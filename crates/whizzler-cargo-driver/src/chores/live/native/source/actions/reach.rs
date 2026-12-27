//! Which entry points could a worker with no verified pin actually use?
//!
//! Every possible visible target remains an edge, including function values,
//! cross-crate aliases and unresolved method calls. A *private* free function
//! can be named only by its declaring module and that module's descendants.
//! When following a call into another module, use the callee's scope there.

mod qualified;
use super::super::{Names, Slots, enclosed::name, identifiers};
use qualified::Target;
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    path::{Path, PathBuf},
};
use syn::{
    Block, Expr, Item, Pat, Visibility,
    spanned::Spanned,
    visit::{self, Visit},
};

// Internal keys disjoint from Rust identifiers. ".f" is a method,
// "=f" a bare reference with a definite same-module declaration and
// "$n" a formal parameter whose source is supplied by a caller.
type Bindings = BTreeMap<String, Names>;
// Both indices and argument counts include the receiver. If a cfg or
// expansion can shift a parameter, preserve all possible argument sources.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Position {
    index: usize,
    arity: usize,
}

type Calls = BTreeMap<(String, Option<Position>), Names>;

#[derive(Default)]
struct Uses<'a> {
    names: Names,
    aliases: Bindings,
    locals: Vec<Bindings>,
    calls: Calls,
    workers: &'a [Range<usize>],
    functions: Option<&'a Names>,
    worker: Names,
    relative: bool,
}

#[derive(Default)]
struct Bound(Names);

impl<'ast> Visit<'ast> for Bound {
    fn visit_pat_ident(&mut self, pat: &'ast syn::PatIdent) {
        self.0.insert(name(&pat.ident));
        visit::visit_pat_ident(self, pat);
    }
}

impl Uses<'_> {
    fn bind(&mut self, pat: &Pat, values: &Names) {
        let mut bound = Bound::default();
        bound.visit_pat(pat);
        for id in bound.0 {
            self.locals.last_mut().unwrap().insert(id, values.clone());
        }
    }

    fn names_for(&self, path: &syn::ExprPath, call: Option<&syn::ExprCall>) -> Names {
        let Some(last) = path.path.segments.last() else {
            return Names::new();
        };
        let id = name(&last.ident);
        if path.path.segments.len() > 1 || path.qself.is_some() {
            // A qualified path can refer to an associated function as well
            // as to a free function in another module.
            [
                format!(".{id}"),
                qualified::reference(path, call, self.relative).unwrap_or(id),
            ]
            .into()
        } else {
            self.locals
                .iter()
                .rev()
                .find_map(|scope| scope.get(&id).cloned())
                .unwrap_or_else(|| {
                    if self.functions.is_some_and(|f| f.contains(&id)) {
                        [format!("={id}")].into()
                    } else {
                        [id].into()
                    }
                })
        }
    }

    fn record(&mut self, at: usize, names: Names) {
        if self.workers.iter().any(|w| w.contains(&at)) {
            self.worker.extend(names.iter().cloned());
        }
        self.names.extend(names);
    }

    fn values(&mut self, expr: &Expr) -> Names {
        let outer = std::mem::take(&mut self.names);
        self.visit_expr(expr);
        let values = std::mem::replace(&mut self.names, outer);
        self.names.extend(values.iter().cloned());
        values
    }

    fn argument(&mut self, callees: &Names, index: usize, arity: Option<usize>, expr: &Expr) {
        let position = arity.map(|arity| Position { index, arity });
        let values = self.values(expr);
        if !values.is_empty() {
            for id in callees {
                self.calls
                    .entry((Target::new(id).key.to_owned(), position))
                    .or_default()
                    .extend(values.iter().cloned());
            }
        }
    }
}

impl<'ast> Visit<'ast> for Uses<'_> {
    fn visit_block(&mut self, block: &'ast Block) {
        let relative = self.relative;
        // Block-local declarations may shadow an otherwise definite module.
        self.relative &= !block
            .stmts
            .iter()
            .any(|s| matches!(s, syn::Stmt::Item(_) | syn::Stmt::Macro(_)));
        self.locals.push(Bindings::new());
        visit::visit_block(self, block);
        self.relative = relative;
        self.locals.pop();
    }

    fn visit_expr_path(&mut self, path: &'ast syn::ExprPath) {
        self.record(path.span().byte_range().start, self.names_for(path, None));
    }

    fn visit_expr_call(&mut self, call: &'ast syn::ExprCall) {
        let Expr::Path(path) = &*call.func else {
            return visit::visit_expr_call(self, call);
        };
        let callees = self.names_for(path, Some(call));
        self.record(path.span().byte_range().start, callees.clone());
        let arity = qualified::call_arity(call);
        for (index, arg) in call.args.iter().enumerate() {
            self.argument(&callees, index, arity, arg);
        }
    }

    fn visit_expr_method_call(&mut self, call: &'ast syn::ExprMethodCall) {
        let method = [format!(".{}", name(&call.method))].into();
        let arity = qualified::method_arity(call);
        self.argument(&method, 0, arity, &call.receiver);
        for (index, arg) in call.args.iter().enumerate() {
            self.argument(&method, index + 1, arity, arg);
        }
        self.record(call.method.span().byte_range().start, method);
    }

    fn visit_macro(&mut self, m: &'ast syn::Macro) {
        // Token arguments may contain callbacks. Resolve lexical locals here
        // too, e.g. the future being awaited in a select! arm.
        let mut all = Names::new();
        identifiers(m.tokens.clone(), &mut all);
        let mut refs = Names::new();
        for id in all {
            if let Some(local) = self.locals.iter().rev().find_map(|scope| scope.get(&id)) {
                refs.extend(local.iter().cloned());
            } else {
                refs.insert(format!(".{id}"));
                refs.insert(id);
            }
        }
        self.record(m.span().byte_range().start, refs);
    }

    fn visit_item_use(&mut self, item: &'ast syn::ItemUse) {
        let mut imports = BTreeMap::new();
        super::import(&mut imports, "", &item.tree);
        for (alias, path) in imports {
            if let Some(target) = path.rsplit("::").next() {
                self.aliases
                    .entry(alias.trim_start_matches("r#").into())
                    .or_default()
                    .insert(target.trim_start_matches("r#").into());
            }
        }
    }

    fn visit_expr_if(&mut self, branch: &'ast syn::ExprIf) {
        let Expr::Let(binding) = &*branch.cond else {
            return visit::visit_expr_if(self, branch);
        };
        let values = self.values(&binding.expr);
        self.locals.push(Bindings::new());
        self.bind(&binding.pat, &values);
        self.visit_block(&branch.then_branch);
        self.locals.pop();
        if let Some((_, otherwise)) = &branch.else_branch {
            self.visit_expr(otherwise);
        }
    }

    fn visit_expr_for_loop(&mut self, loop_: &'ast syn::ExprForLoop) {
        let values = self.values(&loop_.expr);
        self.locals.push(Bindings::new());
        self.bind(&loop_.pat, &values);
        self.visit_block(&loop_.body);
        self.locals.pop();
    }

    fn visit_expr_match(&mut self, branch: &'ast syn::ExprMatch) {
        let values = self.values(&branch.expr);
        for arm in &branch.arms {
            self.locals.push(Bindings::new());
            self.bind(&arm.pat, &values);
            visit::visit_arm(self, arm);
            self.locals.pop();
        }
    }

    fn visit_expr_closure(&mut self, closure: &'ast syn::ExprClosure) {
        // A closure parameter shadows a free function of the same name. If
        // it feeds an unknown nested submission we cannot prove the source
        // of that parameter, so retain the unresolved reference there.
        let span = closure.span().byte_range();
        self.locals.push(Bindings::new());
        if !self.workers.iter().any(|w| span.contains(&w.start)) {
            for input in &closure.inputs {
                self.bind(input, &Names::new());
            }
        }
        self.visit_expr(&closure.body);
        self.locals.pop();
    }

    fn visit_local(&mut self, local: &'ast syn::Local) {
        let mut values = Names::new();
        if let Some(init) = &local.init {
            values = self.values(&init.expr);
            if let Some((_, else_expr)) = &init.diverge {
                self.visit_expr(else_expr);
            }
        }
        self.bind(&local.pat, &values);
    }

    fn visit_expr_assign(&mut self, assign: &'ast syn::ExprAssign) {
        let values = self.values(&assign.right);
        if let Expr::Path(left) = &*assign.left
            && let Some(id) = left.path.get_ident()
            && let Some(binding) = self
                .locals
                .iter_mut()
                .rev()
                .find_map(|s| s.get_mut(&name(id)))
        {
            binding.extend(values);
        } else {
            self.visit_expr(&assign.left);
        }
    }
}

fn expand(aliases: &BTreeMap<String, Names>, names: &mut Names) {
    let mut pending = names.clone();
    while let Some(id) = pending.pop_first() {
        let bare = Target::new(&id).key;
        if let Some(next) = aliases.get(bare) {
            for target in next {
                let next = target.clone();
                if names.insert(next.clone()) {
                    pending.insert(next);
                }
            }
        }
    }
}

#[derive(Clone, Default)]
struct Scope {
    unit: usize,
    module: PathBuf,
}

enum Access {
    Module,
    Parent,
    Crate,
    Public,
}

impl Access {
    fn of(vis: &Visibility) -> Self {
        match vis {
            Visibility::Inherited => Self::Module,
            Visibility::Restricted(v) if v.path.is_ident("self") => Self::Module,
            Visibility::Restricted(v) if v.path.is_ident("super") => Self::Parent,
            Visibility::Restricted(_) => Self::Crate,
            Visibility::Public(_) => Self::Public,
        }
    }
    fn visible(&self, declaration: &Scope, caller: &Scope) -> bool {
        match self {
            Self::Public => true,
            Self::Crate => declaration.unit == caller.unit,
            Self::Parent => {
                declaration.unit == caller.unit
                    && declaration
                        .module
                        .parent()
                        .is_none_or(|p| caller.module.starts_with(p))
            }
            Self::Module => {
                declaration.unit == caller.unit && caller.module.starts_with(&declaration.module)
            }
        }
    }
}

struct Definition {
    name: String,
    access: Access,
    scope: Scope,
    entry: Option<usize>,
    unconditional: bool,
    arity: Option<usize>,
    uses: Names,
    worker: Names,
    calls: Calls,
}

#[derive(Default)]
pub(super) struct Declarations(Vec<Definition>);
struct Module<'a> {
    path: &'a Path,
    unconditional: bool,
    functions: Names,
    workers: &'a [Range<usize>],
}

impl Declarations {
    pub(super) fn collect(file: &syn::File, workers: &[Range<usize>]) -> Self {
        let mut out = Self::default();
        out.items(
            &file.items,
            Path::new(""),
            workers,
            qualified::ordinary(&file.attrs),
        );
        out
    }

    fn items(
        &mut self,
        items: &[Item],
        module: &Path,
        workers: &[Range<usize>],
        unconditional: bool,
    ) {
        let local = Module {
            path: module,
            unconditional,
            workers,
            functions: items
                .iter()
                .filter_map(|item| match item {
                    Item::Fn(f) if super::ordinary(&f.attrs) => Some(name(&f.sig.ident)),
                    _ => None,
                })
                .collect(),
        };
        for item in items {
            match item {
                Item::Mod(m) => {
                    if let Some((_, nested)) = &m.content {
                        self.items(
                            nested,
                            &module.join(name(&m.ident)),
                            workers,
                            unconditional && qualified::ordinary(&m.attrs),
                        );
                    }
                }
                // Cargo builds a normal development binary. Rust's test
                // harness functions have no callers in this process.
                Item::Fn(f) if !f.attrs.iter().any(|a| a.path().is_ident("test")) => {
                    self.body(
                        &local,
                        &f.sig,
                        Access::of(&f.vis),
                        &f.block,
                        true,
                        qualified::ordinary(&f.attrs),
                    );
                }
                Item::Impl(i) => {
                    for member in &i.items {
                        if let syn::ImplItem::Fn(f) = member {
                            let access = if i.trait_.is_some() {
                                Access::Public
                            } else {
                                Access::of(&f.vis)
                            };
                            self.body(
                                &local,
                                &f.sig,
                                access,
                                &f.block,
                                false,
                                qualified::ordinary(&i.attrs) && qualified::ordinary(&f.attrs),
                            );
                        }
                    }
                }
                Item::Trait(t) => {
                    for member in &t.items {
                        if let syn::TraitItem::Fn(f) = member
                            && let Some(block) = &f.default
                        {
                            self.body(
                                &local,
                                &f.sig,
                                Access::of(&t.vis),
                                block,
                                false,
                                qualified::ordinary(&t.attrs) && qualified::ordinary(&f.attrs),
                            );
                        }
                    }
                }
                Item::Const(c) => self.value(module, &c.ident, &c.vis, &c.expr),
                Item::Static(s) => self.value(module, &s.ident, &s.vis, &s.expr),
                _ => (),
            }
        }
    }

    fn value(&mut self, module: &Path, id: &syn::Ident, vis: &Visibility, value: &Expr) {
        let mut refs = Uses::default();
        refs.visit_expr(value);
        self.0.push(Definition {
            name: name(id),
            access: Access::of(vis),
            scope: Scope {
                module: module.into(),
                ..Scope::default()
            },
            entry: None,
            unconditional: false,
            arity: None,
            uses: refs.names,
            worker: Names::new(),
            calls: refs.calls,
        });
    }

    fn body(
        &mut self,
        module: &Module<'_>,
        sig: &syn::Signature,
        access: Access,
        block: &Block,
        free: bool,
        ordinary: bool,
    ) {
        let mut refs = Uses {
            workers: module.workers,
            relative: free && sig.generics.params.is_empty(),
            functions: Some(&module.functions),
            locals: vec![Bindings::new()],
            ..Uses::default()
        };
        for (index, arg) in sig.inputs.iter().enumerate() {
            let source = [format!("${index}")].into();
            match arg {
                syn::FnArg::Typed(t) => refs.bind(&t.pat, &source),
                syn::FnArg::Receiver(_) => {
                    refs.locals[0].insert("self".into(), source);
                }
            }
        }
        refs.visit_block(block);
        expand(&refs.aliases, &mut refs.worker);
        expand(&refs.aliases, &mut refs.names);
        for values in refs.calls.values_mut() {
            expand(&refs.aliases, values);
        }
        let id = name(&sig.ident);
        self.0.push(Definition {
            name: if free { id } else { format!(".{id}") },
            unconditional: module.unconditional && free && ordinary,
            arity: (ordinary
                && sig.variadic.is_none()
                && sig.inputs.iter().all(|arg| match arg {
                    syn::FnArg::Typed(t) => t.attrs.is_empty(),
                    syn::FnArg::Receiver(r) => r.attrs.is_empty(),
                }))
            .then_some(sig.inputs.len()),
            access,
            scope: Scope {
                module: module.path.into(),
                ..Scope::default()
            },
            entry: Some(block.span().byte_range().start),
            uses: refs.names,
            worker: refs.worker,
            calls: refs.calls,
        });
    }
}

#[derive(Default)]
pub(in super::super) struct Graph {
    definitions: Vec<Definition>,
    roots: BTreeMap<usize, PathBuf>,
    aliases: BTreeMap<String, Names>,
}

impl Graph {
    pub(in super::super) fn add(
        &mut self,
        unit: usize,
        dir: &Path,
        plan: &mut super::Plan,
        slots: &Slots,
        aliases: &[(String, String)],
    ) {
        // Layout visits each crate root before descending into its children.
        self.roots.entry(unit).or_insert_with(|| dir.to_owned());
        let ids: BTreeMap<_, _> = slots.values().map(|s| (s.body.start, s.id)).collect();
        for mut definition in plan.declarations.0.drain(..) {
            definition.scope.unit = unit;
            definition.scope.module = dir.join(definition.scope.module);
            definition.entry = definition.entry.and_then(|start| ids.get(&start).copied());
            self.definitions.push(definition);
        }
        for (alias, target) in aliases {
            self.aliases
                .entry(alias.clone())
                .or_default()
                .insert(target.clone());
        }
    }

    pub(in super::super) fn affected(self, deps: &[Vec<usize>]) -> BTreeSet<usize> {
        if self.definitions.iter().all(|def| def.worker.is_empty()) {
            return BTreeSet::new();
        }
        // A call may pass through re-exports in any transitive local dependency.
        // A same-named symbol in a sibling package cannot be its target.
        let visible: Vec<_> = (0..deps.len())
            .map(|unit| {
                let mut seen = BTreeSet::new();
                let mut todo = vec![unit];
                while let Some(id) = todo.pop() {
                    if seen.insert(id) {
                        todo.extend(deps[id].iter().copied());
                    }
                }
                seen
            })
            .collect();
        let mut pending = vec![];
        let mut by_name = BTreeMap::<&str, Vec<usize>>::new();
        let mut arguments = BTreeMap::<String, Vec<(usize, Option<Position>, &Names)>>::new();
        for (id, def) in self.definitions.iter().enumerate() {
            by_name.entry(&def.name).or_default().push(id);
            if !def.worker.is_empty() {
                pending.push((id, &def.worker, true));
            }
            for ((callee, position), passed) in &def.calls {
                let mut names = [callee.clone()].into();
                expand(&self.aliases, &mut names);
                for target in names {
                    arguments
                        .entry(target)
                        .or_default()
                        .push((id, *position, passed));
                }
            }
        }
        let mut seen = BTreeSet::new();
        let mut parameters = BTreeSet::new();
        let mut blocked = BTreeSet::new();
        let reachable = |from: &Definition, to: &Definition| {
            visible[from.scope.unit].contains(&to.scope.unit)
                && to.access.visible(&to.scope, &from.scope)
        };
        while let Some((owner, uses, handed_off)) = pending.pop() {
            let caller = &self.definitions[owner];
            // Follow formal parameters back to their actual arguments only
            // when the parameter itself is handed to an unverified worker.
            // Normal forward calls already include the argument expressions.
            let mut names = uses.clone();
            expand(&self.aliases, &mut names);
            for reference in names {
                if let Some(index) = reference
                    .strip_prefix('$')
                    .and_then(|n| n.parse::<usize>().ok())
                {
                    if handed_off && parameters.insert((owner, index)) {
                        let parameter = caller.arity.map(|arity| Position { index, arity });
                        for &(source, position, values) in
                            arguments.get(&caller.name).into_iter().flatten()
                        {
                            if parameter
                                .zip(position)
                                .is_some_and(|(formal, actual)| formal != actual)
                            {
                                continue;
                            }
                            if reachable(&self.definitions[source], caller) {
                                pending.push((source, values, true));
                            }
                        }
                    }
                    continue;
                }
                let target = Target::new(&reference);
                let Some(candidates) = by_name.get(target.key) else {
                    continue;
                };
                let exact = if reference.starts_with('=') {
                    Some(caller.scope.module.clone())
                } else {
                    target.exact_module(
                        &caller.scope,
                        &self.roots[&caller.scope.unit],
                        candidates,
                        &self.definitions,
                    )
                };
                for &id in candidates {
                    let def = &self.definitions[id];
                    if exact.as_ref().is_some_and(|module| {
                        caller.scope.unit != def.scope.unit || module != &def.scope.module
                    }) || target
                        .arity
                        .zip(def.arity)
                        .is_some_and(|(asked, declared)| asked != declared)
                    {
                        continue;
                    }
                    if reachable(caller, def) && seen.insert(id) {
                        if let Some(entry) = def.entry {
                            blocked.insert(entry);
                        }
                        pending.push((id, &def.uses, false));
                    }
                }
            }
        }
        blocked
    }
}
