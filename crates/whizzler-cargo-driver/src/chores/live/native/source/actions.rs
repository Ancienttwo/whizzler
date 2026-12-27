//! Host-only callers can tie several bridged calls into one action. Insert
//! guards inside functions and callbacks, so saving a callback does not save
//! an obsolete generation. A one-shot thread instead captures at submission.

mod reach;
use super::{Names, Slots, enclosed::ordinary};
pub(super) use reach::Graph;
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};
use syn::{
    Block, Expr, ExprCall, ExprClosure, ExprMethodCall, Item, Pat, ReturnType, Signature, Stmt,
    UseTree,
    spanned::Spanned,
    visit::{self, Visit},
};

const GUARD: &str = "let __wz_guard = ::wz_native_gate::enter();";

#[derive(Default)]
pub(super) struct Plan {
    pub edits: Vec<(Range<usize>, String)>,
    pub futures: bool,
    workers: Vec<Range<usize>>,
    declarations: reach::Declarations,
}

impl Plan {
    pub fn inspect(file: &syn::File, text: &str, slots: &Slots) -> Self {
        let mut plan = Self::default();
        let mut scan = Scan {
            text,
            plan: &mut plan,
            slots: slots.values().map(|s| s.body.start).collect(),
            scopes: Vec::new(),
            imports: vec![],
            services: vec![],
        };
        scan.visit_file(file);
        plan.declarations = reach::Declarations::collect(file, &plan.workers);
        plan
    }
}

struct Scan<'a> {
    text: &'a str,
    plan: &'a mut Plan,
    slots: BTreeSet<usize>,
    scopes: Vec<String>,
    imports: Vec<BTreeMap<String, String>>,
    services: Vec<Names>,
}

fn service_names(items: &[Item]) -> Names {
    items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) if instrument(&f.attrs) && is_service(&f.block) => {
                Some(f.sig.ident.to_string())
            }
            _ => None,
        })
        .collect()
}

fn import(aliases: &mut BTreeMap<String, String>, prefix: &str, tree: &UseTree) {
    let join = |name: &str| match (prefix, name) {
        ("", _) => name.into(),
        (_, "self") => prefix.into(),
        _ => format!("{prefix}::{name}"),
    };
    match tree {
        UseTree::Path(p) => import(aliases, &join(&p.ident.to_string()), &p.tree),
        UseTree::Group(g) => {
            for item in &g.items {
                import(aliases, prefix, item);
            }
        }
        UseTree::Name(n) => {
            let full = join(&n.ident.to_string());
            aliases.insert(full.rsplit("::").next().unwrap().to_owned(), full);
        }
        UseTree::Rename(r) => {
            aliases.insert(r.rename.to_string(), join(&r.ident.to_string()));
        }
        UseTree::Glob(_) if prefix == "std::thread" => {
            for name in ["spawn", "scope", "Builder"] {
                aliases.insert(name.to_owned(), join(name));
            }
        }
        UseTree::Glob(_) => (),
    }
}

fn imports<'a>(items: impl Iterator<Item = &'a Item>) -> BTreeMap<String, String> {
    let mut aliases = BTreeMap::new();
    for item in items {
        if let Item::Use(u) = item
            && ordinary(&u.attrs)
        {
            import(&mut aliases, "", &u.tree);
        }
    }
    aliases
}

fn path(expr: &Expr) -> String {
    match expr {
        Expr::Path(p) => p
            .path
            .segments
            .iter()
            .map(|s| s.ident.to_string())
            .collect::<Vec<_>>()
            .join("::"),
        _ => String::new(),
    }
}

fn ordinary_fn(sig: &Signature) -> bool {
    sig.abi.is_none()
        && sig.constness.is_none()
        && sig.variadic.is_none()
        && matches!(sig.safety, syn::Safety::Default)
}

fn instrument(attrs: &[syn::Attribute]) -> bool {
    ordinary(attrs)
        && attrs
            .iter()
            .all(|a| matches!(a.style, syn::AttrStyle::Outer))
}

// Keep the entire original parameter in the action, even if a field is
// overwritten before its first read. Otherwise async move can capture just
// one field and drop the remaining fields outside the version's scope.
struct Capture<'a>(&'a mut String);

impl<'ast> Visit<'ast> for Capture<'_> {
    fn visit_pat_ident(&mut self, pat: &'ast syn::PatIdent) {
        self.0.push_str(&format!("let _ = &{};", pat.ident));
        visit::visit_pat_ident(self, pat);
    }
}

// A blocking GUI run loop invokes fresh callbacks as events arrive. Never
// surround the lifetime of the application with a synchronous guard.
fn dispatch(expr: &Expr) -> bool {
    match expr {
        Expr::MethodCall(m) => {
            (matches!(
                m.method.to_string().as_str(),
                "run" | "run_app" | "run_return"
            ) && m.args.iter().any(|arg| matches!(arg, Expr::Closure(_))))
                || dispatch(&m.receiver)
        }
        Expr::Try(t) => dispatch(&t.expr),
        Expr::Await(a) => dispatch(&a.base),
        _ => false,
    }
}

// Wait for the next item outside a guard. In particular, a service waiting
// on an empty channel must not retain the previous action or block migration.
fn receive(expr: &Expr) -> bool {
    match expr {
        Expr::MethodCall(m) => {
            matches!(
                m.method.to_string().as_str(),
                "recv" | "recv_timeout" | "blocking_recv" | "read_line" | "accept" | "incoming"
            ) || (matches!(
                m.method.to_string().as_str(),
                "iter" | "into_iter" | "next" | "lines"
            ) && matches!(
                path(&m.receiver).as_str(),
                "rx" | "jobs" | "events" | "receiver" | "stdin" | "lines"
            )) || receive(&m.receiver)
        }
        Expr::Call(c) => {
            path(&c.func).rsplit("::").next() == Some("stdin") || c.args.iter().any(receive)
        }
        Expr::Let(l) => receive(&l.expr),
        Expr::Try(t) => receive(&t.expr),
        Expr::Await(a) => receive(&a.base),
        Expr::Match(m) => receive(&m.expr),
        Expr::Paren(p) => receive(&p.expr),
        _ => false,
    }
}

fn service(expr: &Expr, main: bool) -> Option<(&Block, usize)> {
    let block = match expr {
        Expr::ForLoop(f)
            if main
                || receive(&f.expr)
                || matches!(
                    path(&f.expr).as_str(),
                    "rx" | "jobs" | "events" | "receiver"
                ) =>
        {
            &f.body
        }
        Expr::While(w) if main || receive(&w.cond) || matches!(&*w.cond, Expr::Lit(_)) => &w.body,
        Expr::Loop(l) => {
            // For a free-standing recv in a loop, the job begins after recv.
            for stmt in &l.body.stmts {
                match stmt {
                    Stmt::Local(local) if local.init.as_ref().is_some_and(|i| receive(&i.expr)) => {
                        return Some((&l.body, stmt.span().byte_range().end));
                    }
                    Stmt::Expr(e, _) if receive(e) => {
                        return Some((&l.body, stmt.span().byte_range().end));
                    }
                    _ => (),
                }
            }
            // A finite polling loop within a larger action (e.g. a barrier)
            // is not a service boundary. Only classify top-level event loops.
            if !main {
                return None;
            }
            &l.body
        }
        _ => return None,
    };
    Some((block, block.brace_token.span.open().byte_range().end))
}

fn services(block: &Block, main: bool) -> impl Iterator<Item = (&Block, usize)> {
    block.stmts.iter().filter_map(move |s| match s {
        Stmt::Expr(e, _) => service(e, main),
        _ => None,
    })
}

pub(super) fn is_service(block: &Block) -> bool {
    services(block, false).next().is_some()
        || block
            .stmts
            .iter()
            .any(|stmt| matches!(stmt, Stmt::Expr(e, _) if dispatch(e)))
}

fn stream(expr: &Expr) -> bool {
    match expr {
        Expr::Closure(c) => stream(&c.body),
        Expr::Block(b) => is_service(&b.block),
        Expr::Async(a) => is_service(&a.block),
        _ => service(expr, false).is_some(),
    }
}

// A common submission prepares owned captures before returning the future.
// Only allow straight-line bindings from a local or its no-argument method.
// A label, branch, attribute or macro could select a different future. Keep
// the setup in the submitting action and wrap only the actual async tail.
fn future_tail(expr: &Expr) -> Option<&Expr> {
    let Expr::Block(b) = expr else {
        return matches!(expr, Expr::Async(_)).then_some(expr);
    };
    let (Stmt::Expr(tail @ Expr::Async(future), None), setup) = b.block.stmts.split_last()? else {
        return None;
    };
    if b.label.is_some() || !b.attrs.is_empty() || !future.attrs.is_empty() {
        return None;
    }
    for statement in setup {
        let Stmt::Local(binding) = statement else {
            return None;
        };
        let Pat::Ident(id) = &binding.pat else {
            return None;
        };
        let init = binding.init.as_ref()?;
        if !binding.attrs.is_empty()
            || !id.attrs.is_empty()
            || id.subpat.is_some()
            || init.diverge.is_some()
        {
            return None;
        }
        let value = match &*init.expr {
            Expr::MethodCall(m)
                if m.attrs.is_empty() && m.args.is_empty() && m.turbofish.is_none() =>
            {
                &*m.receiver
            }
            other => other,
        };
        if !matches!(value, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.get_ident().is_some())
        {
            return None;
        }
    }
    Some(tail)
}

impl Scan<'_> {
    // A common worker body is just `move || serve(rx)`. Pinning the
    // delegation itself would retain a generation for the worker's life.
    fn delegates(&self, work: &Expr) -> bool {
        let name = match work {
            Expr::Closure(c) => return self.delegates(&c.body),
            Expr::Block(b) => {
                return matches!(b.block.stmts.as_slice(),
                [Stmt::Expr(e, _)] if self.delegates(e));
            }
            Expr::Call(c) => self.callee(&c.func),
            Expr::Path(_) => self.callee(work),
            _ => return false,
        };
        // Only a direct, unqualified reference to an ordinary service in the
        // current module proves delegation. A method or a namesake in another
        // module may be a one-shot job and must inherit the submitter's pin.
        self.services
            .last()
            .is_some_and(|services| services.contains(&name))
    }

    fn callee(&self, e: &Expr) -> String {
        let original = path(e);
        if original.is_empty() {
            return original;
        }
        let first = original.split("::").next().unwrap();
        if let Some(full) = self.imports.iter().rev().find_map(|scope| scope.get(first)) {
            format!("{full}{}", &original[first.len()..])
        } else {
            original
        }
    }

    fn thread_builder(&self, receiver: &Expr) -> bool {
        match receiver {
            Expr::Call(c) => matches!(
                self.callee(&c.func).as_str(),
                "std::thread::Builder::new" | "thread::Builder::new"
            ),
            Expr::MethodCall(m) => self.thread_builder(&m.receiver),
            _ => false,
        }
    }

    fn insert(&mut self, at: usize, text: impl Into<String>) {
        self.plan.edits.push((at..at, text.into()));
    }

    fn uncertain(&mut self, span: Range<usize>) {
        self.plan.workers.push(span);
    }

    fn iteration(&mut self, body: &Block, start: usize, asynchronous: bool) {
        let end = body.brace_token.span.close().byte_range().start;
        // An ordinary guard is !Send. Do not hold it over an await, and
        // don't extract loop bodies into async blocks that change the
        // destination of return, break, continue or ?. Reject affected saves.
        if asynchronous {
            self.uncertain(body.brace_token.span.open().byte_range().end..end);
        } else if let Some(Stmt::Expr(Expr::Match(m), _)) = body
            .stmts
            .iter()
            .find(|s| s.span().byte_range().end == start)
        {
            // Wait before taking the pin, then retain it across both the
            // selected match arm and any remaining statements of this job.
            self.insert(m.match_token.span.byte_range().start, "let __wz_guard;");
            let span = m.expr.span().byte_range();
            self.insert(span.start, "{ let __wz_item = ");
            self.insert(
                span.end,
                "; __wz_guard = ::wz_native_gate::event(); __wz_item }",
            );
        } else {
            self.insert(start, "let __wz_guard = ::wz_native_gate::event();");
        }
    }

    fn function(&mut self, sig: &Signature, block: &Block) {
        if !ordinary_fn(sig) {
            return;
        }
        let brace = block.brace_token.span;
        let start = brace.open().byte_range();
        let end = brace.close().byte_range().start;
        let main = sig.ident == "main";
        let asynchronous = sig.asyncness.is_some();
        if main || is_service(block) {
            for (body, offset) in services(block, main) {
                self.iteration(body, offset, asynchronous);
            }
        } else if !self.slots.contains(&start.start) {
            if asynchronous {
                self.plan.futures = true;
                let mut prefix = String::from("::wz_native_gate::scoped(async move {");
                for arg in &sig.inputs {
                    match arg {
                        syn::FnArg::Receiver(t) if t.attrs.is_empty() => {
                            prefix.push_str("let _ = &self;")
                        }
                        syn::FnArg::Typed(t) if t.attrs.is_empty() => {
                            Capture(&mut prefix).visit_pat(&t.pat)
                        }
                        _ => (),
                    }
                }
                // Preserve the surrounding function's return type for early
                // returns and match arms coercing to a common trait object.
                if let ReturnType::Type(_, ty) = &sig.output {
                    let output = &self.text[ty.span().byte_range()];
                    if !output.contains("impl") && !output.contains('!') {
                        prefix.push_str(&format!(
                            "if false {{ return ::wz_native_gate::return_type::<{output}>(); }}"
                        ));
                    }
                }
                self.insert(start.end, prefix);
                self.visit_block(block);
                self.insert(end, "}).await");
                return;
            }
            if self.text[start.end..end].contains('(') {
                self.insert(start.end, GUARD);
            }
        } else if asynchronous {
            self.plan.futures = true;
        }
        self.visit_block(block);
    }

    fn submit(&mut self, work: &Expr, thread: bool) {
        if self.delegates(work) {
            return;
        }
        if stream(work) {
            self.visit_expr(work);
            return;
        }
        let span = work.span().byte_range();
        if thread {
            self.insert(span.start, "::wz_native_gate::job(");
        } else {
            self.plan.futures = true;
            self.insert(span.start, "::wz_native_gate::scoped(");
        }
        match work {
            Expr::Closure(c) => self.visit_expr(&c.body),
            Expr::Async(a) => self.visit_block(&a.block),
            _ => self.visit_expr(work),
        }
        self.insert(span.end, ")");
    }
}

impl<'ast> Visit<'ast> for Scan<'_> {
    fn visit_file(&mut self, file: &'ast syn::File) {
        self.imports.push(imports(file.items.iter()));
        self.services.push(service_names(&file.items));
        visit::visit_file(self, file);
        self.services.pop();
        self.imports.pop();
    }

    fn visit_block(&mut self, block: &'ast Block) {
        let uses = imports(block.stmts.iter().filter_map(|s| match s {
            Stmt::Item(i) => Some(i),
            _ => None,
        }));
        self.imports.push(uses);
        visit::visit_block(self, block);
        self.imports.pop();
    }

    fn visit_item(&mut self, item: &'ast Item) {
        // Leave constants, statics, macros and attributed expansions alone.
        match item {
            Item::Mod(m) if ordinary(&m.attrs) => {
                if let Some((_, items)) = &m.content {
                    self.imports.push(imports(items.iter()));
                    self.services.push(service_names(items));
                    for item in items {
                        self.visit_item(item);
                    }
                    self.services.pop();
                    self.imports.pop();
                }
            }
            Item::Fn(f) if instrument(&f.attrs) => self.function(&f.sig, &f.block),
            Item::Trait(t) if ordinary(&t.attrs) => {
                for member in &t.items {
                    if let syn::TraitItem::Fn(f) = member
                        && instrument(&f.attrs)
                        && let Some(block) = &f.default
                    {
                        self.function(&f.sig, block);
                    }
                }
            }
            Item::Impl(i) if ordinary(&i.attrs) && i.unsafety.is_none() => {
                for member in &i.items {
                    if let syn::ImplItem::Fn(f) = member
                        && instrument(&f.attrs)
                    {
                        self.function(&f.sig, &f.block);
                    }
                }
            }
            _ => (),
        }
    }

    fn visit_expr_const(&mut self, _: &'ast syn::ExprConst) {}
    fn visit_type(&mut self, _: &'ast syn::Type) {}

    fn visit_macro(&mut self, m: &'ast syn::Macro) {
        use syn::punctuated::Punctuated;
        let name = m.path.segments.last().unwrap().ident.to_string();
        if matches!(
            name.as_str(),
            "println"
                | "print"
                | "eprintln"
                | "eprint"
                | "format"
                | "assert"
                | "assert_eq"
                | "assert_ne"
                | "dbg"
                | "write"
                | "writeln"
        ) && let Ok(args) =
            m.parse_body_with(Punctuated::<Expr, syn::Token![,]>::parse_terminated)
        {
            for arg in args {
                self.visit_expr(&arg);
            }
        }
    }

    fn visit_expr_closure(&mut self, c: &'ast ExprClosure) {
        if c.constness.is_some() || !ordinary(&c.attrs) {
            return;
        }
        let asynchronous = c.asyncness.is_some();
        let body = &*c.body;
        if let Expr::Block(b) = body
            && is_service(&b.block)
        {
            for (block, at) in services(&b.block, false) {
                self.iteration(block, at, asynchronous);
            }
        } else if let Some((block, at)) = service(body, false) {
            self.iteration(block, at, asynchronous);
        } else if !matches!(body, Expr::Async(_)) {
            let span = body.span().byte_range();
            if self.text[span.clone()].contains('(') {
                if asynchronous {
                    self.plan.futures = true;
                    // An AsyncFnMut lends its captures for this invocation.
                    // Moving them again would make the callback one-shot.
                    let mut prefix = String::from("{ ::wz_native_gate::scoped(async {");
                    for pat in &c.inputs {
                        let pat = if let Pat::Type(t) = pat { &*t.pat } else { pat };
                        if let Pat::Ident(id) = pat
                            && id.by_ref.is_none()
                            && id.mutability.is_none()
                            && id.attrs.is_empty()
                        {
                            prefix.push_str(&format!("let {0} = {0};", id.ident));
                        }
                    }
                    self.insert(span.start, prefix);
                    self.visit_expr(body);
                    self.insert(span.end, "}).await }");
                    return;
                }
                if let Expr::Block(b) = body {
                    self.insert(b.block.brace_token.span.open().byte_range().end, GUARD);
                } else {
                    self.insert(span.start, format!("{{ {GUARD}"));
                    self.visit_expr(body);
                    self.insert(span.end, "}");
                    return;
                }
            }
        }
        self.visit_expr(body);
    }

    fn visit_expr_async(&mut self, a: &'ast syn::ExprAsync) {
        if is_service(&a.block) {
            for (body, offset) in services(&a.block, false) {
                self.iteration(body, offset, true);
            }
            self.visit_block(&a.block);
            return;
        }
        self.plan.futures = true;
        let span = a.span().byte_range();
        self.insert(span.start, "::wz_native_gate::deferred(");
        self.visit_block(&a.block);
        self.insert(span.end, ")");
    }

    fn visit_expr_call(&mut self, c: &'ast ExprCall) {
        if c.args.len() == 1 {
            let callee = self.callee(&c.func);
            let arg = &c.args[0];
            if matches!(
                callee.as_str(),
                "std::thread::spawn"
                    | "thread::spawn"
                    | "tokio::task::spawn_blocking"
                    | "tokio::spawn_blocking"
            ) {
                self.submit(arg, true);
                return;
            }
            if matches!(callee.as_str(), "std::thread::scope" | "thread::scope")
                && let Expr::Closure(closure) = arg
                && let Some(Pat::Ident(id)) = closure.inputs.first()
            {
                self.scopes.push(id.ident.to_string());
                self.visit_expr(arg);
                self.scopes.pop();
                return;
            }
            if matches!(
                callee.as_str(),
                "tokio::spawn"
                    | "tokio::task::spawn"
                    | "tokio::task::spawn_local"
                    | "async_std::task::spawn"
            ) {
                self.submit(arg, false);
                return;
            }
            if (callee.ends_with("::spawn") || callee.ends_with("::spawn_local"))
                && let Some(tail) = future_tail(arg)
            {
                self.submit(tail, false);
                return;
            }
        }
        // Also recognize the explicit receiver in Pool::spawn(&pool, job).
        if self.callee(&c.func).rsplit("::").next() == Some("spawn")
            && let Some(work) = c.args.last()
        {
            self.uncertain(work.span().byte_range());
        }
        visit::visit_expr_call(self, c);
    }

    fn visit_expr_method_call(&mut self, c: &'ast ExprMethodCall) {
        if c.method == "spawn" && c.args.len() == 1 {
            let arg = &c.args[0];
            let thread = self.scopes.iter().any(|name| *name == path(&c.receiver))
                || self.thread_builder(&c.receiver);
            if let Some(work) = if thread { Some(arg) } else { future_tail(arg) } {
                self.visit_expr(&c.receiver);
                self.submit(work, thread);
                return;
            }
            self.uncertain(arg.span().byte_range());
        }
        if c.method == "spawn_scoped" && c.args.len() == 2 && self.thread_builder(&c.receiver) {
            self.visit_expr(&c.receiver);
            self.visit_expr(&c.args[0]);
            self.submit(&c.args[1], true);
            return;
        }
        visit::visit_expr_method_call(self, c);
    }
}
