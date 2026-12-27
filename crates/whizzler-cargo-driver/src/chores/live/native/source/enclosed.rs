//! Helpers that run entirely on the guest side of an existing bridge.
//! Only their bodies can vary. Nothing here adds an ABI for an application
//! type, a receiver or an arbitrary instantiation of a generic function.

use super::{Files, Names, Source, identifiers, rust, tokens};
use proc_macro2::{Delimiter, TokenStream, TokenTree};
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
    ops::Range,
    path::PathBuf,
};
use syn::{Attribute, ImplItem, Item, Signature, Type, UseTree, ext::IdentExt, spanned::Spanned};

#[derive(Default)]
pub(super) struct Context {
    pub functions: Vec<Function>,
    pub host: Vec<Range<usize>>,
    pub aliases: Vec<(String, String)>,
    data: Vec<(String, Range<usize>)>,
    excluded: Names,
}

pub(super) struct Function {
    pub name: String,
    pub body: Range<usize>,
    item: Range<usize>,
    owner: Option<String>,
}

pub(super) fn ordinary(attrs: &[Attribute]) -> bool {
    attrs.iter().all(|a| {
        ["doc", "allow", "inline", "must_use"]
            .iter()
            .any(|n| a.path().is_ident(n))
    })
}

pub(super) fn name(id: &syn::Ident) -> String {
    id.unraw().to_string()
}

impl Context {
    pub fn needed(&self, names: &Names) -> bool {
        self.data.iter().any(|(id, _)| names.contains(id))
    }

    pub fn function(
        &mut self,
        attrs: &[Attribute],
        sig: &Signature,
        item: Range<usize>,
        body: Range<usize>,
        owner: Option<&str>,
    ) {
        if ordinary(attrs)
            && sig.asyncness.is_none()
            && sig.abi.is_none()
            && sig.constness.is_none()
            && sig.variadic.is_none()
            && matches!(sig.safety, syn::Safety::Default)
        {
            self.functions.push(Function {
                name: name(&sig.ident),
                body,
                item,
                owner: owner.map(str::to_owned),
            });
        } else {
            self.host.push(item);
        }
    }

    // These declarations are copied verbatim, including their visibility.
    // A trait implementation can be invoked implicitly (e.g. Drop). Treat
    // that use of the type as host code, never as an ordinary named call.
    pub fn definition(&mut self, item: &Item) -> Option<String> {
        let id = match item {
            Item::Struct(s) => &s.ident,
            Item::Enum(e) => &e.ident,
            Item::Type(t) => &t.ident,
            Item::Const(c) => &c.ident,
            Item::Static(s) => {
                self.excluded.insert(name(&s.ident));
                return None;
            }
            Item::Impl(i) if i.trait_.is_none() && i.unsafety.is_none() && ordinary(&i.attrs) => {
                let Type::Path(p) = i.self_ty.as_ref() else {
                    return None;
                };
                let owner = name(&p.path.segments.last()?.ident);
                for m in &i.items {
                    if let ImplItem::Fn(f) = m {
                        self.function(
                            &f.attrs,
                            &f.sig,
                            f.span().byte_range(),
                            f.block.span().byte_range(),
                            Some(&owner),
                        );
                    } else {
                        self.host.push(m.span().byte_range());
                    }
                }
                return Some(owner);
            }
            _ => return None,
        };
        self.data.push((name(id), item.span().byte_range()));
        Some(name(id))
    }

    pub fn import(&mut self, tree: &UseTree) {
        self.aliases(tree, None);
    }

    fn aliases(&mut self, tree: &UseTree, parent: Option<&syn::Ident>) {
        match tree {
            UseTree::Rename(r) => {
                let id = if r.ident == "self" {
                    parent.unwrap_or(&r.ident)
                } else {
                    &r.ident
                };
                self.aliases.push((name(&r.rename), name(id)));
            }
            UseTree::Path(p) => self.aliases(&p.tree, Some(&p.ident)),
            UseTree::Group(g) => {
                for tree in &g.items {
                    self.aliases(tree, parent);
                }
            }
            _ => (),
        }
    }
}

type Edges = BTreeMap<String, Names>;

fn reachable(graph: &Edges, start: &Names) -> Names {
    let mut seen = start.clone();
    let mut todo: Vec<_> = start.iter().collect();
    while let Some(n) = todo.pop() {
        for next in graph.get(n).into_iter().flatten() {
            if seen.insert(next.clone()) {
                todo.push(next);
            }
        }
    }
    seen
}

fn known_attribute(attr: TokenStream) -> bool {
    let Ok(meta) = syn::parse2::<syn::Meta>(attr) else {
        return false;
    };
    let Some(id) = meta.path().get_ident() else {
        return false;
    };
    if id == "derive" {
        let syn::Meta::List(list) = meta else {
            return false;
        };
        let mut derives = Names::new();
        identifiers(list.tokens, &mut derives);
        return derives.iter().all(|n| {
            [
                "Clone",
                "Copy",
                "Debug",
                "Default",
                "PartialEq",
                "Eq",
                "PartialOrd",
                "Ord",
                "Hash",
            ]
            .contains(&n.as_str())
        });
    }
    [
        "doc",
        "allow",
        "warn",
        "deny",
        "forbid",
        "inline",
        "must_use",
        "repr",
        "cfg",
        "test",
        "non_exhaustive",
        "default",
        "cold",
        "deprecated",
        "track_caller",
    ]
    .contains(&id.to_string().as_str())
}

// A generated or included caller can retain a direct call in the host even
// after a successful guest link. Limit this path to known Rust expansions.
pub(super) fn opaque(stream: TokenStream) -> bool {
    let mut tokens = stream.into_iter().peekable();
    let bang = |t: Option<&TokenTree>| matches!(t, Some(TokenTree::Punct(p)) if p.as_char() == '!');
    while let Some(token) = tokens.next() {
        match token {
            TokenTree::Punct(p) if p.as_char() == '#' => {
                if bang(tokens.peek()) {
                    tokens.next();
                }
                let Some(TokenTree::Group(g)) = tokens.next() else {
                    return true;
                };
                if g.delimiter() != Delimiter::Bracket || !known_attribute(g.stream()) {
                    return true;
                }
            }
            TokenTree::Ident(id) if bang(tokens.peek()) => {
                tokens.next();
                // Distinguish "name!(...)" from "name != ..." and "if !(...)".
                if id == "macro_rules"
                    || (matches!(tokens.peek(), Some(TokenTree::Group(_)))
                        && ![
                            "assert",
                            "assert_eq",
                            "assert_ne",
                            "cfg",
                            "dbg",
                            "debug_assert",
                            "debug_assert_eq",
                            "debug_assert_ne",
                            "eprint",
                            "eprintln",
                            "format",
                            "format_args",
                            "matches",
                            "panic",
                            "print",
                            "println",
                            "todo",
                            "unimplemented",
                            "unreachable",
                            "vec",
                            "write",
                            "writeln",
                            "if",
                            "while",
                            "return",
                            "break",
                            "else",
                        ]
                        .contains(&id.to_string().as_str()))
                {
                    return true;
                }
            }
            TokenTree::Group(g) if opaque(g.stream()) => return true,
            _ => (),
        }
    }
    false
}

// Each identifier is a *possible* edge, never evidence of unique resolution.
// Overlap between modules, shadowing and glob imports can therefore pull in
// extra callers or force a restart. rustc does the actual name resolution.
pub(super) fn callers(
    files: &Files,
    sources: &BTreeMap<&PathBuf, Source>,
    edited: &Names,
    changed: &mut BTreeSet<usize>,
    names: &mut Names,
) -> io::Result<Names> {
    let mut deps = Edges::new();
    let mut host = Names::new();
    let mut entries = BTreeMap::new();
    let mut data = Names::new();
    let mut excluded = Names::new();
    for (path, src) in sources {
        excluded.extend(src.context.excluded.iter().cloned());
        let text = rust(files, path)?;
        if opaque(tokens(&text)?) {
            return Err(io::Error::other(
                "cannot verify generated callers of edited helpers",
            ));
        }
        let mut add = |id: &str, span: &Range<usize>| -> io::Result<()> {
            let used = deps.entry(id.to_owned()).or_default();
            identifiers(tokens(&text[span.clone()])?, used);
            if used.contains("mod") {
                return Err(io::Error::other("cannot verify nested module callers"));
            }
            Ok(())
        };
        for f in &src.context.functions {
            add(&f.name, &f.item)?;
        }
        for (name, span) in &src.added {
            add(name.trim_start_matches("r#"), span)?;
        }
        for (name, span) in &src.context.data {
            data.insert(name.clone());
            add(name, span)?;
        }
        for f in &src.context.functions {
            if let Some(owner) = &f.owner {
                deps.entry(f.name.clone())
                    .or_default()
                    .insert(owner.clone());
            }
        }
        for (alias, original) in &src.context.aliases {
            deps.entry(alias.clone())
                .or_default()
                .insert(original.clone());
        }
        for span in &src.context.host {
            identifiers(tokens(&text[span.clone()])?, &mut host);
        }
        for slot in src.slots.values() {
            let mut used = Names::new();
            identifiers(tokens(&text[slot.body.clone()])?, &mut used);
            if used.contains("mod") {
                return Err(io::Error::other("cannot verify nested module callers"));
            }
            entries.insert(slot.id, used);
        }
    }
    if host.contains("mod") {
        return Err(io::Error::other(
            "cannot verify callers in an undiscovered module",
        ));
    }
    let outside = reachable(&deps, &host);
    if let Some(name) = edited.intersection(&outside).next() {
        return Err(io::Error::other(format!(
            "{name} has a caller outside the native entries"
        )));
    }
    let mut reverse = Edges::new();
    for (user, uses) in &deps {
        for dependency in uses {
            reverse
                .entry(dependency.clone())
                .or_default()
                .insert(user.clone());
        }
    }
    let affected = reachable(&reverse, edited);
    let mut roots = Names::new();
    for (id, used) in entries {
        if changed.contains(&id) || !used.is_disjoint(&affected) {
            changed.insert(id);
            roots.extend(used);
        }
    }
    let inside = reachable(&deps, &roots);
    if let Some(name) = edited.difference(&inside).next() {
        return Err(io::Error::other(format!(
            "{name} has no verified native caller"
        )));
    }
    excluded.extend(data.intersection(&outside).cloned());
    names.extend(inside);
    Ok(excluded)
}
