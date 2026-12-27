//! Check lexical bindings for every item actually copied to an image, on
//! both extraction paths. Omitting a host-only macro or local module can
//! otherwise silently switch a call to the prelude or an extern crate.
use super::{
    Files, Layout, Names,
    enclosed::name,
    leaf::{Imports, bindings_of},
    rust,
};
use proc_macro2::{TokenStream, TokenTree};
use std::{
    io,
    path::{Path, PathBuf},
};
use syn::{Item, UseTree};

#[derive(Default)]
pub(super) struct References {
    names: Names,
    macros: Names,
}

impl References {
    pub(super) fn record(&mut self, stream: TokenStream, used: Names) {
        self.names.extend(used);
        self.calls(stream);
    }

    // Macro arguments are token streams and can contain further invocations.
    fn calls(&mut self, stream: TokenStream) {
        let mut tokens = stream.into_iter().peekable();
        let mut colons = 0;
        while let Some(token) = tokens.next() {
            match token {
                TokenTree::Punct(p) if p.as_char() == ':' => {
                    colons += 1;
                    continue;
                }
                TokenTree::Ident(id)
                    if colons < 2
                        && matches!(tokens.peek(), Some(TokenTree::Punct(p)) if p.as_char() == '!') =>
                {
                    tokens.next();
                    if matches!(tokens.peek(), Some(TokenTree::Group(_))) {
                        self.macros.insert(name(&id));
                    }
                }
                TokenTree::Group(g) => self.calls(g.stream()),
                _ => (),
            }
            colons = 0;
        }
    }
}

impl Layout {
    pub(super) fn verify_bindings(
        &self,
        files: &Files,
        path: &Path,
        scope: &str,
        refs: &References,
    ) -> io::Result<()> {
        if refs.names.is_empty() {
            return Ok(());
        }
        let unit = self.originals[path].unit;
        let empty = Imports::default();
        let imports = self.imports.get(&unit).unwrap_or(&empty);
        if refs.macros.is_empty() && imports.registry.is_empty() {
            return Ok(());
        }
        // Named imports are local to a module. Textual macro scope extends
        // from its ancestors, including inline ancestors of a file module.
        let mut current = path;
        let mut nested = scope
            .split("::")
            .filter(|s| !s.is_empty())
            .map(|s| s.trim_start_matches("r#"))
            .collect::<PathBuf>();
        loop {
            let file =
                syn::parse_str::<syn::File>(&rust(files, current)?).map_err(io::Error::other)?;
            let mut attrs = &file.attrs;
            let mut items = &file.items;
            for part in &nested {
                verify_macros(files, imports, attrs, items, &refs.macros)?;
                let m = items
                    .iter()
                    .find_map(|item| match item {
                        Item::Mod(m) if m.content.is_some() && part == name(&m.ident).as_str() => {
                            Some(m)
                        }
                        _ => None,
                    })
                    .ok_or_else(|| io::Error::other("unknown native module scope"))?;
                attrs = &m.attrs;
                items = &m.content.as_ref().unwrap().1;
            }
            verify_macros(files, imports, attrs, items, &refs.macros)?;
            if current == path {
                verify_imports(items, imports, refs)?;
            }
            let original = &self.originals[current];
            let Some(parent) = &original.parent else {
                return Ok(());
            };
            if refs.macros.is_empty() {
                return Ok(());
            }
            nested = original
                .dir
                .parent()
                .and_then(|p| p.strip_prefix(&self.originals[parent].dir).ok())
                .ok_or_else(|| io::Error::other("unknown native parent scope"))?
                .to_owned();
            current = parent;
        }
    }
}

fn verify_imports(items: &[Item], imports: &Imports, refs: &References) -> io::Result<()> {
    fn external_roots(tree: &UseTree, roots: &mut Names) {
        match tree {
            UseTree::Group(g) => {
                for child in &g.items {
                    external_roots(child, roots);
                }
            }
            UseTree::Path(p) => {
                roots.insert(name(&p.ident));
            }
            _ => (),
        }
    }
    let mut locals = Names::new();
    let mut external = Names::new();
    for item in items {
        let id = match item {
            Item::Use(u) => {
                let mut bound = Vec::new();
                let explicit = bindings_of(&u.tree, "", &mut bound).is_some();
                if bound.iter().any(|s| refs.macros.contains(s)) {
                    return Err(io::Error::other("cannot verify a locally imported macro"));
                }
                if u.leading_colon.is_none()
                    && (!explicit || bound.iter().any(|s| refs.names.contains(s)))
                {
                    external_roots(&u.tree, &mut external);
                }
                locals.extend(bound);
                continue;
            }
            Item::Mod(m) => &m.ident,
            Item::Type(t) => &t.ident,
            Item::Enum(t) => &t.ident,
            Item::Struct(t) => &t.ident,
            Item::Trait(t) => &t.ident,
            Item::Union(t) => &t.ident,
            Item::ExternCrate(c) => c.rename.as_ref().map_or(&c.ident, |(_, id)| id),
            _ => continue,
        };
        locals.insert(name(id));
    }
    for root in locals.intersection(&imports.registry) {
        if external.contains(root) || refs.names.contains(root) {
            return Err(io::Error::other(format!(
                "registry name {root} is shadowed"
            )));
        }
    }
    Ok(())
}

fn verify_macros(
    files: &Files,
    imports: &Imports,
    attrs: &[syn::Attribute],
    items: &[Item],
    calls: &Names,
) -> io::Result<()> {
    if calls.is_empty() {
        return Ok(());
    }
    let macro_use = |a: &syn::Attribute| {
        a.path().is_ident("macro_use")
            || a.path().is_ident("cfg_attr")
                && matches!(&a.meta, syn::Meta::List(l) if l.tokens.to_string().contains("macro_use"))
    };
    let shadow = attrs
        .iter()
        .any(|a| a.path().is_ident("no_implicit_prelude"))
        || items.iter().any(|item| match item {
            Item::Macro(m) => m.ident.as_ref().is_none_or(|id| calls.contains(&name(id))),
            Item::Mod(m) => m.attrs.iter().any(macro_use),
            Item::ExternCrate(c) if c.attrs.iter().any(macro_use) => !imports
                .macros
                .get(&name(&c.ident))
                .is_some_and(|path| attributes_only(files, path)),
            _ => false,
        });
    if shadow {
        return Err(io::Error::other(
            "cannot verify macro bindings for the edited functions",
        ));
    }
    Ok(())
}

fn attributes_only(files: &Files, root: &Path) -> bool {
    let Ok(text) = rust(files, root) else {
        return false;
    };
    let Ok(file) = syn::parse_str::<syn::File>(&text) else {
        return false;
    };
    file.attrs.iter().all(|a| a.path().is_ident("doc"))
        && file.items.iter().all(|item| match item {
            Item::Fn(f) => f
                .attrs
                .iter()
                .all(|a| a.path().is_ident("doc") || a.path().is_ident("proc_macro_attribute")),
            Item::Use(u) => u.attrs.is_empty(),
            Item::Mod(m) => {
                m.attrs
                    .iter()
                    .all(|a| a.path().is_ident("doc") || a.path().is_ident("cfg"))
                    && m.attrs.iter().any(|a| {
                        a.path().is_ident("cfg")
                            && a.parse_args::<syn::Ident>().is_ok_and(|id| id == "test")
                    })
            }
            _ => false,
        })
}
