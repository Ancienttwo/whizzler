//! Keep the path on direct references until all the crate's modules are
//! known. A path through a re-export remains ambiguous unless the actual
//! function is declared unconditionally at that exact location.

use super::{Definition, Scope, name};
use std::path::{Path, PathBuf};
use syn::{Attribute, Expr, ExprCall, ExprPath, PathArguments};

pub(super) fn ordinary(attrs: &[Attribute]) -> bool {
    attrs.iter().all(|a| {
        super::super::ordinary(std::slice::from_ref(a))
            || ["deny", "warn", "forbid"]
                .iter()
                .any(|n| a.path().is_ident(n))
    })
}

// These expressions always supply precisely one argument. In particular,
// cfg attributes or a macro at the argument boundary make arity unknown.
fn fixed(expr: &Expr) -> bool {
    match expr {
        Expr::Async(e) => e.attrs.is_empty(),
        Expr::Path(e) => e.attrs.is_empty(),
        Expr::Lit(e) => e.attrs.is_empty(),
        Expr::Reference(e) => e.attrs.is_empty(),
        Expr::Block(e) => e.attrs.is_empty(),
        Expr::Call(e) => e.attrs.is_empty(),
        Expr::MethodCall(e) => e.attrs.is_empty(),
        Expr::Closure(e) => e.attrs.is_empty(),
        _ => false,
    }
}

pub(super) fn call_arity(c: &ExprCall) -> Option<usize> {
    (c.attrs.is_empty() && c.args.iter().all(fixed)).then_some(c.args.len())
}

pub(super) fn method_arity(c: &syn::ExprMethodCall) -> Option<usize> {
    (c.attrs.is_empty() && fixed(&c.receiver) && c.args.iter().all(fixed))
        .then_some(c.args.len() + 1)
}

pub(super) fn reference(
    path: &ExprPath,
    call: Option<&ExprCall>,
    relative: bool,
) -> Option<String> {
    if path.qself.is_some()
        || path.path.leading_colon.is_some()
        || !path.attrs.is_empty()
        || path
            .path
            .segments
            .iter()
            .any(|s| !matches!(s.arguments, PathArguments::None))
    {
        return None;
    }
    let first = &path.path.segments.first()?.ident;
    let mut target = if relative || matches!(first.to_string().as_str(), "crate" | "self" | "super")
    {
        path.path
            .segments
            .iter()
            .map(|s| name(&s.ident))
            .collect::<Vec<_>>()
            .join("::")
    } else {
        name(&path.path.segments.last()?.ident)
    };
    if let Some(count) = call.and_then(call_arity) {
        target.push_str(&format!("/{count}"));
    }
    Some(target)
}

pub(super) struct Target<'a> {
    pub key: &'a str,
    pub arity: Option<usize>,
    module: Option<&'a str>,
}

impl<'a> Target<'a> {
    pub fn new(reference: &'a str) -> Self {
        let (path, arity) = match reference.rsplit_once('/') {
            Some((p, n)) => (p, n.parse().ok()),
            None => (reference, None),
        };
        let (module, key) = match path.rsplit_once("::") {
            Some((m, k)) => (Some(m), k),
            None => (None, path.trim_start_matches('=')),
        };
        Self { key, arity, module }
    }

    pub fn exact_module(
        &self,
        caller: &Scope,
        root: &Path,
        candidates: &[usize],
        definitions: &[Definition],
    ) -> Option<PathBuf> {
        let mut segments = self.module?.split("::").peekable();
        let mut path = caller.module.clone();
        match *segments.peek()? {
            "crate" => {
                path = root.to_owned();
                segments.next();
            }
            "self" => {
                segments.next();
            }
            _ => {
                while segments.peek() == Some(&"super") {
                    if path == root || !path.pop() {
                        return None;
                    }
                    segments.next();
                }
            }
        }
        path.extend(segments);
        candidates
            .iter()
            .any(|id| {
                let d = &definitions[*id];
                d.unconditional && d.scope.unit == caller.unit && d.scope.module == path
            })
            .then_some(path)
    }
}
