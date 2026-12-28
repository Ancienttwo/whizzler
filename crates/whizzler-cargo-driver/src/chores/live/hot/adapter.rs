//! Insert a call boundary into a disposable dev build. No source, manifest,
//! lockfile or target in the application's checkout is rewritten.

#[cfg(unix)]
use std::fs;
use std::io;
#[cfg(unix)]
use std::ops::Range;
#[cfg(unix)]
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use syn::spanned::Spanned;
#[cfg(unix)]
use syn::{FnArg, Item, ItemFn, Pat, ReturnType, Type};
#[cfg(unix)]
use toml_edit::{DocumentMut, InlineTable, Item as TomlItem, Table, Value};

use super::{Ctx, Matches};
use crate::toolfacts::cargo_layout::{LAYOUT_PROBE_SPAN, cargo_metadata};

#[cfg(unix)]
pub(super) struct Adapter {
    workspace: PathBuf,
    host: PathBuf,
    package: PathBuf,
    source: PathBuf,
    identity: PathBuf,
    entry: Entry,
    // An explicitly selected function may live alongside nonportable
    // platform bindings. Keep the surrounding native code fixed.
    fixed: Option<blake3::Hash>,
}

#[cfg(not(unix))]
pub(super) struct Adapter {
    _private: (),
}

#[cfg(not(unix))]
impl Adapter {
    pub(super) fn detect(
        ctx: &Ctx,
        m: &Matches,
        meta: &serde_json::Value,
        _package: &Path,
        _source: &Path,
        _identity: &Path,
    ) -> io::Result<Option<Self>> {
        let host = ctx.cwd.canonicalize()?;
        let host_manifest = host.join("Cargo.toml");
        let find = |metadata: &serde_json::Value| {
            metadata["packages"].as_array().and_then(|items| {
                items.iter().position(|p| {
                    p["manifest_path"].as_str().is_some_and(|s| {
                        Path::new(s).canonicalize().ok().as_ref() == Some(&host_manifest)
                    })
                })
            })
        };
        let host_meta;
        let metadata = if find(meta).is_some() {
            meta
        } else {
            host_meta = cargo_metadata(&host, ctx.toolchain_arg.as_deref(), LAYOUT_PROBE_SPAN)
                .ok_or_else(|| io::Error::other("cannot read the host manifest"))?;
            &host_meta
        };
        let pkg = &metadata["packages"]
            [find(metadata).ok_or_else(|| io::Error::other("run live from the host package"))?];
        if pkg["dependencies"]
            .as_array()
            .is_some_and(|deps| deps.iter().any(|d| d["name"] == "whizzler-live"))
        {
            if m.has("--hot-fn") {
                return Err(io::Error::other(
                    "this host uses whizzler-live directly, omit --hot-fn",
                ));
            }
            return Ok(None);
        }
        Err(io::Error::other(
            "automatic --hot-file/--hot-crate adaptation requires a Unix host; on Windows add whizzler-live and use whizzler_live::live_module! (or whizzler_live::hot! with --hot)",
        ))
    }

    pub(super) fn name(&self) -> &str {
        unreachable!("automatic adapter is never constructed on non-Unix hosts")
    }

    pub(super) fn guest(&self, _bytes: &[u8]) -> io::Result<Option<Vec<u8>>> {
        unreachable!("automatic adapter is never constructed on non-Unix hosts")
    }

    pub(super) fn bridge(&self, _original: &str) -> String {
        unreachable!("automatic adapter is never constructed on non-Unix hosts")
    }

    pub(super) fn prepare(&self, _scratch: &Path) -> io::Result<PathBuf> {
        unreachable!("automatic adapter is never constructed on non-Unix hosts")
    }
}

#[cfg(unix)]
#[derive(Debug, Eq, PartialEq)]
struct Entry {
    name: String,
    argument: String,
    output: String,
    visibility: String,
    function: Range<usize>,
    offset: usize,
}

#[cfg(unix)]
impl Entry {
    fn context(&self, text: &str) -> blake3::Hash {
        let mut h = blake3::Hasher::new();
        h.update(&(self.offset as u64).to_le_bytes());
        h.update(&text.as_bytes()[..self.offset]);
        h.update(&text.as_bytes()[self.function.end..]);
        h.finalize()
    }
}

#[cfg(unix)]
fn supported(ty: &str) -> bool {
    matches!(
        ty,
        "bool" | "u8" | "u16" | "u32" | "u64" | "i8" | "i16" | "i32" | "i64"
    )
}

#[cfg(unix)]
fn entry(item: &ItemFn, source: &str) -> Option<Entry> {
    let sig = &item.sig;
    if sig.asyncness.is_some()
        || !matches!(sig.safety, syn::Safety::Default)
        || sig.constness.is_some()
        || sig.abi.is_some()
        || !sig.generics.params.is_empty()
        || sig.inputs.len() != 1
        || item
            .attrs
            .iter()
            .any(|a| matches!(a.style, syn::AttrStyle::Inner(_)))
    {
        return None;
    }
    let FnArg::Typed(arg) = sig.inputs.first()? else {
        return None;
    };
    let Pat::Ident(param) = &*arg.pat else {
        return None;
    };
    if param.by_ref.is_some() || param.subpat.is_some() {
        return None;
    }
    let Type::Reference(reference) = &*arg.ty else {
        return None;
    };
    if reference.mutability.is_some()
        || reference.lifetime.is_some()
        || !matches!(&*reference.elem, Type::Path(path) if path.path.is_ident("str"))
    {
        return None;
    }
    let ReturnType::Type(_, ty) = &sig.output else {
        return None;
    };
    let Type::Path(path) = &**ty else { return None };
    let start = path.path.segments.first()?.ident.span().byte_range().start;
    let open = item.block.brace_token.span.open().byte_range();
    let close = item.block.brace_token.span.close().byte_range();
    let keyword = sig.fn_token.span.byte_range();
    if source.get(open.clone())? != "{"
        || source.get(close.clone())? != "}"
        || source.get(keyword.clone())? != "fn"
    {
        return None;
    }
    let visibility = if matches!(item.vis, syn::Visibility::Inherited) {
        String::new()
    } else {
        source
            .get(item.vis.span().byte_range())?
            .split_whitespace()
            .collect()
    };
    let output: String = source.get(start..open.start)?.split_whitespace().collect();
    if output != "String"
        && !supported(&output)
        && !output
            .strip_prefix("Option<")
            .and_then(|s| s.strip_suffix('>'))
            .is_some_and(supported)
    {
        return None;
    }
    Some(Entry {
        name: sig.ident.to_string(),
        argument: param.ident.to_string(),
        output,
        visibility,
        function: keyword.start..close.end,
        offset: open.end,
    })
}

#[cfg(unix)]
fn select(text: &str, requested: Option<&str>) -> io::Result<Entry> {
    // Parse the exact source so token byte ranges are also valid offsets
    // into the native file (parse_file strips BOMs and shebangs).
    let syntax = syn::parse_str::<syn::File>(text).map_err(io::Error::other)?;
    let mut entries = syntax
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Fn(f) => entry(f, text),
            _ => None,
        })
        .filter(|e| requested.is_none_or(|name| e.name == name))
        .collect::<Vec<_>>();
    if requested.is_none() && entries.iter().any(|e| e.name == "render") {
        entries.retain(|e| e.name == "render");
    }
    if entries.len() == 1 {
        let selected = entries.remove(0);
        if syntax
            .items
            .iter()
            .filter(|item| matches!(item, Item::Fn(f) if f.sig.ident == selected.name))
            .count()
            == 1
        {
            return Ok(selected);
        }
        return Err(io::Error::other(
            "multiple definitions of the selected live function",
        ));
    }
    if entries.is_empty() {
        Err(io::Error::other(
            "expected a top-level function taking &str and returning String, a fixed-width integer, bool or an optional integer or bool",
        ))
    } else {
        Err(io::Error::other(
            "several functions qualify, select one with --hot-fn NAME",
        ))
    }
}

#[cfg(unix)]
impl Adapter {
    pub(super) fn detect(
        ctx: &Ctx,
        m: &Matches,
        meta: &serde_json::Value,
        package: &Path,
        source: &Path,
        identity: &Path,
    ) -> io::Result<Option<Self>> {
        let host = ctx.cwd.canonicalize()?;
        let host_manifest = host.join("Cargo.toml");
        let find = |metadata: &serde_json::Value| {
            metadata["packages"].as_array().and_then(|items| {
                items.iter().position(|p| {
                    p["manifest_path"].as_str().is_some_and(|s| {
                        Path::new(s).canonicalize().ok().as_ref() == Some(&host_manifest)
                    })
                })
            })
        };
        let host_meta;
        let metadata = if find(meta).is_some() {
            meta
        } else {
            host_meta = cargo_metadata(&host, ctx.toolchain_arg.as_deref(), LAYOUT_PROBE_SPAN)
                .ok_or_else(|| io::Error::other("cannot read the host manifest"))?;
            &host_meta
        };
        let pkg = &metadata["packages"]
            [find(metadata).ok_or_else(|| io::Error::other("run live from the host package"))?];
        if pkg["dependencies"]
            .as_array()
            .is_some_and(|deps| deps.iter().any(|d| d["name"] == "whizzler-live"))
        {
            if m.has("--hot-fn") {
                return Err(io::Error::other(
                    "this host uses whizzler-live directly, omit --hot-fn",
                ));
            }
            return Ok(None);
        }
        let workspace = Path::new(metadata["workspace_root"].as_str().unwrap()).canonicalize()?;
        let source = source.canonicalize()?;
        if !source.starts_with(package.join("src"))
            || !package.starts_with(&workspace)
            || !host.starts_with(&workspace)
        {
            return Err(io::Error::other(
                "automatic reload needs the source under src/ in the host workspace",
            ));
        }
        if package != host
            && !pkg["dependencies"].as_array().is_some_and(|deps| {
                deps.iter().any(|d| {
                    d["path"].as_str().is_some_and(|s| {
                        Path::new(s).canonicalize().as_deref().ok() == Some(package)
                    })
                })
            })
        {
            return Err(io::Error::other(
                "select a local library that the host depends on directly",
            ));
        }
        let text = fs::read_to_string(&source)?;
        let entry = select(&text, m.text("--hot-fn"))?;
        let fixed = (m.has("--hot-file") && m.has("--hot-fn")).then(|| entry.context(&text));
        Ok(Some(Self {
            workspace,
            host,
            package: package.to_owned(),
            source,
            identity: identity.to_owned(),
            entry,
            fixed,
        }))
    }

    pub(super) fn name(&self) -> &str {
        &self.entry.name
    }

    fn check(&self, text: &str) -> io::Result<Entry> {
        let parsed = select(text, Some(self.name()))?;
        if parsed.output != self.entry.output || parsed.visibility != self.entry.visibility {
            return Err(io::Error::other(
                "live function interface changed, restart to recompile callers",
            ));
        }
        if self
            .fixed
            .is_some_and(|digest| digest != parsed.context(text))
        {
            return Err(io::Error::other(
                "edit outside the selected function body, restart to recompile native code",
            ));
        }
        Ok(parsed)
    }

    pub(super) fn guest(&self, bytes: &[u8]) -> io::Result<Option<Vec<u8>>> {
        let parsed = self.check(std::str::from_utf8(bytes).map_err(io::Error::other)?)?;
        Ok(self.fixed.map(|_| bytes[parsed.function].to_vec()))
    }

    // Pass only textual data across the version boundary. The typed binding
    // makes a changed signature a compiler error before anything is published.
    pub(super) fn bridge(&self, original: &str) -> String {
        let name = &self.entry.name;
        let ty = &self.entry.output;
        let encode = if ty == "String" {
            "value"
        } else if ty.starts_with("Option<") {
            "value.map(|n| n.to_string()).unwrap_or_default()"
        } else {
            "value.to_string()"
        };
        original.replace("let render: fn(&str) -> String = super::render;", &format!(
            "let render = |s: &str| {{ let f: fn(&str) -> {ty} = super::{name}; let value = f(s); {encode} }};"
        ))
    }

    pub(super) fn prepare(&self, scratch: &Path) -> io::Result<PathBuf> {
        let mirror = scratch.join("workspace");
        let runtime = scratch.join("live-runtime");
        runtime_source(&runtime)?;
        let manifest = self.package.join("Cargo.toml");
        let mut source = fs::read_to_string(&self.source)?;
        let parsed = self.check(&source)?;
        let decoder = if parsed.output == "String" {
            "Some"
        } else if parsed.output.starts_with("Option<") {
            "|s| if s.is_empty() { Some(None) } else { s.parse().ok().map(Some) }"
        } else {
            "|s| s.parse().ok()"
        };
        let path = self
            .identity
            .to_str()
            .ok_or_else(|| io::Error::other("expected a UTF-8 path"))?;
        let arg = &parsed.argument;
        source.insert_str(
            parsed.offset,
            &format!(
                r#"
        #[cfg(debug_assertions)]
        {{
            static VIEW: whizzler_live_internal::LiveModule =
                whizzler_live_internal::LiveModule::new({path:?}, |_| unreachable!());
            if let Some(value) = VIEW.try_render({arg}, {decoder}) {{ return value; }}
        }}
"#
            ),
        );
        let mut doc = fs::read_to_string(&manifest)?
            .parse::<DocumentMut>()
            .map_err(io::Error::other)?;
        let deps = doc
            .entry("dependencies")
            .or_insert(TomlItem::Table(Table::new()))
            .as_table_like_mut()
            .ok_or_else(|| io::Error::other("invalid [dependencies] table"))?;
        let mut dep = InlineTable::new();
        dep.insert("path", Value::from(runtime.to_string_lossy().as_ref()));
        deps.insert(
            "whizzler-live-internal",
            TomlItem::Value(Value::InlineTable(dep)),
        );
        let host_manifest = self.host.join("Cargo.toml");
        let selected = [&self.source, &manifest, &host_manifest];
        mirror_tree(&self.workspace, &mirror, &selected)?;
        fs::write(
            mirror.join(self.source.strip_prefix(&self.workspace).unwrap()),
            source,
        )?;
        fs::write(
            mirror.join(manifest.strip_prefix(&self.workspace).unwrap()),
            doc.to_string(),
        )?;
        Ok(mirror.join(host_manifest.strip_prefix(&self.workspace).unwrap()))
    }
}

// Materialize only paths that need changes, plus Cargo's writable lockfile.
// All other sources are read from the original workspace.
#[cfg(unix)]
fn mirror_tree(from: &Path, to: &Path, selected: &[&PathBuf]) -> io::Result<()> {
    fs::create_dir(to)?;
    for item in fs::read_dir(from)? {
        let item = item?;
        let name = item.file_name();
        if name == "target" || name == ".git" {
            continue;
        }
        let path = item.path();
        let dest = to.join(name);
        if selected.iter().any(|p| p.starts_with(&path)) {
            if item.file_type()?.is_dir() {
                mirror_tree(&path, &dest, selected)?;
            } else if item.file_type()?.is_file() {
                fs::copy(path, dest)?;
            } else {
                return Err(io::Error::other(
                    "cannot adapt a symlinked source or manifest",
                ));
            }
        } else if item.file_name() == "Cargo.lock" || item.file_name() == "Cargo.toml" {
            fs::copy(path, dest)?;
        } else {
            symlink(path, dest)?;
        }
    }
    Ok(())
}

// The installed CLI is self-contained. No path back to the checkout that
// built Whizzler is required at runtime.
#[cfg(unix)]
fn runtime_source(dir: &Path) -> io::Result<()> {
    fs::create_dir(dir)?;
    fs::write(
        dir.join("Cargo.toml"),
        r#"[workspace]
[package]
name = "whizzler-live-internal"
version = "0.0.0"
edition = "2024"
[lib]
path = "lib.rs"
[dependencies]
blake3 = "1.8"
wasmi = { version = "2.0.6", default-features = false, features = ["std", "stable", "validate", "portable-dispatch"] }
"#,
    )?;
    fs::write(
        dir.join("lib.rs"),
        "#![allow(dead_code)]\nmod channel; mod rich; pub use rich::LiveModule;\n",
    )?;
    fs::write(
        dir.join("channel.rs"),
        include_str!("../../../../../whizzler-live/src/channel.rs"),
    )?;
    fs::write(
        dir.join("rich.rs"),
        include_str!("../../../../../whizzler-live/src/rich.rs"),
    )
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn isolate_a_function_in_a_native_file_with_unicode() {
        let text = "// 🌹 東京\nuse std::os::unix::net::UnixStream;\n\
            pub(crate) fn key(s: &str) -> Option<u16> { s.parse().ok() }\n\
            fn native(_: UnixStream) {}";
        let entry = select(text, Some("key")).unwrap();
        let adapter = Adapter {
            workspace: PathBuf::new(),
            host: PathBuf::new(),
            package: PathBuf::new(),
            source: PathBuf::new(),
            identity: PathBuf::new(),
            fixed: Some(entry.context(text)),
            entry,
        };
        let edited = text.replace("s.parse().ok()", "Some(s.len() as u16)");
        assert_eq!(
            adapter.guest(edited.as_bytes()).unwrap().unwrap(),
            b"fn key(s: &str) -> Option<u16> { Some(s.len() as u16) }"
        );
        for invalid in [
            text.replace("native", "renamed"),
            text.replace("u16", "u32"),
            text.replace("pub(crate)", "pub"),
            text.replace("&str", "&mut str"),
        ] {
            assert!(adapter.guest(invalid.as_bytes()).is_err());
        }
    }

    #[test]
    fn ambiguous_or_conditional_definitions_are_not_guessed() {
        let text = "fn a(s: &str) -> u8 { 1 } fn b(s: &str) -> bool { false }";
        assert!(select(text, None).is_err());
        assert_eq!(select(text, Some("b")).unwrap().output, "bool");
        let default = text.replace("fn a", "fn render");
        assert_eq!(select(&default, None).unwrap().name, "render");
        let conditional = "#[cfg(unix)] fn render(s: &str) -> u8 { 1 }
                           #[cfg(not(unix))] fn render(s: &str) -> u8 { 0 }";
        assert!(select(conditional, None).is_err());
        assert!(select(conditional, Some("render")).is_err());
    }

    #[test]
    fn rejects_unsupported_boundaries_before_launch() {
        for text in [
            "async fn f(s: &str) -> String { s.into() }",
            "unsafe fn f(s: &str) -> String { s.into() }",
            "fn f(s: &'static str) -> i64 { 0 }",
            "fn f(s: &str) -> usize { s.len() }",
            "fn f(s: &str) -> &str { s }",
            "fn f<T>(s: &str) -> bool { true }",
        ] {
            assert!(select(text, None).is_err(), "{text}");
        }
    }
}
