//! Identify slots from the original build. Reparse every candidate against
//! that baseline (never against the last edit). Keep all state outside
//! reloadable bodies in the host. No linker guesses about Rust type layout.

use super::{bridge::Bridge, tree::Files};
use proc_macro2::{TokenStream, TokenTree};
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
    ops::Range,
    path::{Path, PathBuf},
};
use syn::{Item, spanned::Spanned};

type Names = BTreeSet<String>;
type Slots = BTreeMap<String, Slot>;

struct Slot {
    id: usize,
    body: Range<usize>,
    bridge: Bridge,
}

enum Part {
    Syntax(String),
    Import(String),
    Function {
        name: String,
        full: String,
        text: String,
    },
}

#[derive(Default)]
struct Source {
    parts: Vec<Part>,
    slots: Slots,
    host_tasks: Vec<Range<usize>>,
    main: Option<usize>,
    children: Vec<(PathBuf, PathBuf)>,
    added: Vec<(String, Range<usize>)>,
}

fn tokens(s: &str) -> io::Result<TokenStream> {
    s.parse()
        .map_err(|_| io::Error::other("invalid Rust tokens"))
}

fn identifiers(tokens: TokenStream, names: &mut Names) {
    for t in tokens {
        match t {
            TokenTree::Ident(s) => {
                names.insert(s.to_string());
            }
            TokenTree::Group(g) => identifiers(g.stream(), names),
            _ => (),
        }
    }
}

fn rust(files: &Files, path: &Path) -> io::Result<String> {
    let raw = files
        .get(path)
        .ok_or_else(|| io::Error::other(format!("missing {}", path.display())))?;
    let text = std::str::from_utf8(raw).map_err(io::Error::other)?;
    Ok(text.replace("\r\n", "\n"))
}

impl Source {
    fn parse(files: &Files, path: &Path, dir: &Path, base: Option<&Slots>) -> io::Result<Self> {
        let text = rust(files, path)?;
        let file = syn::parse_str::<syn::File>(&text)
            .map_err(|e| io::Error::other(format!("{}: {e}", path.display())))?;
        let mut src = Self::default();
        src.items(&text, &file.items, files, dir, "", base)?;
        Ok(src)
    }

    fn items(
        &mut self,
        text: &str,
        items: &[Item],
        files: &Files,
        dir: &Path,
        prefix: &str,
        base: Option<&Slots>,
    ) -> io::Result<()> {
        for item in items {
            let bytes = item.span().byte_range();
            let original = text
                .get(bytes.clone())
                .ok_or_else(|| io::Error::other("invalid Rust source span"))?;
            match item {
                Item::Mod(m) if m.attrs.iter().all(|a| a.path().is_ident("doc")) => {
                    let name = m.ident.to_string();
                    let child = dir.join(name.trim_start_matches("r#"));
                    if let Some((brace, items)) = &m.content {
                        self.parts.push(Part::Syntax(
                            text[bytes.start..brace.span.open().byte_range().end].to_owned(),
                        ));
                        self.items(
                            text,
                            items,
                            files,
                            &child,
                            &format!("{prefix}{name}::"),
                            base,
                        )?;
                        self.parts.push(Part::Syntax("}".into()));
                    } else {
                        let first = child.with_extension("rs");
                        let file = if files.contains_key(&first) {
                            first
                        } else {
                            child.join("mod.rs")
                        };
                        self.children.push((file, child));
                        self.parts.push(Part::Syntax(original.to_owned()));
                    }
                }
                Item::Use(_) => self.parts.push(Part::Import(original.to_owned())),
                Item::Fn(f) => {
                    let name = f.sig.ident.to_string();
                    let full = format!("{prefix}{name}");
                    let span = f.block.brace_token.span;
                    let start = span.open().byte_range().start;
                    let end = span.close().byte_range().end;
                    if text.as_bytes().get(start) != Some(&b'{')
                        || text.as_bytes().get(end - 1) != Some(&b'}')
                    {
                        return Err(io::Error::other("unsupported Rust source offsets"));
                    }
                    if name == "main" && prefix.is_empty() {
                        self.main = Some(start + 1);
                        continue;
                    }
                    let ordinary = f.attrs.iter().all(|a| {
                        ["doc", "allow", "inline", "must_use"]
                            .iter()
                            .any(|n| a.path().is_ident(n))
                    });
                    if let Some(bridge) = Bridge::inspect(f) {
                        let prev = base.and_then(|b| b.get(&full));
                        if base.is_some() && prev.is_none() {
                            if !matches!(f.vis, syn::Visibility::Inherited) || !f.attrs.is_empty() {
                                return Err(io::Error::other(
                                    "new functions must be private helpers",
                                ));
                            }
                            self.added.push((name.clone(), bytes));
                        } else {
                            let id = prev.map_or(0, |slot| slot.id);
                            if self
                                .slots
                                .insert(
                                    full.clone(),
                                    Slot {
                                        id,
                                        body: start..end,
                                        bridge,
                                    },
                                )
                                .is_some()
                            {
                                return Err(io::Error::other(format!("ambiguous function {full}")));
                            }
                        }
                    } else if ordinary
                        && f.sig.asyncness.is_some()
                        && f.sig.abi.is_none()
                        && matches!(f.sig.safety, syn::Safety::Default)
                        && f.sig.generics.params.is_empty()
                        && f.sig.generics.where_clause.is_none()
                    {
                        // Keep this task's state in the host. Nested live calls
                        // must still see one generation on either side of await.
                        self.host_tasks.push(start..end);
                    }
                    if ordinary {
                        self.parts.push(Part::Function {
                            name,
                            full,
                            text: original.to_owned(),
                        });
                    }
                }
                _ => (),
            }
        }
        Ok(())
    }

    fn outline(&self, mut text: String) -> io::Result<String> {
        let slots = self.slots.values().map(|s| (&s.body, "{}"));
        let mut edits = slots
            .chain(self.added.iter().map(|(_, span)| (span, "")))
            .collect::<Vec<_>>();
        edits.sort_by_key(|(range, _)| range.start);
        for (range, replacement) in edits.into_iter().rev() {
            text.replace_range(range.clone(), replacement)
        }
        Ok(tokens(&text)?.to_string())
    }

    fn host(&self, mut text: String, bin: bool) -> io::Result<String> {
        let mut edits = Vec::new();
        if bin {
            let i = self
                .main
                .ok_or_else(|| io::Error::other("native reload needs an ordinary fn main"))?;
            edits.push((i..i, "::wz_native_gate::start();".to_owned()));
        }
        for b in &self.host_tasks {
            let block = &text[b.clone()];
            edits.push((
                b.clone(),
                format!("{{ ::wz_native_gate::scoped(async move {block}).await }}"),
            ));
        }
        for slot in self.slots.values() {
            let b = &slot.body;
            let new = slot.bridge.host(slot.id, &text[b.start + 1..b.end - 1]);
            edits.push((b.clone(), new));
        }
        edits.sort_by_key(|(span, _)| span.start);
        for (span, new) in edits.into_iter().rev() {
            text.replace_range(span, &new);
        }
        Ok(text)
    }
}

struct Original {
    unit: usize,
    dir: PathBuf,
    outline: String,
    slots: Slots,
}

#[derive(Default)]
pub(super) struct Layout {
    originals: BTreeMap<PathBuf, Original>,
    pub count: usize,
}

pub(super) struct Patch {
    pub files: Files,
    pub groups: BTreeMap<usize, Vec<usize>>,
}

impl Layout {
    pub fn prepare(files: &Files, host: &mut Files, roots: &[PathBuf]) -> io::Result<Self> {
        let mut layout = Layout::default();
        for (unit, root) in roots.iter().enumerate() {
            let mut todo = vec![(root.clone(), root.parent().unwrap().to_owned())];
            while let Some((path, dir)) = todo.pop() {
                if layout.originals.contains_key(&path) {
                    return Err(io::Error::other(format!(
                        "shared module {} has multiple owners",
                        path.display()
                    )));
                }
                let mut src = Source::parse(files, &path, &dir, None)?;
                todo.append(&mut src.children);
                for slot in src.slots.values_mut() {
                    layout.count += 1;
                    slot.id = layout.count;
                }
                let text = rust(files, &path)?;
                let outline = src.outline(text.clone())?;
                let bin = unit == 0 && path == *root;
                if bin || !src.slots.is_empty() || !src.host_tasks.is_empty() {
                    host.insert(path.clone(), src.host(text, bin)?.into_bytes());
                }
                layout.originals.insert(
                    path,
                    Original {
                        unit,
                        dir,
                        outline,
                        slots: src.slots,
                    },
                );
            }
        }
        if layout.count == 0 {
            return Err(io::Error::other(
                "no compatible functions in the selected app or its local libraries",
            ));
        }
        Ok(layout)
    }

    pub fn diff(&self, base: &Files, next: &Files, key: &str) -> io::Result<Patch> {
        if base.keys().ne(next.keys())
            || next
                .iter()
                .any(|(path, s)| base[path] != *s && !self.originals.contains_key(path))
        {
            return Err(io::Error::other(
                "file set, manifest or host input changed. Restart to apply it",
            ));
        }
        let mut sources = BTreeMap::new();
        let mut changed = BTreeSet::new();
        let mut names = Names::new();
        let mut new_helpers = Names::new();
        for (path, original) in &self.originals {
            let src = Source::parse(next, path, &original.dir, Some(&original.slots))?;
            let after = rust(next, path)?;
            if src.slots.keys().ne(original.slots.keys())
                || src.outline(after.clone())? != original.outline
            {
                return Err(io::Error::other(format!(
                    "{} changed a signature, host code or data layout. Restart to apply it",
                    path.display()
                )));
            }
            let before = rust(base, path)?;
            for (name, _) in &src.added {
                new_helpers.insert(name.clone());
            }
            for (full, slot) in &src.slots {
                if before[original.slots[full].body.clone()] != after[slot.body.clone()] {
                    changed.insert(slot.id);
                    identifiers(tokens(&after[slot.body.clone()])?, &mut names);
                }
            }
            sources.insert(path, src);
        }
        if !new_helpers.is_empty() {
            // A new local function must not shadow an existing binding and
            // silently change an unchanged caller in the running program.
            let mut original_names = Names::new();
            for path in self.originals.keys() {
                identifiers(tokens(&rust(base, path)?)?, &mut original_names);
            }
            if let Some(name) = new_helpers.intersection(&original_names).next() {
                return Err(io::Error::other(format!(
                    "new helper {name} overlaps an existing name"
                )));
            }
        }
        for src in sources.values() {
            for part in &src.parts {
                if let Part::Import(text) = part {
                    identifiers(tokens(text)?, &mut names);
                }
            }
        }
        // Follow names conservatively, then let rustc resolve the actual
        // calls. Crucially, host statics and heap owners are never copied.
        loop {
            let n = names.len();
            for src in sources.values() {
                for p in &src.parts {
                    if let Part::Function { name, text, .. } = p
                        && names.contains(name)
                    {
                        identifiers(tokens(text)?, &mut names);
                    }
                }
            }
            if names.len() == n {
                break;
            }
        }
        if let Some(name) = new_helpers.difference(&names).next() {
            return Err(io::Error::other(format!(
                "new helper {name} is outside the changed functions"
            )));
        }
        let mut patch = Patch {
            files: Files::new(),
            groups: BTreeMap::new(),
        };
        for (path, src) in sources {
            let mut code = String::new();
            let unit = self.originals[path].unit;
            for p in src.parts {
                match p {
                    Part::Syntax(s) | Part::Import(s) => code.push_str(&s),
                    Part::Function { name, full, text } => {
                        let slot = src.slots.get(&full).filter(|s| changed.contains(&s.id));
                        if slot.is_none() && !names.contains(&name) {
                            continue;
                        }
                        let mut used = Names::new();
                        identifiers(tokens(&text)?, &mut used);
                        if [
                            "static",
                            "unsafe",
                            "thread_local",
                            "include",
                            "include_bytes",
                            "include_str",
                            "extern",
                            "macro_rules",
                            "env",
                            "option_env",
                            "module_path",
                            "global_asm",
                            "__wz",
                        ]
                        .iter()
                        .any(|n| used.contains(*n))
                        {
                            return Err(io::Error::other(format!(
                                "{name} requires host-only state or code"
                            )));
                        }
                        code.push_str(&text);
                        if let Some(slot) = slot {
                            code.push_str(&slot.bridge.export(key, slot.id, &name));
                            patch.groups.entry(unit).or_default().push(slot.id);
                        }
                    }
                }
                code.push('\n');
            }
            patch.files.insert(path.clone(), code.into_bytes());
        }
        Ok(patch)
    }
}
