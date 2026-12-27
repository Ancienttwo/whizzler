//! Snapshot one file or a local library. Direct builds use these bytes.
//! Recheck after both Cargo and direct builds for edits during compilation.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use super::{Ctx, Matches, adapter::Adapter, compile::Compiler, wasm};
use crate::toolfacts::cargo_layout::{LAYOUT_PROBE_SPAN, cargo_metadata};
use crate::voice::lines::Said;

enum Backend {
    Scalar(Box<Compiler>),
    Renderer(Box<wasm::Rust>),
}

pub(crate) struct Target {
    pub(super) adapter: Option<Adapter>,
    backend: Backend,
    edition: String,
    identity: PathBuf,
    source: PathBuf,
    library: bool,
}

pub(super) type Stamp = BTreeMap<PathBuf, (u64, u64, i64, i64, i64, i64)>;
pub(super) type Files = BTreeMap<PathBuf, Vec<u8>>;

impl Target {
    pub(super) fn select(ctx: &Ctx, m: &Matches) -> Result<Self, Said> {
        let fail = |text: &str| Said {
            text: text.to_owned(),
            hint: None,
        };
        let library = m.has("--hot-crate");
        let request = m.value("--hot-crate").or_else(|| m.value("--hot-file"));
        let host = ctx
            .cwd
            .canonicalize()
            .map_err(|_| fail("cannot resolve host package directory"))?;
        if !host.join("Cargo.toml").is_file() {
            return Err(fail(
                "run from the host package directory containing Cargo.toml",
            ));
        }
        let identity = match request {
            Some(path) => host
                .join(path)
                .canonicalize()
                .map_err(|e| fail(&format!("cannot open {} ({e})", path.to_string_lossy())))?,
            None => host.clone(),
        };
        let package = if library { &identity } else { &host };
        let source = if library {
            identity.join("src/lib.rs")
        } else if request.is_some() {
            identity.clone()
        } else {
            identity.join("src/hot.rs")
        };
        if !source.is_file() || source.extension().is_none_or(|e| e != "rs") {
            return Err(fail(&format!(
                "expected a Rust file at {}",
                source.display()
            )));
        }
        let meta = cargo_metadata(package, ctx.toolchain_arg.as_deref(), LAYOUT_PROBE_SPAN)
            .ok_or_else(|| fail("cannot read Cargo metadata for the selected package"))?;
        let owner = meta["packages"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|p| {
                let manifest = Path::new(p["manifest_path"].as_str()?)
                    .canonicalize()
                    .ok()?;
                let dir = manifest.parent()?;
                source.starts_with(dir.join("src")).then(|| dir.to_owned())
            })
            .max_by_key(|dir| dir.components().count());
        let package = owner.as_ref().unwrap_or(package);
        let manifest = package.join("Cargo.toml");
        let pkg = meta["packages"]
            .as_array()
            .and_then(|all| {
                all.iter().find(|p| {
                    p["manifest_path"].as_str().is_some_and(|s| {
                        Path::new(s).canonicalize().ok().as_ref() == Some(&manifest)
                    })
                })
            })
            .ok_or_else(|| fail("select a package with its own Cargo.toml"))?;
        let edition = pkg["edition"]
            .as_str()
            .ok_or_else(|| fail("missing Rust edition"))?
            .to_string();
        let adapter = if request.is_some() {
            Adapter::detect(ctx, m, &meta, package, &source, &identity)
                .map_err(|e| fail(&e.to_string()))?
        } else {
            None
        };
        let backend = if request.is_some() {
            Backend::Renderer(Box::new(
                wasm::Rust::resolve(ctx, library.then_some(pkg), adapter.as_ref())
                    .map_err(|e| fail(&e.to_string()))?,
            ))
        } else {
            Backend::Scalar(Box::new(Compiler::resolve(ctx)?))
        };
        Ok(Self {
            adapter,
            backend,
            edition,
            identity,
            source,
            library,
        })
    }

    pub(crate) fn identity(&self) -> &Path {
        &self.identity
    }
    pub(crate) fn variable(&self) -> &'static str {
        if self.scalar() {
            "WHIZZLER_LIVE_ROOT"
        } else {
            "WHIZZLER_LIVE_MODULE"
        }
    }
    pub(crate) fn scalar(&self) -> bool {
        matches!(self.backend, Backend::Scalar(_))
    }
    pub(super) fn label(&self) -> String {
        if self.library {
            self.identity.join("src").display().to_string()
        } else if self.scalar() {
            "src/hot.rs".into()
        } else {
            self.source.display().to_string()
        }
    }

    pub(super) fn stamp(&self) -> io::Result<Stamp> {
        let mut files = BTreeMap::new();
        if self.library {
            scan(self.source.parent().unwrap(), &mut files)?;
        } else {
            note(&self.source, &mut files)?;
        }
        Ok(files)
    }

    pub(super) fn snapshot(&self) -> io::Result<Files> {
        let base = self.source.parent().unwrap();
        self.stamp()?
            .into_keys()
            .map(|path| {
                let bytes = fs::read(&path)?;
                Ok((path.strip_prefix(base).unwrap().to_owned(), bytes))
            })
            .collect()
    }

    pub(super) fn digest(&self, files: &Files) -> blake3::Hash {
        if self.scalar() {
            return blake3::hash(&files[Path::new("hot.rs")]);
        }
        let mut digest = blake3::Hasher::new();
        for (name, bytes) in files {
            for field in [name.as_os_str().as_encoded_bytes(), bytes.as_slice()] {
                digest
                    .update(&(field.len() as u64).to_le_bytes())
                    .update(field);
            }
        }
        digest.finalize()
    }

    pub(super) fn compile(&self, scratch: &Path, files: &Files) -> io::Result<Vec<u8>> {
        let root = Path::new(self.source.file_name().unwrap());
        let source = files
            .get(root)
            .ok_or_else(|| io::Error::other("missing source file"))?;
        let isolated;
        let files = if let Some(adapter) = &self.adapter
            && let Some(function) = adapter.guest(source)?
        {
            isolated = Files::from([(root.to_owned(), function)]);
            &isolated
        } else {
            files
        };
        match &self.backend {
            Backend::Scalar(compiler) => compiler.compile(scratch, source, &self.edition),
            Backend::Renderer(compiler) => compiler.compile(scratch, files, root, &self.edition),
        }
    }
}

fn scan(dir: &Path, files: &mut Stamp) -> io::Result<()> {
    for item in fs::read_dir(dir)? {
        let entry = item?;
        let kind = entry.file_type()?;
        if kind.is_dir() {
            scan(&entry.path(), files)?;
        } else if kind.is_file() && entry.path().extension().is_some_and(|e| e == "rs") {
            note(&entry.path(), files)?;
        }
    }
    Ok(())
}

fn note(path: &Path, files: &mut Stamp) -> io::Result<()> {
    let m = fs::metadata(path)?;
    files.insert(
        path.to_owned(),
        (
            m.ino(),
            m.len(),
            m.ctime(),
            m.ctime_nsec(),
            m.mtime(),
            m.mtime_nsec(),
        ),
    );
    Ok(())
}
