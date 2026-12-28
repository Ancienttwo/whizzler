//! Portable renderer compiler. The host and guest share neither Rust ABI,
//! heap objects nor linkage. Guest code exports only a UTF-8 buffer adapter.

use super::target::Files;
use crate::seams::Ctx;
use std::cell::OnceCell;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

const TARGET: &str = "wasm32-unknown-unknown";
const MAX_MODULE: u64 = 8 * 1024 * 1024;

pub(super) struct Rust {
    rustc: PathBuf,
    package: Option<Package>,
    bridge: String,
    entry_name: String,
}

struct Package {
    name: String,
    path: PathBuf,
    dependencies: Option<Vec<String>>,
    libraries: OnceCell<Vec<(String, PathBuf)>>,
}

impl Rust {
    pub(super) fn resolve(
        ctx: &Ctx,
        library: Option<&serde_json::Value>,
        adapter: Option<&super::adapter::Adapter>,
    ) -> io::Result<Self> {
        let tc = crate::toolchain::pick_toolchain(ctx, &crate::envplan::user_child_env(), None)
            .map_err(|e| io::Error::other(e.text))?;
        let mut rustc = tc.rustc;
        if !available(&rustc) {
            // The native host may require Whizzler's pinned nightly. The
            // portable guest only requires a Rust compiler with wasm std.
            let stable = Command::new("rustup")
                .args(["which", "--toolchain", "stable", "rustc"])
                .output();
            let path = stable
                .ok()
                .filter(|o| o.status.success())
                .map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim()));
            rustc = path.filter(|p| available(p)).ok_or_else(|| io::Error::other(
                "missing Rust WebAssembly standard library. Install it with rustup target add --toolchain stable wasm32-unknown-unknown"))?;
            ctx.voice
                .note("using stable Rust for the WebAssembly renderer");
        }
        // Cargo handles packages with dependencies, features or build scripts.
        // A standalone renderer skips Cargo entirely on subsequent edits.
        let package = if let Some(pkg) = library {
            let needs_cargo = pkg["dependencies"]
                .as_array()
                .is_some_and(|deps| deps.iter().any(|d| d["kind"] != "dev"))
                || pkg["features"].as_object().is_some_and(|f| !f.is_empty())
                || pkg["targets"]
                    .as_array()
                    .is_some_and(|targets| targets.iter().any(|t| t["kind"][0] == "custom-build"));
            if needs_cargo {
                let name = pkg["name"]
                    .as_str()
                    .ok_or_else(|| io::Error::other("missing library name"))?;
                let path = Path::new(pkg["manifest_path"].as_str().unwrap())
                    .parent()
                    .unwrap()
                    .to_path_buf();
                Some(Package {
                    name: name.to_string(),
                    path,
                    dependencies: simple_dependencies(pkg),
                    libraries: OnceCell::new(),
                })
            } else {
                None
            }
        } else {
            None
        };
        let bridge = adapter.map_or_else(|| BRIDGE.to_string(), |a| a.bridge(BRIDGE));
        let entry_name = adapter.map_or("render", |a| a.name()).to_string();
        Ok(Self {
            rustc,
            package,
            bridge,
            entry_name,
        })
    }

    pub(super) fn compile(
        &self,
        root: &Path,
        files: &Files,
        entry: &Path,
        edition: &str,
    ) -> io::Result<Vec<u8>> {
        let output = match &self.package {
            Some(pkg) => match pkg.libraries.get() {
                Some(libraries) if is_standalone(files) => {
                    self.direct(root, files, entry, edition, libraries)?
                }
                _ => self.cargo(root, pkg)?,
            },
            None => self.direct(root, files, entry, edition, &[])?,
        };
        if !(1..=MAX_MODULE).contains(&fs::metadata(&output)?.len()) {
            return Err(io::Error::other(
                "expected a nonempty renderer of at most 8 MiB",
            ));
        }
        fs::read(output)
    }

    fn direct(
        &self,
        root: &Path,
        files: &Files,
        entry: &Path,
        edition: &str,
        libraries: &[(String, PathBuf)],
    ) -> io::Result<PathBuf> {
        let dir = root.join("guest");
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        fs::create_dir(&dir)?;
        for (name, source) in files {
            let path = dir.join(name);
            fs::create_dir_all(path.parent().unwrap())?;
            if name == entry {
                fs::write(path, [source.as_slice(), self.bridge.as_bytes()].concat())?;
            } else {
                fs::write(path, source)?;
            }
        }
        let mut cmd = Command::new(&self.rustc);
        if let Some((_, path)) = libraries.first() {
            cmd.arg("-L")
                .arg(format!("dependency={}", path.parent().unwrap().display()));
            for (name, file) in libraries {
                cmd.arg("--extern")
                    .arg(format!("{name}={}", file.display()));
            }
        }
        let status = cmd
            .current_dir(&dir)
            .args([
                "--target",
                TARGET,
                "--crate-type=cdylib",
                "--crate-name=whizzler_view",
                "-Cpanic=abort",
                "-Cdebuginfo=0",
                "-Cstrip=symbols",
                "-Cdebug-assertions=yes",
            ])
            .arg(format!("--edition={edition}"))
            .arg(entry)
            .args(["-o", "view.wasm"])
            .status()?;
        if !status.success() {
            return Err(io::Error::other("renderer compilation failed"));
        }
        Ok(dir.join("view.wasm"))
    }

    fn cargo(&self, root: &Path, package: &Package) -> io::Result<PathBuf> {
        let name = &package.name;
        let path = &package.path;
        let dir = root.join("package");
        if !dir.exists() {
            fs::create_dir(&dir)?;
            let path = path
                .to_str()
                .ok_or_else(|| io::Error::other("expected a UTF-8 library path"))?;
            fs::write(
                dir.join("Cargo.toml"),
                format!(
                    r#"
[workspace]
[package]
name = "whizzler-view"
version = "0.0.0"
edition = "2024"
[lib]
path = "lib.rs"
crate-type = ["cdylib"]
[dependencies]
renderer = {{ package = {name:?}, path = {path:?} }}
[profile.dev]
panic = "abort"
debug = 0
strip = "symbols"
"#
                ),
            )?;
            fs::write(
                dir.join("lib.rs"),
                format!("pub use renderer::{};\n{}", self.entry_name, self.bridge),
            )?;
        }
        let target = root.join("target");
        let output = Command::new(self.rustc.with_file_name(crate::toolfacts::run::exe_leaf("cargo")))
            .current_dir(&dir)
            .env("RUSTC", &self.rustc)
            .env_remove("RUSTFLAGS")
            .env_remove("CARGO_ENCODED_RUSTFLAGS")
            .env_remove("RUSTC_WRAPPER")
            .env_remove("RUSTC_WORKSPACE_WRAPPER")
            .stderr(std::process::Stdio::inherit())
            .args([
                "build",
                "--message-format=json-render-diagnostics",
                "--lib",
                "--target",
                TARGET,
                "--target-dir",
            ])
            .arg(&target)
            .output()?;
        if !output.status.success() {
            return Err(io::Error::other(
                "Cargo could not build the renderer for WebAssembly",
            ));
        }
        if let Some(names) = &package.dependencies
            && let Some(files) = dependencies_from_cargo(
                &output.stdout,
                names,
                &target.join(TARGET).join("debug").join("deps"),
            )
        {
            let _ = package.libraries.set(files);
        }
        Ok(target.join(TARGET).join("debug").join("whizzler_view.wasm"))
    }
}

// Reuse Cargo's actual guest rlibs for the lifetime of one session. Keep
// Cargo on the path for build scripts, features, local or target-specific
// dependencies, renamed packages and ambiguous versions.
fn simple_dependencies(pkg: &serde_json::Value) -> Option<Vec<String>> {
    if !pkg["features"].as_object()?.is_empty()
        || pkg["targets"]
            .as_array()?
            .iter()
            .any(|t| t["kind"][0] == "custom-build")
    {
        return None;
    }
    pkg["dependencies"]
        .as_array()?
        .iter()
        .filter(|d| d["kind"] != "dev")
        .map(|d| {
            if !d["kind"].is_null()
                || !d["rename"].is_null()
                || !d["target"].is_null()
                || !d["source"].as_str()?.starts_with("registry+")
            {
                return None;
            }
            Some(d["name"].as_str()?.replace('-', "_"))
        })
        .collect()
}

fn is_standalone(files: &Files) -> bool {
    files.values().all(|bytes| {
        let text = String::from_utf8_lossy(bytes);
        ![
            "env!",
            "include!",
            "include_str!",
            "include_bytes!",
            "forbid(unsafe_code)",
            "crate_name",
        ]
        .iter()
        .any(|p| text.contains(p))
    })
}

fn dependencies_from_cargo(
    stdout: &[u8],
    names: &[String],
    dir: &Path,
) -> Option<Vec<(String, PathBuf)>> {
    let dir = dir.canonicalize().ok()?;
    let events: Vec<serde_json::Value> = stdout
        .split(|b| *b == b'\n')
        .filter_map(|line| serde_json::from_slice(line).ok())
        .collect();
    names
        .iter()
        .map(|name| {
            let mut matches = events
                .iter()
                .filter(|e| e["reason"] == "compiler-artifact" && e["target"]["name"] == *name)
                .filter_map(|e| e["filenames"].as_array())
                .flatten()
                .filter_map(|f| f.as_str())
                .map(PathBuf::from)
                .filter(|p| p.extension().is_some_and(|e| e == "rlib"))
                .filter_map(|p| p.canonicalize().ok())
                .filter(|p| p.parent() == Some(dir.as_path()) && p.is_file());
            let file = matches.next()?;
            matches.next().is_none().then(|| (name.clone(), file))
        })
        .collect()
}

fn available(rustc: &Path) -> bool {
    let Ok(out) = Command::new(rustc)
        .args(["--target", TARGET, "--print", "target-libdir"])
        .output()
    else {
        return false;
    };
    out.status.success()
        && fs::read_dir(String::from_utf8_lossy(&out.stdout).trim()).is_ok_and(|mut files| {
            files.any(|f| {
                f.is_ok_and(|item| item.file_name().to_string_lossy().starts_with("libstd-"))
            })
        })
}

const BRIDGE: &str = r#"
// A narrow, owned UTF-8 interface. Both buffers stay in guest memory.
mod __whizzler_guest {
    std::thread_local! { static DATA: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) }; }
    #[unsafe(no_mangle)]
    pub extern "C" fn __whizzler_input_v1(len: u32) -> u32 {
        DATA.with_borrow_mut(|bytes| {
            bytes.resize(len as usize, 0);
            bytes.as_mut_ptr() as u32
        })
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn __whizzler_render_v1() -> u64 {
        DATA.with_borrow_mut(|bytes| {
            let render: fn(&str) -> String = super::render;
            let result = render(std::str::from_utf8(bytes).unwrap());
            *bytes = result.into_bytes();
            ((bytes.len() as u64) << 32) | bytes.as_ptr() as u64
        })
    }
}
"#;
