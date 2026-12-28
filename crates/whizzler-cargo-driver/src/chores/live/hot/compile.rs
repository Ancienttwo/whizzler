//! Recompile the edited file in isolation with the selected Whizzler
//! backend. No linking, executable-memory changes or dynamic loading.

#[cfg(any(windows, test))]
use std::ffi::OsStr;
use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::seams::Ctx;
use crate::toolchain::{self, EngineVerdict, ToolchainPick};
use crate::voice::lines::{self, Said};

pub(super) struct Compiler {
    tc: ToolchainPick,
    backend: PathBuf,
}

impl Compiler {
    pub(super) fn resolve(ctx: &Ctx) -> Result<Self, Said> {
        let env = crate::envplan::user_child_env();
        let (found, searched) = toolchain::seek_engine(ctx, true);
        let tc = toolchain::pick_toolchain(ctx, &env, found.as_deref())?;
        match toolchain::judge_engine(ctx, true, &env, &tc, found.as_deref(), &searched) {
            EngineVerdict::Unavailable { reason, hint } => {
                Err(lines::v2_unavailable(&reason, hint))
            }
            EngineVerdict::Ready {
                plugin, untrusted, ..
            } => {
                if let Some(why) = untrusted {
                    ctx.voice
                        .say_warn(&lines::untrusted_plugin_allowed(&plugin, &why));
                }
                Ok(Self {
                    tc,
                    backend: plugin,
                })
            }
        }
    }

    pub(super) fn compile(&self, root: &Path, source: &[u8], edition: &str) -> io::Result<Vec<u8>> {
        let dir = root.join("compile");
        // A failed rustc invocation must never publish a previous dump.
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        fs::create_dir(&dir)?;
        fs::write(dir.join("wrapper.rs"), WRAPPER)?;
        // Keep line numbers in compiler diagnostics aligned with src/hot.rs.
        fs::write(
            dir.join("hot.rs"),
            [
                b"#![no_std] include!(\"wrapper.rs\"); __live_source!{".as_slice(),
                source,
                b"\n}",
            ]
            .concat(),
        )?;
        let mut backend_flag = OsString::from("-Zcodegen-backend=");
        backend_flag.push(normalize_backend_path(&self.backend));
        let mut cmd = Command::new(&self.tc.rustc);
        cmd.current_dir(&dir)
            .env("WHIZZLER_V2_EMITTER", "ir-only")
            .env("WZ_MIR_DUMP_IR_DIR", &dir)
            .arg(backend_flag)
            .arg(format!("--edition={edition}"))
            .args([
                "--crate-name=whizzler_live_edit",
                "--crate-type=lib",
                "--emit=obj",
                "-Cpanic=abort",
                "-Ccodegen-units=1",
                "-Cdebug-assertions=yes",
                "-Coverflow-checks=yes",
                "-Cembed-bitcode=no",
                "hot.rs",
            ]);
        #[cfg(windows)]
        {
            let mut extra = Vec::new();
            if let Some(bin_dir) = self.tc.rustc.parent() {
                extra.push(bin_dir);
            }
            if let Some(backend_dir) = self.backend.parent() {
                extra.push(backend_dir);
            }
            if let Some(path_val) = prepend_path_entries(&extra, std::env::var_os("PATH").as_deref()) {
                cmd.env("PATH", path_val);
            }
        }
        if let Some(tc) = &self.tc.name {
            cmd.env("RUSTUP_TOOLCHAIN", tc);
        }
        if !self.tc.nightly {
            cmd.env("RUSTC_BOOTSTRAP", "1");
        }
        let status = cmd.status()?;
        if !status.success() {
            return Err(io::Error::other("compilation failed"));
        }
        let mut dumps = fs::read_dir(&dir)?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.to_string_lossy().ends_with(".wzir.bin"));
        let file = dumps
            .next()
            .ok_or_else(|| io::Error::other("the backend produced no live module"))?;
        if dumps.next().is_some() || !(1..=8 * 1024 * 1024).contains(&fs::metadata(&file)?.len()) {
            return Err(io::Error::other(
                "expected a single live module of at most 8 MiB",
            ));
        }
        fs::read(file)
    }
}

/// Strips a Windows `\\?\` extended-length verbatim prefix from ordinary drive paths
/// (e.g., `\\?\C:\foo\backend.dll` -> `C:\foo\backend.dll`) so `-Zcodegen-backend=`
/// passes a clean path to `rustc` / `LoadLibraryExW`.
#[cfg(any(windows, test))]
fn strip_win_verbatim_str(raw: &str) -> &str {
    if let Some(rest) = raw.strip_prefix(r"\\?\")
        && !rest.starts_with(r"UNC\")
        && rest.as_bytes().get(1) == Some(&b':')
    {
        rest
    } else {
        raw
    }
}

fn normalize_backend_path(path: &Path) -> PathBuf {
    #[cfg(windows)]
    if let Some(s) = path.to_str() {
        return PathBuf::from(strip_win_verbatim_str(s));
    }
    path.to_path_buf()
}

#[cfg(any(windows, test))]
fn prepend_path_entries(extra: &[&Path], existing: Option<&OsStr>) -> Option<OsString> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    for &dir in extra {
        if !dir.as_os_str().is_empty() && !dirs.iter().any(|d| d == dir) {
            dirs.push(dir.to_path_buf());
        }
    }
    if let Some(existing) = existing {
        for entry in std::env::split_paths(existing) {
            if !entry.as_os_str().is_empty() && !dirs.iter().any(|d| d == &entry) {
                dirs.push(entry);
            }
        }
    }
    std::env::join_paths(dirs).ok()
}

// The public macro in whizzler-live uses the same export names, including
// visibility, signedness and argument order. Rust type checks the original
// bodies and lowers calls between functions into the same module.
const WRAPPER: &str = r#"
macro_rules! __live_source {
    (whizzler_live::hot! { $( $vis:vis fn $name:ident ( $( $arg:ident : $ty:ident ),* $(,)? ) -> $ret:ident $body:block )+ }) => {
        mod hot {
            $(
                #[unsafe(export_name = concat!("__wz_live.", stringify!($name), ".", stringify!($vis),
                    $(".", stringify!($ty),)* ".to.", stringify!($ret)))]
                $vis extern "C" fn $name($( $arg: $ty ),*) -> $ret {
                    #[forbid(unsafe_code)]
                    $body
                }
            )+
        }
    };
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_win_verbatim_normalizes_drive_paths_only() {
        assert_eq!(
            strip_win_verbatim_str(r"\\?\C:\Users\dev\rustc_codegen_whizzler_v2.dll"),
            r"C:\Users\dev\rustc_codegen_whizzler_v2.dll"
        );
        assert_eq!(
            strip_win_verbatim_str(r"\\?\UNC\server\share\backend.dll"),
            r"\\?\UNC\server\share\backend.dll"
        );
        assert_eq!(
            strip_win_verbatim_str("/usr/local/lib/librustc_codegen_whizzler_v2.so"),
            "/usr/local/lib/librustc_codegen_whizzler_v2.so"
        );
    }

    #[test]
    fn prepend_path_entries_deduplicates_and_preserves_order() {
        let a = Path::new("/toolchain/bin");
        let b = Path::new("/whizzler/backend");
        let existing = std::env::join_paths([b, Path::new("/usr/bin")]).unwrap();
        let joined = prepend_path_entries(&[a, b, a], Some(&existing)).unwrap();
        let items: Vec<PathBuf> = std::env::split_paths(&joined).collect();
        assert_eq!(
            items,
            vec![
                PathBuf::from("/toolchain/bin"),
                PathBuf::from("/whizzler/backend"),
                PathBuf::from("/usr/bin"),
            ]
        );
    }
}
