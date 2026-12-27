//! Toolchain resolution and plugin choice (part B; §2.6, §3.4, §4.2).
//!
//! `pick` chooses the toolchain, `banner` reads (and remembers) its `rustc -vV`,
//! `engine` finds, judges and fingerprints the plugin, `view` is what `checkup` shows.

pub mod adapter_fetch;
mod banner;
mod engine;
mod pick;
mod view;

use std::path::{Path, PathBuf};

use crate::envplan::child::ConductorEnv;
use crate::seams::{Ctx, ToolchainView};
use crate::voice::lines::Said;

/// The toolchain a build runs with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolchainPick {
    /// Value for `RUSTUP_TOOLCHAIN`; `None` when pinned paths or a plain `rustc` on PATH are used.
    pub name: Option<String>,
    /// Where the choice came from: `+<name>`, `RUSTUP_TOOLCHAIN`, `rust-toolchain file`,
    /// `plugin marker`, `default`, `WHIZZLER_PIN_RUSTC`.
    pub source: String,
    pub toolchain_file: Option<PathBuf>,
    pub cargo: PathBuf,
    pub rustc: PathBuf,
    pub rustdoc: PathBuf,
    pub sysroot: PathBuf,
    /// Verbatim `rustc -vV`.
    pub compiler_banner: String,
    pub release: String,
    /// `commit-hash:`; `None` when absent or `unknown`.
    pub commit: Option<String>,
    pub host: String,
    /// The release is a nightly or dev build (nightly-only flags allowed without bootstrap).
    pub nightly: bool,
}

impl ToolchainPick {
    /// `<sysroot>/bin`.
    pub fn tools_dir(&self) -> PathBuf {
        self.sysroot.join("bin")
    }

    /// `<sysroot>/lib`.
    pub fn lib_dir(&self) -> PathBuf {
        self.sysroot.join("lib")
    }

    /// Path-free rustc identity (`whizzler-rustc-identity/k2`): hashes the `-vV` banner
    /// plus the content digest of `rustc_driver` (or `libstd` metadata when present,
    /// falling back to the `rustc` binary itself). Identical toolchains installed at
    /// different paths (`stable` vs `1.100.1`, moved toolchains, containers) share 100%
    /// of unit cache entries!
    pub fn tc_print(&self) -> String {
        let mut sha = wz_runtime::conductor::sha256::Sha256::new();
        sha.field(b"whizzler-rustc-identity/k2");
        sha.field(self.compiler_banner.as_bytes());
        if let Some((kind, digest)) = self.primary_compiler_content_digest() {
            sha.field(kind.as_bytes());
            sha.field(digest);
        } else {
            // Only if no binary/library is readable (e.g. synthetic unit tests), fall back
            // to the compiler banner's release/commit fields rather than an absolute path.
            sha.field(b"banner-only");
            sha.field(self.release.as_bytes());
            sha.field(self.commit.as_deref().unwrap_or("").as_bytes());
            sha.field(self.host.as_bytes());
        }
        sha.hex()
    }

    fn primary_compiler_content_digest(&self) -> Option<(&'static str, [u8; 32])> {
        // On Windows `rustc_driver-*.dll` lives under `<sysroot>/bin`, whereas on Unix
        // `librustc_driver-*.{dylib,so}` lives under `<sysroot>/lib`.
        if let Some(driver) = find_rustc_driver(&self.lib_dir()).or_else(|| find_rustc_driver(&self.tools_dir()))
            && let Some(digest) = digest_file_cached(&driver)
        {
            return Some(("rustc_driver", digest));
        }
        let target_lib = self.sysroot.join("lib").join("rustlib").join(&self.host).join("lib");
        if let Some(std_rlib) = find_libstd_rlib(&target_lib)
            && let Some(digest) = digest_file_cached(&std_rlib)
        {
            return Some(("libstd", digest));
        }
        digest_file_cached(&self.rustc).map(|digest| ("rustc", digest))
    }

    /// The toolchain name, or the release when unnamed.
    pub fn display_name(&self) -> String {
        self.name.clone().unwrap_or_else(|| self.release.clone())
    }
}

fn find_rustc_driver(lib_dir: &Path) -> Option<PathBuf> {
    let mut matches: Vec<PathBuf> = std::fs::read_dir(lib_dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name().and_then(|n| n.to_str()).is_some_and(|name| {
                    (name.starts_with("librustc_driver") && (name.ends_with(".dylib") || name.ends_with(".so")))
                        || (name.starts_with("rustc_driver") && name.ends_with(".dll"))
                })
        })
        .collect();
    matches.sort();
    matches.into_iter().next()
}

fn find_libstd_rlib(target_lib_dir: &Path) -> Option<PathBuf> {
    let mut matches: Vec<PathBuf> = std::fs::read_dir(target_lib_dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|name| name.starts_with("libstd-") && name.ends_with(".rlib"))
        })
        .collect();
    matches.sort();
    matches.into_iter().next()
}

fn digest_file_cached(path: &Path) -> Option<[u8; 32]> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type DigestCache = Mutex<HashMap<(PathBuf, u64, u128), [u8; 32]>>;
    static CACHE: OnceLock<DigestCache> = OnceLock::new();
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    let cache_key = (path.to_path_buf(), meta.len(), mtime_ns);
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(&hit) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&cache_key) {
        return Some(hit);
    }
    let mut file = std::fs::File::open(path).ok()?;
    let mut hasher = wz_runtime::conductor::sha256::Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = std::io::Read::read(&mut file, &mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finish();
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(cache_key, digest);
    Some(digest)
}

pub(crate) const V2_PREFIX: &str = "whizzler-v2:";

/// Whether the plugin can be used for this build.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineVerdict {
    /// `engine_id` is `whizzler-v2:<digest>`, `blake3_hex` is the 64-char lowercase hex
    /// BLAKE3 digest of the plugin file already read/computed with the memo; `untrusted`
    /// carries the trust failure when `WHIZZLER_PLUGIN_ALLOW_UNTRUSTED` let it through
    /// (the caller warns).
    Ready { plugin: PathBuf, engine_id: String, blake3_hex: String, untrusted: Option<String> },
    /// The whole-build LLVM note: reason and optional hint (texts from `voice::lines`).
    Unavailable { reason: String, hint: Option<String> },
}

/// Plugin discovery (§3.4 order) with the process knobs: the plugin found, and every place searched.
pub fn seek_engine(ctx: &Ctx, v2: bool) -> (Option<PathBuf>, Vec<PathBuf>) {
    engine::seek(ctx, v2)
}

/// Resolves the toolchain (§2.6, §4.2). `plugin` is the discovered plugin, whose
/// marker decides floating selectors and the unnamed default.
pub fn pick_toolchain(ctx: &Ctx, env: &ConductorEnv, plugin: Option<&Path>) -> Result<ToolchainPick, Said> {
    pick::resolve(ctx, env, plugin, pick::Remember::Yes)
}

/// Decides whether the plugin may be used with this toolchain (§3.4, §4.1, §4.4).
pub fn judge_engine(ctx: &Ctx, v2: bool, env: &ConductorEnv, pick: &ToolchainPick, found: Option<&Path>, searched: &[PathBuf]) -> EngineVerdict {
    engine::judge(ctx, v2, env, pick, found, searched)
}

/// `whizzler-v2:<digest>` through the digest memo under `<home>/cache/`.
pub fn engine_id_of(plugin: &Path, home: &Path) -> Option<String> {
    engine::recall(plugin, home, pick::Remember::Yes).map(|known| known.engine_id())
}

/// What `checkup` reports about the active toolchain.
pub fn checkup_view(ctx: &Ctx) -> Option<ToolchainView> {
    view::survey(ctx)
}

#[cfg(test)]
mod identity_tests {
    use super::*;

    #[test]
    fn tc_print_is_path_free_for_identical_compilers_and_changes_on_upgrade() {
        let base = crate::chores::burrow::scratch_den("tc-print-path-free");
        let dir_a = base.join("stable/bin");
        let dir_b = base.join("1.100.1/bin");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        let rustc_a = dir_a.join("rustc");
        let rustc_b = dir_b.join("rustc");
        let rustc_c = dir_b.join("rustc-upgraded");
        std::fs::write(&rustc_a, b"identical-rustc-binary-bytes-v1").unwrap();
        std::fs::write(&rustc_b, b"identical-rustc-binary-bytes-v1").unwrap();
        std::fs::write(&rustc_c, b"upgraded-rustc-binary-bytes-v2").unwrap();

        let make = |rustc: PathBuf, release: &str| ToolchainPick {
            name: None,
            source: "default".into(),
            toolchain_file: None,
            rustc,
            cargo: base.join("cargo"),
            rustdoc: base.join("rustdoc"),
            sysroot: base.join("sysroot"),
            host: "aarch64-apple-darwin".into(),
            release: release.into(),
            commit: Some("abcdef0123456789".into()),
            compiler_banner: format!("rustc {release} (abcdef012 2026-11-13)\nhost: aarch64-apple-darwin\n"),
            nightly: false,
        };

        let pick_a = make(rustc_a, "1.100.1");
        let pick_b = make(rustc_b, "1.100.1");
        let pick_c = make(rustc_c, "1.100.2");
        assert_eq!(
            pick_a.tc_print(),
            pick_b.tc_print(),
            "identical rustc installed at different paths must share unit cache identity"
        );
        assert_ne!(
            pick_a.tc_print(),
            pick_c.tc_print(),
            "different compiler binary/version must produce distinct identity"
        );
        let _ = std::fs::remove_dir_all(&base);
    }
}
