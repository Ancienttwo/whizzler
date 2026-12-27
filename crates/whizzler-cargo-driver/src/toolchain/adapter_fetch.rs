//! On-demand thin adapter fetching & 4-way verification (`TS-1603`).
//!
//! Fetches a per-toolchain adapter tarball from a configured local mirror
//! (`WHIZZLER_ADAPTER_MIRROR`, plain path or `file://`) or HTTPS release URL,
//! and enforces all 4 security/ABI gates under `hold_kit_lock(&home)` before
//! atomically renaming the adapter into `$WHIZZLER_HOME/backend/<tc>/`:
//! 1. Dual cryptographic digest check (`SHA-256` AND `BLAKE3`),
//! 2. `core_abi_version` matches installed `$WHIZZLER_HOME/backend/core.manifest.json`,
//! 3. `driver_tag_of(adapter)` is present in `sysroot_driver_tags(&pick.sysroot)`,
//! 4. `trust_verdict()` passes (after ad-hoc codesigning on macOS Apple Silicon).

use std::collections::BTreeMap;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use wz_runtime::conductor::sha256::Sha256;

use super::ToolchainPick;
use crate::chores::burrow::{fresh_private_dir, mint_one_private_dir};
use crate::chores::deploy::{KIT_LOCK_LEAF, Staged, adhoc_resign, hold_kit_lock};
use crate::chores::upgrade::{
    ARCHIVE_LIMITS, DEFAULT_KIT_REPO, download_release_part_capped, find_system_tool,
};
use crate::envplan::child::ConductorEnv;
use crate::seams::Ctx;
use crate::toolfacts::plugin_file::{
    AdapterManifest, BACKEND_DIR, adapter_manifest_beside, adapters_manifest_path,
    core_manifest_path, driver_tag_of, read_adapter_manifest, read_core_manifest,
    slot_whizzlerd_path, v2_dylib_leaf, vv_marker_beside, vv_marker_text,
};
use crate::toolfacts::run::{exe_leaf, run_bounded};
use crate::toolfacts::{Trust, trust_verdict};

/// Environment variable pointing to a local directory, `file://` URI, or `https://`
/// base URL hosting thin adapter tarballs (`whizzler-adapter-<tag>-<tc>-<target>.tar.gz`).
pub const ADAPTER_MIRROR_ENV: &str = "WHIZZLER_ADAPTER_MIRROR";
/// Opt-out flag disabling automatic on-demand adapter downloads.
pub const NO_ADAPTER_FETCH_ENV: &str = "WHIZZLER_NO_ADAPTER_FETCH";
/// Offline opt-out flag.
pub const OFFLINE_ENV: &str = "WHIZZLER_OFFLINE";
/// Maximum compressed thin-adapter tarball size (64 MiB).
pub const MAX_ADAPTER_ARCHIVE_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum uncompressed extracted size for one thin adapter tarball (128 MiB).
pub const MAX_ADAPTER_UNPACKED_BYTES: u64 = 128 * 1024 * 1024;
/// Maximum number of entries allowed inside a thin adapter tarball.
pub const MAX_ADAPTER_ARCHIVE_ENTRIES: usize = 64;

const UNPACK_TIMEOUT: Duration = Duration::from_secs(120);
static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

/// One entry in `adapters.json` / `manifest.json["adapters"]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterEntry {
    pub file: String,
    pub sha256: String,
    pub blake3: String,
    pub core_abi_version: u32,
    pub driver_tag: Option<String>,
}

/// Parsed multi-toolchain adapter catalog from `backend/adapters.json` or `manifest.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdaptersCatalog {
    pub version: Option<String>,
    pub target: Option<String>,
    pub core_abi_version: Option<u32>,
    pub core_blake3: Option<String>,
    pub adapters: BTreeMap<String, AdapterEntry>,
}

impl AdaptersCatalog {
    pub fn parse(text: &str) -> Option<AdaptersCatalog> {
        let value: serde_json::Value = serde_json::from_str(text).ok()?;
        let obj = value.get("adapters")?.as_object()?;
        let mut adapters = BTreeMap::new();
        for (tc, raw) in obj {
            let Some(file) = raw.get("file").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()) else {
                continue;
            };
            let Some(sha256) = raw.get("sha256").and_then(|v| v.as_str()).map(str::trim) else {
                continue;
            };
            let Some(blake3) = raw.get("blake3").and_then(|v| v.as_str()).map(str::trim) else {
                continue;
            };
            let Some(core_abi_version) = raw
                .get("core_abi_version")
                .and_then(|v| v.as_u64())
                .and_then(|v| u32::try_from(v).ok())
            else {
                continue;
            };
            let driver_tag = raw
                .get("driver_tag")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            adapters.insert(
                tc.clone(),
                AdapterEntry {
                    file: file.to_string(),
                    sha256: sha256.to_ascii_lowercase(),
                    blake3: blake3.to_ascii_lowercase(),
                    core_abi_version,
                    driver_tag,
                },
            );
        }
        let version = value
            .get("version")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let target = value
            .get("target")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let core_abi_version = value
            .get("core_abi_version")
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok());
        let core_blake3 = value
            .get("core_blake3")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());
        Some(AdaptersCatalog { version, target, core_abi_version, core_blake3, adapters })
    }

    /// Finds the adapter entry matching `pick` and `sysroot_drivers`: prefers an exact
    /// `driver_tag` match first, then falls back to matching toolchain name or release.
    pub fn find_for(&self, pick: &ToolchainPick, sysroot_drivers: &[String]) -> Option<(&str, &AdapterEntry)> {
        if !sysroot_drivers.is_empty() {
            for (tc, entry) in &self.adapters {
                if let Some(tag) = &entry.driver_tag
                    && sysroot_drivers.iter().any(|d| d == tag)
                {
                    return Some((tc.as_str(), entry));
                }
            }
        }
        if let Some(name) = pick.name.as_deref() {
            if let Some((tc, entry)) = self.adapters.get_key_value(name) {
                return Some((tc.as_str(), entry));
            }
            if let Some(stripped) = name.strip_suffix(&format!("-{}", pick.host))
                && let Some((tc, entry)) = self.adapters.get_key_value(stripped)
            {
                return Some((tc.as_str(), entry));
            }
        }
        self.adapters
            .get_key_value(&pick.release)
            .map(|(tc, entry)| (tc.as_str(), entry))
    }
}

/// Reads `<home>/backend/adapters.json`, falling back to `<home>/manifest.json`.
pub fn read_adapters_catalog(home: &Path) -> Option<AdaptersCatalog> {
    for path in [adapters_manifest_path(home), home.join("manifest.json")] {
        if let Ok(text) = std::fs::read_to_string(&path)
            && let Some(catalog) = AdaptersCatalog::parse(&text)
            && !catalog.adapters.is_empty()
        {
            return Some(catalog);
        }
    }
    None
}

/// Where thin adapter tarballs are fetched from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdapterSource {
    LocalDir(PathBuf),
    HttpsBase(String),
}

impl AdapterSource {
    pub fn parse_mirror(raw: &str) -> Option<AdapterSource> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        if let Some(rest) = trimmed.strip_prefix("file://") {
            let path = PathBuf::from(rest);
            return (!path.as_os_str().is_empty()).then_some(AdapterSource::LocalDir(path));
        }
        if trimmed.starts_with("https://") {
            return Some(AdapterSource::HttpsBase(trimmed.trim_end_matches('/').to_string()));
        }
        Some(AdapterSource::LocalDir(PathBuf::from(trimmed)))
    }
}

/// Typed failure reasons for each of the 4 verification gates and install steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdapterFetchError {
    InvalidSlotName(String),
    LockBusy(PathBuf),
    MissingCoreManifest(PathBuf),
    CoreAbiMismatch { adapter_abi: u32, core_abi: u32 },
    DownloadFailed(String),
    Sha256Mismatch { expected: String, actual: String },
    Blake3Mismatch { expected: String, actual: String },
    UnpackFailed(String),
    DuplicateCoreInAdapter(String),
    MissingAdapterInArchive(String),
    DriverTagMismatch { adapter_driver: Option<String>, sysroot_drivers: Vec<String> },
    UntrustedAdapter(String),
    StageFailed(String),
}

impl std::fmt::Display for AdapterFetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSlotName(s) => write!(f, "invalid adapter slot name `{s}`"),
            Self::LockBusy(p) => write!(f, "kit lock `{}` is held by another process", p.display()),
            Self::MissingCoreManifest(p) => write!(f, "missing installed core manifest `{}`", p.display()),
            Self::CoreAbiMismatch { adapter_abi, core_abi } => {
                write!(f, "adapter core ABI v{adapter_abi} mismatches installed core ABI v{core_abi}")
            }
            Self::DownloadFailed(why) => write!(f, "adapter download failed: {why}"),
            Self::Sha256Mismatch { expected, actual } => {
                write!(f, "adapter SHA-256 mismatch (expected {expected}, got {actual})")
            }
            Self::Blake3Mismatch { expected, actual } => {
                write!(f, "adapter BLAKE3 mismatch (expected {expected}, got {actual})")
            }
            Self::UnpackFailed(why) => write!(f, "adapter archive unpack failed: {why}"),
            Self::DuplicateCoreInAdapter(name) => {
                write!(f, "thin adapter archive must not bundle duplicate shared core `{name}`")
            }
            Self::MissingAdapterInArchive(leaf) => write!(f, "adapter archive did not contain `{leaf}`"),
            Self::DriverTagMismatch { adapter_driver, sysroot_drivers } => write!(
                f,
                "adapter driver tag `{}` does not match sysroot drivers [{}]",
                adapter_driver.as_deref().unwrap_or("none"),
                sysroot_drivers.join(", ")
            ),
            Self::UntrustedAdapter(why) => write!(f, "adapter failed trust verification: {why}"),
            Self::StageFailed(why) => write!(f, "adapter staging failed: {why}"),
        }
    }
}

struct StagingGuard(PathBuf);

impl Drop for StagingGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn valid_slot_name(slot: &str) -> bool {
    !slot.is_empty()
        && !slot.starts_with('.')
        && !slot.contains(['/', '\\'])
        && slot != ".."
        && slot
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | '+'))
}

fn valid_file_leaf(file: &str) -> bool {
    !file.is_empty() && !file.contains(['/', '\\']) && !file.starts_with('.')
}

fn is_hex_64(word: &str) -> bool {
    word.len() == 64 && word.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Streams `path` once, returning `(sha256_hex, blake3_hex)`.
fn dual_hash_file(path: &Path) -> io::Result<(String, String)> {
    let mut file = std::fs::File::open(path)?;
    let mut sha = Sha256::new();
    let mut b3 = wz_runtime::hash::Blake3Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        let slice = &buf[..n];
        sha.update(slice);
        b3.update(slice);
    }
    Ok((sha.hex(), b3.finalize_hex()))
}

struct UnpackedAdapter {
    plugin: PathBuf,
    marker: Option<PathBuf>,
    manifest: Option<PathBuf>,
    daemon: Option<PathBuf>,
}

fn is_core_lib_filename(name: &str) -> bool {
    matches!(name, "libwhizzler_core.dylib" | "libwhizzler_core.so" | "whizzler_core.dll")
}

fn validate_tar_member_path(raw: &str) -> Result<(), AdapterFetchError> {
    if raw.is_empty() || raw.contains('\0') {
        return Err(AdapterFetchError::UnpackFailed("archive contains empty or NUL path".to_string()));
    }
    if raw.starts_with('/') || raw.starts_with('\\') {
        return Err(AdapterFetchError::UnpackFailed(format!(
            "archive contains disallowed absolute path `{raw}`"
        )));
    }
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(AdapterFetchError::UnpackFailed(format!(
            "archive contains disallowed drive path `{raw}`"
        )));
    }
    for part in raw.split(['/', '\\']) {
        if part == ".." {
            return Err(AdapterFetchError::UnpackFailed(format!(
                "archive contains path traversal `{raw}`"
            )));
        }
    }
    if let Some(leaf) = raw.trim_end_matches(['/', '\\']).rsplit(['/', '\\']).next()
        && is_core_lib_filename(leaf)
    {
        return Err(AdapterFetchError::DuplicateCoreInAdapter(leaf.to_string()));
    }
    Ok(())
}

/// Parses the byte size from one `tar -tvzf` listing line (supporting both GNU
/// `-rw-r--r-- owner/group SIZE YYYY-MM-DD ...` and BSD
/// `-rw-r--r-- links owner group SIZE Mon DD ...` formats).
fn parse_tar_verbose_size(line: &str) -> Option<u64> {
    let cols: Vec<&str> = line.split_whitespace().collect();
    if cols.len() < 5 {
        return None;
    }
    let size_col = if cols[1].contains('/') {
        cols.get(2)
    } else {
        cols.get(4)
    };
    size_col?.parse::<u64>().ok()
}

/// Pre-extract safety inspection of a `.tar.gz` adapter archive: validates entry count
/// (`<= 64`), member paths (no `..`, leading `/`, drive prefix, or duplicate core lib),
/// entry types (regular files & directories only — rejects symlinks, hardlinks, devices,
/// FIFOs), and per-file / cumulative uncompressed byte limits (`<= 128 MiB`).
fn precheck_tar_archive(tar: &Path, archive_path: &Path) -> Result<(), AdapterFetchError> {
    let mut list_cmd = Command::new(tar);
    list_cmd.arg("-tzf").arg(archive_path);
    let list_out = run_bounded(&mut list_cmd, UNPACK_TIMEOUT)
        .map_err(|e| AdapterFetchError::UnpackFailed(format!("tar list failed: {e}")))?;
    if !list_out.status.success() {
        return Err(AdapterFetchError::UnpackFailed(
            String::from_utf8_lossy(&list_out.stderr).trim().to_string(),
        ));
    }
    let names_text = String::from_utf8(list_out.stdout)
        .map_err(|_| AdapterFetchError::UnpackFailed("archive member list is not valid UTF-8".to_string()))?;
    let mut entry_count = 0usize;
    for raw in names_text.lines().filter(|l| !l.is_empty()) {
        entry_count += 1;
        if entry_count > MAX_ADAPTER_ARCHIVE_ENTRIES {
            return Err(AdapterFetchError::UnpackFailed(format!(
                "archive exceeds maximum of {MAX_ADAPTER_ARCHIVE_ENTRIES} entries"
            )));
        }
        validate_tar_member_path(raw)?;
    }
    if entry_count == 0 {
        return Err(AdapterFetchError::UnpackFailed("archive is empty".to_string()));
    }

    let mut verb_cmd = Command::new(tar);
    verb_cmd.arg("-tvzf").arg(archive_path);
    let verb_out = run_bounded(&mut verb_cmd, UNPACK_TIMEOUT)
        .map_err(|e| AdapterFetchError::UnpackFailed(format!("tar verbose list failed: {e}")))?;
    if !verb_out.status.success() {
        return Err(AdapterFetchError::UnpackFailed(
            String::from_utf8_lossy(&verb_out.stderr).trim().to_string(),
        ));
    }
    let verb_text = String::from_utf8(verb_out.stdout)
        .map_err(|_| AdapterFetchError::UnpackFailed("archive verbose listing is not valid UTF-8".to_string()))?;
    let mut verbose_entries = 0usize;
    let mut total_unpacked: u64 = 0;
    for line in verb_text.lines().filter(|l| !l.trim().is_empty()) {
        verbose_entries += 1;
        if verbose_entries > MAX_ADAPTER_ARCHIVE_ENTRIES {
            return Err(AdapterFetchError::UnpackFailed(format!(
                "archive exceeds maximum of {MAX_ADAPTER_ARCHIVE_ENTRIES} entries"
            )));
        }
        let kind = line.chars().next().unwrap_or('?');
        if !matches!(kind, '-' | 'd') {
            return Err(AdapterFetchError::UnpackFailed(format!(
                "archive contains disallowed entry type `{kind}`: {line}"
            )));
        }
        if kind == '-' {
            let size = parse_tar_verbose_size(line).ok_or_else(|| {
                AdapterFetchError::UnpackFailed(format!("cannot parse archive entry size from `{line}`"))
            })?;
            if size > MAX_ADAPTER_UNPACKED_BYTES {
                return Err(AdapterFetchError::UnpackFailed(format!(
                    "archive entry size {size} exceeds {MAX_ADAPTER_UNPACKED_BYTES} bytes"
                )));
            }
            total_unpacked = total_unpacked.checked_add(size).ok_or_else(|| {
                AdapterFetchError::UnpackFailed("archive uncompressed size overflow".to_string())
            })?;
            if total_unpacked > MAX_ADAPTER_UNPACKED_BYTES {
                return Err(AdapterFetchError::UnpackFailed(format!(
                    "archive uncompressed total {total_unpacked} exceeds {MAX_ADAPTER_UNPACKED_BYTES} bytes"
                )));
            }
        }
    }
    Ok(())
}

fn inspect_unpacked_adapter(top: &Path) -> Result<UnpackedAdapter, AdapterFetchError> {
    let plugin_leaf = v2_dylib_leaf();
    let daemon_leaf = exe_leaf("whizzlerd-v2");
    let mut plugin: Option<PathBuf> = None;
    let mut marker: Option<PathBuf> = None;
    let mut manifest: Option<PathBuf> = None;
    let mut daemon: Option<PathBuf> = None;
    let mut seen_entries = 0usize;
    let mut total_bytes: u64 = 0;

    let mut stack = vec![top.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let mut children: Vec<PathBuf> = std::fs::read_dir(&dir)
            .map_err(|e| AdapterFetchError::UnpackFailed(format!("cannot read {}: {e}", dir.display())))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| AdapterFetchError::UnpackFailed(format!("cannot inspect entry: {e}")))?
            .into_iter()
            .map(|e| e.path())
            .collect();
        children.sort();

        for path in children {
            seen_entries += 1;
            if seen_entries > MAX_ADAPTER_ARCHIVE_ENTRIES {
                return Err(AdapterFetchError::UnpackFailed(format!(
                    "unpacked archive exceeds maximum of {MAX_ADAPTER_ARCHIVE_ENTRIES} entries"
                )));
            }
            let meta = std::fs::symlink_metadata(&path)
                .map_err(|e| AdapterFetchError::UnpackFailed(format!("cannot stat {}: {e}", path.display())))?;
            if meta.file_type().is_symlink() {
                return Err(AdapterFetchError::UnpackFailed(format!(
                    "adapter archive contains disallowed symlink {}",
                    path.display()
                )));
            }
            if meta.is_dir() {
                stack.push(path);
                continue;
            }
            if !meta.is_file() {
                return Err(AdapterFetchError::UnpackFailed(format!(
                    "adapter archive contains disallowed non-regular entry {}",
                    path.display()
                )));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if meta.nlink() > 1 {
                    return Err(AdapterFetchError::UnpackFailed(format!(
                        "adapter archive contains disallowed hardlink {}",
                        path.display()
                    )));
                }
            }
            total_bytes = total_bytes
                .checked_add(meta.len())
                .filter(|&sum| sum <= MAX_ADAPTER_UNPACKED_BYTES)
                .ok_or_else(|| {
                    AdapterFetchError::UnpackFailed(format!(
                        "unpacked archive exceeds {MAX_ADAPTER_UNPACKED_BYTES} bytes"
                    ))
                })?;

            let Some(name_str) = path.file_name().and_then(|n| n.to_str()) else {
                return Err(AdapterFetchError::UnpackFailed(format!(
                    "adapter archive contains non-UTF-8 filename {}",
                    path.display()
                )));
            };
            if is_core_lib_filename(name_str) {
                return Err(AdapterFetchError::DuplicateCoreInAdapter(name_str.to_string()));
            }
            if name_str == plugin_leaf {
                if plugin.is_some() {
                    return Err(AdapterFetchError::UnpackFailed(format!(
                        "adapter archive contains duplicate plugin `{plugin_leaf}`"
                    )));
                }
                plugin = Some(path);
            } else if name_str == daemon_leaf {
                if daemon.is_some() {
                    return Err(AdapterFetchError::UnpackFailed(format!(
                        "adapter archive contains duplicate daemon `{daemon_leaf}`"
                    )));
                }
                daemon = Some(path);
            } else if name_str == crate::toolfacts::plugin_file::ADAPTER_MANIFEST_LEAF {
                if manifest.is_some() {
                    return Err(AdapterFetchError::UnpackFailed(
                        "adapter archive contains duplicate adapter.manifest.json".to_string(),
                    ));
                }
                manifest = Some(path);
            } else if name_str.ends_with(".rustc-version") {
                if marker.is_some() {
                    return Err(AdapterFetchError::UnpackFailed(
                        "adapter archive contains duplicate .rustc-version marker".to_string(),
                    ));
                }
                marker = Some(path);
            }
        }
    }

    let Some(plugin) = plugin else {
        return Err(AdapterFetchError::MissingAdapterInArchive(plugin_leaf.to_string()));
    };
    Ok(UnpackedAdapter { plugin, marker, manifest, daemon })
}

/// Fetches, verifies through all 4 gates, and atomically installs one thin adapter into
/// `<home>/backend/<toolchain_slot>/` under `hold_kit_lock(home)`.
pub fn install_verified_adapter(
    home: &Path,
    toolchain_slot: &str,
    entry: &AdapterEntry,
    source: &AdapterSource,
    sysroot_drivers: &[String],
    compiler_banner: Option<&str>,
    allow_untrusted: bool,
) -> Result<PathBuf, AdapterFetchError> {
    if !valid_slot_name(toolchain_slot) {
        return Err(AdapterFetchError::InvalidSlotName(toolchain_slot.to_string()));
    }
    if !valid_file_leaf(&entry.file) {
        return Err(AdapterFetchError::DownloadFailed(format!("invalid archive filename `{}`", entry.file)));
    }
    whizzler_depot::mint_owner_dirs(home)
        .map_err(|e| AdapterFetchError::StageFailed(format!("cannot prepare {}: {e}", home.display())))?;

    let _hold = match hold_kit_lock(home) {
        Ok(hold) => hold,
        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
            return Err(AdapterFetchError::LockBusy(home.join(KIT_LOCK_LEAF)));
        }
        Err(e) => {
            return Err(AdapterFetchError::StageFailed(format!("cannot acquire kit lock: {e}")));
        }
    };

    let dest_plugin = home.join(BACKEND_DIR).join(toolchain_slot).join(v2_dylib_leaf());
    if dest_plugin.is_file()
        && let Some(existing_tag) = driver_tag_of(&dest_plugin)
        && sysroot_drivers.iter().any(|d| d == &existing_tag)
        && super::engine::check_core_abi(&dest_plugin, home).is_ok()
        && (allow_untrusted || trust_verdict(&dest_plugin) == Trust::Trusted)
    {
        return Ok(dest_plugin);
    }

    // Gate 2 (pre-check): installed `backend/core.manifest.json` must exist and match ABI.
    let core_manifest = read_core_manifest(home)
        .ok_or_else(|| AdapterFetchError::MissingCoreManifest(core_manifest_path(home)))?;
    if entry.core_abi_version != core_manifest.core_abi_version {
        return Err(AdapterFetchError::CoreAbiMismatch {
            adapter_abi: entry.core_abi_version,
            core_abi: core_manifest.core_abi_version,
        });
    }

    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging = home.join(format!(".adapter-incoming-{}-{seq}", std::process::id()));
    fresh_private_dir(home, &staging)
        .and_then(|_| mint_one_private_dir(&staging.join("unpacked")))
        .map_err(|e| AdapterFetchError::StageFailed(format!("cannot create staging dir: {e}")))?;
    let _cleanup = StagingGuard(staging.clone());

    let archive_path = staging.join(&entry.file);
    match source {
        AdapterSource::LocalDir(dir) => {
            let src = dir.join(&entry.file);
            let meta = std::fs::metadata(&src).map_err(|_| {
                AdapterFetchError::DownloadFailed(format!("mirror archive not found: {}", src.display()))
            })?;
            if !meta.is_file() {
                return Err(AdapterFetchError::DownloadFailed(format!(
                    "mirror archive not found: {}",
                    src.display()
                )));
            }
            if meta.len() > MAX_ADAPTER_ARCHIVE_BYTES {
                return Err(AdapterFetchError::DownloadFailed(format!(
                    "mirror archive size {} exceeds {MAX_ADAPTER_ARCHIVE_BYTES} bytes",
                    meta.len()
                )));
            }
            std::fs::copy(&src, &archive_path)
                .map_err(|e| AdapterFetchError::DownloadFailed(format!("cannot copy {}: {e}", src.display())))?;
        }
        AdapterSource::HttpsBase(base) => {
            let url = format!("{base}/{}", entry.file);
            download_release_part_capped(&url, &archive_path, ARCHIVE_LIMITS, Some(MAX_ADAPTER_ARCHIVE_BYTES))
                .map_err(AdapterFetchError::DownloadFailed)?;
        }
    }
    let archive_len = std::fs::metadata(&archive_path)
        .map_err(|e| AdapterFetchError::DownloadFailed(format!("cannot stat {}: {e}", archive_path.display())))?
        .len();
    if archive_len > MAX_ADAPTER_ARCHIVE_BYTES {
        return Err(AdapterFetchError::DownloadFailed(format!(
            "archive size {archive_len} exceeds {MAX_ADAPTER_ARCHIVE_BYTES} bytes"
        )));
    }

    // Gate 1: dual cryptographic digest verification (SHA-256 AND BLAKE3).
    let expected_sha = entry.sha256.to_ascii_lowercase();
    let expected_b3 = entry.blake3.to_ascii_lowercase();
    let (actual_sha, actual_b3) = dual_hash_file(&archive_path)
        .map_err(|e| AdapterFetchError::DownloadFailed(format!("cannot hash {}: {e}", archive_path.display())))?;
    if !is_hex_64(&expected_sha) || actual_sha != expected_sha {
        return Err(AdapterFetchError::Sha256Mismatch { expected: expected_sha, actual: actual_sha });
    }
    if !is_hex_64(&expected_b3) || actual_b3 != expected_b3 {
        return Err(AdapterFetchError::Blake3Mismatch { expected: expected_b3, actual: actual_b3 });
    }

    // Pre-extract inspection & unpack into private staging directory.
    let unpacked_dir = staging.join("unpacked");
    let tar = find_system_tool("tar")
        .ok_or_else(|| AdapterFetchError::UnpackFailed("tar is not on PATH".to_string()))?;
    precheck_tar_archive(&tar, &archive_path)?;
    let mut untar = Command::new(&tar);
    untar.arg("-xzf").arg(&archive_path).arg("-C").arg(&unpacked_dir);
    match run_bounded(&mut untar, UNPACK_TIMEOUT) {
        Ok(out) if out.status.success() => {}
        Ok(out) => {
            return Err(AdapterFetchError::UnpackFailed(
                String::from_utf8_lossy(&out.stderr).trim().to_string(),
            ));
        }
        Err(e) => return Err(AdapterFetchError::UnpackFailed(e.to_string())),
    }

    let unpacked = inspect_unpacked_adapter(&unpacked_dir)?;

    // Gate 2 (post-unpack): re-verify `adapter.manifest.json` ABI if bundled in archive.
    if let Some(manifest_path) = &unpacked.manifest {
        let parsed = std::fs::read_to_string(manifest_path)
            .ok()
            .and_then(|t| AdapterManifest::parse(&t))
            .ok_or_else(|| AdapterFetchError::UnpackFailed("malformed adapter.manifest.json".to_string()))?;
        if parsed.core_abi_version != core_manifest.core_abi_version {
            return Err(AdapterFetchError::CoreAbiMismatch {
                adapter_abi: parsed.core_abi_version,
                core_abi: core_manifest.core_abi_version,
            });
        }
    } else if let Some(parsed) = read_adapter_manifest(&unpacked.plugin)
        && parsed.core_abi_version != core_manifest.core_abi_version
    {
        return Err(AdapterFetchError::CoreAbiMismatch {
            adapter_abi: parsed.core_abi_version,
            core_abi: core_manifest.core_abi_version,
        });
    }

    // Gate 3: verify adapter's linked `rustc_driver-<hash>` matches active sysroot.
    let adapter_driver = driver_tag_of(&unpacked.plugin);
    let Some(matched_driver) = adapter_driver.as_deref().filter(|tag| sysroot_drivers.iter().any(|d| d == tag)) else {
        return Err(AdapterFetchError::DriverTagMismatch {
            adapter_driver,
            sysroot_drivers: sysroot_drivers.to_vec(),
        });
    };

    // Gate 4: stage supporting metadata & daemon FIRST, `dest_plugin` LAST, then commit atomically.
    let mut staged = stage_verified_adapter_files(
        home,
        toolchain_slot,
        entry.core_abi_version,
        &unpacked,
        &dest_plugin,
        matched_driver,
        compiler_banner,
        allow_untrusted,
    )?;
    staged
        .commit()
        .map_err(|e| AdapterFetchError::StageFailed(e.to_string()))?;
    Ok(dest_plugin)
}

#[allow(clippy::too_many_arguments)]
fn stage_verified_adapter_files(
    home: &Path,
    toolchain_slot: &str,
    core_abi_version: u32,
    unpacked: &UnpackedAdapter,
    dest_plugin: &Path,
    matched_driver: &str,
    compiler_banner: Option<&str>,
    allow_untrusted: bool,
) -> Result<Staged, AdapterFetchError> {
    // Stage supporting metadata & daemon FIRST and `dest_plugin` LAST so
    // `Staged::commit()` never exposes `dest_plugin` before `adapter.manifest.json`
    // and `.rustc-version` are atomically in place; ad-hoc sign and verify `trust_verdict()`
    // before committing any file.
    let mut staged = Staged::default();
    if let Some(marker_src) = &unpacked.marker {
        staged
            .copy(home, marker_src, &vv_marker_beside(dest_plugin), false)
            .map_err(|e| AdapterFetchError::StageFailed(e.to_string()))?;
    } else if let Some(banner) = compiler_banner {
        let marker_text = vv_marker_text(banner, toolchain_slot)
            .map_err(|e| AdapterFetchError::StageFailed(e.to_string()))?;
        staged
            .text(home, &marker_text, &vv_marker_beside(dest_plugin))
            .map_err(|e| AdapterFetchError::StageFailed(e.to_string()))?;
    }

    let adapter_manifest = AdapterManifest {
        core_abi_version,
        toolchain: Some(toolchain_slot.to_string()),
        driver_tag: Some(matched_driver.to_string()),
    };
    staged
        .text(home, &adapter_manifest.render(), &adapter_manifest_beside(dest_plugin))
        .map_err(|e| AdapterFetchError::StageFailed(e.to_string()))?;

    if let Some(daemon_src) = &unpacked.daemon {
        let dest_daemon = slot_whizzlerd_path(home, toolchain_slot);
        let daemon_idx = staged.items.len();
        staged
            .copy(home, daemon_src, &dest_daemon, true)
            .map_err(|e| AdapterFetchError::StageFailed(e.to_string()))?;
        if let Some((twin, _)) = staged.items.get(daemon_idx) {
            adhoc_resign(twin);
            if let Trust::Untrusted(why) = trust_verdict(twin)
                && !allow_untrusted
            {
                return Err(AdapterFetchError::UntrustedAdapter(why));
            }
        }
    }

    let plugin_idx = staged.items.len();
    staged
        .copy(home, &unpacked.plugin, dest_plugin, false)
        .map_err(|e| AdapterFetchError::StageFailed(e.to_string()))?;
    if let Some((twin, _)) = staged.items.get(plugin_idx) {
        adhoc_resign(twin);
        if let Trust::Untrusted(why) = trust_verdict(twin)
            && !allow_untrusted
        {
            return Err(AdapterFetchError::UntrustedAdapter(why));
        }
    }
    debug_assert_eq!(
        staged.items.last().map(|(_, dest)| dest.as_path()),
        Some(dest_plugin),
        "dest_plugin must always be committed last"
    );
    Ok(staged)
}

fn env_flag_on(env: &ConductorEnv, name: &str) -> bool {
    wz_runtime::conductor::env_registry::flag_is_on(env.get(name))
        || wz_runtime::conductor::env_registry::flag_is_on(std::env::var_os(name).as_deref())
}

fn mirror_value(env: &ConductorEnv) -> Option<String> {
    env.text(ADAPTER_MIRROR_ENV)
        .map(str::to_string)
        .or_else(|| std::env::var(ADAPTER_MIRROR_ENV).ok())
        .filter(|s| !s.trim().is_empty())
}

/// Resolves the adapter mirror/release source for `ctx` + `catalog`.
pub fn resolve_adapter_source(ctx: &Ctx, env: &ConductorEnv, catalog: &AdaptersCatalog) -> Option<AdapterSource> {
    if let Some(raw) = mirror_value(env) {
        return AdapterSource::parse_mirror(&raw);
    }
    let tag = catalog.version.as_deref()?;
    let repo = ctx.knobs.kit_repo.as_deref().unwrap_or(DEFAULT_KIT_REPO);
    Some(AdapterSource::HttpsBase(format!("https://github.com/{repo}/releases/download/{tag}")))
}

/// Attempts an on-demand verified adapter install when a catalog and installed shared core
/// are present for the active toolchain `pick`. Returns `None` when disabled, no catalog
/// entry matches, or verification fails (caller falls back cleanly).
pub fn maybe_fetch_adapter_for_pick(
    ctx: &Ctx,
    env: &ConductorEnv,
    pick: &ToolchainPick,
    sysroot_drivers: &[String],
) -> Option<PathBuf> {
    if env_flag_on(env, NO_ADAPTER_FETCH_ENV) || env_flag_on(env, OFFLINE_ENV) {
        return None;
    }
    if sysroot_drivers.is_empty() {
        return None;
    }
    let catalog = read_adapters_catalog(&ctx.home)?;
    let (slot, entry) = catalog.find_for(pick, sysroot_drivers)?;
    let source = resolve_adapter_source(ctx, env, &catalog)?;
    install_verified_adapter(
        &ctx.home,
        slot,
        entry,
        &source,
        sysroot_drivers,
        Some(&pick.compiler_banner),
        ctx.knobs.plugin_allow_untrusted,
    )
    .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tar_member_path_validator_rejects_traversal_absolute_drive_and_core_lib() {
        assert!(validate_tar_member_path("backend/1.100.1/adapter.manifest.json").is_ok());
        assert!(validate_tar_member_path("./backend/1.100.1/whizzlerd-v2").is_ok());
        assert!(matches!(validate_tar_member_path("../escape"), Err(AdapterFetchError::UnpackFailed(_))));
        assert!(matches!(validate_tar_member_path("a/../../b"), Err(AdapterFetchError::UnpackFailed(_))));
        assert!(matches!(validate_tar_member_path("/etc/passwd"), Err(AdapterFetchError::UnpackFailed(_))));
        assert!(matches!(validate_tar_member_path("\\Windows\\win.ini"), Err(AdapterFetchError::UnpackFailed(_))));
        assert!(matches!(validate_tar_member_path("C:evil.dll"), Err(AdapterFetchError::UnpackFailed(_))));
        assert!(matches!(
            validate_tar_member_path("backend/1.100.1/libwhizzler_core.dylib"),
            Err(AdapterFetchError::DuplicateCoreInAdapter(_))
        ));
    }

    #[test]
    fn tar_verbose_size_parses_both_gnu_and_bsd_formats() {
        let bsd = "-rwxr-xr-x  0 0      0       12345 Jan  1  1970 backend/1.100.1/plugin.dylib";
        let gnu = "-rwxr-xr-x 0/0           67890 2026-12-26 09:00 backend/1.100.1/plugin.so";
        assert_eq!(parse_tar_verbose_size(bsd), Some(12345));
        assert_eq!(parse_tar_verbose_size(gnu), Some(67890));
        assert_eq!(parse_tar_verbose_size("short"), None);
    }

    #[test]
    fn stage_verified_adapter_commits_dest_plugin_last_after_metadata_and_daemon() {
        let dir = crate::chores::burrow::scratch_den("stage-order");
        let home = dir.join("home");
        let src = dir.join("unpacked");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&src).unwrap();
        let plugin_src = src.join(v2_dylib_leaf());
        let marker_src = vv_marker_beside(&plugin_src);
        let daemon_src = src.join(exe_leaf("whizzlerd-v2"));
        std::fs::write(&plugin_src, b"plugin").unwrap();
        std::fs::write(&marker_src, b"rustc 1.100.1\ntoolchain: 1.100.1\n").unwrap();
        std::fs::write(&daemon_src, b"daemon").unwrap();

        let unpacked = UnpackedAdapter {
            plugin: plugin_src,
            marker: Some(marker_src),
            manifest: None,
            daemon: Some(daemon_src),
        };
        let dest_plugin = home.join(BACKEND_DIR).join("1.100.1").join(v2_dylib_leaf());
        let staged = stage_verified_adapter_files(
            &home,
            "1.100.1",
            1,
            &unpacked,
            &dest_plugin,
            "rustc_driver-22222222bbbb",
            None,
            true,
        )
        .expect("staging succeeds");

        let dests: Vec<&Path> = staged.items.iter().map(|(_, d)| d.as_path()).collect();
        assert_eq!(dests.len(), 4);
        assert_eq!(dests[0], vv_marker_beside(&dest_plugin).as_path());
        assert_eq!(dests[1], adapter_manifest_beside(&dest_plugin).as_path());
        assert_eq!(dests[2], slot_whizzlerd_path(&home, "1.100.1").as_path());
        assert_eq!(dests[3], dest_plugin.as_path(), "dest_plugin MUST be committed last");
        drop(staged);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
