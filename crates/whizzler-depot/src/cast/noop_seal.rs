//! Verified content-hashed no-op seal (`<shelf>/.wz-noop-seal`), `--target-dir`
//! extraction, and dirty-worktree ancestor seeding helpers for whole-tree casts.

use std::collections::BTreeSet;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use crate::fsguard::{
    has_quiesced, open_regular_unfollowed, read_capped, set_mtime_unfollowed, swap_in_owner_note,
    InodeStamp,
};
use crate::hexkey::HexKey;
use crate::layout::Depot;

use super::codec::{artifact_rel_is_safe, CastRecord, SeenInput, SeenPrint};
use super::gitdir::tracked_paths;
use super::inputs::{
    env_inputs, frozen_prefixes, gather_check_outputs_and_env, gather_seen_with_seeds, print_of, seen_path,
    SeenScope,
};
use super::{
    env_of, CaptureScene, CastPlan, HEAD_MARK_LEAF, NOOP_SEAL_FORMAT, NOOP_SEAL_LEAF,
    NOOP_SEAL_LIMIT_BYTES, WORDS_END,
};

/// Maximum tracked file count eligible for sealing. Repositories above this threshold
/// fail closed (skip sealing) rather than silently omitting tracked files.
const NOOP_SEAL_MAX_TRACKED_FILES: usize = 20_000;

/// Extracts the last `--target-dir <DIR>` / `--target-dir=<DIR>` value before `--`.
pub(super) fn target_dir_from_words(cargo_words: &[OsString]) -> Option<OsString> {
    let mut found = None;
    let mut i = 0usize;
    while i < cargo_words.len() {
        let word = &cargo_words[i];
        if word == WORDS_END {
            break;
        }
        if word == "--target-dir" {
            if let Some(val) = cargo_words.get(i + 1).filter(|v| !v.is_empty()) {
                found = Some(val.clone());
                i += 2;
                continue;
            }
        } else if let Some(val) = word.to_str().and_then(|s| s.strip_prefix("--target-dir=")).filter(|v| !v.is_empty()) {
            found = Some(OsString::from(val));
        }
        i += 1;
    }
    found
}

/// Non-regular watched input stored inside [`NoopSeal`] so directory listings, missing
/// files (negative watches), and symlinks are strictly verified on no-op seal hits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum SealedWatch {
    Dir { path: String, key: HexKey },
    Missing { path: String },
    Link { path: String, target: String },
}

/// Verified content-hashed no-op seal stored at `<shelf>/.wz-noop-seal`.
/// Replaces blind `.wz-cast-head` bailouts with cryptographic verification of:
/// - `bound` key (exact command, profile, target, toolchain, flags, configs, Cargo.lock, HEAD)
/// - watched environment values
/// - shelf output `InodeStamp`s
/// - tracked/seen/external regular input SHA-256 + `InodeStamp`s (sound on same-size/mtime edits)
/// - non-regular watches (`Dir`, `Missing`, `Link`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct NoopSeal {
    pub(super) bound: HexKey,
    pub(super) head: String,
    pub(super) subcommand: String,
    pub(super) artifacts: usize,
    pub(super) outputs: Vec<(String, InodeStamp)>,
    pub(super) inputs: Vec<(String, HexKey, InodeStamp)>,
    pub(super) watches: Vec<SealedWatch>,
    pub(super) env: Vec<(String, Option<String>)>,
}

impl NoopSeal {
    fn encode(&self) -> Vec<u8> {
        let stamp_json = |s: &InodeStamp| {
            serde_json::json!([
                s.dev,
                s.ino,
                s.len,
                s.mtime_ns.to_string(),
                s.ctime_ns.to_string(),
            ])
        };
        let outputs: Vec<serde_json::Value> = self
            .outputs
            .iter()
            .map(|(rel, s)| serde_json::json!([rel, stamp_json(s)]))
            .collect();
        let inputs: Vec<serde_json::Value> = self
            .inputs
            .iter()
            .map(|(path, sha, s)| serde_json::json!([path, sha.as_str(), stamp_json(s)]))
            .collect();
        let watches: Vec<serde_json::Value> = self
            .watches
            .iter()
            .map(|w| match w {
                SealedWatch::Dir { path, key } => serde_json::json!(["dir", path, key.as_str()]),
                SealedWatch::Missing { path } => serde_json::json!(["missing", path]),
                SealedWatch::Link { path, target } => serde_json::json!(["link", path, target]),
            })
            .collect();
        let env: Vec<serde_json::Value> = self
            .env
            .iter()
            .map(|(k, v)| serde_json::json!([k, v]))
            .collect();
        serde_json::json!({
            "wz_noop_seal": NOOP_SEAL_FORMAT,
            "bound": self.bound.as_str(),
            "head": self.head,
            "subcommand": self.subcommand,
            "artifacts": self.artifacts,
            "outputs": outputs,
            "inputs": inputs,
            "watches": watches,
            "env": env,
        })
        .to_string()
        .into_bytes()
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        let doc: serde_json::Value = serde_json::from_slice(bytes).ok()?;
        if doc.get("wz_noop_seal")?.as_u64()? != NOOP_SEAL_FORMAT {
            return None;
        }
        let parse_stamp = |v: &serde_json::Value| -> Option<InodeStamp> {
            Some(InodeStamp {
                dev: v.get(0)?.as_u64()?,
                ino: v.get(1)?.as_u64()?,
                len: v.get(2)?.as_u64()?,
                mtime_ns: v.get(3)?.as_str()?.parse().ok()?,
                ctime_ns: v.get(4)?.as_str()?.parse().ok()?,
            })
        };
        let mut outputs = Vec::new();
        for row in doc.get("outputs")?.as_array()? {
            outputs.push((row.get(0)?.as_str()?.to_string(), parse_stamp(row.get(1)?)?));
        }
        let mut inputs = Vec::new();
        for row in doc.get("inputs")?.as_array()? {
            inputs.push((
                row.get(0)?.as_str()?.to_string(),
                HexKey::parse(row.get(1)?.as_str()?)?,
                parse_stamp(row.get(2)?)?,
            ));
        }
        let mut watches = Vec::new();
        for row in doc.get("watches")?.as_array()? {
            let kind = row.get(0)?.as_str()?;
            let path = row.get(1)?.as_str()?.to_string();
            match kind {
                "dir" => watches.push(SealedWatch::Dir {
                    path,
                    key: HexKey::parse(row.get(2)?.as_str()?)?,
                }),
                "missing" => watches.push(SealedWatch::Missing { path }),
                "link" => watches.push(SealedWatch::Link {
                    path,
                    target: row.get(2)?.as_str()?.to_string(),
                }),
                _ => return None,
            }
        }
        let mut env = Vec::new();
        for row in doc.get("env")?.as_array()? {
            let k = row.get(0)?.as_str()?.to_string();
            let v = match row.get(1)? {
                serde_json::Value::String(s) => Some(s.clone()),
                serde_json::Value::Null => None,
                _ => return None,
            };
            env.push((k, v));
        }
        Some(NoopSeal {
            bound: HexKey::parse(doc.get("bound")?.as_str()?)?,
            head: doc.get("head")?.as_str()?.to_string(),
            subcommand: doc.get("subcommand")?.as_str()?.to_string(),
            artifacts: doc.get("artifacts")?.as_u64()? as usize,
            outputs,
            inputs,
            watches,
            env,
        })
    }
}

pub(super) fn read_noop_seal(shelf: &Path) -> Option<NoopSeal> {
    let path = shelf.join(NOOP_SEAL_LEAF);
    let (mut file, _meta) = open_regular_unfollowed(&path).ok()?;
    let bytes = read_capped(&mut file, NOOP_SEAL_LIMIT_BYTES).ok()?;
    NoopSeal::decode(&bytes)
}

fn stamp_regular_file(path: &Path) -> Option<InodeStamp> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    #[cfg(windows)]
    {
        InodeStamp::at(path).ok()
    }
    #[cfg(not(windows))]
    {
        Some(InodeStamp::of(&meta))
    }
}

/// Strictly builds and writes `<shelf>/.wz-noop-seal`. Fails closed (removing any stale
/// seal and returning `false`) if:
/// - `output_rels` is empty or contains any unsafe/missing/non-regular path
/// - tracked file enumeration fails or exceeds [`NOOP_SEAL_MAX_TRACKED_FILES`]
/// - any tracked or extra regular input is non-UTF-8, missing, a symlink, or unreadable
/// - any non-regular watch has a non-UTF-8 path.
#[allow(clippy::too_many_arguments)]
fn write_noop_seal_strict(
    shelf: &Path,
    checkout_top: &Path,
    bound: HexKey,
    head: &str,
    subcommand: &str,
    output_rels: &[String],
    extra_files: &[PathBuf],
    watches: Vec<SealedWatch>,
    env_checks: &[(String, Option<String>)],
) -> bool {
    let seal_path = shelf.join(NOOP_SEAL_LEAF);
    let fail_closed = || {
        let _ = std::fs::remove_file(&seal_path);
        false
    };
    if output_rels.is_empty() || subcommand.is_empty() {
        return fail_closed();
    }
    let mut outputs = Vec::with_capacity(output_rels.len());
    for rel in output_rels {
        if !artifact_rel_is_safe(rel) {
            return fail_closed();
        }
        let Some(stamp) = stamp_regular_file(&shelf.join(rel)) else {
            return fail_closed();
        };
        outputs.push((rel.clone(), stamp));
    }

    let Some(tracked) = tracked_paths(checkout_top) else {
        return fail_closed();
    };
    if tracked.len() > NOOP_SEAL_MAX_TRACKED_FILES {
        return fail_closed();
    }

    let mut input_paths: BTreeSet<PathBuf> = BTreeSet::new();
    let mut all_watches = watches;
    for rel in tracked {
        let abs = checkout_top.join(rel);
        let Ok(meta) = std::fs::symlink_metadata(&abs) else {
            return fail_closed();
        };
        if meta.file_type().is_symlink() {
            let Some(path_str) = abs.to_str().map(str::to_string) else {
                return fail_closed();
            };
            let Ok(target) = std::fs::read_link(&abs) else {
                return fail_closed();
            };
            let Some(target_str) = target.to_str().map(str::to_string) else {
                return fail_closed();
            };
            all_watches.push(SealedWatch::Link { path: path_str, target: target_str });
        } else if meta.is_file() {
            input_paths.insert(abs);
        } else {
            return fail_closed();
        }
    }
    for p in extra_files {
        input_paths.insert(p.clone());
    }

    let mut inputs = Vec::with_capacity(input_paths.len());
    for path in input_paths {
        let Some(path_str) = path.to_str() else {
            return fail_closed();
        };
        let Some(stamp) = stamp_regular_file(&path) else {
            return fail_closed();
        };
        let Ok((sha, _)) = crate::hexkey::digest_file(&path) else {
            return fail_closed();
        };
        inputs.push((path_str.to_string(), sha, stamp));
    }

    let seal = NoopSeal {
        bound,
        head: head.to_string(),
        subcommand: subcommand.to_string(),
        artifacts: outputs.len(),
        outputs,
        inputs,
        watches: all_watches,
        env: env_checks.to_vec(),
    };
    if !shelf.is_dir() && std::fs::create_dir_all(shelf).is_err() {
        return fail_closed();
    }
    let encoded = seal.encode();
    if encoded.len() as u64 > NOOP_SEAL_LIMIT_BYTES {
        return fail_closed();
    }
    swap_in_owner_note(&seal_path, &encoded).is_ok()
}

/// Splits recorded `seen` + `external` inputs into regular file paths and non-regular watches
/// (`Dir`, `Missing`, `Link`) without dropping any entry. Returns `None` if any path is non-UTF-8.
fn classify_seen_inputs(
    checkout_top: &Path,
    seen: &[SeenInput],
    external: &[SeenInput],
) -> Option<(Vec<PathBuf>, Vec<SealedWatch>)> {
    let mut files = Vec::with_capacity(seen.len() + external.len());
    let mut watches = Vec::new();
    let mut push_one = |abs: PathBuf, print: &SeenPrint| -> Option<()> {
        match print {
            SeenPrint::File(_) => files.push(abs),
            SeenPrint::Dir(key) => {
                let path = abs.to_str()?.to_string();
                watches.push(SealedWatch::Dir { path, key: *key });
            }
            SeenPrint::Gone => {
                let path = abs.to_str()?.to_string();
                watches.push(SealedWatch::Missing { path });
            }
        }
        Some(())
    };
    for s in seen {
        push_one(seen_path(checkout_top, &s.path), &s.print)?;
    }
    for e in external {
        push_one(PathBuf::from(&e.path), &e.print)?;
    }
    Some((files, watches))
}

pub(super) fn write_noop_seal_from_record(plan: &CastPlan, record: &CastRecord) {
    if !plan.dirty_paths.is_empty() || plan.suppressed {
        return;
    }
    let output_rels: Vec<String> = record.artifacts.iter().map(|a| a.rel.clone()).collect();
    let Some((extra_files, watches)) = classify_seen_inputs(&plan.checkout_top, &record.seen, &record.external) else {
        let _ = std::fs::remove_file(plan.shelf.join(NOOP_SEAL_LEAF));
        return;
    };
    write_noop_seal_strict(
        &plan.shelf,
        &plan.checkout_top,
        plan.bound,
        &plan.head,
        &plan.subcommand,
        &output_rels,
        &extra_files,
        watches,
        &record.env,
    );
}

/// Writes `<shelf>/.wz-noop-seal` from a [`CaptureScene`] (used by BOTH synchronous
/// `record_cast` and asynchronous `cast/recorder.rs` via `publish_cast_with_tree`).
pub(super) fn write_noop_seal_from_scene(scene: &CaptureScene, record: &CastRecord) {
    if scene.subcommand.is_empty() {
        return;
    }
    let output_rels: Vec<String> = record.artifacts.iter().map(|a| a.rel.clone()).collect();
    let Some((extra_files, watches)) = classify_seen_inputs(&scene.checkout_top, &record.seen, &record.external) else {
        let _ = std::fs::remove_file(scene.shelf.join(NOOP_SEAL_LEAF));
        return;
    };
    write_noop_seal_strict(
        &scene.shelf,
        &scene.checkout_top,
        scene.bound,
        &scene.head,
        &scene.subcommand,
        &output_rels,
        &extra_files,
        watches,
        &record.env,
    );
}

/// Verifies `<shelf>/.wz-noop-seal` against `plan`:
/// - `plan.dirty_paths` must be empty
/// - `(bound, head, subcommand)` must match exactly
/// - all recorded env values must match `plan.cargo_env`
/// - every sealed shelf output must still exist with identical `InodeStamp`
/// - every sealed regular input must match its recorded content SHA-256 (fast-pathing only on
///   exact `InodeStamp` match including `ctime_ns` AND quiescence, re-hashing otherwise so
///   same-size/mtime edits are ALWAYS caught!)
/// - every sealed non-regular watch (`Dir`, `Missing`, `Link`) must still hold.
pub(super) fn verify_noop_seal(plan: &CastPlan) -> Option<usize> {
    if !plan.dirty_paths.is_empty() {
        return None;
    }
    let seal = read_noop_seal(&plan.shelf)?;
    if seal.bound != plan.bound
        || seal.head != plan.head
        || seal.subcommand != plan.subcommand
        || seal.outputs.is_empty()
    {
        return None;
    }
    for (name, recorded) in &seal.env {
        let now = env_of(&plan.cargo_env, name);
        let matches = match (now.as_deref().and_then(OsStr::to_str), recorded.as_deref()) {
            (None, None) => true,
            (Some(a), Some(b)) => a == b,
            _ => false,
        };
        if !matches {
            return None;
        }
    }
    for (rel, expected_stamp) in &seal.outputs {
        if !artifact_rel_is_safe(rel) {
            return None;
        }
        let actual = stamp_regular_file(&plan.shelf.join(rel))?;
        if actual != *expected_stamp {
            return None;
        }
    }
    let now = SystemTime::now();
    for (path_str, expected_sha, expected_stamp) in &seal.inputs {
        let path = Path::new(path_str);
        let meta = std::fs::symlink_metadata(path).ok()?;
        if !meta.is_file() {
            return None;
        }
        #[cfg(windows)]
        let actual_stamp = InodeStamp::at(path).ok()?;
        #[cfg(not(windows))]
        let actual_stamp = InodeStamp::of(&meta);
        if actual_stamp == *expected_stamp && has_quiesced(&meta, now) {
            continue;
        }
        let (actual_sha, _) = crate::hexkey::digest_file(path).ok()?;
        if actual_sha != *expected_sha {
            return None;
        }
    }
    for watch in &seal.watches {
        match watch {
            SealedWatch::Dir { path, key } => {
                if print_of(Path::new(path), &plan.yard).ok() != Some(SeenPrint::Dir(*key)) {
                    return None;
                }
            }
            SealedWatch::Missing { path } => {
                if std::fs::symlink_metadata(path).is_ok() {
                    return None;
                }
            }
            SealedWatch::Link { path, target } => {
                let actual = std::fs::read_link(path).ok()?;
                if actual.to_str() != Some(target.as_str()) {
                    return None;
                }
            }
        }
    }
    Some(seal.artifacts)
}

/// True when `shelf` is fresh/cold (missing or contains no prior Cargo/cast artifacts),
/// making it safe to seed from a matching `HEAD` ancestor cast on a dirty worktree.
pub(super) fn shelf_is_cold_for_dirty_seed(shelf: &Path) -> bool {
    if !shelf.is_dir() {
        return true;
    }
    if shelf.join(HEAD_MARK_LEAF).exists()
        || shelf.join(NOOP_SEAL_LEAF).exists()
        || shelf.join(".fingerprint").is_dir()
        || shelf.join("incremental").is_dir()
    {
        return false;
    }
    std::fs::read_dir(shelf).map_or(true, |mut rd| rd.next().is_none())
}

/// Computes a safe past timestamp strictly older (`- 2s`) than the oldest dirty file in
/// `dirty_paths` (and strictly older than `now - 2s`). If any dirty path was deleted or
/// cannot be stat'd, returns `now - 60s` so Cargo never treats seeded outputs as newer.
pub(super) fn dirty_seed_stamp_time(checkout_top: &Path, dirty_paths: &[String]) -> SystemTime {
    let now = SystemTime::now();
    let floor_now = now.checked_sub(Duration::from_secs(2)).unwrap_or(SystemTime::UNIX_EPOCH);
    let mut oldest: Option<SystemTime> = None;
    for rel in dirty_paths {
        let Ok(meta) = std::fs::symlink_metadata(checkout_top.join(rel)) else {
            return now.checked_sub(Duration::from_secs(60)).unwrap_or(SystemTime::UNIX_EPOCH);
        };
        let Ok(mtime) = meta.modified() else {
            return now.checked_sub(Duration::from_secs(60)).unwrap_or(SystemTime::UNIX_EPOCH);
        };
        oldest = Some(match oldest {
            Some(cur) => cur.min(mtime),
            None => mtime,
        });
    }
    oldest
        .and_then(|t| t.checked_sub(Duration::from_secs(2)))
        .map_or(floor_now, |t| t.min(floor_now))
}

/// Hardens a dirty-seeded shelf so Cargo ALWAYS recompiles every workspace crate affected
/// by `plan.dirty_paths` while preserving third-party dependency fingerprints and rlibs:
/// 1. Removes clean-tree marks (`.wz-cast-head`, `.wz-noop-seal`).
/// 2. Stamps all restored artifacts (and `.d` sidecars) strictly older than the oldest dirty file.
/// 3. Scrubs `<shelf>/.fingerprint/<pkg>-<hash>/` entries whose dep-info references any file
///    under `plan.checkout_top` (workspace members) or any dirty path, or that lack a readable
///    `dep-*` file (fail closed). Third-party external registry fingerprints stay intact.
pub(super) fn scrub_dirty_seed_shelf(plan: &CastPlan, record: &CastRecord) {
    let _ = std::fs::remove_file(plan.shelf.join(HEAD_MARK_LEAF));
    let _ = std::fs::remove_file(plan.shelf.join(NOOP_SEAL_LEAF));

    let stamp = dirty_seed_stamp_time(&plan.checkout_top, &plan.dirty_paths);
    for art in &record.artifacts {
        if !artifact_rel_is_safe(&art.rel) {
            continue;
        }
        let p = plan.shelf.join(&art.rel);
        let _ = set_mtime_unfollowed(&p, stamp);
    }

    let fp_root = plan.shelf.join(".fingerprint");
    let mut checkout_needles: Vec<Vec<u8>> = Vec::new();
    let push_needle = |needles: &mut Vec<Vec<u8>>, p: &Path| {
        if let Some(s) = p.to_str() {
            let trimmed = s.trim_end_matches(['/', '\\']);
            if !trimmed.is_empty() {
                let b = trimmed.as_bytes().to_vec();
                if !needles.contains(&b) {
                    needles.push(b);
                }
            }
        }
    };
    push_needle(&mut checkout_needles, &plan.checkout_top);
    push_needle(&mut checkout_needles, &plan.checkout_given);
    if let Ok(canon) = std::fs::canonicalize(&plan.checkout_top) {
        push_needle(&mut checkout_needles, &canon);
    }
    let dirty_bytes: Vec<Vec<u8>> = plan
        .dirty_paths
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| s.as_bytes().to_vec())
        .collect();

    if let Ok(entries) = std::fs::read_dir(&fp_root) {
        for entry in entries.flatten() {
            let dir = entry.path();
            if !entry.file_type().is_ok_and(|ft| ft.is_dir()) {
                continue;
            }
            if fingerprint_should_scrub(&dir, &checkout_needles, &dirty_bytes) {
                let _ = std::fs::remove_dir_all(&dir);
            }
        }
    }

    // Also scrub Cargo 1.102+ `<shelf>/build/<pkg>/<hash>/fingerprint/` directories whose
    // dep-info references any workspace/dirty path.
    let build_root = plan.shelf.join("build");
    if let Ok(pkgs) = std::fs::read_dir(&build_root) {
        for pkg in pkgs.flatten() {
            if !pkg.file_type().is_ok_and(|ft| ft.is_dir()) {
                continue;
            }
            if let Ok(hashes) = std::fs::read_dir(pkg.path()) {
                for hash in hashes.flatten() {
                    if !hash.file_type().is_ok_and(|ft| ft.is_dir()) {
                        continue;
                    }
                    let fp_dir = hash.path().join("fingerprint");
                    if fp_dir.is_dir() && fingerprint_should_scrub(&fp_dir, &checkout_needles, &dirty_bytes) {
                        let _ = std::fs::remove_dir_all(&fp_dir);
                    }
                }
            }
        }
    }
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

/// Returns `true` if a `.fingerprint/<crate>-<hash>/` directory should be removed during
/// dirty-worktree seeding: true when any `dep-*` file mentions `checkout_top` or a dirty
/// relative path, OR when no readable `dep-*` file exists (fail closed on build scripts /
/// synthetic entries). Third-party registry crates whose `dep-*` only references external
/// registry paths return `false` and stay cached!
fn fingerprint_should_scrub(fp_dir: &Path, checkout_needles: &[Vec<u8>], dirty_bytes: &[Vec<u8>]) -> bool {
    let Ok(entries) = std::fs::read_dir(fp_dir) else {
        return true;
    };
    let mut saw_dep_file = false;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else { continue };
        if !name_str.starts_with("dep-") {
            continue;
        }
        let path = entry.path();
        let Ok(bytes) = std::fs::read(&path) else {
            return true;
        };
        saw_dep_file = true;
        if checkout_needles.iter().any(|n| contains_subslice(&bytes, n))
            || dirty_bytes.iter().any(|d| contains_subslice(&bytes, d))
        {
            return true;
        }
    }
    !saw_dep_file
}

impl Depot {
    /// Writes a verified content-hashed no-op seal in `<shelf>/.wz-noop-seal` after a
    /// successful clean build/check when explicit outputs and extra inputs are provided.
    /// Fails closed (never seals) if `output_rels` is empty or any input cannot be verified.
    pub fn seal_noop(&self, plan: &CastPlan, output_rels: &[String], extra_inputs: &[PathBuf]) {
        if plan.suppressed || !plan.dirty_paths.is_empty() {
            return;
        }
        if plan.verify_clean_head_tree().is_err() {
            return;
        }
        write_noop_seal_strict(
            &plan.shelf,
            &plan.checkout_top,
            plan.bound,
            &plan.head,
            &plan.subcommand,
            output_rels,
            extra_inputs,
            Vec::new(),
            &[],
        );
    }

    /// Writes a full verified no-op seal after a clean `cargo check` / `c` by collecting all
    /// produced `.rmeta` artifacts in `deps/` and `build/<pkg>/<hash>/out/`, every dep-info input
    /// (`File`/`Dir`/`Missing`/`Link`), and every build-script env var. Fails closed (never
    /// seals) if no `.rmeta` outputs exist or if any input/env check fails.
    pub fn seal_check_noop(&self, plan: &CastPlan) -> bool {
        if plan.suppressed || !plan.dirty_paths.is_empty() || !plan.is_check() {
            return false;
        }
        if plan.verify_clean_head_tree().is_err() {
            return false;
        }
        let Ok((output_rels, env_names)) = gather_check_outputs_and_env(&plan.shelf) else {
            let _ = std::fs::remove_file(plan.shelf.join(NOOP_SEAL_LEAF));
            return false;
        };
        if output_rels.is_empty() {
            let _ = std::fs::remove_file(plan.shelf.join(NOOP_SEAL_LEAF));
            return false;
        }
        let lookup = |name: &str| env_of(&plan.cargo_env, name);
        let skip_roots = frozen_prefixes(&lookup);
        let Some(tracked) = tracked_paths(&plan.checkout_top) else {
            let _ = std::fs::remove_file(plan.shelf.join(NOOP_SEAL_LEAF));
            return false;
        };
        let scope = SeenScope {
            checkout_top: &plan.checkout_top,
            tree_top: &plan.tree_top,
            yard: &plan.yard,
            skip_roots: &skip_roots,
            tracked: &tracked,
            done: None,
        };
        let Ok((seen, _seeds)) = gather_seen_with_seeds(&plan.shelf, &output_rels, &scope, SystemTime::now()) else {
            let _ = std::fs::remove_file(plan.shelf.join(NOOP_SEAL_LEAF));
            return false;
        };
        let Ok(env_checks) = env_inputs(&env_names, &lookup) else {
            let _ = std::fs::remove_file(plan.shelf.join(NOOP_SEAL_LEAF));
            return false;
        };
        let Some((extra_files, watches)) = classify_seen_inputs(&plan.checkout_top, &seen, &[]) else {
            let _ = std::fs::remove_file(plan.shelf.join(NOOP_SEAL_LEAF));
            return false;
        };
        write_noop_seal_strict(
            &plan.shelf,
            &plan.checkout_top,
            plan.bound,
            &plan.head,
            &plan.subcommand,
            &output_rels,
            &extra_files,
            watches,
            &env_checks,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::time::{Duration, Instant, SystemTime};

    use crate::fsguard::set_mtime_unfollowed;
    #[cfg(target_os = "macos")]
    use super::super::fixture::git;
    use super::super::fixture::scene;
    use super::super::*;

    #[test]
    fn check_seal_tracks_both_cargo_layouts_and_their_dep_info() {
        let s = scene("check-mixed-layouts");
        let words = [OsString::from("check")];
        let plan = s.depot.plan_cast(&CastRequest {
            subcommand: "check",
            cargo_words: &words,
            ..s.request(&s.env)
        }).unwrap();
        let shelf = plan.shelf();
        let dep_info = format!("libdemo-abcd.rmeta: {}\n", s.outside.display());
        crate::testkit::sow_files(shelf, &[
            ("build/demo/abcd/out/libdemo-abcd.rmeta", b"new"),
            ("build/demo/abcd/out/demo-abcd.d", dep_info.as_bytes()),
            ("build/demo/abcd/out/generated/extra.rmeta", b"nested"),
            ("build/other/out/ignored.rmeta", b"build script"),
            ("examples/ignored.rmeta", b"example"),
        ]);
        assert!(s.depot.seal_check_noop(&plan));
        assert_eq!(verify_noop_seal(&plan), Some(1));

        crate::testkit::sow_files(shelf, &[
            ("deps/liblegacy.rmeta", b"old"),
            ("deps/legacy.d", b"liblegacy.rmeta: src/main.rs\n"),
        ]);
        assert!(s.depot.seal_check_noop(&plan));
        assert_eq!(verify_noop_seal(&plan), Some(2));
        std::fs::write(&s.outside, b"changed").unwrap();
        assert_eq!(verify_noop_seal(&plan), None);

        assert!(s.depot.seal_check_noop(&plan));
        std::fs::remove_file(shelf.join("build/demo/abcd/out/libdemo-abcd.rmeta")).unwrap();
        assert_eq!(verify_noop_seal(&plan), None);

        // An unrelated, readable legacy .d file cannot vouch for a new output.
        std::fs::write(shelf.join("build/demo/abcd/out/libdemo-abcd.rmeta"), b"new").unwrap();
        std::fs::remove_file(shelf.join("build/demo/abcd/out/demo-abcd.d")).unwrap();
        assert!(!s.depot.seal_check_noop(&plan));
        assert!(!shelf.join(NOOP_SEAL_LEAF).exists());
    }

    #[test]
    fn cast_noop_seal_catches_same_size_mtime_edits_and_supports_check() {
        let s = scene("cast-noop-seal");
        let check_words = vec![OsString::from("check")];
        let plan = s
            .depot
            .plan_cast(&CastRequest {
                subcommand: "check",
                cargo_words: &check_words,
                ..s.request(&s.env)
            })
            .expect("check plans");
        std::fs::create_dir_all(plan.shelf().join("deps")).unwrap();
        let rmeta = plan.shelf().join("deps/libdemo.rmeta");
        std::fs::write(&rmeta, b"rmeta-bytes").unwrap();
        // Write a real `.d` dep-info referencing an outside `include_str!` file (`s.outside`).
        let depinfo = format!(
            "{}: {} {}\n\n{}:\n",
            rmeta.display(),
            s.repo.join("src/main.rs").display(),
            s.outside.display(),
            s.outside.display(),
        );
        std::fs::write(plan.shelf().join("deps/libdemo.d"), depinfo).unwrap();
        assert!(s.depot.seal_check_noop(&plan), "check seal writes with rmeta + dep-info");

        let again = s
            .depot
            .plan_cast(&CastRequest {
                subcommand: "check",
                cargo_words: &check_words,
                ..s.request(&s.env)
            })
            .expect("plans with seal");
        assert!(again.holds_noop_seal());
        assert!(matches!(s.depot.try_cast(&again, Instant::now(), true), CastTry::NoOpSealed { artifacts: 1 }));

        // Same-size, same-mtime edit to the outside `include_str!` file MUST invalidate the check seal!
        let orig_mtime = std::fs::metadata(&s.outside).unwrap().modified().unwrap();
        std::fs::write(&s.outside, b"v9").unwrap();
        std::fs::File::options().write(true).open(&s.outside).unwrap().set_modified(orig_mtime).unwrap();
        let tampered = s
            .depot
            .plan_cast(&CastRequest {
                subcommand: "check",
                cargo_words: &check_words,
                ..s.request(&s.env)
            })
            .expect("plans");
        assert!(matches!(s.depot.try_cast(&tampered, Instant::now(), true), CastTry::NotRestored));

        // Empty outputs must fail closed (never write a seal).
        s.depot.seal_noop(&plan, &[], &[]);
        assert!(!plan.shelf().join(NOOP_SEAL_LEAF).exists());
    }

    #[test]
    fn cast_noop_seal_invalidates_on_watched_dir_edit_and_missing_file_creation_or_deletion() {
        let s = scene("cast-noop-watches");
        let assets = s.scratch.join("outside/assets");
        let asset_file = assets.join("theme.txt");
        let absent_file = s.scratch.join("outside/optional.txt");
        std::fs::create_dir_all(&assets).unwrap();
        std::fs::write(&asset_file, b"v1").unwrap();

        let plan = s.plan().expect("clean plans");
        let listing = s.fake_build(plan.shelf(), b"\x7fELF watched-app");
        // Reference watched directory + missing optional file + existing outside file in `app.d`.
        let dep_info = format!(
            "{}: {} {} {} {}\n",
            plan.shelf().join("app").display(),
            s.repo.join("src/main.rs").display(),
            assets.display(),
            absent_file.display(),
            s.outside.display(),
        );
        std::fs::write(plan.shelf().join("app.d"), dep_info).unwrap();
        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { artifacts: 1 }));

        // Unchanged tree hits NoOpSealed.
        let p1 = s.plan().expect("plans");
        assert!(matches!(s.depot.try_cast(&p1, Instant::now(), true), CastTry::NoOpSealed { artifacts: 1 }));

        // 1. Editing a file inside a watched `SeenPrint::Dir` MUST invalidate the no-op seal!
        std::fs::write(&asset_file, b"v2").unwrap();
        let p2 = s.plan().expect("plans");
        assert!(
            !matches!(s.depot.try_cast(&p2, Instant::now(), true), CastTry::NoOpSealed { .. }),
            "edit inside watched Dir must invalidate NoOpSeal"
        );
        // Restore and re-record cleanly.
        std::fs::write(&asset_file, b"v1").unwrap();
        let p3 = s.plan().expect("plans");
        assert!(matches!(s.depot.record_cast(&p3, &listing), CastRecording::Recorded { artifacts: 1 }));
        assert!(matches!(
            s.depot.try_cast(&s.plan().unwrap(), Instant::now(), true),
            CastTry::NoOpSealed { artifacts: 1 }
        ));

        // 2. Creating a previously-`SeenPrint::Missing` file MUST invalidate the no-op seal!
        std::fs::write(&absent_file, b"now-present").unwrap();
        assert!(
            !matches!(s.depot.try_cast(&s.plan().unwrap(), Instant::now(), true), CastTry::NoOpSealed { .. }),
            "creating a Missing watched file must invalidate NoOpSeal"
        );
        std::fs::remove_file(&absent_file).unwrap();
        assert!(matches!(s.depot.record_cast(&s.plan().unwrap(), &listing), CastRecording::Recorded { artifacts: 1 }));

        // 3. Deleting a watched `include_str!` file MUST invalidate the no-op seal!
        std::fs::remove_file(&s.outside).unwrap();
        assert!(
            !matches!(s.depot.try_cast(&s.plan().unwrap(), Instant::now(), true), CastTry::NoOpSealed { .. }),
            "deleting a watched include_str! file must invalidate NoOpSeal"
        );
    }

    #[test]
    fn cast_dirty_worktree_seeds_cold_shelf_older_than_dirty_files_and_scrubs_workspace_fingerprints() {
        let s = scene("cast-dirty-seed");
        let clean_plan = s.plan().expect("clean plans");
        let listing = s.fake_build(clean_plan.shelf(), b"\x7fELF ancestor-app");
        // Plant both a workspace `.fingerprint` entry (referencing `s.repo`) and a third-party
        // registry `.fingerprint` entry (referencing external `/registry/src/serde/lib.rs`).
        let ws_fp = clean_plan.shelf().join(".fingerprint/demo-1111");
        let dep_fp = clean_plan.shelf().join(".fingerprint/serde-2222");
        std::fs::create_dir_all(&ws_fp).unwrap();
        std::fs::create_dir_all(&dep_fp).unwrap();
        std::fs::write(ws_fp.join("invoked.timestamp"), b"").unwrap();
        // Real Cargo `.fingerprint` dep files record workspace-relative paths (e.g. `src/main.rs`).
        std::fs::write(ws_fp.join("dep-bin-app"), b"dummy: src/main.rs\n").unwrap();
        std::fs::write(dep_fp.join("invoked.timestamp"), b"").unwrap();
        std::fs::write(dep_fp.join("dep-lib-serde"), b"dummy: /cargo-home/registry/src/serde-1.0/src/lib.rs\n").unwrap();

        // Check the scrub decision even on filesystems without directory clones.
        let dirty = [b"src/main.rs".to_vec()];
        assert!(super::fingerprint_should_scrub(&ws_fp, &[], &dirty));
        assert!(!super::fingerprint_should_scrub(&dep_fp, &[], &dirty));

        assert!(matches!(s.depot.record_cast(&clean_plan, &listing), CastRecording::Recorded { artifacts: 1 }));

        // Wipe the shelf to simulate a fresh/cold dirty worktree at the same HEAD whose
        // dirty edit occurred BEFORE seeding (e.g. 5 seconds ago).
        std::fs::remove_dir_all(clean_plan.shelf()).unwrap();
        let dirty_file = s.repo.join("src/main.rs");
        std::fs::write(&dirty_file, b"fn main() { SYNTAX ERROR }\n").unwrap();
        let dirty_mtime = SystemTime::now() - Duration::from_secs(5);
        set_mtime_unfollowed(&dirty_file, dirty_mtime).unwrap();
        let actual_dirty_mtime = std::fs::metadata(&dirty_file).unwrap().modified().unwrap();

        let dirty_plan = s.plan().expect("cold dirty worktree plans ancestor seed");
        assert!(dirty_plan.is_dirty_seed());
        assert_eq!(dirty_plan.dirty_paths(), &["src/main.rs".to_string()]);
        match s.depot.try_cast(&dirty_plan, Instant::now(), true) {
            CastTry::DirtySeeded { artifacts, dirty_paths, .. } => {
                assert_eq!(artifacts, 1);
                assert_eq!(dirty_paths, vec!["src/main.rs".to_string()]);
            }
            _ => panic!("expected DirtySeeded"),
        }
        let app = dirty_plan.shelf().join("app");
        assert_eq!(std::fs::read(&app).unwrap(), b"\x7fELF ancestor-app");
        let app_mtime = std::fs::metadata(&app).unwrap().modified().unwrap();
        assert!(
            app_mtime < actual_dirty_mtime,
            "seeded output mtime ({app_mtime:?}) MUST be strictly older than dirty file mtime ({actual_dirty_mtime:?})"
        );
        assert!(
            !dirty_plan.shelf().join(".fingerprint/demo-1111").exists(),
            "workspace crate fingerprint must be scrubbed so Cargo always recompiles dirty files"
        );
        // Only the macOS clonefile path restores Cargo's fingerprint directory.
        let restored_dep = dirty_plan.shelf().join(".fingerprint/serde-2222");
        if cfg!(target_os = "macos") && !clones_switched_off() {
            assert!(restored_dep.is_dir(), "registry fingerprint should remain intact for fast reuse");
            let dep_ts_mtime = std::fs::metadata(restored_dep.join("invoked.timestamp")).unwrap().modified().unwrap();
            assert!(dep_ts_mtime < actual_dirty_mtime, "retained fingerprint must predate the edit");
        } else {
            assert!(!restored_dep.exists(), "artifact-only restore must leave fingerprint creation to Cargo");
        }
        assert!(!dirty_plan.shelf().join(NOOP_SEAL_LEAF).exists(), "dirty seed never writes a clean no-op seal");
        assert!(!dirty_plan.shelf().join(HEAD_MARK_LEAF).exists(), "dirty seed never writes a clean head mark");
        assert!(matches!(s.depot.record_cast(&dirty_plan, &listing), CastRecording::NotRecorded(_)));
    }

    #[test]
    fn cast_suppressed_plan_never_records_and_lister_words_add_once() {
        let s = scene("cast-sup");
        let mut plan = s.plan().expect("plans");
        let listing = s.fake_build(plan.shelf(), b"app");
        plan.suppress();
        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::NotRecorded(_)));
        assert!(s.depot.load_cast(&plan.portable).is_none());
        let words = |list: &[&str]| list.iter().map(OsString::from).collect::<Vec<_>>();
        assert_eq!(
            plan.lister_words(&words(&["build", "--release"])),
            words(&["build", "--release", LISTING_FORMAT_WORD, "--quiet"])
        );
        assert_eq!(plan.lister_words(&words(&["build", "-q", "--message-format=json"])), words(&["build", "-q", "--message-format=json"]));
        assert_eq!(
            plan.lister_words(&words(&["build", "--", "--quiet"])),
            words(&["build", LISTING_FORMAT_WORD, "--quiet", "--", "--quiet"])
        );
    }

    #[test]
    fn cast_listing_keeps_only_profile_dir_artifacts() {
        let dir = crate::testkit::scratch_dir("cast-list");
        let shelf = dir.join("debug");
        std::fs::create_dir_all(shelf.join("examples")).unwrap();
        std::fs::create_dir_all(shelf.join("deps")).unwrap();
        for leaf in ["app", "libx.rlib", "examples/demo", "deps/app-1", ".hidden"] {
            std::fs::write(shelf.join(leaf), b"x").unwrap();
        }
        std::fs::create_dir_all(shelf.join("app.dSYM")).unwrap();
        let line = |files: &[&str]| {
            let files: Vec<String> = files.iter().map(|f| shelf.join(f).display().to_string()).collect();
            serde_json::json!({"reason": "compiler-artifact", "filenames": files}).to_string()
        };
        let listing = [
            line(&["app", "app.d", "app.dSYM"]),
            line(&["libx.rlib", "deps/app-1"]),
            line(&["examples/demo", ".hidden"]),
            line(&["app"]),
        ]
        .join("\n");
        let listed = list_artifacts(listing.as_bytes(), &shelf).unwrap();
        let rels: Vec<&str> = listed.iter().map(|l| l.rel.as_str()).collect();
        assert_eq!(rels, ["app", "examples/demo", "libx.rlib"]);
        assert!(list_artifacts(b"{}", &shelf).is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cast_snapshot_skips_mtime_refresh_for_old_seen_dir_and_refreshes_on_touch() {
        if clones_switched_off() {
            return;
        }
        let s = scene("cast-snapshot-seen-dir");
        let assets = s.scratch.join("outside/assets");
        let asset_file = assets.join("sub/theme.txt");
        std::fs::create_dir_all(asset_file.parent().unwrap()).unwrap();
        std::fs::write(&asset_file, b"theme-v1").unwrap();
        let plan = s.plan().expect("plans");
        let shelf = plan.shelf();
        let listing = s.fake_build(shelf, b"\x7fELF dir-seen");
        let dep_info = format!(
            "{}: {} {}\n\n{}:\n",
            shelf.join("app").display(),
            s.repo.join("src/main.rs").display(),
            assets.display(),
            s.repo.join("src/main.rs").display(),
        );
        crate::testkit::sow_files(
            shelf,
            &[
                ("app.d", dep_info.as_bytes()),
                ("build/app/1111aaaa/fingerprint/invoked.timestamp", b""),
                ("build/app/1111aaaa/fingerprint/bin-app", b"fp"),
            ],
        );
        let past = SystemTime::now() - std::time::Duration::from_secs(30);
        for p in [
            s.repo.join("src/main.rs"),
            s.repo.join("Cargo.toml"),
            s.repo.join("Cargo.lock"),
            asset_file.clone(),
            assets.join("sub"),
            assets.clone(),
        ] {
            crate::fsguard::set_mtime_unfollowed(&p, past).unwrap();
        }
        git(&s.repo, &["update-index", "--refresh"]);
        crate::fsguard::set_mtime_unfollowed(&s.repo.join(".git/HEAD"), past).unwrap();
        crate::fsguard::set_mtime_unfollowed(&s.repo.join(".git/index"), past).unwrap();

        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { artifacts: 1 }));
        let found = s.depot.load_cast(&plan.portable).expect("stored");
        assert!(
            found.record.seen.iter().chain(found.record.external.iter()).any(|i| matches!(i.print, SeenPrint::Dir(_))),
            "expected recorded SeenPrint::Dir input"
        );

        std::fs::remove_dir_all(shelf).unwrap();
        let replay = s.plan().expect("plans");
        assert!(matches!(
            s.depot.try_restore_cast_snapshot(&replay, replay.found.as_ref().unwrap()),
            SnapshotOutcome::Restored { artifacts: 1, mtimes_refreshed: false }
        ));

        let future = SystemTime::now() + std::time::Duration::from_secs(5);
        crate::fsguard::set_mtime_unfollowed(&asset_file, future).unwrap();
        std::fs::remove_dir_all(shelf).unwrap();
        let replay_touched = s.plan().expect("plans");
        assert!(matches!(
            s.depot.try_restore_cast_snapshot(&replay_touched, replay_touched.found.as_ref().unwrap()),
            SnapshotOutcome::Restored { artifacts: 1, mtimes_refreshed: true }
        ));

        std::fs::write(&asset_file, b"theme-v2").unwrap();
        std::fs::remove_dir_all(shelf).unwrap();
        let replay_dirty = s.plan().expect("plans");
        assert!(matches!(
            s.depot.try_restore_cast_snapshot(&replay_dirty, replay_dirty.found.as_ref().unwrap()),
            SnapshotOutcome::Refused(_)
        ));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cast_whole_shelf_snapshot_skips_bare_area_check_when_unverified() {
        let _env = crate::testkit::EnvGuard::set(crate::cow::ENV_STORE_NO_CLONE, None);
        let s = scene("cast-snapshot-skip-bare");
        let plan = s.plan().expect("clean tree plans");
        let shelf = plan.shelf();
        let payload = b"\x7fELF snapshot without bare";
        let listing = s.fake_build(shelf, payload);
        assert!(matches!(s.depot.record_cast(&plan, &listing), CastRecording::Recorded { artifacts: 1 }));
        let found = s.depot.load_cast(&plan.portable).expect("stored");
        let bare_obj = sharded_path(&s.depot.base(), AREA_BARE, &found.record.artifacts[0].key);
        assert!(bare_obj.is_file());
        std::fs::remove_file(&bare_obj).unwrap();

        std::fs::remove_dir_all(shelf).unwrap();
        let replay = s.plan().expect("plans");
        match s.depot.try_restore_cast_snapshot(&replay, replay.found.as_ref().unwrap()) {
            SnapshotOutcome::Restored { artifacts: 1, .. } => {}
            other => panic!("expected snapshot restore without AREA_BARE object, got {other:?}"),
        }
        assert_eq!(std::fs::read(shelf.join("app")).unwrap(), payload);

        std::fs::remove_dir_all(shelf).unwrap();
        assert!(s.depot.restore_cast(&replay, &found.key, &found.record).is_err());
    }
}
