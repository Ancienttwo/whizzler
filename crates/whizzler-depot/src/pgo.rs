//! Content-addressed `.wzpgo` v1 profile storage (`<root>/ed1/pgo`) and atomic index
//! (`<root>/ed1/pgo/index.json`).
//!
//! Blobs live at `<root>/ed1/pgo/<sss>/<hex>.wzpgo` where `<hex>` is the 64-char
//! lowercase BLAKE3 digest of the canonical encoded `.wzpgo` v1 bytes (which also carry
//! an internal trailing 32-byte BLAKE3 checksum verified via [`WzPgoProfile::decode`]).

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{Map, Value};
use wz_runtime::pgo::{WzPgoError, WzPgoKind, WzPgoProfile};

use crate::edition::{inspect_root, RootState};
use crate::fault::{DepotError, DepotResult, IntegrityFault};
use crate::fsguard::{mint_owner_file, open_unfollowed, read_capped, unix_now};
use crate::hexkey::{hash_of_bytes, HexKey};
use crate::latch::{Latch, LatchKind};
use crate::layout::{Depot, AREA_PGO};

/// Index filename inside `<root>/ed1/pgo`.
pub const PGO_INDEX_LEAF: &str = "index.json";
/// Extension for content-addressed PGO profile blobs.
pub const PGO_EXT: &str = ".wzpgo";
/// Maximum `.wzpgo` profile size accepted by the depot (256 MiB).
pub const PGO_PROFILE_LIMIT_BYTES: u64 = 256 << 20;
/// Maximum `index.json` size accepted by the depot (16 MiB).
pub const PGO_INDEX_LIMIT_BYTES: u64 = 16 << 20;

const PGO_INDEX_VERSION: u64 = 1;

/// Metadata for one `.wzpgo` v1 profile stored in the depot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PgoEntry {
    /// 64-char lowercase BLAKE3 hex digest of canonical `.wzpgo` bytes.
    pub digest: String,
    /// Workspace identifier (canonical workspace root or explicit key).
    pub workspace_key: String,
    /// Target triple (e.g. `aarch64-apple-darwin`).
    pub target: String,
    /// Profile kind (`Instr` or `Sample`).
    pub kind: WzPgoKind,
    /// Number of function records in the profile (`instr_records + sample_records`).
    pub functions: usize,
    /// Size of the canonical `.wzpgo` blob in bytes.
    pub bytes: u64,
    /// Unix timestamp (seconds) when stored.
    pub created_secs: u64,
    /// Absolute path to `<root>/ed1/pgo/<sss>/<hex>.wzpgo`.
    pub path: PathBuf,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct IndexRow {
    digest: String,
    workspace_key: String,
    target: String,
    kind: WzPgoKind,
    functions: usize,
    bytes: u64,
    created_secs: u64,
}

impl IndexRow {
    fn into_entry(self, depot: &Depot) -> Option<PgoEntry> {
        let key = HexKey::parse(&self.digest)?;
        let path = pgo_blob_path(&depot.pgo_dir(), &key);
        Some(PgoEntry {
            digest: self.digest,
            workspace_key: self.workspace_key,
            target: self.target,
            kind: self.kind,
            functions: self.functions,
            bytes: self.bytes,
            created_secs: self.created_secs,
            path,
        })
    }

    fn to_json(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("digest".into(), Value::String(self.digest.clone()));
        obj.insert("workspace_key".into(), Value::String(self.workspace_key.clone()));
        obj.insert("target".into(), Value::String(self.target.clone()));
        obj.insert("kind".into(), Value::String(self.kind.as_str().to_owned()));
        obj.insert("functions".into(), Value::from(self.functions as u64));
        obj.insert("bytes".into(), Value::from(self.bytes));
        obj.insert("created_secs".into(), Value::from(self.created_secs));
        Value::Object(obj)
    }

    fn from_json(v: &Value) -> Option<Self> {
        let obj = v.as_object()?;
        let digest = obj.get("digest")?.as_str()?;
        HexKey::parse(digest)?;
        let workspace_key = obj.get("workspace_key")?.as_str()?.to_owned();
        let target = obj.get("target")?.as_str()?.to_owned();
        let kind = match obj.get("kind")?.as_str()? {
            "instr" => WzPgoKind::Instr,
            "sample" => WzPgoKind::Sample,
            _ => return None,
        };
        let functions = usize::try_from(obj.get("functions")?.as_u64()?).ok()?;
        let bytes = obj.get("bytes")?.as_u64()?;
        let created_secs = obj.get("created_secs")?.as_u64()?;
        Some(Self {
            digest: digest.to_owned(),
            workspace_key,
            target,
            kind,
            functions,
            bytes,
            created_secs,
        })
    }
}

fn pgo_blob_path(pgo_dir: &Path, key: &HexKey) -> PathBuf {
    pgo_dir.join(key.shard()).join(format!("{}{PGO_EXT}", key.as_str()))
}

fn encode_index(rows: &[IndexRow]) -> Vec<u8> {
    let mut root = Map::new();
    root.insert("pgo_index_version".into(), Value::from(PGO_INDEX_VERSION));
    root.insert("entries".into(), Value::Array(rows.iter().map(IndexRow::to_json).collect()));
    let mut bytes = serde_json::to_vec_pretty(&Value::Object(root)).expect("valid JSON");
    bytes.push(b'\n');
    bytes
}

fn decode_index(bytes: &[u8]) -> Option<Vec<IndexRow>> {
    let value: Value = serde_json::from_slice(bytes).ok()?;
    let obj = value.as_object()?;
    if obj.get("pgo_index_version")?.as_u64()? != PGO_INDEX_VERSION {
        return None;
    }
    let arr = obj.get("entries")?.as_array()?;
    let mut rows = Vec::with_capacity(arr.len());
    for item in arr {
        rows.push(IndexRow::from_json(item)?);
    }
    Some(rows)
}

/// Returns `true` when `bytes` is a well-formed `ed1/pgo/index.json` document.
pub(crate) fn validate_pgo_index_bytes(bytes: &[u8]) -> bool {
    decode_index(bytes).is_some()
}

/// Parses `<hex>.wzpgo` into its validated [`HexKey`].
pub(crate) fn parse_pgo_filename(name: &str) -> Option<HexKey> {
    let stem = name.strip_suffix(PGO_EXT)?;
    HexKey::parse(stem)
}

fn pgo_index_latch_name() -> String {
    hash_of_bytes(b"whizzler-pgo-index-v1").as_str().to_owned()
}

impl Depot {
    /// Content-addressed path `<root>/ed1/pgo/<sss>/<hex>.wzpgo` for a 64-hex BLAKE3 digest.
    pub fn pgo_path(&self, digest_hex: &str) -> DepotResult<PathBuf> {
        let key = HexKey::parse(digest_hex).ok_or_else(|| DepotError::BadName(digest_hex.to_owned()))?;
        Ok(pgo_blob_path(&self.pgo_dir(), &key))
    }

    fn lock_pgo_index(&self) -> DepotResult<Latch> {
        let name = pgo_index_latch_name();
        for attempt in 0..40 {
            match self.try_latch(LatchKind::Recorder, &name) {
                Ok(latch) => return Ok(latch),
                Err(DepotError::Busy) if attempt < 39 => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => return Err(e),
            }
        }
        Err(DepotError::Busy)
    }

    fn read_pgo_index_rows(&self) -> DepotResult<Vec<IndexRow>> {
        let Some(pgo_dir) = self.seek_dir(&[AREA_PGO])? else {
            return Ok(Vec::new());
        };
        let path = pgo_dir.join(PGO_INDEX_LEAF);
        let mut file = match open_unfollowed(&path) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            #[cfg(unix)]
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => {
                return Err(DepotError::integrity(&path, IntegrityFault::NotRegular));
            }
            Err(e) => return Err(DepotError::io("read the PGO index", &path, e)),
        };
        let meta = file.metadata().map_err(|e| DepotError::io("inspect the PGO index", &path, e))?;
        if !meta.is_file() {
            return Err(DepotError::integrity(&path, IntegrityFault::NotRegular));
        }
        if meta.len() > PGO_INDEX_LIMIT_BYTES {
            return Err(DepotError::TooLarge { what: "PGO index", limit: PGO_INDEX_LIMIT_BYTES });
        }
        let bytes = read_capped(&mut file, PGO_INDEX_LIMIT_BYTES)
            .map_err(|e| DepotError::io("read the PGO index", &path, e))?;
        decode_index(&bytes)
            .ok_or_else(|| DepotError::integrity(&path, IntegrityFault::Undecodable("malformed PGO index")))
    }

    fn write_pgo_index_rows(&self, rows: &[IndexRow]) -> DepotResult<()> {
        let pgo_dir = self.ready_dir(&[AREA_PGO])?;
        let dest = pgo_dir.join(PGO_INDEX_LEAF);
        let bytes = encode_index(rows);
        if bytes.len() as u64 > PGO_INDEX_LIMIT_BYTES {
            return Err(DepotError::TooLarge { what: "PGO index", limit: PGO_INDEX_LIMIT_BYTES });
        }
        let staging = self.dock_path("pgo-index")?;
        let res = (|| {
            let mut file = mint_owner_file(&staging)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&staging, &dest)
        })();
        if let Err(e) = res {
            let _ = std::fs::remove_file(&staging);
            return Err(DepotError::io("write the PGO index", &dest, e));
        }
        Ok(())
    }

    /// Stores a `.wzpgo` v1 profile content-addressed under `<root>/ed1/pgo/<sss>/<hex>.wzpgo`
    /// and updates `<root>/ed1/pgo/index.json` atomically.
    pub fn write_pgo(&self, workspace_key: &str, target: &str, profile: &WzPgoProfile) -> DepotResult<PgoEntry> {
        self.ensure_claimed()?;
        let encoded = profile.encode();
        if encoded.len() as u64 > PGO_PROFILE_LIMIT_BYTES {
            return Err(DepotError::TooLarge { what: "PGO profile", limit: PGO_PROFILE_LIMIT_BYTES });
        }
        let digest = blake3::hash(&encoded).to_hex().to_string();
        let key = HexKey::parse(&digest).expect("blake3 hex is 64 lowercase hex chars");
        let shard_dir = self.ready_dir(&[AREA_PGO, key.shard()])?;
        let dest = shard_dir.join(format!("{digest}{PGO_EXT}"));

        // Write the content-addressed blob atomically via dock + rename.
        let staging = self.dock_path("pgo")?;
        let blob_res = (|| {
            let mut file = mint_owner_file(&staging)?;
            file.write_all(&encoded)?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&staging, &dest)
        })();
        if let Err(e) = blob_res {
            let _ = std::fs::remove_file(&staging);
            return Err(DepotError::io("write the PGO profile", &dest, e));
        }

        let created_secs = unix_now();
        let row = IndexRow {
            digest: digest.clone(),
            workspace_key: workspace_key.to_owned(),
            target: target.to_owned(),
            kind: profile.kind,
            functions: profile.record_count(),
            bytes: encoded.len() as u64,
            created_secs,
        };

        let _latch = self.lock_pgo_index()?;
        let mut rows = self.read_pgo_index_rows().unwrap_or_default();
        rows.retain(|existing| {
            !(existing.workspace_key == row.workspace_key
                && existing.target == row.target
                && existing.digest == row.digest)
        });
        rows.push(row.clone());
        self.write_pgo_index_rows(&rows)?;

        Ok(PgoEntry {
            digest,
            workspace_key: row.workspace_key,
            target: row.target,
            kind: row.kind,
            functions: row.functions,
            bytes: row.bytes,
            created_secs: row.created_secs,
            path: dest,
        })
    }

    /// Reads and verifies a stored `.wzpgo` v1 profile by its 64-hex BLAKE3 digest.
    ///
    /// Verifies BOTH the content-addressed file BLAKE3 digest AND the internal `.wzpgo` v1
    /// magic/structure/trailing BLAKE3 checksum via [`WzPgoProfile::decode`].
    pub fn read_pgo(&self, digest_hex: &str) -> DepotResult<WzPgoProfile> {
        let key = HexKey::parse(digest_hex).ok_or_else(|| DepotError::BadName(digest_hex.to_owned()))?;
        let Some(shard_dir) = self.seek_dir(&[AREA_PGO, key.shard()])? else {
            return Err(DepotError::Absent);
        };
        let path = shard_dir.join(format!("{}{PGO_EXT}", key.as_str()));
        let mut file = match open_unfollowed(&path) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(DepotError::Absent),
            #[cfg(unix)]
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => {
                return Err(DepotError::integrity(&path, IntegrityFault::NotRegular));
            }
            Err(e) => return Err(DepotError::io("read the PGO profile", &path, e)),
        };
        let meta = file.metadata().map_err(|e| DepotError::io("inspect the PGO profile", &path, e))?;
        if !meta.is_file() {
            return Err(DepotError::integrity(&path, IntegrityFault::NotRegular));
        }
        if meta.len() > PGO_PROFILE_LIMIT_BYTES {
            return Err(DepotError::TooLarge { what: "PGO profile", limit: PGO_PROFILE_LIMIT_BYTES });
        }
        let bytes = read_capped(&mut file, PGO_PROFILE_LIMIT_BYTES)
            .map_err(|e| DepotError::io("read the PGO profile", &path, e))?;
        let actual_hex = blake3::hash(&bytes).to_hex();
        if actual_hex.as_str() != key.as_str() {
            return Err(DepotError::integrity(&path, IntegrityFault::WrongHash));
        }
        WzPgoProfile::decode(&bytes).map_err(|err| {
            let fault = match err {
                WzPgoError::ChecksumMismatch => IntegrityFault::WrongHash,
                _ => IntegrityFault::Undecodable("corrupt .wzpgo v1 profile"),
            };
            DepotError::integrity(&path, fault)
        })
    }

    /// Returns the most recently stored valid `.wzpgo` entry matching `(workspace_key, target)`.
    pub fn latest_pgo(&self, workspace_key: &str, target: &str) -> Option<PgoEntry> {
        if inspect_root(self.root()) != RootState::Ready {
            return None;
        }
        let rows = self.read_pgo_index_rows().ok()?;
        let mut best: Option<(u64, usize, PgoEntry)> = None;
        for (idx, row) in rows.into_iter().enumerate() {
            if row.workspace_key != workspace_key || row.target != target {
                continue;
            }
            let Some(entry) = row.into_entry(self) else { continue };
            if !std::fs::symlink_metadata(&entry.path).is_ok_and(|m| m.is_file()) {
                continue;
            }
            let replace = match &best {
                None => true,
                Some((best_ts, best_idx, _)) => {
                    entry.created_secs > *best_ts || (entry.created_secs == *best_ts && idx > *best_idx)
                }
            };
            if replace {
                best = Some((entry.created_secs, idx, entry));
            }
        }
        best.map(|(_, _, entry)| entry)
    }

    /// Lists all indexed `.wzpgo` profiles whose blob exists on disk (read-only; never creates a depot).
    pub fn list_pgo(&self) -> DepotResult<Vec<PgoEntry>> {
        match inspect_root(self.root()) {
            RootState::Missing | RootState::Empty => return Ok(Vec::new()),
            RootState::Foreign { why } => {
                return Err(DepotError::NotADepot { root: self.root().to_path_buf(), why });
            }
            RootState::Ready => {}
        }
        let rows = self.read_pgo_index_rows()?;
        let mut entries = Vec::with_capacity(rows.len());
        for row in rows {
            if let Some(entry) = row.into_entry(self)
                && std::fs::symlink_metadata(&entry.path).is_ok_and(|m| m.is_file())
            {
                entries.push(entry);
            }
        }
        Ok(entries)
    }

    /// Removes stored `.wzpgo` entries for `workspace_key` (`None` clears every workspace),
    /// deleting unreferenced `.wzpgo` blobs and updating `index.json` atomically.
    pub fn clear_pgo(&self, workspace_key: Option<&str>) -> DepotResult<usize> {
        match inspect_root(self.root()) {
            RootState::Missing | RootState::Empty => return Ok(0),
            RootState::Foreign { why } => {
                return Err(DepotError::NotADepot { root: self.root().to_path_buf(), why });
            }
            RootState::Ready => {}
        }
        if self.seek_dir(&[AREA_PGO])?.is_none() {
            return Ok(0);
        }
        let _latch = self.lock_pgo_index()?;
        let rows = self.read_pgo_index_rows().unwrap_or_default();
        let (removed, kept): (Vec<IndexRow>, Vec<IndexRow>) = match workspace_key {
            None => (rows, Vec::new()),
            Some(ws) => rows.into_iter().partition(|r| r.workspace_key == ws),
        };
        let removed_count = removed.len();
        let kept_digests: HashSet<String> = kept.iter().map(|r| r.digest.clone()).collect();

        if kept.is_empty() && workspace_key.is_none() {
            let index_path = self.pgo_dir().join(PGO_INDEX_LEAF);
            let _ = std::fs::remove_file(index_path);
        } else if removed_count > 0 {
            self.write_pgo_index_rows(&kept)?;
        }

        let pgo_dir = self.pgo_dir();
        for row in &removed {
            if !kept_digests.contains(&row.digest)
                && let Some(key) = HexKey::parse(&row.digest)
            {
                let blob = pgo_blob_path(&pgo_dir, &key);
                let _ = std::fs::remove_file(&blob);
                if let Some(parent) = blob.parent() {
                    let _ = std::fs::remove_dir(parent);
                }
            }
        }
        // When clearing everything, also remove any unindexed `.wzpgo` blobs.
        if workspace_key.is_none()
            && let Ok(Some(dir)) = self.seek_dir(&[AREA_PGO])
            && let Ok(shards) = std::fs::read_dir(&dir)
        {
            for shard in shards.flatten() {
                if !shard.file_type().is_ok_and(|t| t.is_dir()) {
                    continue;
                }
                if let Ok(files) = std::fs::read_dir(shard.path()) {
                    for file in files.flatten() {
                        if file
                            .file_name()
                            .to_str()
                            .is_some_and(|n| parse_pgo_filename(n).is_some())
                        {
                            let _ = std::fs::remove_file(file.path());
                        }
                    }
                }
                let _ = std::fs::remove_dir(shard.path());
            }
        }
        Ok(removed_count)
    }

    /// Removes index rows referencing any digest in `removed_digests` (called by `depot trim`).
    pub(crate) fn prune_pgo_index_digests(&self, removed_digests: &HashSet<String>) {
        if removed_digests.is_empty() {
            return;
        }
        let Ok(_latch) = self.lock_pgo_index() else { return };
        let Ok(mut rows) = self.read_pgo_index_rows() else { return };
        let before = rows.len();
        rows.retain(|r| !removed_digests.contains(&r.digest));
        if rows.len() != before {
            let _ = self.write_pgo_index_rows(&rows);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{scratch_depot, scratch_dir};
    use wz_runtime::pgo::{WzPgoInstrRecord, WzPgoSampleRecord};

    fn sample_instr_profile(sym: &str, count: u64) -> WzPgoProfile {
        let mut prof = WzPgoProfile::new_instr("aarch64-apple-darwin");
        prof.instr_records.push(WzPgoInstrRecord {
            normalized_symbol: sym.to_owned(),
            cfg_hash: 0x1234_5678,
            entry_count: count,
            block_counts: vec![(0, count), (1, count / 2)],
            edge_counts: vec![(0, 1, count / 2)],
        });
        prof
    }

    fn sample_autofdo_profile(sym: &str, samples: u64) -> WzPgoProfile {
        let mut prof = WzPgoProfile::new_sample("x86_64-unknown-linux-gnu");
        prof.sample_records.push(WzPgoSampleRecord {
            normalized_symbol: sym.to_owned(),
            total_samples: samples,
            line_samples: vec![(42, 0, samples)],
            branch_pairs: vec![(42, 50, samples / 2)],
        });
        prof
    }

    #[test]
    fn pgo_write_read_latest_list_and_clear_round_trip() {
        let (_root, depot) = scratch_depot("pgo-roundtrip");
        assert!(depot.list_pgo().unwrap().is_empty());
        assert!(depot.latest_pgo("/ws/a", "aarch64-apple-darwin").is_none());

        let prof1 = sample_instr_profile("hot_a", 100);
        let e1 = depot.write_pgo("/ws/a", "aarch64-apple-darwin", &prof1).unwrap();
        assert_eq!(e1.digest, prof1.blake3_hex());
        assert_eq!(e1.kind, WzPgoKind::Instr);
        assert_eq!(e1.functions, 1);
        assert!(e1.path.is_file());
        assert_eq!(e1.path, depot.pgo_path(&e1.digest).unwrap());

        let decoded1 = depot.read_pgo(&e1.digest).unwrap();
        assert_eq!(decoded1, prof1);

        // Second profile for the same workspace+target becomes `latest_pgo`.
        let prof2 = sample_instr_profile("hot_a", 5000);
        let e2 = depot.write_pgo("/ws/a", "aarch64-apple-darwin", &prof2).unwrap();
        assert_ne!(e1.digest, e2.digest);
        assert_eq!(depot.latest_pgo("/ws/a", "aarch64-apple-darwin"), Some(e2.clone()));

        // Different workspace + target is isolated.
        let prof3 = sample_autofdo_profile("parse_loop", 900);
        let e3 = depot.write_pgo("/ws/b", "x86_64-unknown-linux-gnu", &prof3).unwrap();
        assert_eq!(e3.kind, WzPgoKind::Sample);
        assert_eq!(depot.latest_pgo("/ws/b", "x86_64-unknown-linux-gnu"), Some(e3.clone()));
        assert_eq!(depot.list_pgo().unwrap().len(), 3);

        // Clear only workspace /ws/a; /ws/b stays intact.
        assert_eq!(depot.clear_pgo(Some("/ws/a")).unwrap(), 2);
        assert!(depot.latest_pgo("/ws/a", "aarch64-apple-darwin").is_none());
        assert!(!e1.path.exists() && !e2.path.exists());
        assert_eq!(depot.latest_pgo("/ws/b", "x86_64-unknown-linux-gnu"), Some(e3.clone()));
        assert!(e3.path.exists());

        // Clear all removes the rest.
        assert_eq!(depot.clear_pgo(None).unwrap(), 1);
        assert!(depot.list_pgo().unwrap().is_empty());
        assert!(!e3.path.exists());
    }

    #[test]
    fn pgo_read_verifies_blake3_integrity_and_rejects_corruption() {
        let (_root, depot) = scratch_depot("pgo-integrity");
        let prof = sample_instr_profile("verify_me", 42);
        let entry = depot.write_pgo("/ws/int", "aarch64-apple-darwin", &prof).unwrap();

        // Corrupt a single byte in the stored `.wzpgo` file.
        let mut bytes = std::fs::read(&entry.path).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xFF;
        std::fs::write(&entry.path, &bytes).unwrap();

        let err = depot.read_pgo(&entry.digest).unwrap_err();
        assert!(
            matches!(err, DepotError::Integrity { fault: IntegrityFault::WrongHash, .. }),
            "expected WrongHash, got {err:?}"
        );
        assert!(matches!(depot.read_pgo("not-a-hex-digest"), Err(DepotError::BadName(_))));
        assert!(matches!(depot.read_pgo(&"0".repeat(64)), Err(DepotError::Absent)));
    }

    #[test]
    fn pgo_missing_empty_and_foreign_roots_behave_read_only() {
        let dir = scratch_dir("pgo-roots");
        let missing = Depot::at(dir.join("missing"));
        assert!(missing.list_pgo().unwrap().is_empty());
        assert_eq!(missing.clear_pgo(None).unwrap(), 0);
        assert!(!dir.join("missing").exists());

        std::fs::write(dir.join("stray"), b"x").unwrap();
        let foreign = Depot::at(&dir);
        assert!(matches!(foreign.list_pgo(), Err(DepotError::NotADepot { .. })));
        assert!(matches!(foreign.clear_pgo(None), Err(DepotError::NotADepot { .. })));
    }
}
