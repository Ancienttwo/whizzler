//! Solid `WZSQ` v2 companion packing and unpacking for small companion files.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use crate::fsguard::{chmod_path, open_regular_unfollowed, read_capped};
use crate::hexkey::HexKey;
use crate::layout::{Depot, AREA_CAST_COMPANIONS};
use crate::squeeze::{squeeze_pack, unsqueeze_pack};

use super::companion::{
    write_atomic_bytes, CompanionBundle, CompanionPackItem, COMPANION_BLOBS_SUBDIR,
    COMPANION_LIMIT_BYTES, SMALL_COMPANION_PACK_MAX_BYTES, SMALL_COMPANION_PACK_MIN_COUNT,
};
use super::{OBJECT_FILE_MODE, RESTORED_EXEC_MODE, RESTORED_FILE_MODE};

impl Depot {
    pub(super) fn stage_companion_bytes(&self, bytes: &[u8]) -> Result<HexKey, String> {
        let key = crate::hexkey::hash_of_bytes(bytes);
        let dest = self.companion_blob_path(&key);
        if std::fs::symlink_metadata(&dest).is_ok_and(|m| m.is_file() && m.len() == bytes.len() as u64) {
            return Ok(key);
        }
        self.ready_dir(&[AREA_CAST_COMPANIONS, COMPANION_BLOBS_SUBDIR, key.shard()])
            .map_err(|e| e.to_string())?;
        write_atomic_bytes(&dest, bytes).map_err(|e| e.to_string())?;
        let _ = chmod_path(&dest, OBJECT_FILE_MODE);
        Ok(key)
    }

    pub(super) fn pack_small_companion_blobs(&self, bundle: &mut CompanionBundle) -> Result<(), String> {
        let small_count = bundle
            .blobs
            .iter()
            .filter(|b| b.size <= SMALL_COMPANION_PACK_MAX_BYTES)
            .count();
        if small_count < SMALL_COMPANION_PACK_MIN_COUNT {
            return Ok(());
        }
        let mut packed_indices: Vec<usize> = Vec::with_capacity(small_count);
        let mut packed_items: Vec<CompanionPackItem> = Vec::with_capacity(small_count);
        let mut packed_bodies: Vec<(String, Vec<u8>)> = Vec::with_capacity(small_count);
        for (idx, blob) in bundle.blobs.iter().enumerate() {
            if blob.size <= SMALL_COMPANION_PACK_MAX_BYTES {
                let path = self.companion_blob_path(&blob.key);
                if let Ok((mut file, _)) = open_regular_unfollowed(&path)
                    && let Ok(raw) = read_capped(&mut file, SMALL_COMPANION_PACK_MAX_BYTES)
                {
                    packed_indices.push(idx);
                    packed_items.push(CompanionPackItem {
                        rel: blob.rel.clone(),
                        executable: blob.executable,
                    });
                    packed_bodies.push((blob.rel.clone(), raw));
                }
            }
        }
        // Fail closed without mutating `bundle.blobs` when fewer than 2 small blobs were readable.
        if packed_bodies.len() < SMALL_COMPANION_PACK_MIN_COUNT {
            return Ok(());
        }
        let refs: Vec<(&str, &[u8])> = packed_bodies
            .iter()
            .map(|(rel, body)| (rel.as_str(), body.as_slice()))
            .collect();
        let pack_bytes = squeeze_pack(&refs);
        let pack_key = self.stage_companion_bytes(&pack_bytes)?;
        let packed_set: HashSet<usize> = packed_indices.into_iter().collect();
        let mut remaining = Vec::with_capacity(bundle.blobs.len() - packed_set.len());
        for (idx, blob) in std::mem::take(&mut bundle.blobs).into_iter().enumerate() {
            if !packed_set.contains(&idx) {
                remaining.push(blob);
            }
        }
        bundle.blobs = remaining;
        bundle.pack_key = Some(pack_key);
        bundle.pack_items = packed_items;
        Ok(())
    }

    pub(super) fn restore_companion_pack<F>(
        &self,
        bundle: &CompanionBundle,
        verified_dirs: &mut HashSet<PathBuf>,
        written_files: &mut Vec<PathBuf>,
        mut resolve_dest: F,
    ) -> Result<usize, String>
    where
        F: FnMut(&str, &mut HashSet<PathBuf>) -> Result<PathBuf, String>,
    {
        let Some(pack_key) = bundle.pack_key else {
            return Ok(0);
        };
        let pack_path = self.companion_blob_path(&pack_key);
        let (mut file, _meta) = open_regular_unfollowed(&pack_path)
            .map_err(|_| format!("missing companion pack blob {pack_key}"))?;
        let pack_bytes = read_capped(&mut file, COMPANION_LIMIT_BYTES).map_err(|e| e.to_string())?;
        if self.verify_reads() && crate::hexkey::hash_of_bytes(&pack_bytes) != pack_key {
            return Err(format!("corrupt companion pack blob {pack_key}: sha256 mismatch"));
        }
        let entries = unsqueeze_pack(&pack_bytes, COMPANION_LIMIT_BYTES)
            .map_err(|e| format!("corrupt companion pack blob {pack_key}: {e:?}"))?;
        let exec_map: HashMap<&str, bool> = bundle
            .pack_items
            .iter()
            .map(|item| (item.rel.as_str(), item.executable))
            .collect();
        let mut restored = 0usize;
        for (rel, body) in entries {
            let dest = resolve_dest(&rel, verified_dirs)?;
            let executable = exec_map.get(rel.as_str()).copied().unwrap_or(false);
            write_atomic_bytes(&dest, &body)
                .map_err(|e| format!("companion pack restore failed: {} ({e})", dest.display()))?;
            let _ = chmod_path(&dest, if executable { RESTORED_EXEC_MODE } else { RESTORED_FILE_MODE });
            written_files.push(dest);
            restored += 1;
        }
        Ok(restored)
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use serde_json::json;

    use super::super::companion::{
        companion_blob_refs, join_rel_native, prepared_src_stamp, CompanionBlob, CompanionBundle,
        SpliceEntry, COMPANION_BLOB_PARALLEL_FROM, PLACEHOLDER_SHELF, SPLICE_DIR,
    };
    use super::super::fixture::scene;
    use super::*;

    #[cfg(unix)]
    fn has_exec_bit(meta: &std::fs::Metadata) -> bool {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }

    #[test]
    fn restore_companion_parallel_blobs_preserves_parity_and_rolls_back_cleanly() {
        fn collect_temp_files(root: &Path, out: &mut Vec<PathBuf>) {
            let Ok(entries) = std::fs::read_dir(root) else { return };
            for entry in entries.flatten() {
                let path = entry.path();
                if let Ok(ft) = entry.file_type() {
                    if ft.is_dir() {
                        collect_temp_files(&path, out);
                    } else if entry.file_name().to_string_lossy().contains(".wz~") {
                        out.push(path);
                    }
                }
            }
        }

        let s = scene("cast-companion-parallel-blobs");
        let plan = s.plan().expect("clean tree plans");
        let shelf = plan.shelf();
        std::fs::create_dir_all(shelf).unwrap();
        let cast_key = plan.portable;

        let mut blobs = Vec::new();
        let mut expected_files: Vec<(String, Vec<u8>, bool)> = Vec::new();
        for i in 0..18usize {
            let body = format!("companion-blob-body-{i:02}\n").into_bytes();
            let key = crate::hexkey::hash_of_bytes(&body);
            let blob_path = s.depot.companion_blob_path(&key);
            std::fs::create_dir_all(blob_path.parent().unwrap()).unwrap();
            std::fs::write(&blob_path, &body).unwrap();
            let rel = match i % 3 {
                0 => format!("deps/sub/blob-{i:02}.bin"),
                1 => format!(".whizzler-delta/shared/blob-{i:02}.rlib"),
                _ => format!("top-blob-{i:02}.dat"),
            };
            let executable = i % 2 == 0;
            expected_files.push((rel.clone(), body.clone(), executable));
            blobs.push(CompanionBlob {
                rel,
                key,
                size: body.len() as u64,
                executable,
            });
        }
        assert!(blobs.len() >= COMPANION_BLOB_PARALLEL_FROM);

        let snap_bytes = b"\x7fELF splice-snap-parallel".to_vec();
        let snap_key = crate::hexkey::hash_of_bytes(&snap_bytes);
        let prep_bytes = b"\x7fELF splice-prep-parallel".to_vec();
        let prep_key = crate::hexkey::hash_of_bytes(&prep_bytes);
        for (k, body) in [(snap_key, snap_bytes.as_slice()), (prep_key, prep_bytes.as_slice())] {
            let blob_path = s.depot.companion_blob_path(&k);
            std::fs::create_dir_all(blob_path.parent().unwrap()).unwrap();
            std::fs::write(&blob_path, body).unwrap();
        }
        let output_rel = "deps/app-parallel";
        let expected_tag =
            crate::hexkey::hash_of_bytes(join_rel_native(shelf, output_rel).as_os_str().as_encoded_bytes())
                .as_str()[..16]
                .to_string();
        let splice_dir_rel = format!("{SPLICE_DIR}/{expected_tag}");
        let links_templated = json!({
            "links": 1,
            "output": format!("{PLACEHOLDER_SHELF}/{output_rel}"),
            "rlibs": [],
            "snap_stamp": "stale"
        })
        .to_string();
        let bundle = CompanionBundle {
            splices: vec![SpliceEntry {
                output_rel: output_rel.to_string(),
                old_tag: "0123456789abcdef".to_string(),
                links_templated,
                blobs: vec![
                    CompanionBlob {
                        rel: "image.snap".to_string(),
                        key: snap_key,
                        size: snap_bytes.len() as u64,
                        executable: true,
                    },
                    CompanionBlob {
                        rel: "image.prepared".to_string(),
                        key: prep_key,
                        size: prep_bytes.len() as u64,
                        executable: false,
                    },
                ],
            }],
            blobs,
            texts: Vec::new(),
            pack_key: None,
            pack_items: Vec::new(),
        };
        let manifest_path = s.depot.companion_manifest_path(&cast_key);
        std::fs::create_dir_all(manifest_path.parent().unwrap()).unwrap();
        std::fs::write(&manifest_path, bundle.encode()).unwrap();

        let done = s.depot.restore_companion(&cast_key, &plan).expect("parallel companion restore");
        let snap_dest = shelf.join(format!("{splice_dir_rel}/image.snap"));
        let prep_dest = shelf.join(format!("{splice_dir_rel}/image.prepared"));
        let links_dest = shelf.join(format!("{splice_dir_rel}/image.links"));
        let src_stamp_dest = shelf.join(format!("{splice_dir_rel}/image.prepared.src"));
        assert!(done.restored >= expected_files.len() + 3);
        for (rel, expected_body, expected_exec) in &expected_files {
            let path = shelf.join(rel);
            assert_eq!(std::fs::read(&path).unwrap(), *expected_body, "mismatch at {rel}");
            #[cfg(not(unix))]
            let _ = expected_exec;
            #[cfg(unix)]
            assert_eq!(
                has_exec_bit(&std::fs::symlink_metadata(&path).unwrap()),
                *expected_exec,
                "mode mismatch at {rel}"
            );
        }
        assert_eq!(std::fs::read(&snap_dest).unwrap(), snap_bytes);
        assert_eq!(std::fs::read(&prep_dest).unwrap(), prep_bytes);
        #[cfg(unix)]
        {
            assert!(has_exec_bit(&std::fs::symlink_metadata(&snap_dest).unwrap()));
            assert!(!has_exec_bit(&std::fs::symlink_metadata(&prep_dest).unwrap()));
        }
        assert!(links_dest.is_file());
        if prepared_src_stamp(&snap_dest).is_some() {
            assert!(src_stamp_dest.is_file());
        }
        let mut temps = Vec::new();
        collect_temp_files(shelf, &mut temps);
        assert!(temps.is_empty(), "leftover temp files after success: {temps:?}");

        std::fs::remove_dir_all(shelf).unwrap();
        std::fs::create_dir_all(shelf).unwrap();
        let missing_key = bundle.blobs[14].key;
        let missing_blob_path = s.depot.companion_blob_path(&missing_key);
        let saved_missing = std::fs::read(&missing_blob_path).unwrap();
        std::fs::remove_file(&missing_blob_path).unwrap();
        let err = match s.depot.restore_companion(&cast_key, &plan) {
            Ok(_) => panic!("missing companion blob must fail closed"),
            Err(err) => err,
        };
        assert!(err.contains(missing_key.as_str()), "unexpected error: {err}");
        for (rel, _, _) in &expected_files {
            assert!(!shelf.join(rel).exists(), "partial file not rolled back: {rel}");
        }
        assert!(!snap_dest.exists());
        assert!(!prep_dest.exists());
        assert!(!links_dest.exists());
        assert!(!src_stamp_dest.exists());
        temps.clear();
        collect_temp_files(shelf, &mut temps);
        assert!(temps.is_empty(), "leftover temp files after rollback: {temps:?}");

        std::fs::write(&missing_blob_path, saved_missing).unwrap();
        let mut dup_bundle = bundle;
        let dup_clone = dup_bundle.blobs[0].clone();
        dup_bundle.blobs.push(dup_clone);
        std::fs::write(&manifest_path, dup_bundle.encode()).unwrap();
        s.depot.restore_companion(&cast_key, &plan).expect("duplicate dest serial fallback");
        assert_eq!(std::fs::read(shelf.join(&expected_files[0].0)).unwrap(), expected_files[0].1);
        temps.clear();
        collect_temp_files(shelf, &mut temps);
        assert!(temps.is_empty(), "leftover temp files after dup fallback: {temps:?}");
    }

    #[test]
    fn companion_wzsq_v2_solid_pack_round_trips_and_reports_pack_ref() {
        let s = scene("companion-wzsq-v2");
        let plan = s.plan().expect("clean tree plans");
        let shelf = plan.shelf();
        std::fs::create_dir_all(shelf).unwrap();
        let cast_key = plan.portable;

        let mut blobs = Vec::new();
        let mut expected = Vec::new();
        for i in 0..8usize {
            let rel = format!(".whizzler-delta/small-{i}.bin");
            let payload = format!("compressible companion metadata #{i} {}", "abcd1234".repeat(40)).into_bytes();
            let key = crate::hexkey::hash_of_bytes(&payload);
            let blob_path = s.depot.companion_blob_path(&key);
            std::fs::create_dir_all(blob_path.parent().unwrap()).unwrap();
            std::fs::write(&blob_path, &payload).unwrap();
            blobs.push(CompanionBlob {
                rel: rel.clone(),
                key,
                size: payload.len() as u64,
                executable: i % 2 == 0,
            });
            expected.push((rel, payload, i % 2 == 0));
        }

        let mut bundle = CompanionBundle {
            splices: Vec::new(),
            blobs,
            texts: Vec::new(),
            pack_key: None,
            pack_items: Vec::new(),
        };
        s.depot.pack_small_companion_blobs(&mut bundle).expect("pack small companion blobs");
        assert!(bundle.pack_key.is_some(), "small blobs should be packed into a WZSQ v2 pack");
        assert_eq!(bundle.pack_items.len(), expected.len());
        assert!(bundle.blobs.is_empty());

        let encoded = bundle.encode_packed();
        assert!(crate::squeeze::is_squeeze_pack(&encoded));
        let decoded = CompanionBundle::decode(&encoded).expect("decode WZSQ v2 manifest");
        assert_eq!(decoded.pack_key, bundle.pack_key);
        assert_eq!(decoded.pack_items.len(), expected.len());

        let refs = companion_blob_refs(&encoded).expect("extract blob refs from WZSQ v2 manifest");
        assert!(refs.contains(&bundle.pack_key.unwrap()), "pack blob must be referenced for upkeep/audit/trim");

        let manifest_path = s.depot.companion_manifest_path(&cast_key);
        std::fs::create_dir_all(manifest_path.parent().unwrap()).unwrap();
        std::fs::write(&manifest_path, &encoded).unwrap();

        let done = s.depot.restore_companion(&cast_key, &plan).expect("restore WZSQ v2 pack");
        assert_eq!(done.restored, expected.len());
        for (rel, body, exec) in &expected {
            let p = shelf.join(rel);
            assert_eq!(std::fs::read(&p).unwrap(), *body);
            #[cfg(unix)]
            assert_eq!(has_exec_bit(&std::fs::symlink_metadata(&p).unwrap()), *exec);
            #[cfg(not(unix))]
            let _ = exec;
        }

        // Corrupt pack blob must fail closed when `verify_reads()` is active.
        let pack_key = bundle.pack_key.unwrap();
        let pack_path = s.depot.companion_blob_path(&pack_key);
        let valid_pack = std::fs::read(&pack_path).unwrap();
        let mut tampered_pack = valid_pack.clone();
        if let Some(last) = tampered_pack.last_mut() {
            *last ^= 0xff;
        }
        let _ = std::fs::remove_file(&pack_path);
        std::fs::write(&pack_path, &tampered_pack).unwrap();
        let verifying = s.depot.clone().with_options(crate::DepotOptions { verify_reads: Some(true), ..crate::DepotOptions::default() });
        let err = match verifying.restore_companion(&cast_key, &plan) {
            Ok(_) => panic!("corrupt pack must fail closed under verify_reads"),
            Err(err) => err,
        };
        assert!(err.contains("sha256 mismatch") || err.contains("corrupt"), "{err}");
        let _ = std::fs::remove_file(&pack_path);
        std::fs::write(&pack_path, &valid_pack).unwrap();

        // If < 2 small blobs are readable on disk, `pack_small_companion_blobs` must keep ALL
        // original blobs untouched (never silently dropping already-read blobs).
        let p0 = b"single-readable-blob".to_vec();
        let k0 = crate::hexkey::hash_of_bytes(&p0);
        let bp0 = s.depot.companion_blob_path(&k0);
        std::fs::create_dir_all(bp0.parent().unwrap()).unwrap();
        std::fs::write(&bp0, &p0).unwrap();
        let missing_k = crate::hexkey::hash_of_bytes(b"missing-blob-not-on-disk");
        let mut partial_bundle = CompanionBundle {
            splices: Vec::new(),
            blobs: vec![
                CompanionBlob { rel: "a.bin".into(), key: k0, size: p0.len() as u64, executable: false },
                CompanionBlob { rel: "b.bin".into(), key: missing_k, size: 16, executable: false },
            ],
            texts: Vec::new(),
            pack_key: None,
            pack_items: Vec::new(),
        };
        s.depot.pack_small_companion_blobs(&mut partial_bundle).unwrap();
        assert!(partial_bundle.pack_key.is_none());
        assert_eq!(partial_bundle.blobs.len(), 2, "must preserve all blobs when < 2 are readable");
    }
}
