//! Give the first trial a private copy of the compiler's saved queries.
//! A pinned rustc hard-links its finished metadata to Cargo's output. The
//! file identity selects exactly one session, even if check and Clippy have
//! different flags. A missing match simply starts an empty cache.
use std::fs;
use std::path::Path;

const FILES: [&str; 4] = [
    "dep-graph.bin",
    "metadata.rmeta",
    "query-cache.bin",
    "work-products.bin",
];

pub(super) fn seed(root: &Path, name: &str, meta: &Path, stage: &Path, dest: &Path) -> Option<()> {
    if dest.exists() {
        return None;
    }
    let baseline = meta.symlink_metadata().ok()?;
    if !baseline.is_file() {
        return None;
    }
    let baseline_stamp = whizzler_depot::InodeStamp::at(meta).ok()?;
    if baseline_stamp.dev == 0 && baseline_stamp.ino == 0 {
        return None;
    }
    let prefix = format!("{name}-");
    for unit in fs::read_dir(root).ok()?.flatten() {
        if !unit.file_name().to_str()?.starts_with(&prefix) || !unit.file_type().ok()?.is_dir() {
            continue;
        }
        for session in fs::read_dir(unit.path()).ok()?.flatten() {
            if !session.file_type().ok()?.is_dir() {
                continue;
            }
            let path = session.path();
            let cand = path.join("metadata.rmeta");
            let Ok(cand_meta) = cand.symlink_metadata() else {
                continue;
            };
            if !cand_meta.is_file() {
                continue;
            }
            let Ok(cand_stamp) = whizzler_depot::InodeStamp::at(&cand) else {
                continue;
            };
            if (cand_stamp.dev, cand_stamp.ino) != (baseline_stamp.dev, baseline_stamp.ino)
                || !whizzler_depot::same_file_identity(meta, &cand)
            {
                continue;
            }
            let session_name = session.file_name();
            let (id, hash) = session_name.to_str()?.rsplit_once('-')?;
            if !id.starts_with("s-") || hash.is_empty() || hash == "working" {
                return None;
            }
            let lock = format!("{id}.lock");
            let guard = fs::File::open(unit.path().join(&lock)).ok()?;
            guard.try_lock_shared().ok()?;
            // Stage a complete session under the disposable trial directory.
            // Never link writable files back to Cargo or share its lock.
            let fork = stage.join("seed");
            let dir = fork.join(unit.file_name());
            let out = dir.join(&session_name);
            fs::create_dir_all(&out).ok()?;
            let mut budget = 128_u64 << 20;
            for file in FILES {
                let input = path.join(file);
                let info = input.symlink_metadata().ok()?;
                if !info.is_file() {
                    return None;
                }
                budget = budget.checked_sub(info.len())?;
                if fs::copy(input, out.join(file)).ok()? != info.len() {
                    return None;
                }
            }
            fs::File::create_new(dir.join(lock)).ok()?;
            fs::create_dir_all(dest.parent()?).ok()?;
            fs::rename(fork, dest).ok()?;
            return Some(());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_forks_complete_matching_sessions_without_aliasing_cargo_files() {
        let dir = std::env::temp_dir().join(crate::session::mint_token_hex());
        fs::create_dir(&dir).unwrap();
        let _guard = super::super::Scratch(dir.clone());
        let root = dir.join("incremental");
        let stage = dir.join("stage");
        let dest = dir.join("queries");
        let meta = dir.join("libunit.rmeta");
        let rel = Path::new("unit-123/s-a-b-hash");
        let session = root.join(rel);
        fs::create_dir_all(&session).unwrap();
        let lock = fs::File::create_new(root.join("unit-123/s-a-b.lock")).unwrap();
        fs::write(&meta, "baseline").unwrap();
        for file in FILES {
            fs::write(session.join(file), "baseline").unwrap();
        }
        // Equal contents alone don't establish which saved queries to use.
        let attempt = || seed(&root, "unit", &meta, &stage, &dest);
        assert!(attempt().is_none());
        fs::remove_file(session.join("metadata.rmeta")).unwrap();
        fs::hard_link(&meta, session.join("metadata.rmeta")).unwrap();
        lock.lock().unwrap();
        assert!(attempt().is_none());
        lock.unlock().unwrap();
        fs::remove_file(session.join("work-products.bin")).unwrap();
        assert!(attempt().is_none());
        assert!(!dest.exists());
        fs::write(session.join("work-products.bin"), "baseline").unwrap();
        attempt().unwrap();
        for file in FILES {
            let copy = dest.join(rel).join(file);
            assert_eq!(fs::read(&copy).unwrap(), b"baseline");
            fs::write(copy, "trial").unwrap();
            assert_eq!(fs::read(session.join(file)).unwrap(), b"baseline");
        }
        assert!(attempt().is_none());
        assert_eq!(fs::read(&meta).unwrap(), b"baseline");
    }
}
