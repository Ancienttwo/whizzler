//! Platform abstraction for pure-Rust Git index verification (`cast/index.rs`) across
//! Unix (macOS/Linux `MetadataExt`/`OsStrExt`) and Windows (NTFS `InodeStamp`/UTF-8 paths).

use std::ffi::OsStr;
use std::fs::{File, Metadata};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use super::index::{StagedRow, MODE_EXEC, MODE_GITLINK, MODE_LINK};
use crate::fsguard::{regular_stamp_of_file, stamp_has_quiesced, InodeStamp};

/// Platform-normalized stat snapshot of one working-tree entry.
pub(super) struct EntryStat {
    pub stamp: InodeStamp,
    pub is_file: bool,
    pub is_dir: bool,
    pub is_symlink: bool,
    #[cfg(unix)]
    pub meta: Metadata,
}

/// Inspects `path` without following a final symlink/reparse point.
pub(super) fn stat_entry(path: &Path) -> Option<EntryStat> {
    #[cfg(unix)]
    {
        let meta = std::fs::symlink_metadata(path).ok()?;
        let ft = meta.file_type();
        Some(EntryStat {
            stamp: InodeStamp::of(&meta),
            is_file: ft.is_file(),
            is_dir: ft.is_dir(),
            is_symlink: ft.is_symlink(),
            meta,
        })
    }
    #[cfg(windows)]
    {
        let (stamp, is_file, is_dir, is_reparse) = crate::fsguard::win_stamp_and_kind(path).ok()?;
        if stamp.dev == 0 && stamp.ino == 0 {
            return None;
        }
        Some(EntryStat { stamp, is_file, is_dir, is_symlink: is_reparse })
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        None
    }
}

/// True when `stat` matches the Git index entry's file type (and exec bit on Unix).
pub(super) fn kind_matches_stat(mode: u32, stat: &EntryStat) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        match mode {
            MODE_LINK => stat.is_symlink,
            MODE_GITLINK => stat.is_dir,
            MODE_EXEC => stat.is_file && stat.meta.mode() & 0o100 != 0,
            _ => stat.is_file && stat.meta.mode() & 0o100 == 0,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = MODE_EXEC;
        match mode {
            // Fail closed on tracked symlinks off Unix (`core.symlinks` may be false or true).
            MODE_LINK => false,
            MODE_GITLINK => stat.is_dir,
            // NTFS has no POSIX exec bit (`core.filemode = false`).
            _ => stat.is_file,
        }
    }
}

/// True when the OS stat matches Git's racy-safe index stat cache (Unix only).
/// On Windows, Git writes `ino = 0` and CreationTime instead of NTFS ChangeTime, and
/// `core.autocrlf` can transform line endings, so we verify via the depot's real-NTFS
/// `InodeStamp` `.blobs` sidecar or blob hashing instead.
pub(super) fn entry_stat_matches_stat(stat: &EntryStat, entry: &StagedRow<'_>, index_mtime: i64) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let meta = &stat.meta;
        meta.ctime() as u32 == entry.ctime_s
            && meta.ctime_nsec() as u32 == entry.ctime_ns
            && meta.mtime() as u32 == entry.mtime_s
            && meta.mtime_nsec() as u32 == entry.mtime_ns
            && meta.ino() as u32 == entry.ino
            && meta.uid() == entry.uid
            && meta.gid() == entry.gid
            && meta.len() as u32 == entry.size
            && meta.mtime() < index_mtime
    }
    #[cfg(not(unix))]
    {
        let _ = (stat, entry, index_mtime);
        false
    }
}

/// True when both `mtime` and `ctime` of `stamp` have quiesced before `now`.
/// Uses `fsguard::fine_guard()` whenever `subsec != 0` on macOS, Linux, and Windows,
/// keeping the 2-second guard only for coarse whole-second timestamps (`subsec == 0`).
pub(super) fn stamp_is_quiesced(stamp: InodeStamp, now: SystemTime) -> bool {
    stamp_has_quiesced(stamp, now)
}

pub(super) fn file_stamp(file: &File, meta: &Metadata) -> Option<InodeStamp> {
    regular_stamp_of_file(file, meta)
}

pub(super) fn file_stamp_after(file: &File) -> Option<InodeStamp> {
    let meta = file.metadata().ok()?;
    regular_stamp_of_file(file, &meta)
}

pub(super) fn stamp_mtime_secs(stamp: InodeStamp) -> i64 {
    stamp.mtime_ns.div_euclid(1_000_000_000) as i64
}

pub(super) fn join_index_name(top: &Path, name: &[u8]) -> Option<PathBuf> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Some(top.join(OsStr::from_bytes(name)))
    }
    #[cfg(not(unix))]
    {
        std::str::from_utf8(name).ok().map(|s| top.join(s))
    }
}

pub(super) fn os_name_bytes(name: &OsStr) -> Option<&[u8]> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Some(name.as_bytes())
    }
    #[cfg(not(unix))]
    {
        name.to_str().map(str::as_bytes)
    }
}

pub(super) fn push_index_component(dir_buf: &mut PathBuf, name_bytes: &[u8]) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        dir_buf.push(OsStr::from_bytes(name_bytes));
        true
    }
    #[cfg(not(unix))]
    {
        if let Ok(s) = std::str::from_utf8(name_bytes) {
            dir_buf.push(s);
            true
        } else {
            false
        }
    }
}

pub(super) fn read_link_target_bytes(path: &Path) -> Option<Vec<u8>> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        std::fs::read_link(path).ok().map(|t| t.as_os_str().as_bytes().to_vec())
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

pub(super) fn meta_mtime_ns(meta: &Metadata) -> Option<i128> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Some(i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec()))
    }
    #[cfg(not(unix))]
    {
        meta.modified().ok().and_then(super::system_time_to_ns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, UNIX_EPOCH};

    #[test]
    fn quiescence_uses_fine_guard_for_subsecond_and_2s_for_coarse_timestamps() {
        let base_secs = 1_700_000_000u64;
        let fine_ns = i128::from(base_secs) * 1_000_000_000 + 123_456_789;
        let fine_stamp = InodeStamp { dev: 1, ino: 2, len: 10, mtime_ns: fine_ns, ctime_ns: fine_ns };
        let fine_time = UNIX_EPOCH + Duration::new(base_secs, 123_456_789);
        let fine_guard = crate::fsguard::fine_guard();

        assert!(!stamp_is_quiesced(fine_stamp, fine_time), "timestamp equal to now is not quiesced");
        assert!(!stamp_is_quiesced(fine_stamp, fine_time + fine_guard), "at exact fine_guard boundary is not quiesced");
        assert!(
            stamp_is_quiesced(fine_stamp, fine_time + fine_guard + Duration::from_millis(1)),
            "sub-second timestamp must quiesce right after fine_guard (never waiting 2s)"
        );

        let coarse_ns = i128::from(base_secs) * 1_000_000_000;
        let coarse_stamp = InodeStamp { dev: 1, ino: 2, len: 10, mtime_ns: coarse_ns, ctime_ns: coarse_ns };
        let coarse_time = UNIX_EPOCH + Duration::from_secs(base_secs);
        assert!(
            !stamp_is_quiesced(coarse_stamp, coarse_time + Duration::from_millis(1_500)),
            "coarse whole-second timestamp must still wait full 2s"
        );
        assert!(
            stamp_is_quiesced(coarse_stamp, coarse_time + Duration::from_millis(2_001)),
            "coarse whole-second timestamp quiesces strictly after 2s"
        );

        // Mixed: coarse mtime + fine ctime must still wait 2s for the coarse component.
        let mixed = InodeStamp { dev: 1, ino: 2, len: 10, mtime_ns: coarse_ns, ctime_ns: fine_ns };
        assert!(!stamp_is_quiesced(mixed, coarse_time + Duration::from_millis(1_500)));
        assert!(stamp_is_quiesced(mixed, coarse_time + Duration::from_millis(2_500)));
    }

    #[test]
    fn pure_rust_index_check_caches_and_detects_edits_cross_platform() {
        let top = crate::testkit::scratch_dir("index-xplat");
        let depot_base = crate::testkit::scratch_dir("index-xplat-depot");
        std::fs::create_dir_all(top.join("src")).unwrap();
        std::fs::write(top.join("src/lib.rs"), b"pub fn hi() {}\n").unwrap();
        super::super::fixture::git(&top, &["init", "-q"]);
        super::super::fixture::git(&top, &["config", "core.autocrlf", "false"]);
        super::super::fixture::git(&top, &["add", "-A"]);
        super::super::fixture::git(&top, &["commit", "-q", "-m", "init"]);

        let place = super::super::gitdir::discover(&top).expect("discover git");
        let head = super::super::gitdir::read_head(&place).expect("read head");
        let tree = super::super::gitdir::tree_of(&top, &head).expect("tree");
        let yard = top.join("target");

        // Verify raw index decode directly too.
        let raw = std::fs::read(place.git_dir.join("index")).unwrap();
        let format = super::super::gitdir::object_format(&place);
        let decoded = super::super::index::decode_git_index(&raw, format).expect("decode index");
        assert_eq!(decoded.len(), 1);

        // Wait past fine_guard so NTFS/Linux/macOS timestamps quiesce.
        std::thread::sleep(Duration::from_millis(50));
        let first = super::super::index::check_index_cached(&depot_base, &place, &yard, &tree, false);
        assert!(matches!(first.verdict, super::super::index::IndexVerdict::Clean { .. }), "{first:?}");
        assert!(first.max_tracked_mtime_ns.is_some());

        // Second check hits both `.idx` and `.blobs` sidecars with 0 hashes.
        let second = super::super::index::check_index_cached(&depot_base, &place, &yard, &tree, false);
        assert_eq!(second.verdict, super::super::index::IndexVerdict::Clean { hashed: 0 });

        // Prepopulate runs cleanly and leaves cache valid.
        super::super::index::prepopulate_blob_cache(&depot_base, &place, SystemTime::now() + Duration::from_secs(5));
        assert!(matches!(
            super::super::index::check_index(&place, &yard, &tree),
            super::super::index::IndexVerdict::Clean { .. }
        ));

        // Same-size edit is immediately detected (returns Unknown -> git status).
        std::fs::write(top.join("src/lib.rs"), b"pub fn lo() {}\n").unwrap();
        let dirty = super::super::index::check_index_cached(&depot_base, &place, &yard, &tree, false);
        assert_eq!(dirty.verdict, super::super::index::IndexVerdict::Unknown);
    }
}
