//! Cross-platform copy-on-write directory tree cloning and O(1) capability preflight:
//! - macOS APFS: kernel-recursive `clonefile(2)` with disjoint top-level parallelization
//! - Linux Btrfs/XFS: O(1) per-device `statfs`/single-probe memoization + recursive/parallel `FICLONE`
//! - Windows ReFS / Dev Drive: O(1) `FILE_SUPPORTS_BLOCK_REFCOUNTING` preflight (instant `Unsupported`
//!   on NTFS with zero walk) + recursive/parallel `FSCTL_DUPLICATE_EXTENTS_TO_FILE`

use std::io;
use std::path::Path;
#[cfg(any(target_os = "macos", target_os = "linux", windows))]
use std::path::PathBuf;
#[cfg(any(target_os = "macos", target_os = "linux", windows))]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(any(target_os = "macos", target_os = "linux", windows))]
use std::sync::Mutex;

#[cfg(any(target_os = "macos", target_os = "linux", windows))]
use crate::cow::reflink_or_fail;
use crate::cow::clones_switched_off;

#[cfg(any(target_os = "linux", windows))]
const PARALLEL_FILES_FROM_COUNT: usize = 16;
#[cfg(any(target_os = "linux", windows))]
const PARALLEL_FILES_THREADS_MAX: usize = 8;

/// O(1) preflight: true when the volume holding `src` (or its nearest existing ancestor)
/// supports copy-on-write directory cloning and `WHIZZLER_STORE_NO_CLONE` is off.
/// - macOS: true (APFS `clonefile(2)`).
/// - Linux: fast `statfs` rejection for ext2/3/4/tmpfs/ramfs + one-time `FICLONE` probe
///   memoized per device ID (true on Btrfs / reflink XFS, false in O(1) on ext4).
/// - Windows: single `GetVolumeInformationByHandleW` check for `FILE_SUPPORTS_BLOCK_REFCOUNTING`
///   (true on ReFS / Dev Drive, false in O(1) on NTFS/FAT).
pub(crate) fn supports_dir_cow(src: &Path) -> bool {
    if clones_switched_off() {
        return false;
    }
    #[cfg(target_os = "macos")]
    {
        let _ = src;
        true
    }
    #[cfg(target_os = "linux")]
    {
        linux_supports_dir_cow(src)
    }
    #[cfg(windows)]
    {
        win_supports_dir_cow(src)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        let _ = src;
        false
    }
}

/// O(1) preflight for cloning between `src` and `dst`: requires same volume/device and
/// filesystem CoW support.
pub(crate) fn supports_dir_cow_pair(src: &Path, dst: &Path) -> bool {
    if clones_switched_off() || crate::fsguard::straddles_devices(src, dst) {
        return false;
    }
    if supports_dir_cow(src) {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        supports_dir_cow(dst)
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[cfg(windows)]
fn win_supports_dir_cow(path: &Path) -> bool {
    let mut cursor = Some(path);
    while let Some(p) = cursor {
        let probe = if p.as_os_str().is_empty() { Path::new(".") } else { p };
        if let Some(supported) = crate::fsguard::win_path_supports_block_refcounting(probe) {
            return supported;
        }
        cursor = p.parent();
    }
    false
}

#[cfg(target_os = "linux")]
fn linux_statfs_known_non_cow(dir: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    const EXT4_SUPER_MAGIC: u64 = 0xEF53;
    const TMPFS_MAGIC: u64 = 0x0102_1994;
    const RAMFS_MAGIC: u64 = 0x8584_58F6;
    let Ok(c_path) = std::ffi::CString::new(dir.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: plain-old-data `libc::statfs`, zero-initialized and populated by kernel.
    let mut stat: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statfs(c_path.as_ptr(), &mut stat) } != 0 {
        return false;
    }
    matches!(stat.f_type as u64, EXT4_SUPER_MAGIC | TMPFS_MAGIC | RAMFS_MAGIC)
}

#[cfg(target_os = "linux")]
fn linux_supports_dir_cow(path: &Path) -> bool {
    use std::collections::HashMap;
    use std::io::Write;
    use std::os::unix::fs::MetadataExt;
    use std::sync::OnceLock;

    static MEMO: OnceLock<Mutex<HashMap<u64, bool>>> = OnceLock::new();
    let memo = MEMO.get_or_init(|| Mutex::new(HashMap::new()));

    let mut nearest_dir = None;
    let mut cursor = Some(path);
    while let Some(p) = cursor {
        let probe = if p.as_os_str().is_empty() { Path::new(".") } else { p };
        if let Ok(meta) = std::fs::metadata(probe)
            && meta.is_dir()
        {
            nearest_dir = Some((probe.to_path_buf(), meta.dev()));
            break;
        }
        cursor = p.parent();
    }
    let Some((dir, dev)) = nearest_dir else { return false };
    if let Ok(map) = memo.lock()
        && let Some(&cached) = map.get(&dev)
    {
        return cached;
    }
    if linux_statfs_known_non_cow(&dir) {
        if let Ok(mut map) = memo.lock() {
            map.insert(dev, false);
        }
        return false;
    }
    let pid = std::process::id();
    let probe_a = dir.join(format!(".wz~cow-a.{pid}.{}", crate::fsguard::next_seq()));
    let probe_b = dir.join(format!(".wz~cow-b.{pid}.{}", crate::fsguard::next_seq()));
    let probed = (|| -> Option<bool> {
        let mut f = crate::fsguard::mint_owner_file(&probe_a).ok()?;
        f.write_all(&[0u8; 4096]).ok()?;
        drop(f);
        match reflink_or_fail(&probe_a, &probe_b) {
            Ok(()) => Some(true),
            Err(e)
                if matches!(
                    e.raw_os_error(),
                    Some(libc::EOPNOTSUPP | libc::EINVAL | libc::ENOSYS | libc::EXDEV | libc::EPERM)
                ) =>
            {
                Some(false)
            }
            Err(_) => None,
        }
    })();
    let _ = std::fs::remove_file(&probe_a);
    let _ = std::fs::remove_file(&probe_b);
    if let Some(supported) = probed {
        if let Ok(mut map) = memo.lock() {
            map.insert(dev, supported);
        }
        supported
    } else {
        false
    }
}

/// Zero-cost copy-on-write directory tree clone (`clonefile(2)` on macOS APFS, recursive
/// `FICLONE` on Linux Btrfs/XFS, recursive `FSCTL_DUPLICATE_EXTENTS_TO_FILE` on Windows ReFS).
/// Never follows symlinks/reparse points; fails closed with `Unsupported` on ext4/NTFS
/// without leaving partial directories behind.
pub(crate) fn clone_dir_or_fail(src: &Path, dst: &Path) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        if clones_switched_off() {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "clones switched off"));
        }
        if !std::fs::symlink_metadata(src)?.is_dir() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "source is not a directory"));
        }
        reflink_or_fail(src, dst)
    }
    #[cfg(target_os = "linux")]
    {
        clone_tree_linux(src, dst, false)
    }
    #[cfg(windows)]
    {
        clone_tree_windows(src, dst, false)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        let _ = (src, dst);
        Err(io::Error::new(io::ErrorKind::Unsupported, "directory CoW cloning is not supported on this platform"))
    }
}

/// Parallel copy-on-write directory tree clone across macOS APFS, Linux Btrfs/XFS, and
/// Windows ReFS / Dev Drive. Never modifies or erases an already-existing `dst`.
pub(crate) fn clone_dir_parallel_or_fail(src: &Path, dst: &Path) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        clone_dir_parallel_macos(src, dst)
    }
    #[cfg(target_os = "linux")]
    {
        clone_tree_linux(src, dst, true)
    }
    #[cfg(windows)]
    {
        clone_tree_windows(src, dst, true)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        let _ = (src, dst);
        Err(io::Error::new(io::ErrorKind::Unsupported, "directory CoW cloning is not supported on this platform"))
    }
}

#[cfg(any(target_os = "linux", windows))]
fn clone_files_batch(files: &[(PathBuf, PathBuf)], parallel: bool) -> io::Result<()> {
    if !parallel || files.len() < PARALLEL_FILES_FROM_COUNT {
        for (src, dst) in files {
            reflink_or_fail(src, dst)?;
        }
        return Ok(());
    }
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let workers = files.len().min(PARALLEL_FILES_THREADS_MAX).min(cpus.max(1));
    if workers <= 1 {
        for (src, dst) in files {
            reflink_or_fail(src, dst)?;
        }
        return Ok(());
    }
    let cursor = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let first_err: Mutex<Option<io::Error>> = Mutex::new(None);
    let mut panicked = false;
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    while !failed.load(Ordering::Relaxed) {
                        let idx = cursor.fetch_add(1, Ordering::Relaxed);
                        let Some((src, dst)) = files.get(idx) else { break };
                        if let Err(err) = reflink_or_fail(src, dst) {
                            failed.store(true, Ordering::Relaxed);
                            if let Ok(mut slot) = first_err.lock()
                                && slot.is_none()
                            {
                                *slot = Some(err);
                            }
                            break;
                        }
                    }
                })
            })
            .collect();
        for handle in handles {
            if handle.join().is_err() {
                failed.store(true, Ordering::Relaxed);
                panicked = true;
            }
        }
    });
    if failed.load(Ordering::Relaxed) {
        let err = first_err.into_inner().ok().flatten().unwrap_or_else(|| {
            let msg = if panicked { "parallel CoW clone worker panicked" } else { "parallel CoW clone failed" };
            io::Error::other(msg)
        });
        return Err(err);
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn clone_tree_linux(src: &Path, dst: &Path, parallel: bool) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;

    if clones_switched_off() {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "clones switched off"));
    }
    let src_meta = std::fs::symlink_metadata(src)?;
    if src_meta.file_type().is_symlink() || !src_meta.is_dir() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "source is not a directory"));
    }
    if std::fs::symlink_metadata(dst).is_ok() {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, "destination already exists"));
    }
    if !supports_dir_cow_pair(src, dst) {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "filesystem does not support CoW directory cloning"));
    }

    let staging = crate::fsguard::scratch_twin(dst);
    let src_mode = src_meta.permissions().mode() & 0o7777;
    let mut dirs: Vec<(PathBuf, u32)> = Vec::new();
    let mut files: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut stack: Vec<(PathBuf, PathBuf)> = vec![(src.to_path_buf(), staging.clone())];
    while let Some((cur_src, cur_dst)) = stack.pop() {
        for entry in std::fs::read_dir(&cur_src)? {
            let entry = entry?;
            let child_src = entry.path();
            let meta = std::fs::symlink_metadata(&child_src)?;
            let ft = meta.file_type();
            if ft.is_symlink() || !(ft.is_dir() || ft.is_file()) {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "refusing symlink or special entry in CoW clone"));
            }
            let child_dst = cur_dst.join(entry.file_name());
            if ft.is_dir() {
                dirs.push((child_dst.clone(), meta.permissions().mode() & 0o7777));
                stack.push((child_src, child_dst));
            } else {
                files.push((child_src, child_dst));
            }
        }
    }

    crate::fsguard::mint_owner_dir(&staging)?;
    let run = (|| -> io::Result<()> {
        for (dir, _) in &dirs {
            crate::fsguard::mint_owner_dir(dir)?;
        }
        clone_files_batch(&files, parallel)?;
        for (dir, mode) in dirs.iter().rev() {
            crate::fsguard::chmod_path(dir, *mode)?;
        }
        crate::fsguard::chmod_path(&staging, src_mode)?;
        crate::sickbay::shift_into_ward(&staging, dst)
    })();
    if let Err(err) = run {
        let _ = crate::fsguard::chmod_path(&staging, 0o700);
        for (dir, _) in &dirs {
            let _ = crate::fsguard::chmod_path(dir, 0o700);
        }
        let _ = crate::fsguard::erase_path(&staging);
        if matches!(err.raw_os_error(), Some(libc::EOPNOTSUPP | libc::EINVAL | libc::ENOSYS | libc::EXDEV)) {
            return Err(io::Error::new(io::ErrorKind::Unsupported, err));
        }
        return Err(err);
    }
    Ok(())
}

#[cfg(windows)]
fn clone_tree_windows(src: &Path, dst: &Path, parallel: bool) -> io::Result<()> {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;

    if clones_switched_off() {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "clones switched off"));
    }
    let src_meta = std::fs::symlink_metadata(src)?;
    if src_meta.file_type().is_symlink()
        || (src_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
        || !src_meta.is_dir()
    {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "source is not a directory"));
    }
    if std::fs::symlink_metadata(dst).is_ok() {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, "destination already exists"));
    }
    if crate::fsguard::win_path_supports_block_refcounting(src) != Some(true) {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "volume does not support block cloning"));
    }
    if crate::fsguard::straddles_devices(src, dst) {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "cross-device directory clone"));
    }

    let staging = crate::fsguard::scratch_twin(dst);
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut files: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut stack: Vec<(PathBuf, PathBuf)> = vec![(src.to_path_buf(), staging.clone())];
    while let Some((cur_src, cur_dst)) = stack.pop() {
        for entry in std::fs::read_dir(&cur_src)? {
            let entry = entry?;
            let child_src = entry.path();
            let meta = std::fs::symlink_metadata(&child_src)?;
            let ft = meta.file_type();
            if ft.is_symlink()
                || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
                || !(ft.is_dir() || ft.is_file())
            {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "refusing symlink or reparse entry in CoW clone"));
            }
            let child_dst = cur_dst.join(entry.file_name());
            if ft.is_dir() {
                dirs.push(child_dst.clone());
                stack.push((child_src, child_dst));
            } else {
                files.push((child_src, child_dst));
            }
        }
    }

    std::fs::create_dir(&staging)?;
    let run = (|| -> io::Result<()> {
        for dir in &dirs {
            std::fs::create_dir(dir)?;
        }
        clone_files_batch(&files, parallel)?;
        crate::sickbay::shift_into_ward(&staging, dst)
    })();
    if let Err(err) = run {
        let _ = crate::fsguard::erase_path(&staging);
        return Err(err);
    }
    Ok(())
}

#[cfg(target_os = "macos")]
enum CloneDirPlan {
    Sequential,
    Parallel {
        src_mode: u32,
        tasks: Vec<(PathBuf, PathBuf)>,
    },
}

#[cfg(target_os = "macos")]
fn plan_clone_dir_tasks(src: &Path, src_meta: &std::fs::Metadata, staging: &Path) -> io::Result<CloneDirPlan> {
    use std::os::unix::fs::PermissionsExt;

    let src_mode = src_meta.permissions().mode() & 0o7777;
    let mut top_dirs = 0usize;
    let mut tasks: Vec<(PathBuf, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let path = entry.path();
        let meta = std::fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() || !(meta.is_dir() || meta.is_file()) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "refusing symlink or special entry in snapshot"));
        }
        if meta.is_dir() {
            top_dirs += 1;
        }
        tasks.push((path, staging.join(entry.file_name())));
    }
    // Fanning out hundreds of sibling entries inside one directory (`build/*` or
    // `deps/*`) contends on APFS's parent-directory vnode lock (3x-4x slower than
    // a single recursive `clonefile(2)`). Only parallelize disjoint top-level trees.
    if tasks.len() < 3 || top_dirs < 2 {
        return Ok(CloneDirPlan::Sequential);
    }
    tasks.sort_by(|a, b| a.1.cmp(&b.1));
    Ok(CloneDirPlan::Parallel { src_mode, tasks })
}

#[cfg(target_os = "macos")]
fn clone_dir_parallel_macos(src: &Path, dst: &Path) -> io::Result<()> {
    use std::os::unix::fs::DirBuilderExt;

    if clones_switched_off() {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "clones switched off"));
    }
    let src_meta = std::fs::symlink_metadata(src)?;
    if !src_meta.is_dir() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "source is not a directory"));
    }
    if std::fs::symlink_metadata(dst).is_ok() {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, "destination already exists"));
    }
    let staging = crate::fsguard::scratch_twin(dst);
    let (src_mode, tasks) = match plan_clone_dir_tasks(src, &src_meta, &staging)? {
        CloneDirPlan::Sequential => return reflink_or_fail(src, dst),
        CloneDirPlan::Parallel { src_mode, tasks } => (src_mode, tasks),
    };

    let mut builder = std::fs::DirBuilder::new();
    builder.mode(0o700);
    builder.create(&staging)?;

    let run = (|| -> io::Result<()> {
        crate::fsguard::chmod_path(&staging, 0o700)?;
        let clone_one = |task_src: &Path, task_dst: &Path| -> io::Result<()> { reflink_or_fail(task_src, task_dst) };
        let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let workers = tasks.len().min(4).min(cpus.max(1));
        if workers <= 1 {
            for (task_src, task_dst) in &tasks {
                clone_one(task_src, task_dst)?;
            }
        } else {
            let cursor = AtomicUsize::new(0);
            let failed = AtomicBool::new(false);
            let first_err: Mutex<Option<io::Error>> = Mutex::new(None);
            let mut panicked = false;
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        scope.spawn(|| {
                            while !failed.load(Ordering::Relaxed) {
                                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                                let Some((task_src, task_dst)) = tasks.get(idx) else {
                                    break;
                                };
                                if let Err(err) = clone_one(task_src, task_dst) {
                                    failed.store(true, Ordering::Relaxed);
                                    if let Ok(mut slot) = first_err.lock()
                                        && slot.is_none()
                                    {
                                        *slot = Some(err);
                                    }
                                    break;
                                }
                            }
                        })
                    })
                    .collect();
                for handle in handles {
                    if handle.join().is_err() {
                        failed.store(true, Ordering::Relaxed);
                        panicked = true;
                    }
                }
            });
            if failed.load(Ordering::Relaxed) {
                let err = first_err.into_inner().ok().flatten().unwrap_or_else(|| {
                    let msg = if panicked {
                        "parallel snapshot clone worker panicked"
                    } else {
                        "parallel snapshot clone failed"
                    };
                    io::Error::other(msg)
                });
                return Err(err);
            }
        }
        crate::fsguard::chmod_path(&staging, src_mode)?;
        crate::sickbay::shift_into_ward(&staging, dst)
    })();
    if run.is_err() {
        let _ = crate::fsguard::chmod_path(&staging, 0o700);
        let _ = crate::fsguard::erase_path(&staging);
    }
    run
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::scratch_dir;

    #[test]
    fn cow_dir_clone_fails_closed_without_partial_leftovers_when_unsupported_or_disabled() {
        let dir = scratch_dir("cow-dir-clean");
        let src = dir.join("src");
        std::fs::create_dir_all(src.join("sub")).unwrap();
        std::fs::write(src.join("a.bin"), b"payload-a").unwrap();
        std::fs::write(src.join("sub/b.bin"), b"payload-b").unwrap();

        // With `WHIZZLER_STORE_NO_CLONE=1`, both sequential and parallel return `Unsupported`
        // and leave neither `dst` nor any `.wz~` staging directory behind.
        let _no_clone = crate::testkit::EnvGuard::set(crate::cow::ENV_STORE_NO_CLONE, Some("1"));
        assert!(!supports_dir_cow(&src));
        let dst = dir.join("dst-off");
        assert_eq!(clone_dir_or_fail(&src, &dst).unwrap_err().kind(), io::ErrorKind::Unsupported);
        assert_eq!(clone_dir_parallel_or_fail(&src, &dst).unwrap_err().kind(), io::ErrorKind::Unsupported);
        assert!(!dst.exists());
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with(".wz~"))
            .collect();
        assert!(leftovers.is_empty(), "must leave zero staging leftovers: {leftovers:?}");
        drop(_no_clone);

        // Live check on host filesystem: succeeds cleanly on APFS/Btrfs/XFS/ReFS, or returns
        // `Unsupported` cleanly with zero partial `dst`/staging on NTFS/ext4.
        let live_dst = dir.join("dst-live");
        match clone_dir_or_fail(&src, &live_dst) {
            Ok(()) => {
                assert_eq!(std::fs::read(live_dst.join("a.bin")).unwrap(), b"payload-a");
                assert_eq!(std::fs::read(live_dst.join("sub/b.bin")).unwrap(), b"payload-b");
                assert_eq!(clone_dir_or_fail(&src, &live_dst).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
                let par_dst = dir.join("dst-par");
                clone_dir_parallel_or_fail(&src, &par_dst).unwrap();
                assert_eq!(std::fs::read(par_dst.join("sub/b.bin")).unwrap(), b"payload-b");
            }
            Err(err) => {
                assert_eq!(err.kind(), io::ErrorKind::Unsupported, "unexpected error: {err}");
                assert!(!live_dst.exists(), "unsupported clone must not leave partial dst");
                let par_dst = dir.join("dst-par");
                assert_eq!(clone_dir_parallel_or_fail(&src, &par_dst).unwrap_err().kind(), io::ErrorKind::Unsupported);
                assert!(!par_dst.exists());
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cow_parallel_clone_avoids_single_subdir_fanout_and_parallelizes_disjoint_top_dirs() {
        if clones_switched_off() {
            return;
        }
        use std::os::unix::fs::PermissionsExt;

        let dir = scratch_dir("cow-top-dir-plan");
        let src = dir.join("release");
        std::fs::create_dir_all(src.join("build")).unwrap();
        std::fs::write(src.join("bat"), b"\x7fELFbat").unwrap();
        crate::fsguard::chmod_path(&src.join("bat"), 0o755).unwrap();
        for i in 0..4 {
            let crate_dir = src.join(format!("build/pkg-{i}"));
            std::fs::create_dir_all(&crate_dir).unwrap();
            std::fs::write(crate_dir.join("out.rs"), format!("const V: usize = {i};")).unwrap();
        }
        let staging = dir.join("staging-check");
        let src_meta = std::fs::symlink_metadata(&src).unwrap();
        assert!(matches!(plan_clone_dir_tasks(&src, &src_meta, &staging).unwrap(), CloneDirPlan::Sequential));

        let seq_dst = dir.join("seq");
        clone_dir_parallel_or_fail(&src, &seq_dst).expect("single recursive clone");
        assert_eq!(std::fs::read(seq_dst.join("bat")).unwrap(), b"\x7fELFbat");
        for i in 0..4 {
            assert_eq!(
                std::fs::read(seq_dst.join(format!("build/pkg-{i}/out.rs"))).unwrap(),
                format!("const V: usize = {i};").as_bytes()
            );
        }

        let multi = dir.join("multi");
        std::fs::create_dir_all(multi.join("deps")).unwrap();
        std::fs::create_dir_all(multi.join("build")).unwrap();
        std::fs::write(multi.join("app"), b"bin").unwrap();
        std::fs::write(multi.join("deps/liba.rlib"), b"rlib").unwrap();
        std::fs::write(multi.join("build/out.rs"), b"out").unwrap();
        crate::fsguard::chmod_path(&multi, 0o555).unwrap();

        let multi_meta = std::fs::symlink_metadata(&multi).unwrap();
        match plan_clone_dir_tasks(&multi, &multi_meta, &staging).expect("multi plan") {
            CloneDirPlan::Parallel { src_mode, tasks } => {
                assert_eq!(src_mode, 0o555);
                assert_eq!(tasks.len(), 3, "only top-level entries are scheduled");
            }
            CloneDirPlan::Sequential => panic!("3-entry multi-subdir snapshot must parallelize top-level trees"),
        }
        let multi_dst = dir.join("multi-dst");
        clone_dir_parallel_or_fail(&multi, &multi_dst).expect("parallel top-level clone");
        assert_eq!(std::fs::symlink_metadata(&multi_dst).unwrap().permissions().mode() & 0o777, 0o555);
        assert_eq!(std::fs::read(multi_dst.join("deps/liba.rlib")).unwrap(), b"rlib");
        assert_eq!(std::fs::read(multi_dst.join("build/out.rs")).unwrap(), b"out");
        crate::fsguard::chmod_path(&multi, 0o755).unwrap();
        crate::fsguard::chmod_path(&multi_dst, 0o755).unwrap();

        std::os::unix::fs::symlink(multi.join("app"), multi.join("evil-link")).unwrap();
        let bad_dst = dir.join("bad-dst");
        assert!(clone_dir_parallel_or_fail(&multi, &bad_dst).is_err());
        assert!(!bad_dst.exists());
    }
}
