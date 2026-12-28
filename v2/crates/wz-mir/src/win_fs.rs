//! Windows NTFS/ReFS file identity and timestamp queries for cache invalidation.
//!
//! Extracts real `(volume_serial, file_index, mtime_ns, ctime_ns)` metadata via
//! `GetFileInformationByHandle` and `GetFileInformationByHandleEx(FileBasicInfo)`
//! so same-size / same-mtime overwrites and atomic rename-over replacements
//! always invalidate cached source and delta-ABI fingerprints on Windows.

use std::ffi::c_void;
use std::fs::{self, OpenOptions};
use std::io;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const FILE_READ_ATTRIBUTES: u32 = 0x0000_0080;
const FILE_SHARE_ALL: u32 = 0x0000_0007;
const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
const FILE_ATTRIBUTE_DEVICE: u32 = 0x0000_0040;
const FILE_BASIC_INFO_CLASS: i32 = 0;
/// 100-nanosecond ticks between 1601-01-01T00:00:00Z (Win32 FILETIME epoch) and 1970-01-01T00:00:00Z.
const FILETIME_UNIX_DIFF_100NS: i128 = 116_444_736_000_000_000;

/// Real NTFS/ReFS file identity and timestamp snapshot captured from a single Win32 handle.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WinFileIdentity {
    pub dev: u64,
    pub ino: u64,
    pub len: u64,
    pub mtime_ns: i128,
    pub ctime_ns: i128,
    pub modified: Option<SystemTime>,
    pub is_file: bool,
}

#[repr(C)]
#[derive(Default)]
struct WinFileTime {
    low: u32,
    high: u32,
}

#[repr(C)]
#[derive(Default)]
#[allow(dead_code)]
struct ByHandleFileInformation {
    file_attributes: u32,
    creation_time: WinFileTime,
    last_access_time: WinFileTime,
    last_write_time: WinFileTime,
    volume_serial_number: u32,
    file_size_high: u32,
    file_size_low: u32,
    number_of_links: u32,
    file_index_high: u32,
    file_index_low: u32,
}

#[repr(C)]
#[derive(Default)]
#[allow(dead_code)]
struct FileBasicInfo {
    creation_time: i64,
    last_access_time: i64,
    last_write_time: i64,
    change_time: i64,
    file_attributes: u32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetFileInformationByHandle(
        h_file: *mut c_void,
        lp_file_information: *mut ByHandleFileInformation,
    ) -> i32;
    fn GetFileInformationByHandleEx(
        h_file: *mut c_void,
        file_information_class: i32,
        lp_file_information: *mut c_void,
        dw_buffer_size: u32,
    ) -> i32;
}

#[inline]
fn filetime_to_unix_ns(ft: i64) -> i128 {
    (i128::from(ft) - FILETIME_UNIX_DIFF_100NS).saturating_mul(100)
}

#[inline]
fn unix_ns_to_system_time(unix_ns: i128) -> Option<SystemTime> {
    if unix_ns >= 0 {
        let secs = u64::try_from(unix_ns / 1_000_000_000).ok()?;
        let nanos = (unix_ns % 1_000_000_000) as u32;
        UNIX_EPOCH.checked_add(Duration::new(secs, nanos))
    } else {
        let abs = unix_ns.unsigned_abs();
        let secs = u64::try_from(abs / 1_000_000_000).ok()?;
        let nanos = (abs % 1_000_000_000) as u32;
        UNIX_EPOCH.checked_sub(Duration::new(secs, nanos))
    }
}

fn query_handle_identity(path: &Path) -> io::Result<WinFileIdentity> {
    let file = OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .share_mode(FILE_SHARE_ALL)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)?;
    let raw_handle = file.as_raw_handle().cast::<c_void>();

    let mut info = ByHandleFileInformation::default();
    // SAFETY: `raw_handle` is a valid live handle owned by `file`, and `info` is valid writable storage.
    if unsafe { GetFileInformationByHandle(raw_handle, &mut info) } == 0 {
        return Err(io::Error::last_os_error());
    }

    let mut basic = FileBasicInfo::default();
    // SAFETY: `raw_handle` is valid and `basic` matches Win32 `FILE_BASIC_INFO` for class `FileBasicInfo` (0).
    let got_basic = unsafe {
        GetFileInformationByHandleEx(
            raw_handle,
            FILE_BASIC_INFO_CLASS,
            (&mut basic as *mut FileBasicInfo).cast::<c_void>(),
            std::mem::size_of::<FileBasicInfo>() as u32,
        )
    } != 0;

    let write_ft = ((u64::from(info.last_write_time.high) << 32)
        | u64::from(info.last_write_time.low)) as i64;
    let mtime_ns = filetime_to_unix_ns(if got_basic {
        basic.last_write_time
    } else {
        write_ft
    });
    let ctime_ns = filetime_to_unix_ns(if got_basic {
        basic.change_time
    } else {
        write_ft
    });
    let dev = u64::from(info.volume_serial_number);
    let ino = (u64::from(info.file_index_high) << 32) | u64::from(info.file_index_low);
    let len = (u64::from(info.file_size_high) << 32) | u64::from(info.file_size_low);
    let is_file = (info.file_attributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_DEVICE)) == 0;

    Ok(WinFileIdentity {
        dev,
        ino,
        len,
        mtime_ns,
        ctime_ns,
        modified: unix_ns_to_system_time(mtime_ns),
        is_file,
    })
}

/// Queries real NTFS/ReFS `(dev, ino, len, mtime_ns, ctime_ns)` for `path` (following symlinks).
///
/// Falls back to `std::fs::metadata` only if the backing filesystem rejects
/// `GetFileInformationByHandle`, returning `None` if `path` does not exist or cannot be queried.
pub fn query_file_identity(path: &Path) -> Option<WinFileIdentity> {
    if let Ok(id) = query_handle_identity(path) {
        return Some(id);
    }
    let meta = fs::metadata(path).ok()?;
    let modified = meta.modified().ok();
    let mtime_ns = modified
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as i128);
    Some(WinFileIdentity {
        dev: 0,
        ino: 0,
        len: meta.len(),
        mtime_ns,
        ctime_ns: mtime_ns,
        modified,
        is_file: meta.is_file(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "wz_mir_win_fs_{tag}_{}_{}",
                std::process::id(),
                id
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn win32_ntfs_struct_layouts_match_abi() {
        assert_eq!(std::mem::size_of::<ByHandleFileInformation>(), 52);
        assert_eq!(std::mem::size_of::<FileBasicInfo>(), 40);
    }

    #[test]
    fn ntfs_identity_populates_real_dev_ino_and_distinguishes_dirs() {
        let tmp = TempDir::new("basic");
        let file_path = tmp.0.join("sample.rs");
        fs::write(&file_path, b"pub fn alpha() {}\n").unwrap();

        let id = query_file_identity(&file_path).expect("query file identity");
        assert!(id.is_file);
        assert_eq!(id.len, 18);
        assert_ne!(id.dev, 0, "NTFS volume serial number must be non-zero");
        assert_ne!(id.ino, 0, "NTFS file index must be non-zero");
        assert!(id.mtime_ns > 0);
        assert!(id.ctime_ns > 0);
        assert!(id.modified.is_some());

        let dir_id = query_file_identity(&tmp.0).expect("query dir identity");
        assert!(!dir_id.is_file);

        assert!(query_file_identity(&tmp.0.join("nonexistent.rs")).is_none());
    }

    #[test]
    fn ntfs_identity_detects_same_size_same_mtime_overwrite_and_rename() {
        let tmp = TempDir::new("same_size_mtime");
        let target = tmp.0.join("lib.rs");
        fs::write(&target, b"pub fn v() -> i32 { 111 }\n").unwrap();

        // Set a fixed older mtime so we can restore the exact same mtime after edits.
        let pinned_mtime = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        {
            let f = OpenOptions::new().write(true).open(&target).unwrap();
            f.set_modified(pinned_mtime).unwrap();
        }
        let fp_before = query_file_identity(&target).expect("before");

        // 1. In-place same-size overwrite with exact restored mtime: NTFS `ChangeTime` (`ctime_ns`) advances.
        std::thread::sleep(Duration::from_millis(30));
        fs::write(&target, b"pub fn v() -> i32 { 222 }\n").unwrap();
        {
            let f = OpenOptions::new().write(true).open(&target).unwrap();
            f.set_modified(pinned_mtime).unwrap();
        }
        let fp_inplace = query_file_identity(&target).expect("after inplace");
        assert_eq!(fp_inplace.len, fp_before.len);
        assert_eq!(fp_inplace.mtime_ns, fp_before.mtime_ns);
        assert_ne!(
            fp_inplace.ctime_ns, fp_before.ctime_ns,
            "NTFS ChangeTime (ctime_ns) must detect same-size/same-mtime in-place overwrite"
        );
        assert_ne!(fp_inplace, fp_before);

        // 2. Rename-over replacement with same size & restored mtime: NTFS `FileIndex` (`ino`) changes.
        let staging = tmp.0.join("lib.rs.tmp");
        fs::write(&staging, b"pub fn v() -> i32 { 333 }\n").unwrap();
        {
            let f = OpenOptions::new().write(true).open(&staging).unwrap();
            f.set_modified(pinned_mtime).unwrap();
        }
        fs::rename(&staging, &target).unwrap();
        let fp_renamed = query_file_identity(&target).expect("after rename");
        assert_eq!(fp_renamed.len, fp_inplace.len);
        assert_eq!(fp_renamed.mtime_ns, fp_inplace.mtime_ns);
        assert_ne!(
            fp_renamed.ino, fp_inplace.ino,
            "NTFS FileIndex (ino) must detect same-size/same-mtime rename-over replacement"
        );
        assert_ne!(fp_renamed, fp_inplace);
    }
}
