//! Windows OS helpers for `whizzlerd-v2`: inheritable-write capture pipes and
//! directory-replacing incremental session finalization.

use core::ffi::c_void;
use std::io;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::Path;

const HANDLE_FLAG_INHERIT: u32 = 0x0000_0001;

#[repr(C)]
#[allow(dead_code)]
struct SecurityAttributes {
    n_length: u32,
    lp_security_descriptor: *mut c_void,
    b_inherit_handle: i32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreatePipe(
        h_read_pipe: *mut *mut c_void,
        h_write_pipe: *mut *mut c_void,
        lp_pipe_attributes: *const SecurityAttributes,
        n_size: u32,
    ) -> i32;
    fn SetHandleInformation(h_object: *mut c_void, dw_mask: u32, dw_flags: u32) -> i32;
}

/// Creates an anonymous Windows pipe whose **write** end is inheritable (so child
/// processes spawned with `Stdio::inherit()` keep valid stdout/stderr handles) while
/// explicitly clearing `HANDLE_FLAG_INHERIT` on the **read** end so children never
/// keep the pipe reader open.
pub(super) fn create_inheritable_write_pipe(
    buffer_bytes: u32,
) -> io::Result<(OwnedHandle, OwnedHandle)> {
    let sa = SecurityAttributes {
        n_length: std::mem::size_of::<SecurityAttributes>() as u32,
        lp_security_descriptor: std::ptr::null_mut(),
        b_inherit_handle: 1,
    };
    let mut read_raw: *mut c_void = std::ptr::null_mut();
    let mut write_raw: *mut c_void = std::ptr::null_mut();
    // SAFETY: `read_raw`, `write_raw`, and `sa` are valid stack objects with `sa.n_length` initialized.
    let ok = unsafe { CreatePipe(&mut read_raw, &mut write_raw, &sa, buffer_bytes) };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    let invalid = std::ptr::without_provenance_mut(usize::MAX);
    if read_raw.is_null()
        || read_raw == invalid
        || write_raw.is_null()
        || write_raw == invalid
    {
        return Err(io::Error::other(
            "CreatePipe succeeded but returned an invalid handle",
        ));
    }
    // Wrap immediately so both handles close automatically if `SetHandleInformation` fails.
    // SAFETY: `CreatePipe` succeeded and returned two distinct newly-owned handles.
    let (read_handle, write_handle) = unsafe {
        (
            OwnedHandle::from_raw_handle(read_raw),
            OwnedHandle::from_raw_handle(write_raw),
        )
    };
    // SAFETY: `read_handle` is a valid open pipe handle owned by this function.
    if unsafe { SetHandleInformation(read_handle.as_raw_handle(), HANDLE_FLAG_INHERIT, 0) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((read_handle, write_handle))
}

/// Renames `src` directory onto `dst` on Windows, removing any pre-existing stale
/// `dst` directory first so `MoveFileExW` does not fail with `ERROR_ACCESS_DENIED`.
pub(super) fn rename_dir_replacing(src: &Path, dst: &Path) -> io::Result<()> {
    if dst.exists() {
        let _ = std::fs::remove_dir_all(dst);
    }
    std::fs::rename(src, dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetHandleInformation(h_object: *mut c_void, lpdw_flags: *mut u32) -> i32;
    }

    #[test]
    fn security_attributes_layout_matches_win32_abi() {
        let expected = if cfg!(target_pointer_width = "64") { 24 } else { 12 };
        assert_eq!(std::mem::size_of::<SecurityAttributes>(), expected);
    }

    #[test]
    fn create_inheritable_write_pipe_sets_inherit_only_on_write_end() {
        let (read_h, write_h) = create_inheritable_write_pipe(64 * 1024).expect("create pipe");
        let mut read_flags: u32 = 0;
        let mut write_flags: u32 = 0;
        // SAFETY: both handles are valid open pipe ends.
        assert_ne!(
            unsafe { GetHandleInformation(read_h.as_raw_handle(), &mut read_flags) },
            0
        );
        assert_ne!(
            unsafe { GetHandleInformation(write_h.as_raw_handle(), &mut write_flags) },
            0
        );
        assert_eq!(
            read_flags & HANDLE_FLAG_INHERIT,
            0,
            "read end must not be inheritable"
        );
        assert_ne!(
            write_flags & HANDLE_FLAG_INHERIT,
            0,
            "write end must be inheritable for child processes with Stdio::inherit()"
        );
    }

    #[test]
    fn rename_dir_replacing_replaces_existing_finalized_dir() {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "wz_win_os_rename_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&root);
        let working: PathBuf = root.join("s-working");
        let finalized: PathBuf = root.join("s-final");
        std::fs::create_dir_all(&working).unwrap();
        std::fs::create_dir_all(&finalized).unwrap();
        std::fs::write(working.join("dep-graph.bin"), b"new-graph").unwrap();
        std::fs::write(finalized.join("dep-graph.bin"), b"stale-graph").unwrap();

        rename_dir_replacing(&working, &finalized).expect("rename over existing dir");
        assert!(!working.exists());
        assert_eq!(
            std::fs::read(finalized.join("dep-graph.bin")).unwrap(),
            b"new-graph"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
