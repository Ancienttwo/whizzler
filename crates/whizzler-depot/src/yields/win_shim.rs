//! Windows build-script shim installer: moves `build-script-build.exe` aside to
//! `<stem>.wz-inner.exe`, places `whizzler.exe` at the original path via same-volume
//! hard-link (falling back to CoW clone or byte copy across volumes, requiring zero
//! admin or symlink privileges), and writes the `<exe>.wz-shim` sidecar with the
//! installed shim's NTFS [`InodeStamp`] for fail-closed verification.

use std::io;
use std::path::{Path, PathBuf};

use super::shim::SYMLINK_SHIM_HEADER;
use super::ShimOutcome;
use crate::cow::duplicate_into;
use crate::fsguard::{
    replace_file_moving_locked_aside, set_mtime_unfollowed, swap_in_owner_note, InodeStamp,
};

/// Strips the Windows local-drive `\\?\` verbatim prefix when the resulting path fits
/// comfortably below legacy `MAX_PATH`, leaving `\\?\UNC\` and long paths untouched.
pub(super) fn strip_short_verbatim(path: PathBuf) -> PathBuf {
    if let Some(text) = path.to_str()
        && !text.starts_with(r"\\?\UNC\")
        && let Some(stripped) = text.strip_prefix(r"\\?\")
        && stripped.len() < 248
    {
        return PathBuf::from(stripped);
    }
    path
}

/// Installs the Windows PE build-script shim with atomic rollback on any failure.
pub(super) fn install_win_shim(
    exe: &Path,
    inner: &Path,
    sidecar: &Path,
    real: &str,
    root: &str,
    self_exe: &Path,
) -> ShimOutcome {
    let inner_mtime = std::fs::symlink_metadata(exe).ok().and_then(|m| m.modified().ok());
    if replace_file_moving_locked_aside(exe, inner).is_err() {
        return ShimOutcome::Skipped("cannot rename the build script aside");
    }
    let ok = (|| -> io::Result<()> {
        let _ = std::fs::remove_file(sidecar);
        let copied = if std::fs::hard_link(self_exe, exe).is_ok() {
            false
        } else {
            let _ = std::fs::remove_file(exe);
            if duplicate_into(self_exe, exe).is_err() {
                std::fs::copy(self_exe, exe)?;
            }
            true
        };
        if copied && let Some(mtime) = inner_mtime {
            // Only stamp a private copy; never mutate `self_exe`'s shared mtime.
            let _ = set_mtime_unfollowed(exe, mtime);
        }
        let stamp = InodeStamp::at(exe)?;
        if stamp.dev == 0 && stamp.ino == 0 {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "missing NTFS file identity"));
        }
        let meta_text = format!(
            "{SYMLINK_SHIM_HEADER}\n{real}\n{root}\nshim {} {} {} {} {}\n",
            stamp.dev, stamp.ino, stamp.len, stamp.mtime_ns, stamp.ctime_ns
        );
        swap_in_owner_note(sidecar, meta_text.as_bytes())?;
        Ok(())
    })();
    match ok {
        Ok(()) => ShimOutcome::Wrapped,
        Err(_) => {
            let _ = std::fs::remove_file(exe);
            let _ = std::fs::remove_file(sidecar);
            let _ = replace_file_moving_locked_aside(inner, exe);
            ShimOutcome::Skipped("cannot write the shim")
        }
    }
}
