//! Part of the generated host. Resolve only exports from this exact image.

use std::collections::BTreeSet;
use std::ffi::{CStr, CString, c_char, c_void};

#[cfg(target_os = "linux")]
#[repr(C)]
struct DlInfo {
    filename: *const c_char,
    base: *mut c_void,
    symbol: *const c_char,
    address: *mut c_void,
}

#[cfg_attr(target_os = "linux", link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(path: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(image: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    #[cfg(target_os = "linux")]
    fn dladdr(address: *const c_void, info: *mut DlInfo) -> i32;
}

fn loader_error() {
    // Inspect this thread's most recent loader failure before another call.
    let error = unsafe { dlerror() };
    if !error.is_null() {
        let detail = unsafe { CStr::from_ptr(error) }.to_string_lossy();
        eprintln!("native library failed to load ({detail})");
    }
}

// Handles deliberately survive process lifetime, including rejected images.
// An outstanding future, waker or destructor can still refer to native code.
pub(super) struct Image {
    handle: *mut c_void,
    #[cfg(target_os = "linux")]
    path: CString,
}

impl Image {
    pub(super) fn open(file: String) -> Option<Self> {
        let path = CString::new(file).ok()?;
        // NOW | LOCAL, plus FIRST on Darwin to exclude dependency exports.
        let flags = if cfg!(target_os = "macos") { 0x106 } else { 2 };
        let handle = unsafe { dlopen(path.as_ptr(), flags) };
        if handle.is_null() {
            loader_error();
            return None;
        }
        Some(Self {
            handle,
            #[cfg(target_os = "linux")]
            path,
        })
    }

    pub(super) fn symbol(&self, name: String) -> Option<*mut c_void> {
        let name = CString::new(name).ok()?;
        let ptr = unsafe { dlsym(self.handle, name.as_ptr()) };
        if ptr.is_null() {
            loader_error();
            return None;
        }
        // Linux dlsym also searches dependencies. The driver opens a fresh
        // absolute path per revision and keeps it until the acknowledgement.
        #[cfg(target_os = "linux")]
        {
            let mut info = std::mem::MaybeUninit::uninit();
            if unsafe { dladdr(ptr, info.as_mut_ptr()) } == 0 {
                return None;
            }
            // SAFETY: dladdr succeeded, and the image stays loaded.
            let file = unsafe { info.assume_init() }.filename;
            if file.is_null() || unsafe { CStr::from_ptr(file) } != self.path.as_c_str() {
                eprintln!("native symbol came from a different library");
                return None;
            }
        }
        Some(ptr)
    }
}

// Validate a complete request before opening its first library. Only an
// explicit empty list is an undo. A short read must never restore the host.
pub(super) fn request(spec: &str, slots: usize) -> Option<(usize, Vec<Vec<usize>>)> {
    let (version, groups) = spec.strip_suffix('\n')?.split_once(' ')?;
    let version = version.parse::<usize>().ok()?;
    let mut seen = BTreeSet::new();
    let mut images = Vec::new();
    if !groups.is_empty() {
        for group in groups.strip_suffix(' ')?.split(' ') {
            let mut image = Vec::new();
            for word in group.split(',') {
                let id = word.parse::<usize>().ok()?;
                if !(1..=slots).contains(&id) || !seen.insert(id) {
                    return None;
                }
                image.push(id);
            }
            images.push(image);
        }
    }
    Some((version, images))
}
