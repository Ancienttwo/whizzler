//! Thin ThinLTO/FatLTO adapter delegating all LTO planning, merging, internalization,
//! and partition emission to `libwhizzler_core` (`wz-core`).

use std::collections::HashSet;
use std::ffi::c_void;

use wz_ir::{Module, decode_module, encode_module};

use crate::core_ffi::core_lib;

/// Opaque handle to a live in-core ThinLTO session (`CoreThinSession`) allocated inside
/// `libwhizzler_core`, released deterministically on `Drop`.
pub struct WzThinData {
    handle: *mut c_void,
}

// SAFETY: `CoreThinSession` inside `libwhizzler_core` is immutable during parallel
// `optimize_and_codegen_thin` calls and uses internal atomics for `remaining_modules`.
unsafe impl Send for WzThinData {}
unsafe impl Sync for WzThinData {}

impl WzThinData {
    /// Wraps a raw `CoreThinSession` pointer returned by `wz_core_thin_session_create`.
    pub(crate) fn from_raw(handle: *mut c_void) -> Self {
        Self { handle }
    }

    #[inline]
    pub(crate) fn raw_handle(&self) -> *const c_void {
        self.handle as *const c_void
    }
}

impl Drop for WzThinData {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            if let Ok(lib) = core_lib() {
                lib.thin_session_free(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Internalizes non-exported symbols in `ir` via `libwhizzler_core`.
pub fn internalize_thin_module(ir: &mut Module, exported_symbols: &HashSet<String>) {
    let raw = encode_module(ir);
    let op = serde_json::json!({
        "op": "internalize_thin_module",
        "exported": exported_symbols.iter().collect::<Vec<_>>(),
    });
    if let Ok(lib) = core_lib()
        && let Ok(out) = lib.lto_helper(&op, &raw)
        && let Ok(decoded) = decode_module(&out)
    {
        *ir = decoded;
    }
}

/// Merges multiple `wz_ir::Module`s into a single FatLTO module via `libwhizzler_core`.
pub fn merge_ir_modules(
    modules: &[Module],
    exported_symbols: &HashSet<String>,
) -> Result<Module, String> {
    let mut blob = Vec::new();
    blob.extend_from_slice(&(modules.len() as u32).to_le_bytes());
    for m in modules {
        let enc = encode_module(m);
        blob.extend_from_slice(&(enc.len() as u32).to_le_bytes());
        blob.extend_from_slice(&enc);
    }
    let op = serde_json::json!({
        "op": "merge_ir_modules",
        "exported": exported_symbols.iter().collect::<Vec<_>>(),
    });
    let out = core_lib()?.lto_helper(&op, &blob)?;
    decode_module(&out).map_err(|e| format!("WZIR decode failed after merge_ir_modules: {e}"))
}
