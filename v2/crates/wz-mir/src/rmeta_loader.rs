//! Stat-validated zero-copy metadata loader (`CachingMetadataLoader`) backed by
//! `wz_runtime::RmetaCache` and `libwhizzler_core`'s zero-copy `wz_core_extract_rmeta` slicer.

use std::path::Path;
use std::sync::{Arc, OnceLock};

use rustc_codegen_ssa::back::metadata::DefaultMetadataLoader;
use rustc_data_structures::owned_slice::{OwnedSlice, try_slice_owned};
use rustc_data_structures::sync::IntoDynSyncSend;
use rustc_metadata::creader::MetadataLoader;
use rustc_metadata::fs::METADATA_FILENAME;
use rustc_target::spec::Target;

use wz_runtime::rmeta_cache::{RmetaCache, RmetaCacheStats};

use crate::core_ffi::core_lib;

static GLOBAL_RMETA_CACHE: OnceLock<Arc<RmetaCache>> = OnceLock::new();

/// Returns the process-wide shared `RmetaCache` instance.
pub fn global_rmeta_cache() -> Arc<RmetaCache> {
    Arc::clone(GLOBAL_RMETA_CACHE.get_or_init(|| Arc::new(RmetaCache::new())))
}

/// Clears all entries from the process-wide `RmetaCache` (called by daemon reset).
pub fn clear_global_rmeta_cache() {
    if let Some(cache) = GLOBAL_RMETA_CACHE.get() {
        cache.clear();
    }
}

/// Metadata loader that maps `.rlib` and `.dylib`/`.so` files via `wz_runtime::RmetaCache`
/// (stat-validated `mmap` + bounded LRU) and slices out `lib.rmeta` / `.rmeta` / `.rustc`
/// zero-copy via `libwhizzler_core::wz_core_extract_rmeta`.
#[derive(Clone)]
pub struct CachingMetadataLoader {
    cache: IntoDynSyncSend<Arc<RmetaCache>>,
}

impl std::fmt::Debug for CachingMetadataLoader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachingMetadataLoader")
            .field("stats", &self.stats())
            .finish()
    }
}

impl CachingMetadataLoader {
    pub fn new(cache: Arc<RmetaCache>) -> Self {
        Self {
            cache: IntoDynSyncSend(cache),
        }
    }

    pub fn global() -> Self {
        Self::new(global_rmeta_cache())
    }

    pub fn stats(&self) -> RmetaCacheStats {
        self.cache.0.stats()
    }
}

impl Default for CachingMetadataLoader {
    fn default() -> Self {
        Self::global()
    }
}

impl MetadataLoader for CachingMetadataLoader {
    fn get_rlib_metadata(&self, target: &Target, path: &Path) -> Result<OwnedSlice, String> {
        if target.is_like_aix {
            return DefaultMetadataLoader.get_rlib_metadata(target, path);
        }
        let slice = match self.cache.0.get_or_load(path) {
            Ok(s) => s,
            Err(_) => return DefaultMetadataLoader.get_rlib_metadata(target, path),
        };
        match try_slice_owned(slice, |bytes| extract_rlib_metadata_slice(path, bytes)) {
            Ok(owned) => Ok(owned),
            Err(_) => DefaultMetadataLoader.get_rlib_metadata(target, path),
        }
    }

    fn get_dylib_metadata(&self, target: &Target, path: &Path) -> Result<OwnedSlice, String> {
        if target.is_like_aix {
            return DefaultMetadataLoader.get_dylib_metadata(target, path);
        }
        let slice = match self.cache.0.get_or_load(path) {
            Ok(s) => s,
            Err(_) => return DefaultMetadataLoader.get_dylib_metadata(target, path),
        };
        match try_slice_owned(slice, |bytes| find_object_section(bytes, ".rustc")) {
            Ok(owned) => Ok(owned),
            Err(_) => DefaultMetadataLoader.get_dylib_metadata(target, path),
        }
    }
}

/// Extracts the `lib.rmeta` member slice from an `ar` archive zero-copy via `libwhizzler_core`.
pub fn extract_rlib_metadata_slice<'a>(path: &Path, archive: &'a [u8]) -> Result<&'a [u8], String> {
    let lib = core_lib()?;
    let (off, len) = lib
        .extract_rmeta_range(0, archive, METADATA_FILENAME)
        .map_err(|e| format!("{e} (in `{}`)", path.display()))?;
    let end = off
        .checked_add(len)
        .ok_or_else(|| "rmeta range overflow".to_owned())?;
    archive
        .get(off..end)
        .ok_or_else(|| format!("rmeta range out of bounds for `{}`", path.display()))
}

/// Extracts `section_name` from an ELF64 / Mach-O 64 / COFF/PE object zero-copy via `libwhizzler_core`.
pub fn find_object_section<'a>(bytes: &'a [u8], section_name: &str) -> Result<&'a [u8], String> {
    let lib = core_lib()?;
    let (off, len) = lib.extract_rmeta_range(1, bytes, section_name)?;
    let end = off
        .checked_add(len)
        .ok_or_else(|| "object section range overflow".to_owned())?;
    bytes
        .get(off..end)
        .ok_or_else(|| format!("section `{section_name}` range out of bounds"))
}

/// Extracts `name` from a standard Unix/BSD/GNU `ar` archive zero-copy via `libwhizzler_core`.
pub fn find_ar_member<'a>(archive: &'a [u8], name: &[u8]) -> Option<&'a [u8]> {
    let name_str = std::str::from_utf8(name).ok()?;
    let lib = core_lib().ok()?;
    let (off, len) = lib.extract_rmeta_range(0, archive, name_str).ok()?;
    let end = off.checked_add(len)?;
    archive.get(off..end)
}
