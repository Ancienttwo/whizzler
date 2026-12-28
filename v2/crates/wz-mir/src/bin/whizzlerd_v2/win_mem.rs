//! Windows host physical memory and process RSS queries for `whizzlerd-v2`.

use std::ffi::c_void;

#[repr(C)]
#[allow(dead_code)]
struct MemoryStatusEx {
    dw_length: u32,
    dw_memory_load: u32,
    ull_total_phys: u64,
    ull_avail_phys: u64,
    ull_total_page_file: u64,
    ull_avail_page_file: u64,
    ull_total_virtual: u64,
    ull_avail_virtual: u64,
    ull_avail_extended_virtual: u64,
}

#[repr(C)]
#[allow(dead_code)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
    fn GetProcessHeap() -> *mut c_void;
    fn HeapCompact(h_heap: *mut c_void, dw_flags: u32) -> usize;
    fn K32GetProcessMemoryInfo(
        process: *mut c_void,
        counters: *mut ProcessMemoryCounters,
        cb: u32,
    ) -> i32;
    fn K32EmptyWorkingSet(h_process: *mut c_void) -> i32;
}

/// Returns total physical host RAM in bytes via `GlobalMemoryStatusEx`.
pub(super) fn total_host_ram_bytes() -> Option<u64> {
    // SAFETY: plain-old-data Win32 struct zeroed with `dw_length` set.
    let mut status: MemoryStatusEx = unsafe { std::mem::zeroed() };
    status.dw_length = std::mem::size_of::<MemoryStatusEx>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 && status.ull_total_phys > 0 {
        Some(status.ull_total_phys)
    } else {
        None
    }
}

/// Returns the current process resident working set size (`WorkingSetSize`, exact RSS) in bytes
/// via `GetCurrentProcess()` + `K32GetProcessMemoryInfo` (kernel32, Windows 7+).
pub(super) fn current_rss_bytes() -> Option<u64> {
    let cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
    // SAFETY: `ProcessMemoryCounters` is a plain-old-data Win32 C struct.
    let mut counters: ProcessMemoryCounters = unsafe { std::mem::zeroed() };
    counters.cb = cb;
    // SAFETY: `GetCurrentProcess()` returns the current-process pseudo-handle and `counters`
    // provides valid writable storage of size `cb`.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, cb) };
    if ok != 0 && counters.working_set_size > 0 {
        u64::try_from(counters.working_set_size).ok()
    } else {
        None
    }
}

/// Compacts the default Windows process heap (`HeapCompact`) and trims unused resident
/// working-set pages (`K32EmptyWorkingSet`) so daemon RSS drops between compiles.
pub(super) fn release_windows_memory() {
    // SAFETY: `GetProcessHeap()` returns the current process's default heap handle (or null).
    let heap = unsafe { GetProcessHeap() };
    if !heap.is_null() {
        // SAFETY: `heap` is the live default process heap and `0` uses default locking.
        let _ = unsafe { HeapCompact(heap, 0) };
    }
    // SAFETY: `GetCurrentProcess()` returns the current-process pseudo-handle with
    // query/quota access required by `K32EmptyWorkingSet`.
    let _ = unsafe { K32EmptyWorkingSet(GetCurrentProcess()) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_memory_counters_layout_matches_win32_abi() {
        let expected = 8 + 8 * std::mem::size_of::<usize>();
        assert_eq!(std::mem::size_of::<ProcessMemoryCounters>(), expected);
    }

    #[test]
    fn current_rss_bytes_reports_positive_working_set() {
        let rss = current_rss_bytes().expect("K32GetProcessMemoryInfo must return Some on Windows");
        assert!(rss > 0, "expected positive Windows RSS (WorkingSetSize), got {rss}");
    }

    #[test]
    fn total_host_ram_bytes_reports_positive_ram() {
        let ram = total_host_ram_bytes().expect("GlobalMemoryStatusEx must return Some on Windows");
        assert!(ram > 0, "expected positive physical RAM, got {ram}");
    }

    #[test]
    fn release_windows_memory_compacts_heap_and_trims_working_set_safely() {
        let scratch = vec![0xA5u8; 4 * 1024 * 1024];
        std::hint::black_box(&scratch);
        drop(scratch);
        release_windows_memory();
        let rss = current_rss_bytes().expect("RSS must remain queryable after memory release");
        assert!(rss > 0);
    }
}
