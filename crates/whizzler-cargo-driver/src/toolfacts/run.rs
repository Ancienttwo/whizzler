//! Spawning with a timeout (no unbounded waits) and `PATH` lookup, including
//! Windows `PATHEXT` and case-insensitive `.exe` matching (design D4.4).

use std::ffi::{OsStr, OsString};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Captured output is capped so a chatty child cannot exhaust memory.
pub const CAPTURE_LIMIT_BYTES: u64 = 16 << 20;

/// Runs `cmd` to completion with stdin closed and stdout/stderr captured; kills it
/// (and on Windows, all descendants via a Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`)
/// and returns `TimedOut` when it takes longer than `timeout`.
pub fn run_bounded(cmd: &mut Command, timeout: Duration) -> io::Result<Output> {
    let mut child = cmd.stderr(Stdio::piped()).stdout(Stdio::piped()).stdin(Stdio::null()).spawn()?;
    #[cfg(windows)]
    let job_guard = windows_job::attach_kill_on_close(&child);
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let active = u8::from(stdout_pipe.is_some()) + u8::from(stderr_pipe.is_some());
    let pending = Arc::new((Mutex::new(active), Condvar::new()));
    // Both pipes drain on their own threads so neither can fill up and stall the child.
    let drains = [
        stdout_pipe.map(|pipe| drain_in_background(pipe, Arc::clone(&pending))),
        stderr_pipe.map(|pipe| drain_in_background(pipe, Arc::clone(&pending))),
    ];
    let Some(status) = wait_bounded_with_signal(&mut child, timeout, &pending)? else {
        #[cfg(windows)]
        drop(job_guard);
        reap_after_kill(&mut child);
        let why = format!("it did not finish within {} s", timeout.as_secs_f32().ceil());
        return Err(io::Error::new(io::ErrorKind::TimedOut, why));
    };
    #[cfg(windows)]
    drop(job_guard);
    let [stdout, stderr] = drains.map(|drain| drain.and_then(|thread| thread.join().ok()).unwrap_or_default());
    Ok(Output { status, stdout, stderr })
}

#[cfg(windows)]
mod windows_job {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(security_attributes: *mut c_void, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            job: *mut c_void,
            info_class: u32,
            info: *const c_void,
            info_len: u32,
        ) -> i32;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    pub(super) struct JobGuard(*mut c_void);

    impl Drop for JobGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is an owned Win32 Job Object handle created in `attach_kill_on_close`.
                // Closing the handle triggers `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, terminating
                // the child and every surviving descendant process.
                unsafe {
                    CloseHandle(self.0);
                }
                self.0 = std::ptr::null_mut();
            }
        }
    }

    /// Creates an anonymous Win32 Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`
    /// and assigns `child` to it. Returns `None` (best-effort) if nested job assignment is
    /// disallowed by an older host OS policy.
    pub(super) fn attach_kill_on_close(child: &Child) -> Option<JobGuard> {
        // SAFETY: standard Win32 Job Object FFI calls with valid stack-allocated structs.
        let job = unsafe { CreateJobObjectW(std::ptr::null_mut(), std::ptr::null()) };
        if job.is_null() {
            return None;
        }
        let guard = JobGuard(job);
        let mut info = JobObjectExtendedLimitInformation::default();
        info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok_set = unsafe {
            SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                std::ptr::addr_of!(info).cast::<c_void>(),
                std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
            )
        };
        if ok_set == 0 {
            return None;
        }
        let ok_assign = unsafe { AssignProcessToJobObject(job, child.as_raw_handle().cast::<c_void>()) };
        if ok_assign == 0 {
            return None;
        }
        Some(guard)
    }
}

/// Kills `child` and reaps it; a child that already exited is just reaped.
pub fn reap_after_kill(child: &mut Child) {
    child.kill().ok();
    child.wait().ok();
}

/// Waits for `child` at most `timeout`; `None` when it is still running.
pub fn wait_bounded(child: &mut Child, timeout: Duration) -> io::Result<Option<std::process::ExitStatus>> {
    let deadline = Instant::now() + timeout;
    let mut pause = Duration::from_millis(1);
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(Some(status));
        }
        let now = Instant::now();
        if now >= deadline {
            return Ok(None);
        }
        std::thread::sleep(pause.min(deadline - now));
        pause = (pause * 2).min(Duration::from_millis(25));
    }
}

/// Like [`wait_bounded`], but wakes immediately when the pipe-drain threads reach EOF
/// (the child closed stdout/stderr on exit), avoiding up to 25 ms of poll sleep overshoot.
fn wait_bounded_with_signal(
    child: &mut Child,
    timeout: Duration,
    pending: &(Mutex<u8>, Condvar),
) -> io::Result<Option<std::process::ExitStatus>> {
    let deadline = Instant::now() + timeout;
    let mut pause = Duration::from_millis(1);
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(Some(status));
        }
        let now = Instant::now();
        if now >= deadline {
            return Ok(None);
        }
        let remaining = deadline - now;
        let (lock, cvar) = pending;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if *guard == 0 {
            drop(guard);
            std::thread::yield_now();
            if let Some(status) = child.try_wait()? {
                return Ok(Some(status));
            }
            std::thread::sleep(Duration::from_millis(1).min(remaining));
            continue;
        }
        let _ = cvar.wait_timeout(guard, pause.min(remaining));
        pause = (pause * 2).min(Duration::from_millis(25));
    }
}

struct SignalOnDrop(Arc<(Mutex<u8>, Condvar)>);

impl Drop for SignalOnDrop {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.0;
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        if *count == 0 {
            cvar.notify_one();
        }
    }
}

fn drain_in_background(mut pipe: impl Read + Send + 'static, pending: Arc<(Mutex<u8>, Condvar)>) -> std::thread::JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let _signal = SignalOnDrop(pending);
        let mut bytes = Vec::new();
        let _ = (&mut pipe).take(CAPTURE_LIMIT_BYTES).read_to_end(&mut bytes);
        let _ = io::copy(&mut pipe, &mut io::sink());
        bytes
    })
}

/// The first `name` on `path_var` (a `PATH` value). On Windows a name without an
/// extension also matches `PATHEXT` extensions, case-insensitively.
pub fn find_on_path(name: &str, path_var: Option<&OsStr>, pathext: Option<&OsStr>) -> Option<PathBuf> {
    let path_var = path_var?;
    let candidates = program_file_names(name, pathext);
    std::env::split_paths(path_var)
        .filter(|dir| !dir.as_os_str().is_empty())
        .flat_map(|dir| candidates.iter().map(move |leaf| dir.join(leaf)))
        .find(|candidate| is_runnable_file(candidate))
}

/// `find_on_path` with this process's `PATH` and `PATHEXT`.
pub fn find_program(name: &str) -> Option<PathBuf> {
    find_on_path(name, std::env::var_os("PATH").as_deref(), std::env::var_os("PATHEXT").as_deref())
}

fn program_file_names(name: &str, pathext: Option<&OsStr>) -> Vec<OsString> {
    if !cfg!(windows) {
        return vec![OsString::from(name)];
    }
    let exts = pathext.and_then(OsStr::to_str).unwrap_or(".EXE;.CMD;.BAT;.COM");
    let ext_list: Vec<&str> = exts.split(';').filter(|e| !e.is_empty()).collect();
    if let Some(dot_ext) = Path::new(name).extension().and_then(OsStr::to_str)
        && ext_list.iter().any(|e| e.trim_start_matches('.').eq_ignore_ascii_case(dot_ext))
    {
        return vec![OsString::from(name)];
    }
    let mut names: Vec<OsString> =
        ext_list.into_iter().map(|ext| OsString::from(format!("{name}{}", ext.to_ascii_lowercase()))).collect();
    names.push(OsString::from(name));
    names
}

fn is_runnable_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|meta| meta.is_file() && exec_permitted(&meta))
}

/// Some execute bit is set (unix); elsewhere any file may be run.
#[cfg(unix)]
fn exec_permitted(meta: &std::fs::Metadata) -> bool {
    std::os::unix::fs::MetadataExt::mode(meta) & 0o111 != 0
}

#[cfg(not(unix))]
fn exec_permitted(_meta: &std::fs::Metadata) -> bool {
    true
}

/// The executable file name of a tool on this OS (`whizzlerd` or `whizzlerd.exe`).
pub fn exe_leaf(stem: &str) -> String {
    format!("{stem}{}", std::env::consts::EXE_SUFFIX)
}

/// True when two executable paths name the same program on this OS (case-insensitive on Windows).
pub fn same_program_name(a: &OsStr, b: &str) -> bool {
    let a = a.to_string_lossy();
    if cfg!(windows) {
        let a = a.to_ascii_lowercase();
        let b = b.to_ascii_lowercase();
        a == b || a.strip_suffix(".exe") == Some(b.as_str())
    } else {
        a == b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn run_bounded_captures_output_and_times_out() {
        let sh = |script: &str, limit: Duration| run_bounded(Command::new("sh").args(["-c", script]), limit);
        let out = sh("echo out; echo err >&2; exit 3", Duration::from_secs(10)).unwrap();
        assert_eq!((&out.stdout[..], &out.stderr[..], out.status.code()), (&b"out\n"[..], &b"err\n"[..], Some(3)));
        let started = Instant::now();
        let slow = sh("sleep 5", Duration::from_millis(200));
        assert!(matches!(&slow, Err(e) if e.kind() == io::ErrorKind::TimedOut), "{slow:?}");
        assert!(started.elapsed() < Duration::from_secs(4));
    }

    #[cfg(unix)]
    #[test]
    fn run_find_on_path_needs_an_executable_file() {
        let dir = crate::chores::burrow::scratch_den("run-path");
        let tool = dir.join("wztool");
        crate::chores::burrow::plant_files(&dir, &[("wztool", b"#!/bin/sh\n")]);
        let path_var = dir.clone().into_os_string();
        let found_at_mode = |mode: u32| {
            crate::chores::burrow::chmod(&tool, mode);
            find_on_path("wztool", Some(&path_var), None)
        };
        assert_eq!(found_at_mode(0o644), None, "not executable");
        assert_eq!(found_at_mode(0o755), Some(tool.clone()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_program_names_compare_per_os() {
        assert!(same_program_name(OsStr::new("whizzler"), "whizzler"));
        assert_eq!(same_program_name(OsStr::new("Whizzler.EXE"), "whizzler"), cfg!(windows));
        assert_eq!(exe_leaf("whizzlerd"), format!("whizzlerd{}", std::env::consts::EXE_SUFFIX));
    }
}
