//! Interrupt bookkeeping for the front end (§3.5: an interrupted build still cleans up).
//!
//! While armed, Unix `SIGINT`/`SIGTERM`/`SIGHUP` and Windows console control events
//! (`Ctrl-C`, `Ctrl-Break`, console close/logoff/shutdown) only set a flag instead of
//! killing the front end, so it outlives Cargo (which receives the terminal signal
//! itself) and can still clean up. Dropping the guard restores the previous disposition.

use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(windows)]
use std::sync::Mutex;

static INTERRUPT_SEEN: AtomicBool = AtomicBool::new(false);

/// Keeps the interrupt handlers installed while alive.
pub struct InterruptGuard {
    #[cfg(unix)]
    previous: Vec<(libc::c_int, libc::sigaction)>,
    #[cfg(windows)]
    armed: bool,
}

#[cfg(unix)]
const WATCHED_SIGNALS: [libc::c_int; 3] = [libc::SIGINT, libc::SIGTERM, libc::SIGHUP];

#[cfg(unix)]
extern "C" fn note_interrupt(_signal: libc::c_int) {
    // Only an atomic write: async-signal-safe.
    INTERRUPT_SEEN.store(true, Ordering::SeqCst);
}

#[cfg(windows)]
mod win_ctrl {
    use super::{INTERRUPT_SEEN, Mutex, Ordering};

    pub(super) const CTRL_C_EVENT: u32 = 0;
    pub(super) const CTRL_BREAK_EVENT: u32 = 1;
    pub(super) const CTRL_CLOSE_EVENT: u32 = 2;
    pub(super) const CTRL_LOGOFF_EVENT: u32 = 5;
    pub(super) const CTRL_SHUTDOWN_EVENT: u32 = 6;

    type CtrlHandler = extern "system" fn(u32) -> i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub(super) fn SetConsoleCtrlHandler(handler_routine: Option<CtrlHandler>, add: i32) -> i32;
    }

    pub(super) static HANDLER_REFS: Mutex<usize> = Mutex::new(0);

    pub(super) extern "system" fn note_console_ctrl(ctrl_type: u32) -> i32 {
        match ctrl_type {
            CTRL_C_EVENT
            | CTRL_BREAK_EVENT
            | CTRL_CLOSE_EVENT
            | CTRL_LOGOFF_EVENT
            | CTRL_SHUTDOWN_EVENT => {
                // Only an atomic write: safe from Windows' console control thread.
                INTERRUPT_SEEN.store(true, Ordering::SeqCst);
                1
            }
            _ => 0,
        }
    }

    pub(super) fn acquire() -> bool {
        let mut refs = HANDLER_REFS.lock().unwrap_or_else(|e| e.into_inner());
        if *refs == 0 {
            // SAFETY: `note_console_ctrl` matches Win32 `PHANDLER_ROUTINE`
            // (`BOOL WINAPI (DWORD)`) and only performs an atomic store; `add = 1` installs it.
            if unsafe { SetConsoleCtrlHandler(Some(note_console_ctrl), 1) } == 0 {
                return false;
            }
        }
        *refs += 1;
        true
    }

    pub(super) fn release() {
        let mut refs = HANDLER_REFS.lock().unwrap_or_else(|e| e.into_inner());
        if *refs == 0 {
            return;
        }
        *refs -= 1;
        if *refs == 0 {
            // SAFETY: matches the exact handler pointer installed in `acquire`; `add = 0` removes it.
            unsafe {
                SetConsoleCtrlHandler(Some(note_console_ctrl), 0);
            }
        }
    }
}

impl InterruptGuard {
    /// Installs the interrupt handlers (Unix signals / Windows console control handler);
    /// elsewhere a no-op guard.
    pub fn arm() -> InterruptGuard {
        #[cfg(unix)]
        {
            let mut previous = Vec::with_capacity(WATCHED_SIGNALS.len());
            for signal in WATCHED_SIGNALS {
                // SAFETY: zeroed `sigaction` is a valid "default" value; we fill the handler,
                // an empty mask and flags before passing it, and `old` is a valid out-pointer.
                // The handler only performs an atomic write.
                unsafe {
                    let mut action: libc::sigaction = std::mem::zeroed();
                    action.sa_sigaction = note_interrupt as extern "C" fn(libc::c_int) as libc::sighandler_t;
                    libc::sigemptyset(&mut action.sa_mask);
                    action.sa_flags = libc::SA_RESTART;
                    let mut old: libc::sigaction = std::mem::zeroed();
                    if libc::sigaction(signal, &action, &mut old) == 0 {
                        previous.push((signal, old));
                    }
                }
            }
            InterruptGuard { previous }
        }
        #[cfg(windows)]
        {
            InterruptGuard { armed: win_ctrl::acquire() }
        }
        #[cfg(not(any(unix, windows)))]
        {
            InterruptGuard {}
        }
    }

    /// True once an interrupt arrived while a guard was armed.
    pub fn was_broken_off() -> bool {
        INTERRUPT_SEEN.load(Ordering::SeqCst)
    }
}

impl Drop for InterruptGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        for (signal, old) in self.previous.drain(..).rev() {
            // SAFETY: `old` was filled by a successful `sigaction` call for this signal.
            unsafe {
                libc::sigaction(signal, &old, std::ptr::null_mut());
            }
        }
        #[cfg(windows)]
        if self.armed {
            win_ctrl::release();
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn current_handler(signal: libc::c_int) -> libc::sighandler_t {
        // SAFETY: a null new action only queries; `now` is a valid out-pointer.
        unsafe {
            let mut now: libc::sigaction = std::mem::zeroed();
            libc::sigaction(signal, std::ptr::null(), &mut now);
            now.sa_sigaction
        }
    }

    #[test]
    fn interrupt_guard_notes_a_signal_and_restores_the_previous_handler() {
        // SIGHUP is the one the test harness never relies on.
        let before = current_handler(libc::SIGHUP);
        let guard = InterruptGuard::arm();
        assert_ne!(current_handler(libc::SIGHUP), before);
        // SAFETY: raising a signal whose handler only writes an atomic.
        unsafe {
            libc::raise(libc::SIGHUP);
        }
        assert!(InterruptGuard::was_broken_off());
        drop(guard);
        assert_eq!(current_handler(libc::SIGHUP), before);
    }
}

#[cfg(all(test, windows))]
mod win_tests {
    use super::*;

    #[test]
    fn windows_interrupt_guard_arms_refcounts_and_records_ctrl_events() {
        let base = *win_ctrl::HANDLER_REFS.lock().unwrap();
        let g1 = InterruptGuard::arm();
        assert!(g1.armed, "SetConsoleCtrlHandler registration must succeed");
        assert_eq!(*win_ctrl::HANDLER_REFS.lock().unwrap(), base + 1);

        // Nested guard shares the single registered callback via ref-counting.
        let g2 = InterruptGuard::arm();
        assert!(g2.armed);
        assert_eq!(*win_ctrl::HANDLER_REFS.lock().unwrap(), base + 2);

        // Dropping one guard keeps the handler installed until the last guard drops.
        drop(g1);
        assert_eq!(*win_ctrl::HANDLER_REFS.lock().unwrap(), base + 1);

        // Save/restore global flag so sibling tests in the binary never observe a stray interrupt.
        let prior = INTERRUPT_SEEN.swap(false, Ordering::SeqCst);
        assert!(!InterruptGuard::was_broken_off());
        assert_eq!(win_ctrl::note_console_ctrl(99), 0, "unknown ctrl event is passed through");
        assert!(!InterruptGuard::was_broken_off());

        for event in [win_ctrl::CTRL_C_EVENT, win_ctrl::CTRL_BREAK_EVENT, win_ctrl::CTRL_CLOSE_EVENT] {
            INTERRUPT_SEEN.store(false, Ordering::SeqCst);
            assert_eq!(win_ctrl::note_console_ctrl(event), 1, "event {event} must be handled");
            assert!(InterruptGuard::was_broken_off(), "event {event} must set was_broken_off()");
        }
        INTERRUPT_SEEN.store(prior, Ordering::SeqCst);

        // Dropping the last guard uninstalls the handler cleanly.
        drop(g2);
        assert_eq!(*win_ctrl::HANDLER_REFS.lock().unwrap(), base);
        if base == 0 {
            // SAFETY: attempting to remove an already-removed handler returns 0 (FALSE).
            let removed_again = unsafe { win_ctrl::SetConsoleCtrlHandler(Some(win_ctrl::note_console_ctrl), 0) };
            assert_eq!(removed_again, 0, "handler must already be uninstalled after final Drop");
        }
    }
}
