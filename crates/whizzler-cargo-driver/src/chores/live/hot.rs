//! Opt-in in-process updates. Only the app's own cooperating runtime can
//! attach. A save never kills the existing process or changes the host ABI.

mod adapter;
mod compile;
mod target;
mod wasm;

pub(super) use target::Target;

use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use super::ipc::{LiveListener, LiveStream};
use super::watch::ManagedChild;
use super::{Ctx, Matches, RunCode, spawn_app, watch};

pub(super) const DEBOUNCE: Duration = Duration::from_millis(3);
const POLL: Duration = Duration::from_millis(3);

struct Scratch(PathBuf);

impl Scratch {
    fn create() -> io::Result<Self> {
        // Keep the socket address well under the Unix path limit, including
        // on macOS where the default temporary directory can be very long.
        #[cfg(unix)]
        let path = Path::new("/tmp").join(format!(
            "whizzler-live-{}",
            crate::session::mint_token_hex()
        ));
        #[cfg(not(unix))]
        let path = std::env::temp_dir().join(format!(
            "whizzler-live-{}",
            crate::session::mint_token_hex()
        ));
        #[cfg(unix)]
        fs::DirBuilder::new().mode(0o700).create(&path)?;
        #[cfg(not(unix))]
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(super) fn run(ctx: &Ctx, m: &Matches, debounce: Duration) -> RunCode {
    if incompatible_flags(&m.forwarded) || std::env::var_os("CARGO_BUILD_TARGET").is_some() {
        ctx.voice.error(
            "live reload runs a native dev build from the package directory",
            Some("select a binary with --bin"),
        );
        return RunCode::USAGE;
    }
    let target = match Target::select(ctx, m) {
        Ok(target) => target,
        Err(said) => return ctx.voice.failure(&said),
    };
    match launch(ctx, m, debounce, &target) {
        Ok(code) => code,
        Err(error) => {
            ctx.voice
                .error(&format!("live reload failed ({error})"), None);
            RunCode::FAILED
        }
    }
}

fn incompatible_flags(words: &[std::ffi::OsString]) -> bool {
    for arg in words {
        let word = arg.to_string_lossy();
        if matches!(
            word.split('=').next(),
            Some("--release" | "--profile" | "--target" | "--manifest-path" | "--package")
        ) {
            return true;
        }
        if let Some(bundle) = word.strip_prefix('-').filter(|s| !s.starts_with('-')) {
            for ch in bundle.chars() {
                match ch {
                    'p' | 'r' => return true,
                    'j' | 'F' | 'Z' | 'C' => break,
                    _ => (),
                }
            }
        }
    }
    false
}

fn launch(ctx: &Ctx, m: &Matches, debounce: Duration, target: &Target) -> io::Result<RunCode> {
    let temp = Scratch::create()?;
    let socket = temp.0.join("app");
    let listener = LiveListener::bind(&socket)?;
    listener.set_nonblocking(true)?;
    // Confirm the initial module also compiles in isolation. This warms
    // rustc and its backend before the first interactive save.
    let stop = watch::install_interrupt_flag();
    let initial = target.snapshot()?;
    let warm = target.compile(&temp.0, &initial)?;
    if watch::ctrl_c_seen(stop) {
        return Ok(RunCode::OK);
    }
    let mut args = m.forwarded.clone();
    if let Some(adapter) = &target.adapter {
        let manifest = adapter.prepare(&temp.0)?;
        ctx.voice.status(
            "Preparing",
            &format!(
                "temporary dev build for {} (original sources unchanged)",
                adapter.name()
            ),
        );
        args.extend([
            "--manifest-path".into(),
            manifest.into_os_string(),
            "--target-dir".into(),
            temp.0.join("host-target").into_os_string(),
        ]);
    }
    let Some(mut app) = spawn_app(ctx, &args, &m.after_dashes, Some((&socket, target))) else {
        return Ok(RunCode::FAILED);
    };
    ctx.voice.note(if target.scalar() {
        "waiting for the first call to a whizzler_live::hot! function"
    } else if target.adapter.is_some() {
        "waiting for the app to call the selected function"
    } else {
        "waiting for the host to call whizzler_live::live_module!"
    });
    let session = Live {
        ctx,
        target,
        scratch: &temp.0,
        stop,
        debounce,
    };
    let result = session.follow(&listener, &mut app, target.digest(&initial), &warm);
    // Only an explicit stop or a driver error ends a running process group.
    if !matches!(result, Ok(Some(_))) {
        watch::end_group(app);
    }
    result.map(|code| code.unwrap_or(RunCode::OK))
}

struct Live<'a> {
    ctx: &'a Ctx,
    target: &'a Target,
    scratch: &'a Path,
    stop: &'a AtomicBool,
    debounce: Duration,
}

impl Live<'_> {
    /// Some(exit) means the app was already reaped. None means Ctrl-C.
    fn follow(
        &self,
        listener: &LiveListener,
        app: &mut ManagedChild,
        initial: blake3::Hash,
        warm: &[u8],
    ) -> io::Result<Option<RunCode>> {
        let mut stream = loop {
            if watch::ctrl_c_seen(self.stop) {
                return Ok(None);
            }
            if let Some(status) = app.try_wait()? {
                self.ctx
                    .voice
                    .warn("app exited before a hot function ran", None);
                return Ok(Some(RunCode::from_child_exit(status)));
            }
            match listener.accept() {
                Ok(stream) => break stream,
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::PermissionDenied
                    ) =>
                {
                    std::thread::sleep(POLL)
                }
                Err(e) => return Err(e),
            }
        };
        // BSD sockets inherit the nonblocking flag from the listener.
        // The hello and acknowledgements use bounded blocking reads.
        stream.set_nonblocking(false)?;
        stream.set_read_timeout(Some(Duration::from_secs(10)))?;
        stream.set_write_timeout(Some(Duration::from_secs(2)))?;
        let mut hello = [0; 40];
        stream.read_exact(&mut hello)?;
        let protocol = if self.target.scalar() {
            b"WZH1"
        } else {
            b"WZM1"
        };
        if &hello[..4] != protocol {
            return Err(io::Error::other("incompatible whizzler-live runtime"));
        }
        let pid = u32::from_le_bytes(hello[4..8].try_into().unwrap());
        // Use what was actually compiled, even if a save raced the initial build.
        let original = blake3::Hash::from_bytes(hello[8..].try_into().unwrap());
        let scalar = self.target.scalar();
        let label = self.target.label();
        let mut seen = if scalar { original } else { initial };
        if !scalar {
            let identity = blake3::hash(self.target.identity().as_os_str().as_encoded_bytes());
            if identity != original {
                return Err(io::Error::other("renderer path mismatch"));
            }
            if self
                .target
                .snapshot()
                .is_ok_and(|files| self.target.digest(&files) == initial)
                && let Some(reason) = publish(&mut stream, warm)?
            {
                return Err(io::Error::other(reason));
            }
        }
        let mut changed = None;
        let mut pause = POLL;
        let mut stamp = None;
        self.ctx.voice.status(
            "Attached",
            &format!("PID {pid}, watching {label} (restart for host edits, Ctrl-C to stop)"),
        );
        loop {
            if watch::ctrl_c_seen(self.stop) {
                return Ok(None);
            }
            if let Some(status) = app.try_wait()? {
                return Ok(Some(RunCode::from_child_exit(status)));
            }
            std::thread::sleep(pause);
            let scan = Instant::now();
            let Ok(now) = self.target.stamp() else {
                continue;
            };
            // Avoid busy scanning a large library when there are no edits.
            pause = (scan.elapsed() * 6).clamp(POLL, Duration::from_millis(100));
            if stamp.as_ref() != Some(&now) {
                stamp = Some(now);
                changed = Some(Instant::now());
                pause = POLL;
            }
            let Some(start) = changed.filter(|t| t.elapsed() >= self.debounce) else {
                continue;
            };
            let Ok(files) = self.target.snapshot() else {
                continue;
            };
            changed = None;
            let hash = self.target.digest(&files);
            if hash == seen {
                continue;
            }
            let result = if scalar && hash == original {
                Ok(Vec::new())
            } else if hash == initial {
                Ok(warm.to_vec())
            } else {
                self.target.compile(self.scratch, &files)
            };
            // Never send an already superseded edit, including a save followed
            // immediately by undo or a rename while the compiler was running.
            if self.target.snapshot().as_ref().ok() != Some(&files) {
                stamp = None;
                continue;
            }
            seen = hash;
            let payload = match result {
                Ok(buf) => buf,
                Err(e) => {
                    self.ctx
                        .voice
                        .warn(&format!("{e}, kept the previous version"), None);
                    continue;
                }
            };
            if watch::ctrl_c_seen(self.stop) {
                return Ok(None);
            }
            match publish(&mut stream, &payload) {
                Ok(None) => {
                    let verb = if payload.is_empty() {
                        "Restored"
                    } else {
                        "Reloaded"
                    };
                    self.ctx.voice.status(
                        verb,
                        &format!("{label} in {} ms (PID {pid})", start.elapsed().as_millis()),
                    );
                }
                Ok(Some(reason)) => self
                    .ctx
                    .voice
                    .warn(&format!("{reason}, kept the previous version"), None),
                Err(e) => {
                    // Never discard application state when a connection fails.
                    self.ctx.voice.warn(
                        &format!("live connection lost ({e}), app still running"),
                        Some("restart to reattach"),
                    );
                    while !watch::ctrl_c_seen(self.stop) {
                        if let Some(status) = app.try_wait()? {
                            return Ok(Some(RunCode::from_child_exit(status)));
                        }
                        std::thread::sleep(Duration::from_millis(50));
                    }
                    return Ok(None);
                }
            }
        }
    }
}

fn publish(stream: &mut LiveStream, bytes: &[u8]) -> io::Result<Option<String>> {
    stream.write_all(&(bytes.len() as u32).to_le_bytes())?;
    stream.write_all(bytes)?;
    stream.flush()?;
    let mut line = String::new();
    BufReader::new(stream.take(512)).read_line(&mut line)?;
    if line == "OK\n" {
        Ok(None)
    } else if let Some(reason) = line.trim().strip_prefix("ERR ") {
        Ok(Some(reason.to_owned()))
    } else {
        Err(io::Error::other("invalid live response"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_dev_mode_rejects_profile_overrides_and_package_selection() {
        for flag in [
            "--release",
            "-r",
            "-qr",
            "-vpfoo",
            "--profile=bench",
            "--target",
            "--package=xyz",
            "--manifest-path",
        ] {
            assert!(incompatible_flags(&[flag.into()]), "{flag}");
        }
        for flag in [
            "--bin=server",
            "--offline",
            "-q",
            "-j4",
            "-Fpreview",
            "--features=preview",
        ] {
            assert!(!incompatible_flags(&[flag.into()]), "{flag}");
        }
    }

    #[test]
    fn hot_ipc_publish_roundtrip_handles_ok_err_and_reset() {
        let scratch = Scratch::create().unwrap();
        let socket = scratch.0.join("app");
        let listener = LiveListener::bind(&socket).unwrap();

        std::thread::scope(|scope| {
            let guest = scope.spawn(|| {
                let mut stream = LiveStream::connect(&socket).unwrap();
                stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let mut hello = [0u8; 40];
                hello[..4].copy_from_slice(b"WZH1");
                hello[4..8].copy_from_slice(&std::process::id().to_le_bytes());
                hello[8..40].copy_from_slice(blake3::hash(b"hot-source").as_bytes());
                stream.write_all(&hello).unwrap();
                stream.flush().unwrap();

                for (expected, reply) in [
                    (b"wzir-v1".as_slice(), b"OK\n".as_slice()),
                    (b"bad".as_slice(), b"ERR invalid live module\n".as_slice()),
                    (b"".as_slice(), b"OK\n".as_slice()),
                ] {
                    let mut len_hdr = [0u8; 4];
                    stream.read_exact(&mut len_hdr).unwrap();
                    let len = u32::from_le_bytes(len_hdr) as usize;
                    let mut body = vec![0u8; len];
                    stream.read_exact(&mut body).unwrap();
                    assert_eq!(body, expected);
                    stream.write_all(reply).unwrap();
                    stream.flush().unwrap();
                }
            });

            let mut conn = listener.accept().unwrap();
            conn.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut hello = [0u8; 40];
            conn.read_exact(&mut hello).unwrap();
            assert_eq!(&hello[..4], b"WZH1");
            assert_eq!(&hello[8..], blake3::hash(b"hot-source").as_bytes());

            assert_eq!(publish(&mut conn, b"wzir-v1").unwrap(), None);
            assert_eq!(
                publish(&mut conn, b"bad").unwrap().as_deref(),
                Some("invalid live module")
            );
            assert_eq!(publish(&mut conn, b"").unwrap(), None);
            guest.join().unwrap();
        });
    }
}
