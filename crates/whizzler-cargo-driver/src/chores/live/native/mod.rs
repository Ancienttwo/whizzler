//! Native development mode. The driver builds immutable candidates. Only
//! the cooperating process it launched can publish a generation.

mod bridge;
mod build;
mod recipe;
mod source;
#[cfg(test)]
mod tests;
mod tree;

use super::{Ctx, Matches, RunCode, watch};
use crate::toolfacts::cargo_layout::{LAYOUT_PROBE_SPAN, cargo_metadata};
use build::Build;
use std::{
    fs,
    io::{self, BufRead, BufReader, Read, Write},
    os::unix::{
        fs::DirBuilderExt,
        net::{UnixListener, UnixStream},
        process::CommandExt,
    },
    path::{Path, PathBuf},
    process::{Child, Command},
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};
use tree::{Files, snapshot};

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Default)]
struct Options {
    pkg: Option<String>,
    bin: Option<String>,
    offline: bool,
}
fn options(m: &Matches) -> io::Result<Options> {
    let mut opts = Options::default();
    let mut args = m.forwarded.iter().map(|s| s.to_string_lossy());
    while let Some(arg) = args.next() {
        let (flag, inline) = arg
            .split_once('=')
            .map_or((arg.as_ref(), None), |(f, v)| (f, Some(v.to_string())));
        let dst = match flag {
            "--bin" => &mut opts.bin,
            "-p" | "--package" => &mut opts.pkg,
            "--offline" if inline.is_none() => {
                opts.offline = true;
                continue;
            }
            _ => {
                return Err(io::Error::other(format!(
                    "unsupported native option {arg}. Use --bin, -p, --offline or -- before app arguments"
                )));
            }
        };
        let value = inline
            .or_else(|| args.next().map(|v| v.into_owned()))
            .filter(|v| !v.is_empty() && !v.starts_with('-'))
            .ok_or_else(|| io::Error::other(format!("expected a name after {flag}")))?;
        if dst.replace(value).is_some() {
            return Err(io::Error::other("select only one native app"));
        }
    }
    Ok(opts)
}

pub(super) fn run(ctx: &Ctx, m: &Matches, debounce: Duration) -> RunCode {
    if !cfg!(any(target_os = "linux", target_os = "macos"))
        || std::env::var_os("CARGO_BUILD_TARGET").is_some()
    {
        ctx.voice.error(
            "native reload requires a local macOS or Linux development build",
            None,
        );
        return RunCode::USAGE;
    }
    let opts = match options(m) {
        Ok(o) => o,
        Err(e) => {
            ctx.voice.error(&e.to_string(), None);
            return RunCode::USAGE;
        }
    };
    match launch(ctx, m, opts, debounce) {
        Ok(code) => code,
        Err(e) => {
            ctx.voice
                .error(&format!("native reload failed ({e})"), None);
            RunCode::FAILED
        }
    }
}

fn launch(ctx: &Ctx, m: &Matches, opts: Options, debounce: Duration) -> io::Result<RunCode> {
    let stop = watch::install_interrupt_flag();
    let meta = cargo_metadata(&ctx.cwd, ctx.toolchain_arg.as_deref(), LAYOUT_PROBE_SPAN)
        .ok_or_else(|| io::Error::other("run from a Cargo workspace"))?;
    let workspace = Path::new(
        meta["workspace_root"]
            .as_str()
            .ok_or_else(|| io::Error::other("missing workspace root"))?,
    )
    .canonicalize()?;
    let cwd = ctx.cwd.canonicalize()?;
    let relative = cwd.strip_prefix(&workspace).map_err(io::Error::other)?;
    let dir = Path::new("/tmp").join(format!("wz-native-{}", crate::session::mint_token_hex()));
    fs::DirBuilder::new().mode(0o700).create(&dir)?;
    let scratch = Scratch(dir.canonicalize()?);
    let temp = &scratch.0;
    let listener = UnixListener::bind(temp.join("control"))?;
    listener.set_nonblocking(true)?;
    let base = snapshot(&workspace)?;
    ctx.voice
        .status("Preparing", "temporary native development build");
    let (build, exe) = Build::prepare(
        ctx,
        temp,
        &base,
        relative,
        opts.pkg.as_deref(),
        opts.bin.as_deref(),
        opts.offline,
    )?;
    if watch::ctrl_c_seen(stop) {
        return Ok(RunCode::OK);
    }
    let mut app = Command::new(exe)
        .current_dir(&ctx.cwd)
        .args(&m.after_dashes)
        .process_group(0)
        .spawn()?;
    let session = Session {
        ctx,
        stop,
        debounce,
        workspace,
        base,
        build,
    };
    let result = session.follow(listener, &mut app);
    match result {
        Ok(Some(exit)) => Ok(exit),
        Ok(None) => {
            watch::end_group(app);
            Ok(RunCode::OK)
        }
        Err(e) => {
            // Do not discard user state even when the live control path fails.
            ctx.voice.warn(
                &format!("native channel failed ({e}), app still running"),
                Some("restart to reattach"),
            );
            loop {
                if let Some(status) = app.try_wait()? {
                    return Ok(RunCode::from_child_exit(status));
                }
                if watch::ctrl_c_seen(stop) {
                    watch::end_group(app);
                    return Ok(RunCode::OK);
                }
                std::thread::sleep(Duration::from_millis(40));
            }
        }
    }
}

struct Session<'a> {
    ctx: &'a Ctx,
    stop: &'a AtomicBool,
    debounce: Duration,
    workspace: PathBuf,
    base: Files,
    build: Build,
}

fn read_byte(stream: &mut UnixStream) -> io::Result<u8> {
    let mut b = [0];
    stream.read_exact(&mut b)?;
    Ok(b[0])
}

impl Session<'_> {
    fn follow(&self, listener: UnixListener, app: &mut Child) -> io::Result<Option<RunCode>> {
        let pid = app.id();
        let mut channel = loop {
            if watch::ctrl_c_seen(self.stop) {
                return Ok(None);
            }
            if let Some(status) = app.try_wait()? {
                return Ok(Some(RunCode::from_child_exit(status)));
            }
            match listener.accept() {
                Ok((mut stream, _)) => {
                    stream.set_nonblocking(false)?;
                    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
                    stream.set_write_timeout(Some(Duration::from_secs(3)))?;
                    let mut hello = String::new();
                    BufReader::new((&mut stream).take(128)).read_line(&mut hello)?;
                    if hello == format!("{} {pid}\n", self.build.key) {
                        break stream;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10))
                }
                Err(e) => return Err(e),
            }
        };
        drop(listener);
        self.ctx.voice.status(
            "Attached",
            &format!(
                "native PID {pid}, {} functions in {}",
                self.build.layout.count,
                self.workspace.display()
            ),
        );
        let mut seen = self.base.clone();
        let mut changed = None;
        let mut revision = 0;
        let mut loaded = 0;
        let mut patched = false;
        let mut bytes = 0u64;
        let mut pause = Duration::from_millis(20);
        let mut unreadable = false;
        let mut last_index = None;
        let mut verified = Instant::now();
        loop {
            if watch::ctrl_c_seen(self.stop) {
                return Ok(None);
            }
            if let Some(status) = app.try_wait()? {
                return Ok(Some(RunCode::from_child_exit(status)));
            }
            std::thread::sleep(pause);
            let scan = Instant::now();
            let sampled = tree::index(&self.workspace).and_then(|index| {
                if last_index.as_ref() == Some(&index)
                    && verified.elapsed() < Duration::from_secs(2)
                {
                    return Ok(None);
                }
                let files = index.read(&self.workspace)?;
                verified = Instant::now();
                last_index = Some(index);
                Ok(Some(files))
            });
            pause =
                (scan.elapsed() * 8).clamp(Duration::from_millis(20), Duration::from_millis(300));
            match sampled {
                Ok(now) => {
                    unreadable = false;
                    if let Some(now) = now
                        && now != seen
                    {
                        seen = now;
                        changed = Some(Instant::now());
                    }
                }
                Err(e) => {
                    if !unreadable {
                        self.reject(e);
                        unreadable = true
                    }
                    last_index = None;
                    continue;
                }
            }
            let Some(start) = changed.filter(|t| t.elapsed() >= self.debounce) else {
                continue;
            };
            changed = None;
            revision += 1;
            let result = self.build.compile(
                &self.base,
                &seen,
                revision,
                loaded < 128 && bytes < 512 * 1024 * 1024,
            );
            if watch::ctrl_c_seen(self.stop) {
                return Ok(None);
            }
            if !self.current(&seen) {
                last_index = None;
                changed = Some(Instant::now());
                continue;
            }
            let candidate = match result {
                Ok(x) => x,
                Err(e) => {
                    self.reject(e);
                    continue;
                }
            };
            let size = candidate.size;
            if size == 0 && !patched {
                self.ctx
                    .voice
                    .status("Unchanged", "the original native code is still active");
                continue;
            }
            if size != 0 {
                if loaded >= 128 || bytes + size > 512 * 1024 * 1024 {
                    self.reject("native image limit reached. Restart to release retained code");
                    continue;
                }
                // Even a rejected batch can have loaded libraries and
                // registered destructors. The host never unloads these.
                loaded += 1;
                bytes += size;
            }
            writeln!(channel, "{}", candidate.message)?;
            match read_byte(&mut channel)? {
                b'!' => {
                    self.reject("could not load every native entry");
                    continue;
                }
                b'?' => (),
                _ => return Err(io::Error::other("unexpected response from host")),
            }
            let commit = !watch::ctrl_c_seen(self.stop) && self.current(&seen);
            channel.write_all(if commit { b"+\n" } else { b"-\n" })?;
            if read_byte(&mut channel)? != b'.' {
                return Err(io::Error::other("no activation acknowledgement"));
            }
            if commit {
                patched = size != 0;
                self.ctx.voice.status(
                    if size == 0 { "Restored" } else { "Reloaded" },
                    &format!(
                        "native functions in {} ms (PID {pid})",
                        start.elapsed().as_millis()
                    ),
                );
            } else {
                last_index = None;
                changed = Some(Instant::now());
            }
        }
    }
    fn current(&self, seen: &Files) -> bool {
        snapshot(&self.workspace).as_ref().ok() == Some(seen)
    }
    fn reject(&self, why: impl std::fmt::Display) {
        self.ctx
            .voice
            .warn(&format!("{why}, kept the previous version"), None)
    }
}
