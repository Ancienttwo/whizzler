//! Hold work across acknowledgements from the real loader, with barriers
//! on stdin rather than sleeps or assumptions about the compiler's speed.

use super::{Project, Session, Write, fs, project};
use std::path::PathBuf;

fn app(p: &Project, main: &str, manifest: &str) -> PathBuf {
    let workspace = p.0.join("workspace");
    let path = workspace.join("src/main.rs");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(
        workspace.join("Cargo.toml"),
        format!("[package]\nname='actions'\nversion='0.1.0'\nedition='2024'\n{manifest}"),
    )
    .unwrap();
    fs::write(&path, main).unwrap();
    path
}

const HOST: &str = r#"
#![deny(warnings)]
use std::io::stdin;
use std::thread::{spawn, scope as scoped};
struct Session(fn()->u32);

fn left() -> u32 { 1 }
fn right() -> u32 { 2 }
fn nested() -> u32 { right() }

#[allow(dead_code)]
mod service {
    pub fn right(rx: std::sync::mpsc::Receiver<()>) {
        while let Ok(()) = rx.recv() {}
    }
}

fn pause() {
    println!("suspended work");
    let mut line = String::new();
    stdin().read_line(&mut line).unwrap();
}

impl Session {
    fn run(&self) { pause() }
}

trait Action {
    fn begin(&self) -> String {
        let a = left();
        pause();
        let b = spawn(move || right()).join().unwrap();
        format!("{a}/{b}")
    }
}
impl Action for Session {}

fn sync_action(host: &Session) -> String {
    let a = (host.0)();
    host.run();
    // All workers are submitted after the save, from the old action.
    let b = scoped(|scope| {
        scope.spawn(|| nested()).join().unwrap()
    });
    let c = std::thread::spawn(move || right()).join().unwrap();
    let d = std::thread::Builder::new().name("job".into())
        .spawn(move || left()).unwrap().join().unwrap();
    format!("{a}/{b}/{c}/{d}")
}

fn main() {
    let label = String::from("session");
    let host = Session(left);
    let begin = Session::begin;
    let saved = || {
        let a = (host.0)();
        pause();
        format!("{}/{}", a, nested())
    };
    let identity = format!("{} {:p}", std::process::id(), label.as_ptr());
    stdin().read_line(&mut String::new()).unwrap();
    let initial = sync_action(&host);
    println!("frame {identity} {initial} {}:{}", left(), right());
    let callback = saved();
    println!("frame {identity} {callback} {}:{}", left(), right());
    let pair = begin(&host);
    println!("frame {identity} {pair} {}:{}", left(), right());
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let handle = std::thread::spawn(move || {
        while let Ok(()) = rx.recv() {
            let a = left();
            pause();
            println!("worker {a}/{}", right());
        }
    });
    for line in stdin().lines() {
        if line.unwrap() == "worker" {
            tx.send(()).unwrap();
            // Keep the main thread off stdin until the worker releases it.
            break;
        }
    }
    drop(tx);
    handle.join().unwrap();
    println!("frame {identity} {}:{}", left(), right());
}
"#;

#[test]
fn host_call_callback_and_workers_share_one_version_per_invocation() {
    let p = project();
    let original = HOST;
    let path = app(&p, original, "");
    let mut live = Session::start(&p, &["--offline"]);
    writeln!(live.child.stdin.as_mut().unwrap(), "start").unwrap();
    live.expect("suspended work");
    let next = original.replace("{ 1 }", "{ 3 }").replace("{ 2 }", "{ 4 }");
    fs::write(&path, &next).unwrap();
    live.expect("Reloaded native");
    live.frame("resume", "1/2/2/1 3:4");
    live.expect("suspended work");
    fs::write(&path, original.as_bytes()).unwrap();
    live.expect("Restored native");
    live.frame("resume", "3/4 1:2");
    live.expect("suspended work");
    fs::write(&path, &next).unwrap();
    live.expect("Reloaded native");
    live.frame("resume", "1/2 3:4");
    writeln!(live.child.stdin.as_mut().unwrap(), "worker").unwrap();
    live.expect("suspended work");
    fs::write(&path, original.as_bytes()).unwrap();
    live.expect("Restored native");
    writeln!(live.child.stdin.as_mut().unwrap(), "resume").unwrap();
    live.expect("worker 3/4");
    let frame = live.expect("frame ");
    assert_eq!(frame, format!("{} 1:2", live.identity));
    live.finish();
}

const ASYNC: &str = r#"
#![deny(warnings)]
use std::future::Future;
use std::task::{Context, Poll, Waker};
fn value() -> u32 { 1 }
struct Runtime;
impl Runtime {
    fn spawn<F: Future<Output=u32> + Send + 'static>(&self, future: F)
        -> std::pin::Pin<Box<dyn Future<Output=u32> + Send>> {
        Box::pin(future)
    }
}
struct State(u32);
impl Drop for State {
    fn drop(&mut self) {
        println!("dropping {}/{}", self.0, value());
    }
}
async fn operation(#[cfg(any())] absent: String, mut state: State) -> u32 {
    state.0 = value();
    let mut pending = true;
    std::future::poll_fn(move |_| {
        if std::mem::take(&mut pending) { Poll::Pending } else { Poll::Ready(()) }
    }).await;
    assert_eq!(state.0, value());
    state.0
}

// Preserve the contextual type of match arms and early returns.
async fn connect(port: bool) -> Result<Box<dyn Send>, String> {
    if value() == 0 { return Ok(Box::new(())); }
    match port {
        true => Ok(Box::new(5u32)),
        false => Ok(Box::new(7i32)),
    }
}
fn is_send<T: Send>(_: T) {}
fn main() {
    is_send(connect(true));
    let mut text = String::new();
    let mut callback = async move |n: u32| {
        text.push('!');
        std::future::ready(()).await;
        text.len() + n as usize
    };
    is_send(callback(1));
    is_send(callback(2));
    let owned = String::from("active");
    let mut task = None;
    let mut submitted = None;
    for line in std::io::stdin().lines() {
        let mut result = 0;
        match line.unwrap().as_str() {
            "start" => {
                // Set up synchronously but defer the first poll until after
                // the save. It must still see the submitting generation.
                let capture = std::cell::Cell::new(value());
                submitted = Some(Runtime.spawn({
                    let before = capture.take();
                    async move {
                        assert_eq!(before, value());
                        before
                    }
                }));
                assert_eq!(capture.get(), 0);
                let mut pending = Box::pin(operation(State(0)));
                let mut cx = Context::from_waker(Waker::noop());
                assert!(pending.as_mut().poll(&mut cx).is_pending());
                task = Some(pending);
            }
            "resume" => {
                let mut pending = task.take().unwrap();
                let mut job = submitted.take().unwrap();
                result = std::thread::spawn(move || {
                    let mut cx = Context::from_waker(Waker::noop());
                    match pending.as_mut().poll(&mut cx) {
                        Poll::Ready(v) => {
                            assert_eq!(job.as_mut().poll(&mut cx), Poll::Ready(v));
                            v
                        }
                        Poll::Pending => panic!(),
                    }
                }).join().unwrap();
            }
            "cancel" => {
                let pending = task.take().unwrap();
                std::thread::spawn(move || drop(pending)).join().unwrap();
            }
            _ => unreachable!(),
        }
        println!("frame {} {:p} {result}:{}", std::process::id(), owned.as_ptr(), value());
    }
}
"#;

#[test]
fn polling_and_cancellation_on_another_thread_restore_the_suspended_version() {
    let p = project();
    // A deep but valid chain of Send obligations can exceed the default
    // trait recursion limit once each async call has its own scoped future.
    let mut original = ASYNC.to_owned();
    let mut last = "connect".to_owned();
    for n in 0..23 {
        original.push_str(&format!(
            "async fn nested{n}(p:bool) -> Result<Box<dyn Send>,String> {{ {last}(p).await }}\n"
        ));
        last = format!("nested{n}");
    }
    let original = original.replace("is_send(connect(", &format!("is_send({last}("));
    let path = app(&p, &original, "");
    let mut live = Session::start(&p, &["--offline"]);
    live.frame("start", "0:1");
    fs::write(&path, original.replace("{ 1 }", "{ 2 }")).unwrap();
    live.expect("Reloaded native");
    for (command, before, after) in [("resume", 1, 2), ("cancel", 2, 1)] {
        writeln!(live.child.stdin.as_mut().unwrap(), "{command}").unwrap();
        live.expect(&format!("dropping {before}/{before}"));
        let result = if command == "resume" { before } else { 0 };
        assert_eq!(
            live.expect("frame "),
            format!("{} {result}:{after}", live.identity)
        );
        if command == "resume" {
            live.frame("start", "0:2");
            fs::write(&path, original.as_bytes()).unwrap();
            live.expect("Restored native");
        }
    }
    live.finish();
}

// Supply a registry dependency entirely offline. Its constructor is only
// linked into a candidate that actually calls the dependency.
#[test]
fn dependency_constructor_is_rejected_before_it_can_run() {
    let p = project();
    let original = r#"
fn value() -> u32 { 1 }
fn main() {
    let note = String::from("held");
    for line in std::io::stdin().lines() {
        line.unwrap();
        println!("frame {} {:p} {}", std::process::id(), note.as_ptr(), value());
    }
}
"#;
    let path = app(&p, original, "[dependencies]\nstartup_marker='0.1.0'\n");
    let workspace = p.0.join("workspace");
    let vendor = p.0.join("vendor");
    let dep = vendor.join("startup_marker");
    fs::create_dir_all(dep.join("src")).unwrap();
    fs::create_dir_all(workspace.join(".cargo")).unwrap();
    fs::write(
        workspace.join(".cargo/config.toml"),
        format!(
            "[source.crates-io]\nreplace-with='vendored'\n[source.vendored]\ndirectory={vendor:?}\n"
        ),
    )
    .unwrap();
    fs::write(
        dep.join("Cargo.toml"),
        "[package]\nname='startup_marker'\nversion='0.1.0'\nedition='2021'\n",
    )
    .unwrap();
    fs::write(
        dep.join(".cargo-checksum.json"),
        r#"{"files":{},"package":null}"#,
    )
    .unwrap();
    let sentinel = p.0.join("started");
    fs::write(
        dep.join("src/lib.rs"),
        r#"
#[used]
#[cfg_attr(target_os="macos", link_section = "__DATA,__mod_init_func")]
#[cfg_attr(target_os="linux", link_section = ".init_array")]
static INIT: extern "C" fn() = mark;
extern "C" fn mark() { let _ = std::fs::write(SENTINEL, "ran"); }
pub fn value() -> u32 { 9 }
"#
        .replace("SENTINEL", &format!("{sentinel:?}")),
    )
    .unwrap();
    let mut live = Session::start(&p, &["--offline"]);
    live.frame("show", "1");
    assert!(!sentinel.exists());
    fs::write(
        &path,
        original.replace("{ 1 }", "{ startup_marker::value() }"),
    )
    .unwrap();
    let message = live.expect("kept the previous");
    assert!(message.contains("initializer"), "{message}");
    live.frame("show", "1");
    assert!(!sentinel.exists());
    fs::write(&path, original.replace("{ 1 }", "{ 2 }")).unwrap();
    live.expect("Reloaded native");
    live.frame("show", "2");
    live.finish();
}

// Private functions with identical spellings have distinct owners. Exercise
// both the edited file's field projection and a same-named worker function
// reached by a saved callback through an import in a child module.
#[test]
fn unverified_worker_only_blocks_entries_it_can_reach() {
    let p = project();
    let main = app(
        &p,
        r#"
mod notes;
mod background;
fn render() -> String { notes::show(42) }
fn main() {
    let label = String::from("session");
    for line in std::io::stdin().lines() {
        line.unwrap();
        println!("frame {} {:p} {} {}", std::process::id(), label.as_ptr(),
            render(), background::run());
    }
}
"#,
        "[dependencies]\nlabels = { package = 'numbers', path = 'numbers' }\n",
    );
    let dir = main.parent().unwrap();
    let notes = dir.join("notes.rs");
    let background = dir.join("background.rs");
    let dep = dir.parent().unwrap().join("numbers");
    fs::create_dir_all(dep.join("src")).unwrap();
    fs::write(
        dep.join("Cargo.toml"),
        "[package]\nname='numbers'\nversion='0.1.0'\nedition='2024'\n",
    )
    .unwrap();
    let numbers = dep.join("src/lib.rs");
    let dependency = "pub fn number(value: u32) -> u32 { value + 0 }\n";
    fs::write(&numbers, dependency).unwrap();
    let view = r#"
pub struct Metadata { pub revision: u32 }
pub fn accessor(meta: &Metadata) -> u32 { meta.revision }
fn revision(value: u32) -> String { format!("{:x}", value) }
pub fn show(value: u32) -> String { revision(value) }
"#;
    let work = r#"
use crate::notes::{Metadata, accessor};
use labels::number as read;
struct Pool;
impl Pool {
    fn spawn(&self, action: impl FnOnce() -> u32) -> u32 { action() }
}
fn revision(value: u32) -> u32 { value + 1 }
fn render() -> u32 { accessor(&Metadata { revision: 6 }) }
mod inner {
    use super::revision as compute;
    pub fn callback(n: u32) -> u32 { compute(n) }
}
fn submit(saved: fn(u32) -> u32) -> u32 {
    Pool.spawn(move || saved(read(render())))
}
pub fn run() -> u32 {
    let saved: fn(u32) -> u32 = inner::callback;
    submit(saved)
}
"#;
    fs::write(&notes, view).unwrap();
    fs::write(&background, work).unwrap();
    let mut live = Session::start(&p, &["--offline"]);
    live.frame("show", "2a 7");
    let upper = view.replace("{:x}", "{:X}");
    fs::write(&notes, &upper).unwrap();
    live.expect("Reloaded native");
    live.frame("show", "2A 7");

    // Reject the other entry, including on the general extraction path.
    fs::write(&background, work.replace("value + 1", "value + 2")).unwrap();
    let reason = live.expect("kept the previous");
    assert!(reason.contains("verified action boundary"), "{reason}");
    live.frame("show", "2A 7");
    fs::write(&background, work).unwrap();
    fs::write(&numbers, dependency.replace("value + 0", "value + 1")).unwrap();
    let reason = live.expect("kept the previous");
    assert!(reason.contains("verified action boundary"), "{reason}");
    live.frame("show", "2A 7");
    fs::write(&numbers, dependency).unwrap();
    fs::write(&notes, view).unwrap();
    live.expect("Restored native");
    live.frame("show", "2a 7");
    live.finish();
}
