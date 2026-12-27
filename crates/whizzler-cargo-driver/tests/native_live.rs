//! Run the CLI against real sources. Readiness and reload acknowledgements
//! drive the test. No timing assumptions about the compiler or the watcher.
#![cfg(any(target_os = "macos", target_os = "linux"))]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant, SystemTime};

const MAIN: &str = include_str!("native_live/notebook.rs");
const LIB: &str = "pub fn decorate(s: &str) -> String { format!(\"({s})\") }\n";
const REVERSE: &str = r#"pub fn decorate(s: &str) -> String {
    if cfg!(debug_assertions) || !cfg!(feature = "labels") { return "wrong-profile".into(); }
    backwards(s)
}
fn backwards(s: &str) -> String { s.chars().rev().collect() }
"#;
const MANIFEST: &str = r#"[package]
name = "notebook"
version = "0.1.0"
edition = "2024"
[dependencies]
labels = { package = "rules", path = "../rules" }
"#;
const WORKSPACE: &str = r#"[workspace]
members = ["notebook", "rules"]
resolver = "2"
[profile.dev.package.rules]
debug-assertions = false
"#;
const RULES: &str = r#"[package]
name = "rules"
version = "0.1.0"
edition = "2021"
[features]
default = ["labels"]
labels = []
"#;

struct Project(PathBuf);
impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn reader(stream: impl Read + Send + 'static, tx: Sender<String>) {
    std::thread::spawn(move || {
        for line in BufReader::new(stream).lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
}

struct Session {
    child: Child,
    messages: Receiver<String>,
    identity: String,
}

impl Drop for Session {
    fn drop(&mut self) {
        drop(self.child.stdin.take());
        let until = Instant::now() + Duration::from_secs(3);
        while self.child.try_wait().ok().flatten().is_none() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(25));
        }
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

impl Session {
    fn start(project: &Project, args: &[&str]) -> Self {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_whizzler"));
        cmd.current_dir(project.0.join("workspace"))
            .args(["live", "--native"])
            .args(args)
            .env("CARGO_NET_OFFLINE", "true")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (key, _) in std::env::vars_os() {
            let name = key.to_string_lossy();
            if name.starts_with("WHIZZLER")
                || name.starts_with("__WHIZZLER")
                || matches!(name.as_ref(), "CARGO_BUILD_TARGET" | "CARGO_TARGET_DIR")
            {
                cmd.env_remove(key);
            }
        }
        let mut child = cmd
            .env("WHIZZLER_HOME", project.0.join("home"))
            .env("NO_COLOR", "1")
            .env("CARGO_TERM_COLOR", "never")
            .spawn()
            .unwrap();
        let (tx, messages) = mpsc::channel();
        reader(child.stdout.take().unwrap(), tx.clone());
        reader(child.stderr.take().unwrap(), tx);
        let session = Self {
            child,
            messages,
            identity: String::new(),
        };
        session.expect("Attached native PID");
        session
    }

    fn expect(&self, expected: &str) -> String {
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            let line = self
                .messages
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap_or_else(|e| panic!("waiting for {expected}: {e}"));
            eprintln!("{line}");
            if line.contains(expected) {
                return line;
            }
            assert!(
                ![
                    "kept the previous",
                    "Reloaded native",
                    "Restored native",
                    "frame "
                ]
                .iter()
                .any(|s| line.contains(s)),
                "unexpected {line}, expected {expected}"
            );
        }
    }

    fn frame(&mut self, command: &str, expected: &str) {
        writeln!(self.child.stdin.as_mut().unwrap(), "{command}").unwrap();
        let line = self.expect("frame ");
        let id = line
            .split_whitespace()
            .take(3)
            .collect::<Vec<_>>()
            .join(" ");
        if self.identity.is_empty() {
            self.identity = id;
        }
        assert_eq!(line, format!("{} {expected}", self.identity));
    }

    fn finish(mut self) {
        drop(self.child.stdin.take());
        let until = Instant::now() + Duration::from_secs(15);
        while self.child.try_wait().unwrap().is_none() {
            assert!(
                Instant::now() < until,
                "live did not follow the child's exit"
            );
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(self.child.wait().unwrap().success());
    }
}

fn project() -> Project {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let nonce = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "native-live-{}-{nonce}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&path).unwrap();
    Project(path)
}

#[test]
fn a_superseded_build_never_reaches_the_callback() {
    let p = project();
    let workspace = p.0.join("workspace");
    let main = workspace.join("src/main.rs");
    let lib = workspace.join("src/lib.rs");
    fs::create_dir_all(workspace.join("src")).unwrap();
    fs::write(
        workspace.join("Cargo.toml"),
        r#"[package]
name="print-card"
version="0.1.0"
edition="2021"
"#,
    )
    .unwrap();
    let app = r#"
fn caption() -> String { format!("a{}", print_card::number()) }
fn main() {
    let f:fn()->String=caption;
    let note=String::from("note");
    for line in std::io::stdin().lines() {
        line.unwrap();
        println!("frame {} {:p} {}",std::process::id(),note.as_ptr(),f());
    }
}
"#;
    fs::write(&main, app).unwrap();
    fs::write(&lib, "pub fn number() -> u32 {1}").unwrap();
    // This build script gives the test a deterministic window to save another
    // edit. Neither the app nor the watcher needs an extra testing hook.
    let barrier = p.0.join("building");
    fs::write(
        workspace.join("build.rs"),
        r#"
fn main(){
    println!("cargo:rerun-if-changed=src/main.rs");
    if std::fs::read_to_string("src/main.rs").unwrap().contains("slow") {
        let path=std::path::Path::new(BARRIER);
        std::fs::write(path,"waiting").unwrap();
        for _ in 0..3000 {
            if !path.exists(){return;}
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("second save never arrived");
    }
}
"#
        .replace("BARRIER", &format!("{barrier:?}")),
    )
    .unwrap();
    let mut live = Session::start(&p, &[]);
    live.frame("show", "a1");
    fs::write(&main, app.replace("a{}", "slow{}")).unwrap();
    let deadline = Instant::now() + Duration::from_secs(90);
    while !barrier.exists() {
        assert!(
            Instant::now() < deadline,
            "compiler never reached the barrier"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    live.frame("show", "a1");
    fs::write(&main, app.replace("a{}", "fast{}")).unwrap();
    fs::write(&lib, "pub fn number() -> u32 {2}").unwrap();
    fs::remove_file(&barrier).unwrap();
    live.expect("Reloaded native");
    live.frame("show", "fast2");
    // Reverting just the binary must remove its replacement while retaining
    // the library entry. A merge into the previous table would leave fast2.
    fs::write(&main, app).unwrap();
    live.expect("Reloaded native");
    live.frame("show", "a2");
    live.finish();
}

#[test]
fn saved_callback_and_suspended_futures_survive_reload_rejection_and_undo() {
    let p = project();
    let workspace = p.0.join("workspace");
    let main = workspace.join("notebook/src/main.rs");
    let lib = workspace.join("rules/src/render.rs");
    let manifest = workspace.join("notebook/Cargo.toml");
    fs::create_dir_all(main.parent().unwrap()).unwrap();
    fs::create_dir_all(lib.parent().unwrap()).unwrap();
    fs::write(workspace.join("Cargo.toml"), WORKSPACE).unwrap();
    fs::write(&manifest, MANIFEST).unwrap();
    fs::write(workspace.join("rules/Cargo.toml"), RULES).unwrap();
    fs::write(
        workspace.join("rules/src/lib.rs"),
        "pub mod render;\npub use render::decorate;\npub static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);\n",
    )
    .unwrap();
    fs::write(&main, MAIN).unwrap();
    fs::write(&lib, LIB).unwrap();

    let mut live = Session::start(&p, &["--offline", "--debounce=100ms", "--", "notebook"]);
    live.frame("pending", "1:(hello) A-(hello) -");
    let v2 = MAIN
        .replace("A-{}", "B-{}")
        .replace("{first}/", "v2:{first}/");
    fs::write(&main, &v2).unwrap();
    fs::write(&lib, REVERSE).unwrap();
    live.expect("Reloaded native");
    live.frame("resume", "2:OLLEH B-OLLEH A-(hello)/A-(hello)");
    live.frame("pending", "3:OLLEH B-OLLEH -");

    // Only the library changes. The already patched binary also needs to see it.
    let bracket = LIB.replace("({s})", "[{s}]");
    fs::write(&lib, &bracket).unwrap();
    live.expect("Reloaded native");
    live.frame("resume", "4:[HELLO] B-[HELLO] v2:B-OLLEH/B-OLLEH");
    live.frame("pending", "5:[HELLO] B-[HELLO] -");
    live.frame("cancel", "6:[HELLO] B-[HELLO] -");

    // No partial activation, even if another file in the same save is valid.
    let v3 = v2.replace("B-{}", "C-{}");
    fs::write(&main, &v3).unwrap();
    fs::write(&lib, "pub fn decorate(s: &str) -> String { 7 }").unwrap();
    live.expect("kept the previous");
    live.frame("pending", "7:[HELLO] B-[HELLO] -");
    fs::write(&lib, "pub fn decorate(").unwrap();
    live.expect("kept the previous");
    live.frame("show", "8:[HELLO] B-[HELLO] -");
    fs::write(&lib, LIB.replace("&str", "&String")).unwrap();
    live.expect("kept the previous");
    live.frame("show", "9:[HELLO] B-[HELLO] -");
    fs::write(&lib, &bracket).unwrap();
    fs::write(
        &main,
        v3.replace(
            "struct Signal(AtomicUsize)",
            "struct Signal(AtomicUsize, usize)",
        ),
    )
    .unwrap();
    live.expect("kept the previous");
    live.frame("show", "10:[HELLO] B-[HELLO] -");
    fs::write(&main, &v3).unwrap();
    fs::write(&manifest, format!("{MANIFEST}\n# changed\n")).unwrap();
    live.expect("kept the previous");
    live.frame("resume", "11:[HELLO] B-[HELLO] v2:B-[HELLO]/B-[HELLO]");
    // This is valid, ordinary Rust. It cannot be copied into a second image
    // without access to the original app's static, so it must fail closed.
    fs::write(
        &lib,
        r#"pub fn decorate(s: &str) -> String {
        format!("{}:{s}", crate::CALLS.load(std::sync::atomic::Ordering::Relaxed))
    }"#,
    )
    .unwrap();
    fs::write(&manifest, MANIFEST).unwrap();
    let reason = live.expect("kept the previous");
    assert!(reason.contains("outside the isolated native functions"));
    live.frame("show", "12:[HELLO] B-[HELLO] -");
    fs::write(&lib, &bracket).unwrap();
    fs::write(
        &main,
        v3.replace("items.to_vec()", "items.iter().rev().cloned().collect()"),
    )
    .unwrap();
    live.expect("Reloaded native");
    live.frame("list", "13:[HELLO] C-[HELLO] ☀,é:é");
    live.frame("pending", "14:[HELLO] C-[HELLO] -");
    fs::write(&main, MAIN).unwrap();
    fs::write(&lib, LIB).unwrap();
    live.expect("Restored native");
    live.frame("resume", "15:(HELLO) A-(HELLO) v2:C-[HELLO]/C-[HELLO]");
    live.frame("list", "16:(HELLO) A-(HELLO) é,☀:é");

    live.finish();
    assert_eq!(fs::read_to_string(&manifest).unwrap(), MANIFEST);
    assert_eq!(fs::read_to_string(&main).unwrap(), MAIN);
    assert_eq!(fs::read_to_string(&lib).unwrap(), LIB);
    assert_eq!(
        fs::read_to_string(workspace.join("rules/Cargo.toml")).unwrap(),
        RULES
    );
    assert_eq!(
        fs::read_to_string(workspace.join("Cargo.toml")).unwrap(),
        WORKSPACE
    );
    assert!(!workspace.join("target").exists());
    assert!(!workspace.join("Cargo.lock").exists());
}
