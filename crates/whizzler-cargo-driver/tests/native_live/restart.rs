//! Restart through the real CLI while the unmodified application owns
//! stdin. A successful replacement must itself remain a native session.
use super::{Project, Session, project};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    time::{Duration, Instant},
};

const MANIFEST: &str = r#"[package]
name="journal"
version="0.1.0"
edition="2021"
[features]
enabled=[]
"#;
const APP: &str = r#"
fn score() -> u32 { 7 }
fn main() {
    assert!(cfg!(feature = "enabled"));
    assert_eq!(std::env::args().nth(1).as_deref(), Some("--restart"));
    assert_eq!(std::env::var("NO_COLOR").as_deref(), Ok("1"));
    assert!(std::path::Path::new("src/main.rs").is_file());
    let note = String::from("note");
    let mut count = 0;
    for line in std::io::stdin().lines() {
        count += 1;
        println!("frame {} {:p} {} {} {} {}", std::process::id(), note.as_ptr(),
            count, env!("CARGO_PKG_VERSION"), score(), line.unwrap());
    }
}
"#;

fn create() -> (Project, PathBuf) {
    let p = project();
    let root = p.0.join("workspace");
    let main = root.join("src/main.rs");
    fs::create_dir_all(main.parent().unwrap()).unwrap();
    fs::write(root.join("Cargo.toml"), MANIFEST).unwrap();
    fs::write(&main, APP).unwrap();
    (p, main)
}

fn start(p: &Project) -> Session {
    Session::start(
        p,
        &[
            "--features=enabled",
            "--bin=journal",
            "--offline",
            "--",
            "--restart",
        ],
    )
}

fn ticket(live: &Session) -> String {
    let reason = live.expect("kept the previous version");
    assert!(reason.contains("host") || reason.contains("signature"));
    let prompt = live.expect("whizzler live --native --restart ");
    prompt.split_whitespace().last().unwrap().to_owned()
}

fn approve(p: &Project, ticket: &str, accepted: bool) {
    // The controller can run outside the workspace. Its argv and environment
    // are never used to start the app.
    let result = Command::new(env!("CARGO_BIN_EXE_whizzler"))
        .current_dir(&p.0)
        .env("WHIZZLER_HOME", p.0.join("home"))
        .env("NO_COLOR", "controller")
        .args(["live", "--native", "--restart", ticket])
        .output()
        .unwrap();
    assert_eq!(result.status.success(), accepted, "{result:?}");
    if accepted {
        assert!(String::from_utf8_lossy(&result.stderr).contains("Restarted"));
    }
}

#[test]
fn approved_revision_relaunches_once_and_reattaches_to_the_new_workspace() {
    let (p, main) = create();
    let root = p.0.join("workspace");
    let manifest = root.join("Cargo.toml");
    let extra = root.join("extra/src/lib.rs");
    let mut live = start(&p);
    live.frame("first", "1 0.1.0 7 first");
    let old_pid = live.identity.split_whitespace().nth(1).unwrap().to_owned();

    let staged = p.0.join("extra");
    fs::create_dir_all(staged.join("src")).unwrap();
    fs::write(
        staged.join("Cargo.toml"),
        MANIFEST.replace("journal", "extra"),
    )
    .unwrap();
    fs::write(staged.join("src/lib.rs"), "pub fn points() -> u32 { 23 }").unwrap();
    let updated = format!(
        "{}\n[dependencies]\nextra={{path='extra'}}\n",
        MANIFEST.replace("0.1.0", "0.2.0")
    );
    let mut save = p.stage(&[
        (&manifest, &updated),
        (&main, &APP.replace("{ 7 }", "{ extra::points() }")),
    ]);
    save.rename(staged.clone(), root.join("extra"));
    save.publish();
    let id = ticket(&live);
    live.frame("still here", "2 0.1.0 7 still here");
    let mut wrong = id.clone();
    let last = wrong.pop().unwrap();
    wrong.push(if last == '0' { '1' } else { '0' });
    approve(&p, &wrong, false);
    live.frame("unchanged", "3 0.1.0 7 unchanged");
    approve(&p, &id, true);
    live.expect("Attached native PID");
    live.identity.clear();
    live.frame("fresh", "1 0.2.0 23 fresh");
    assert_ne!(live.identity.split_whitespace().nth(1).unwrap(), old_pid);
    approve(&p, &id, false);

    p.save(&[(&extra, "pub fn points() -> u32 { 42 }")]);
    live.expect("Reloaded native");
    live.frame("edit", "2 0.2.0 42 edit");
    // Reuse the first slot, removing the crate and restoring the manifest.
    let mut save = p.stage(&[(&manifest, MANIFEST), (&main, APP)]);
    save.rename(root.join("extra"), staged);
    save.publish();
    let second = ticket(&live);
    assert_ne!(id, second);
    approve(&p, &id, false);
    live.frame("waiting", "3 0.2.0 42 waiting");
    approve(&p, &second, true);
    live.expect("Attached native PID");
    live.identity.clear();
    live.frame("again", "1 0.1.0 7 again");
    live.finish();
    approve(&p, &second, false);
    assert!(!root.join("Cargo.lock").exists());
    assert!(!root.join("target").exists());
    assert_eq!(fs::read_to_string(&main).unwrap(), APP);
    assert_eq!(fs::read_to_string(&manifest).unwrap(), MANIFEST);
}

#[test]
fn saved_or_unreadable_inputs_undo_and_broken_builds_revoke_approval() {
    let (p, main) = create();
    let mut live = start(&p);
    live.frame("before", "1 0.1.0 7 before");
    let edit = APP.replace("count = 0", "count = 100");
    fs::write(&main, &edit).unwrap();
    let first = ticket(&live);
    fs::write(&main, APP).unwrap();
    approve(&p, &first, false);
    live.expect("Unchanged");
    live.frame("undo", "2 0.1.0 7 undo");

    fs::write(&main, &edit).unwrap();
    let next = ticket(&live);
    approve(&p, &first, false);
    let bad_link = p.0.join("workspace/invalid");
    std::os::unix::fs::symlink(&p.0, &bad_link).unwrap();
    approve(&p, &next, false);
    live.expect("kept the previous");
    live.frame("unreadable", "3 0.1.0 7 unreadable");
    fs::remove_file(bad_link).unwrap();
    fs::write(&main, edit.replace("count = 100", "count = missing()")).unwrap();
    live.expect("kept the previous");
    live.expect("no restart for native revision");
    approve(&p, &next, false);
    live.frame("broken", "4 0.1.0 7 broken");
    fs::write(&main, APP.replace("{ 7 }", "{ 9 }")).unwrap();
    live.expect("Reloaded native");
    live.frame("later", "5 0.1.0 9 later");
    live.finish();
}

#[test]
fn a_slow_replacement_never_blocks_undo_or_supersedes_later_saves() {
    let (p, main) = create();
    let barrier = p.0.join("building");
    fs::write(
        p.0.join("workspace/build.rs"),
        r#"
fn main() {
    println!("cargo:rerun-if-changed=src/main.rs");
    if std::fs::read_to_string("src/main.rs").unwrap().contains("count = 100") {
        std::fs::write(BARRIER, "waiting").unwrap();
        std::thread::sleep(std::time::Duration::from_secs(60));
        panic!("superseded build should have stopped");
    }
}
"#
        .replace("BARRIER", &format!("{barrier:?}")),
    )
    .unwrap();
    let mut live = start(&p);
    live.frame("before", "1 0.1.0 7 before");
    fs::write(&main, APP.replace("count = 0", "count = 100")).unwrap();
    live.expect("kept the previous");
    let until = Instant::now() + Duration::from_secs(90);
    while !barrier.exists() {
        assert!(
            Instant::now() < until,
            "replacement build did not reach script"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    live.frame("building", "2 0.1.0 7 building");
    fs::write(&main, APP).unwrap();
    live.expect("Unchanged");
    live.frame("cancelled", "3 0.1.0 7 cancelled");
    fs::write(&main, APP.replace("count = 0", "count = 200")).unwrap();
    let id = ticket(&live);
    live.frame("ready", "4 0.1.0 7 ready");
    approve(&p, &id, true);
    live.expect("Attached native PID");
    live.identity.clear();
    live.frame("new", "201 0.1.0 7 new");
    live.finish();
}

#[test]
fn warmed_target_rebuilds_script_inputs_even_if_their_size_and_mtime_are_restored() {
    let (p, main) = create();
    let root = p.0.join("workspace");
    let version = root.join("version.txt");
    fs::write(&version, "old").unwrap();
    let mtime = fs::metadata(&version).unwrap().modified().unwrap();
    fs::write(
        root.join("build.rs"),
        r#"
fn main() {
    println!("cargo:rerun-if-changed=version.txt");
    println!("cargo:rustc-env=LEVEL={}", std::fs::read_to_string("version.txt").unwrap());
}
"#,
    )
    .unwrap();
    // This version has zero live functions. The next app adds one, after
    // which normal body-only reloads work again.
    let text = APP.replace("CARGO_PKG_VERSION", "LEVEL");
    fs::write(
        &main,
        text.replace("fn score() -> u32 { 7 }", "")
            .replace("score(), line", "7, line"),
    )
    .unwrap();
    let mut live = start(&p);
    live.frame("old", "1 old 7 old");
    let write = |mut save: super::Save, value: &str| {
        let staged = p.0.join("version.txt");
        fs::write(&staged, value).unwrap();
        fs::File::options()
            .write(true)
            .open(&staged)
            .unwrap()
            .set_modified(mtime)
            .unwrap();
        save.rename(staged, version.clone());
        save.publish();
        assert_eq!(fs::metadata(&version).unwrap().modified().unwrap(), mtime);
    };
    write(p.stage(&[(&main, &text)]), "one");
    let stale = ticket(&live);
    write(p.stage(&[]), "two");
    let fresh = ticket(&live);
    approve(&p, &stale, false);
    live.frame("old", "2 old 7 old");
    approve(&p, &fresh, true);
    live.expect("Attached native PID");
    live.identity.clear();
    live.frame("new", "1 two 7 new");
    p.save(&[(&main, &text.replace("{ 7 }", "{ 8 }"))]);
    live.expect("Reloaded native");
    live.frame("edit", "2 two 8 edit");
    live.finish();
}

#[test]
fn startup_exec_keeps_the_owned_pid_and_rebinds_counters_after_restart() {
    let (p, main) = create();
    let app = r#"
use std::os::unix::process::CommandExt;
use std::sync::atomic::{AtomicUsize, Ordering};
static TOTAL: AtomicUsize = AtomicUsize::new(0);
fn increment() -> usize { TOTAL.fetch_add(1, Ordering::SeqCst) }
fn main() {
    if std::env::var_os("JOURNAL_PROBE").is_some() { return; }
    let pid = std::process::id().to_string();
    if let Ok(original) = std::env::var("JOURNAL_EXEC_PID") {
        assert_eq!(pid, original);
    } else {
        // The other process knows this build's private key. Refuse it
        // without consuming the real startup exec's chance to connect.
        let exe = std::env::current_exe().unwrap();
        let probe = std::process::Command::new(&exe)
            .env("JOURNAL_PROBE", "1")
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status().unwrap();
        assert!(!probe.success());
        let error = std::process::Command::new(exe)
            .args(std::env::args_os().skip(1))
            .env("JOURNAL_EXEC_PID", pid)
            .exec();
        panic!("exec failed: {error}");
    }
    assert_eq!(std::env::args().nth(1).as_deref(), Some("--restart"));
    for line in std::io::stdin().lines() {
        line.unwrap();
        println!("frame {pid} {:p} {} {}", TOTAL.as_ptr(), increment(), TOTAL.load(Ordering::SeqCst));
    }
}
"#;
    fs::write(&main, app).unwrap();
    let mut live = start(&p);
    live.frame("first", "0 1");
    let old_pid = live.identity.split_whitespace().nth(1).unwrap().to_owned();
    fs::write(&main, app.replace("fetch_add(1", "fetch_add(7")).unwrap();
    live.expect("Reloaded native");
    live.frame("edit", "1 8");
    fs::write(&main, app).unwrap();
    live.expect("Restored native");
    live.frame("undo", "8 9");

    let revised = app.replace("new(0)", "new(20)");
    fs::write(&main, &revised).unwrap();
    let id = ticket(&live);
    live.frame("waiting", "9 10");
    approve(&p, &id, true);
    live.expect("Attached native PID");
    live.identity.clear();
    live.frame("new", "20 21");
    assert_ne!(live.identity.split_whitespace().nth(1).unwrap(), old_pid);
    approve(&p, &id, false);
    fs::write(&main, revised.replace("fetch_add(1", "fetch_add(8")).unwrap();
    live.expect("Reloaded native");
    live.frame("edit", "21 29");
    fs::write(&main, revised).unwrap();
    live.expect("Restored native");
    live.frame("undo", "29 30");
    live.finish();
}
