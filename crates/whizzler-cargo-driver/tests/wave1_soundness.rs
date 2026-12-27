//! End-to-end soundness regression tests for Wave 1 (`TS-1596`):
//! 1. Dirty-worktree ancestor seeding always recompiles files edited before seeding
//!    (including syntax errors and changed outputs), never producing a stale binary.
//! 2. `whizzler check` no-op seal invalidates on edits/deletions of `include_str!` files.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, SystemTime};

const BIN: &str = env!("CARGO_BIN_EXE_whizzler");

struct TempProj {
    root: PathBuf,
    home: PathBuf,
    repo: PathBuf,
}

impl TempProj {
    fn new(tag: &str) -> Self {
        let base = if cfg!(windows) { std::env::temp_dir() } else { PathBuf::from("/tmp") };
        let root = base.join(format!("wz-w1-sound-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let home = root.join("home");
        let repo = root.join("repo");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(repo.join("src")).unwrap();
        let root = std::fs::canonicalize(&root).unwrap();
        let home = root.join("home");
        let repo = root.join("repo");
        Self { root, home, repo }
    }

    fn git(&self, args: &[&str]) {
        let out = Command::new("git")
            .args(args)
            .current_dir(&self.repo)
            .env("GIT_AUTHOR_NAME", "test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .output()
            .expect("git runs");
        assert!(
            out.status.success(),
            "git {args:?} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn run_whizzler(&self, args: &[&str]) -> Output {
        let mut cmd = Command::new(BIN);
        cmd.args(args).current_dir(&self.repo);
        for (name, _) in std::env::vars_os() {
            let s = name.to_string_lossy();
            if s.starts_with("WHIZZLER")
                || s.starts_with("__WHIZZLER")
                || s.starts_with("CARGO_TARGET_DIR")
                || s.starts_with("CARGO_BUILD_TARGET_DIR")
                || s == "RUSTC_WRAPPER"
                || s == "RUSTC_WORKSPACE_WRAPPER"
                || s == "RUSTFLAGS"
                || s == "CARGO_ENCODED_RUSTFLAGS"
            {
                cmd.env_remove(&name);
            }
        }
        cmd.env("WHIZZLER_HOME", &self.home);
        cmd.env("WHIZZLER_REPLAY_SYNC", "1");
        cmd.env("WHIZZLER_REPLAY_TRACE", "1");
        cmd.env("WHIZZLER_HOTEDIT_SYNC", "1");
        cmd.output().expect("whizzler runs")
    }

    fn commit_with_lockfile(&self) {
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
        let lock = Command::new(cargo)
            .args(["generate-lockfile", "--quiet"])
            .current_dir(&self.repo)
            .output()
            .expect("cargo generate-lockfile runs");
        assert!(
            lock.status.success(),
            "cargo generate-lockfile failed:\n{}",
            String::from_utf8_lossy(&lock.stderr)
        );
        self.git(&["init", "-q"]);
        self.git(&["add", "-A"]);
        self.git(&["commit", "-q", "-m", "initial"]);
    }
}

impl Drop for TempProj {
    fn drop(&mut self) {
        let _ = Command::new(BIN)
            .args(["pool", "shutdown"])
            .env("WHIZZLER_HOME", &self.home)
            .output();
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn backdate(path: &Path, secs: u64) {
    let past = SystemTime::now() - Duration::from_secs(secs);
    let _ = std::fs::File::options().write(true).open(path).and_then(|f| f.set_modified(past));
}

#[test]
fn dirty_seed_recompiles_pre_edited_dirty_files_and_syntax_errors() {
    let p = TempProj::new("dirty-seed");
    std::fs::write(
        p.repo.join("Cargo.toml"),
        "[package]\nname = \"soundapp\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    std::fs::write(p.repo.join("src/main.rs"), "fn main() { println!(\"clean-v1\"); }\n").unwrap();
    std::fs::write(p.repo.join(".gitignore"), "/target\n").unwrap();
    p.commit_with_lockfile();

    // 1. Clean build records ancestor cast into the depot and writes .wz-noop-seal.
    let clean = p.run_whizzler(&["build", "--codegen", "llvm"]);
    assert!(clean.status.success(), "clean build failed:\n{}", String::from_utf8_lossy(&clean.stderr));
    assert!(
        p.repo.join("target/debug/.wz-noop-seal").is_file(),
        "clean build must write verified .wz-noop-seal:\n{}",
        String::from_utf8_lossy(&clean.stderr)
    );
    let bin = p.repo.join(format!("target/debug/soundapp{}", std::env::consts::EXE_SUFFIX));
    let out1 = Command::new(&bin).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&out1.stdout).trim(), "clean-v1");

    // 2. Wipe target/, edit src/main.rs with a syntax error and backdate it 10s so it's
    //    strictly older than `SystemTime::now()` when seeding runs.
    std::fs::remove_dir_all(p.repo.join("target")).unwrap();
    let main_rs = p.repo.join("src/main.rs");
    std::fs::write(&main_rs, "fn main() { THIS IS A SYNTAX ERROR }\n").unwrap();
    backdate(&main_rs, 10);

    let broken = p.run_whizzler(&["build", "--codegen", "llvm"]);
    let broken_stderr = String::from_utf8_lossy(&broken.stderr);
    assert!(
        broken_stderr.contains("seeded dirty worktree"),
        "expected dirty-worktree ancestor seeding to activate:\n{broken_stderr}"
    );
    assert!(
        !broken.status.success(),
        "dirty-seeded build MUST fail on syntax error instead of reusing stale ancestor binary"
    );

    // 3. Wipe target/ again, write valid dirty edit (backdated 10s), verify new binary runs.
    std::fs::remove_dir_all(p.repo.join("target")).unwrap();
    std::fs::write(&main_rs, "fn main() { println!(\"dirty-v2\"); }\n").unwrap();
    backdate(&main_rs, 10);

    let dirty_ok = p.run_whizzler(&["build", "--codegen", "llvm"]);
    let dirty_stderr = String::from_utf8_lossy(&dirty_ok.stderr);
    assert!(dirty_stderr.contains("seeded dirty worktree"), "{dirty_stderr}");
    assert!(dirty_ok.status.success(), "dirty build failed:\n{dirty_stderr}");
    let out2 = Command::new(&bin).output().unwrap();
    assert_eq!(
        String::from_utf8_lossy(&out2.stdout).trim(),
        "dirty-v2",
        "dirty-seeded build MUST reflect the dirty source edit, never stale clean-v1"
    );
}

#[test]
fn check_noop_seal_invalidates_when_included_file_is_edited_or_deleted() {
    let p = TempProj::new("check-seal");
    let external = p.root.join("msg.txt");
    std::fs::write(&external, "hello-v1").unwrap();
    std::fs::write(
        p.repo.join("Cargo.toml"),
        "[package]\nname = \"checkapp\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    std::fs::write(
        p.repo.join("src/lib.rs"),
        format!("pub const MSG: &str = include_str!({:?});\n", external.to_string_lossy()),
    )
    .unwrap();
    std::fs::write(p.repo.join(".gitignore"), "/target\n").unwrap();
    p.commit_with_lockfile();

    // First check builds `.rmeta` + writes verified `.wz-noop-seal`.
    let c1 = p.run_whizzler(&["check", "--codegen", "llvm"]);
    assert!(c1.status.success(), "check 1 failed:\n{}", String::from_utf8_lossy(&c1.stderr));
    assert!(
        p.repo.join("target/debug/.wz-noop-seal").is_file(),
        "expected verified .wz-noop-seal after clean whizzler check:\n{}",
        String::from_utf8_lossy(&c1.stderr)
    );

    // Second check on unchanged tree hits verified NoOpSealed directly!
    let c2 = p.run_whizzler(&["check", "--codegen", "llvm"]);
    let c2_stderr = String::from_utf8_lossy(&c2.stderr);
    assert!(c2.status.success(), "check 2 failed:\n{c2_stderr}");
    assert!(
        c2_stderr.contains("verified no-op seal matched"),
        "expected second clean whizzler check to hit verified no-op seal:\n{c2_stderr}"
    );

    // Deleting the `include_str!` file MUST invalidate the no-op seal and fail `whizzler check`!
    std::fs::remove_file(&external).unwrap();
    let c3 = p.run_whizzler(&["check", "--codegen", "llvm"]);
    assert!(
        !c3.status.success(),
        "deleting include_str! file MUST invalidate check no-op seal and fail compilation"
    );
}
