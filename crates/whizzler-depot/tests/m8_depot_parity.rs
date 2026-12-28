//! Milestone 8B cross-platform & Windows depot parity integration tests:
//! - Executable hard-linking (`frozen_exec_leaf` for `.so`/`.dll`/`.dylib`/`build-script-*`)
//! - Windows & Unix build-script shim recognition, sidecar reading, cache hit, & `.wz-open-script.json`
//! - Cross-platform pure-Rust Git index caching (`.idx`/`.blobs`), `DirStatCacheCtx`, & `.wzid` reuse

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use whizzler_depot::{
    claim_root_dir, clones_switched_off, frozen_exec_leaf, hash_of_bytes, materialize_build_script_shim,
    read_build_script_shim, run_build_script_shim, same_file_identity, wears_shim, CargoFacts, CastRecording,
    CastRequest, CastTry, Depot, Duplication, InodeStamp, UnitOutput,
};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);
static ENV_LOCK: Mutex<()> = Mutex::new(());

fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "wzdepot-m8parity-{tag}-{}-{}",
        std::process::id(),
        TEST_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir.canonicalize().expect("canonical scratch dir")
}

struct TestEnvGuard {
    saved: Vec<(String, Option<OsString>)>,
    _lock: MutexGuard<'static, ()>,
}

impl TestEnvGuard {
    fn lock() -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        Self { saved: Vec::new(), _lock: lock }
    }

    fn put(&mut self, name: &str, value: Option<&str>) {
        if !self.saved.iter().any(|(n, _)| n == name) {
            self.saved.push((name.to_string(), std::env::var_os(name)));
        }
        // SAFETY: serialized under `ENV_LOCK` for the duration of the test.
        unsafe {
            match value {
                Some(v) => std::env::set_var(name, v),
                None => std::env::remove_var(name),
            }
        }
    }
}

impl Drop for TestEnvGuard {
    fn drop(&mut self) {
        for (name, value) in self.saved.drain(..).rev() {
            // SAFETY: `ENV_LOCK` is still held here.
            unsafe {
                match value {
                    Some(v) => std::env::set_var(&name, v),
                    None => std::env::remove_var(&name),
                }
            }
        }
    }
}

struct SimpleFacts {
    top: PathBuf,
}

impl CargoFacts for SimpleFacts {
    fn config_moves_yard(&self, _dir: &Path) -> bool {
        false
    }

    fn tree_top(&self, _dir: &Path) -> Option<PathBuf> {
        Some(self.top.clone())
    }
}

fn run_git(dir: &Path, args: &[&str]) {
    let clean_args: Vec<&str> = args
        .iter()
        .map(|&a| {
            if cfg!(windows) && !a.starts_with(r"\\?\UNC\") {
                a.strip_prefix(r"\\?\").unwrap_or(a)
            } else {
                a
            }
        })
        .collect();
    let status = Command::new("git")
        .args(["-c", "user.name=wz", "-c", "user.email=wz@example.invalid", "-c", "commit.gpgsign=false"])
        .args(["-c", "init.defaultBranch=main", "-c", "core.hooksPath=/dev/null", "-c", "core.autocrlf=false"])
        .args(&clean_args)
        .current_dir(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run git");
    assert!(status.success(), "git {clean_args:?} failed");
}

#[test]
fn m8_frozen_exec_leaf_and_hard_linking_across_platforms() {
    for yes in [
        "build-script-build",
        "build-script-build.exe",
        "build_script_build-0123",
        "build_script_build-0123.exe",
        "libproc.dylib",
        "libproc.so",
        "proc_macro.dll",
        "PROC_MACRO.DLL",
    ] {
        assert!(frozen_exec_leaf(OsStr::new(yes)), "{yes} must match frozen_exec_leaf");
    }
    for no in ["libfoo.rlib", "libfoo.rmeta", "app", "app.exe", "foo.pdb", "foo.d"] {
        assert!(!frozen_exec_leaf(OsStr::new(no)), "{no} must not match frozen_exec_leaf");
    }

    let _env = TestEnvGuard::lock();
    if clones_switched_off() {
        return;
    }

    let base = scratch_dir("hardlink-exec");
    let depot_root = base.join("depot");
    claim_root_dir(&depot_root).unwrap();
    let depot = Depot::at(&depot_root);

    let leaf = if cfg!(windows) {
        "proc_macro-abcd.dll"
    } else if cfg!(target_os = "macos") {
        "libproc_macro-abcd.dylib"
    } else {
        "libproc_macro-abcd.so"
    };
    let payload = vec![b'E'; 16 * 1024];
    let src = base.join("wt1").join(leaf);
    std::fs::create_dir_all(src.parent().unwrap()).unwrap();
    std::fs::write(&src, &payload).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&src, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    let key = hash_of_bytes(&payload);
    let receipt = depot.put_file(&src, &key).unwrap();
    let bare = depot.bare_path(&key);
    assert_eq!(receipt.method, Duplication::HardLinked, "frozen exec must hard-link on ingest");
    assert!(same_file_identity(&src, &bare));

    let dst = base.join("wt2").join("deps").join(leaf);
    let out = UnitOutput {
        rel_path: format!("deps/{leaf}"),
        key,
        size: payload.len() as u64,
        executable: true,
    };
    let placed = depot.ready_placement(&out, &dst).unwrap().publish(true).unwrap();
    assert_eq!(placed.method, Duplication::HardLinked, "frozen exec must hard-link on restore");
    assert!(same_file_identity(&dst, &bare));
    assert_eq!(std::fs::read(&dst).unwrap(), payload);

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn m8_cast_plan_record_and_replay_populates_index_and_stat_sidecars() {
    let _env = TestEnvGuard::lock();
    let base = scratch_dir("cast-xplat-fast");
    let depot_root = base.join("depot");
    claim_root_dir(&depot_root).unwrap();
    let depot = Depot::at(&depot_root);

    let repo = base.join("repo");
    std::fs::create_dir_all(repo.join("src")).unwrap();
    std::fs::write(repo.join("Cargo.toml"), b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\n").unwrap();
    std::fs::write(repo.join("Cargo.lock"), b"# lock\nversion = 3\n").unwrap();
    std::fs::write(repo.join("src/main.rs"), b"fn main() {}\n").unwrap();
    run_git(&repo, &["init", "-q"]);
    run_git(&repo, &["add", "-A"]);
    run_git(&repo, &["commit", "-q", "-m", "initial"]);

    let assets = base.join("assets");
    std::fs::create_dir_all(&assets).unwrap();
    let asset_file = assets.join("theme.txt");
    std::fs::write(&asset_file, b"v1-theme").unwrap();

    let facts = SimpleFacts { top: repo.clone() };
    let words = vec![OsString::from("build")];
    let make_req = || CastRequest {
        cargo_words: &words,
        subcommand: "build",
        profile: "dev",
        targets: &[],
        quiet: true,
        uncached: false,
        timings_active: false,
        compiler_banner: "rustc 1.101.0",
        setup_print: "setup-m8",
        handed_env: &[],
        flag_files: &[],
        cwd: &repo,
        facts: &facts,
        cargo_config_paths: Some(&[]),
        cargo_config_contents: Some(&[]),
        canonical_cwd: Some(&repo),
    };

    let plan = depot.plan_cast(&make_req()).expect("plan cast");
    let shelf = plan.shelf().to_path_buf();
    std::fs::create_dir_all(&shelf).unwrap();

    let bin_leaf = if cfg!(windows) { "demo.exe" } else { "demo" };
    let bin_path = shelf.join(bin_leaf);
    let bin_body = b"MZ-or-ELF-demo-binary-payload";
    std::fs::write(&bin_path, bin_body).unwrap();
    let bin_key = hash_of_bytes(bin_body);
    let _ = depot.put_bytes(bin_body).unwrap();

    // Write matching `.wzid` sidecar so `try_reuse_wzid_object` exercises on Windows and Unix.
    let stamp = InodeStamp::at(&bin_path).unwrap();
    let wzid = format!(
        "wzid 1\nsha {bin_key}\nunit -\ncomplete 0\nstamp {} {} {} {} {}\n",
        stamp.dev, stamp.ino, stamp.len, stamp.mtime_ns, stamp.ctime_ns
    );
    let mut wzid_path = bin_path.as_os_str().to_os_string();
    wzid_path.push(".wzid");
    std::fs::write(PathBuf::from(wzid_path), wzid).unwrap();

    let esc = |p: &Path| p.to_str().unwrap().replace(' ', "\\ ");
    let dep_path = shelf.join("demo.d");
    let dep_body = format!(
        "{}: {} {}\n",
        esc(&bin_path),
        esc(&repo.join("src/main.rs")),
        esc(&assets)
    );
    std::fs::write(&dep_path, dep_body).unwrap();

    let bin_json = serde_json::to_string(bin_path.to_str().unwrap()).unwrap();
    let listing = format!(
        "{{\"reason\":\"compiler-artifact\",\"filenames\":[{bin_json}],\"executable\":{bin_json}}}\n"
    );

    std::thread::sleep(Duration::from_millis(50));
    assert!(matches!(
        depot.record_cast(&plan, listing.as_bytes()),
        CastRecording::Recorded { artifacts: 1 }
    ));

    // Verify pure-Rust `.git/index` sidecar was pre-populated on all platforms (including Windows).
    let idx_dir = depot_root.join("ed1").join("wz").join("git-index-stat");
    assert!(
        std::fs::read_dir(&idx_dir)
            .ok()
            .is_some_and(|mut rd| rd.any(|e| e.ok().is_some_and(|e| e.file_name().to_string_lossy().ends_with(".idx")))),
        "expected .idx sidecar under {}",
        idx_dir.display()
    );

    // Clear target/debug and replay from depot.
    std::fs::remove_dir_all(&shelf).unwrap();
    let replay_plan = depot.plan_cast(&make_req()).expect("replay plan");
    match depot.try_cast(&replay_plan, Instant::now(), true) {
        CastTry::Restored { artifacts: 1, .. } => {}
        CastTry::Restored { artifacts, .. } => {
            panic!("expected Restored {{ artifacts: 1 }}, got Restored {{ artifacts: {artifacts} }}")
        }
        CastTry::NoOpSealed { artifacts } => {
            panic!("expected Restored {{ artifacts: 1 }}, got NoOpSealed {{ artifacts: {artifacts} }}")
        }
        CastTry::DirtySeeded { .. } => {
            panic!("expected Restored {{ artifacts: 1 }}, got DirtySeeded")
        }
        CastTry::NotRestored => panic!("expected Restored {{ artifacts: 1 }}, got NotRestored"),
    }
    assert_eq!(std::fs::read(&bin_path).unwrap(), bin_body);

    // Second replay exercises warmed `DirStatCacheCtx` + `.git/index` sidecar.
    std::fs::remove_dir_all(&shelf).unwrap();
    let replay_plan2 = depot.plan_cast(&make_req()).expect("replay plan 2");
    assert!(matches!(
        depot.try_cast(&replay_plan2, Instant::now(), true),
        CastTry::Restored { artifacts: 1, .. }
    ));

    // Same-size edit inside the watched `assets/` directory invalidates replay cleanly.
    std::thread::sleep(Duration::from_millis(50));
    std::fs::write(&asset_file, b"v2-theme").unwrap();
    std::fs::remove_dir_all(&shelf).unwrap();
    let dirty_plan = depot.plan_cast(&make_req()).expect("dirty asset plan");
    assert!(matches!(
        depot.try_cast(&dirty_plan, Instant::now(), true),
        CastTry::NotRestored
    ));

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn m8_build_script_shim_sidecar_and_open_receipt_work_end_to_end() {
    let mut env = TestEnvGuard::lock();
    let base = scratch_dir("yields-m8-e2e");
    let depot_root = base.join("depot");
    claim_root_dir(&depot_root).unwrap();

    #[cfg(windows)]
    {
        let Some(comspec) = std::env::var_os("COMSPEC").map(PathBuf::from).filter(|p| p.is_file()) else {
            return;
        };
        let strip_v = |p: &Path| -> PathBuf {
            p.to_str()
                .filter(|s| !s.starts_with(r"\\?\UNC\"))
                .and_then(|s| s.strip_prefix(r"\\?\"))
                .map_or_else(|| p.to_path_buf(), PathBuf::from)
        };
        let win_base = strip_v(&base);
        let win_depot = strip_v(&depot_root);
        let dir = win_base.join("script_dir");
        std::fs::create_dir_all(&dir).unwrap();
        let shim = dir.join("build-script-build.exe");
        let real = dir.join("build-script-build.wz-inner.exe");
        std::fs::copy(&comspec, &real).unwrap();
        std::fs::write(&shim, b"MZ-placeholder-whizzler").unwrap();
        let stamp = InodeStamp::at(&shim).unwrap();
        let sidecar = dir.join("build-script-build.exe.wz-shim");
        std::fs::write(
            &sidecar,
            format!(
                "whizzler-build-script-shim 1\n{}\n{}\nshim {} {} {} {} {}\n",
                real.display(),
                win_depot.display(),
                stamp.dev,
                stamp.ino,
                stamp.len,
                stamp.mtime_ns,
                stamp.ctime_ns
            ),
        )
        .unwrap();

        assert!(wears_shim(&shim));
        let (got_real, got_root) = read_build_script_shim(&shim).expect("read Windows shim");
        assert_eq!(got_real, real);
        assert_eq!(got_root, win_depot);
        // Materialize is a safe no-op on Windows.
        materialize_build_script_shim(&shim, &got_real, &got_root);
        assert!(sidecar.is_file());

        let manifest = win_base.join("pkg");
        let out_dir = manifest.join("target").join("debug").join("build").join("pkg-1111").join("out");
        std::fs::create_dir_all(&out_dir).unwrap();
        std::fs::write(manifest.join("build.rs"), b"fn main() {}\n").unwrap();

        env.put("WHIZZLER_BUILD_SCRIPT_CACHE", None);
        env.put("WHIZZLER_BUILD_SCRIPT_CACHE_LOG", None);
        env.put("__WHIZZLER_CACHE_ROOT", None);
        env.put("CARGO_TARGET_DIR", None);
        env.put("CARGO_BUILD_TARGET_DIR", None);
        env.put("OUT_DIR", Some(out_dir.to_str().unwrap()));
        env.put("CARGO_MANIFEST_DIR", Some(manifest.to_str().unwrap()));
        env.put("CARGO_PKG_NAME", Some("m8_open_pkg"));

        let args = vec![
            real.as_os_str().to_owned(),
            win_depot.as_os_str().to_owned(),
            OsString::from("/C"),
            OsString::from("echo cargo:rustc-cfg=m8_win_open"),
        ];
        assert_eq!(run_build_script_shim(&args), 0);
        let receipt_path = out_dir.parent().unwrap().join(".wz-open-script.json");
        assert!(receipt_path.is_file(), "expected .wz-open-script.json receipt on Windows");
        let receipt: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&receipt_path).unwrap()).unwrap();
        assert!(receipt["stdout"].as_str().unwrap().contains("cargo:rustc-cfg=m8_win_open"));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir = base.join("script_dir");
        std::fs::create_dir_all(&dir).unwrap();
        let shim = dir.join("build-script-build");
        let real = dir.join("build-script-build.wz-inner");
        std::fs::write(&real, "#!/bin/sh\necho cargo:rustc-cfg=m8_unix_open\n").unwrap();
        std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::os::unix::fs::symlink("/usr/bin/whizzler", &shim).unwrap();
        let sidecar = dir.join("build-script-build.wz-shim");
        std::fs::write(
            &sidecar,
            format!("whizzler-build-script-shim 1\n{}\n{}\n", real.display(), depot_root.display()),
        )
        .unwrap();

        assert!(wears_shim(&shim));
        let (got_real, got_root) = read_build_script_shim(&shim).expect("read Unix symlink shim");
        assert_eq!(got_real, real);
        assert_eq!(got_root, depot_root);

        let manifest = base.join("pkg");
        let out_dir = manifest.join("target/debug/build/pkg-1111/out");
        std::fs::create_dir_all(&out_dir).unwrap();
        std::fs::write(manifest.join("build.rs"), b"fn main() {}\n").unwrap();

        env.put("WHIZZLER_BUILD_SCRIPT_CACHE", None);
        env.put("WHIZZLER_BUILD_SCRIPT_CACHE_LOG", None);
        env.put("__WHIZZLER_CACHE_ROOT", None);
        env.put("CARGO_TARGET_DIR", None);
        env.put("CARGO_BUILD_TARGET_DIR", None);
        env.put("OUT_DIR", Some(out_dir.to_str().unwrap()));
        env.put("CARGO_MANIFEST_DIR", Some(manifest.to_str().unwrap()));
        env.put("CARGO_PKG_NAME", Some("m8_open_pkg"));

        let args = vec![real.as_os_str().to_owned(), depot_root.as_os_str().to_owned()];
        assert_eq!(run_build_script_shim(&args), 0);
        materialize_build_script_shim(&shim, &got_real, &got_root);
        assert!(!std::fs::symlink_metadata(&shim).unwrap().file_type().is_symlink());
        assert!(wears_shim(&shim));
        assert!(!sidecar.exists());
        assert!(out_dir.parent().unwrap().join(".wz-open-script.json").is_file());
    }

    let _ = std::fs::remove_dir_all(&base);
}
