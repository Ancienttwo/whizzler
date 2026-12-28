use super::{super::Scratch, *};
use std::{io::Write, os::unix::fs::FileExt, process::Command};

fn scratch() -> Scratch {
    let root = std::env::temp_dir().join(format!("wz-tree-{}", crate::session::mint_token_hex()));
    fs::create_dir(&root).unwrap();
    Scratch(root.canonicalize().unwrap())
}

#[test]
fn only_a_snapshot_race_gets_one_silent_rescan() {
    let tmp = scratch();
    let path = Path::new("main.rs");
    fs::write(tmp.0.join(path), b"old").unwrap();
    let inputs = Workspace::new(&tmp.0, None, &serde_json::Value::Null).unwrap();
    let before = inputs.snapshot().unwrap();
    fs::write(tmp.0.join(path), b"updated").unwrap();
    let race = before.read(path).unwrap_err();
    let mut errors = ScanErrors::default();
    assert!(!errors.should_report(&race));
    let fresh = inputs.index().unwrap().read().unwrap();
    assert_eq!(fresh.read(path).unwrap(), b"updated");

    let workspace_race = changed(Path::new(""));
    let mut errors = ScanErrors::default();
    assert!(!errors.should_report(&workspace_race));
    assert!(errors.should_report(&race));
    assert!(!errors.should_report(&workspace_race));
    assert!(ScanErrors::default().should_report(&io::Error::other(race.to_string())));

    symlink("missing", tmp.0.join("broken")).unwrap();
    let invalid = inputs.snapshot().unwrap_err();
    assert!(ScanErrors::default().should_report(&invalid));
    let mut errors = ScanErrors::default();
    assert!(!errors.should_report(&race));
    assert!(errors.should_report(&invalid));
}

#[test]
fn cancelled_build_never_stages_a_tree_and_verification_stops_between_reads() {
    let tmp = scratch();
    let root = tmp.0.join("workspace");
    fs::create_dir_all(root.join("src")).unwrap();
    let path = root.join("src/main.rs");
    fs::write(&path, b"fn main() {}").unwrap();
    let files = snapshot(&root).unwrap();
    let private = tmp.0.join("host");
    let cancel = AtomicBool::new(true);
    let err = write_tree_cancellable(&private, &files, &cancel).unwrap_err();
    assert_eq!(err.to_string(), "native build cancelled");
    assert!(!private.exists());

    cancel.store(false, Ordering::Release);
    write_tree_cancellable(&private, &files, &cancel).unwrap();
    let file = fs::File::open(private.join("src/main.rs")).unwrap();
    let mut reader = Verification {
        file: &file,
        cancel: &cancel,
    };
    reader.read_exact(&mut [0; 2]).unwrap();
    cancel.store(true, Ordering::Release);
    let err = reader.read_to_end(&mut Vec::new()).unwrap_err();
    assert_eq!(err.to_string(), "native build cancelled");
    assert_eq!(snapshot(&root).unwrap(), files);
}

#[test]
fn large_asset_is_streamed_and_verified_again_during_copy() {
    let tmp = scratch();
    let root = tmp.0.join("workspace");
    fs::create_dir(&root).unwrap();
    let path = root.join("assets.bin");
    let mut file = fs::File::create_new(&path).unwrap();
    let chunk = vec![0x53; 1024 * 1024];
    for _ in 0..129 {
        file.write_all(&chunk).unwrap();
    }
    let before = snapshot(&root).unwrap();
    assert!(before.sources.lock().unwrap().is_empty());
    let copy = tmp.0.join("private");
    write_tree(&copy, &before).unwrap();
    assert_eq!(snapshot(&copy).unwrap(), before);
    assert!(before.sources.lock().unwrap().is_empty());
    let old_time = file.metadata().unwrap().modified().unwrap();
    file.write_all_at(&[0x54], 128 * 1024 * 1024).unwrap();
    file.set_modified(old_time).unwrap();
    assert_ne!(snapshot(&root).unwrap(), before);
    assert!(write_tree(&tmp.0.join("stale"), &before).is_err());
    assert_eq!(snapshot(&copy).unwrap(), before);
}

#[test]
fn inputs_are_immutable_across_edits_and_file_modes_are_part_of_identity() {
    let tmp = scratch();
    let root = tmp.0.join("workspace");
    fs::create_dir(&root).unwrap();
    let path = Path::new("build.rs");
    let file = root.join(path);
    fs::write(&file, b"old").unwrap();
    fs::set_permissions(&file, fs::Permissions::from_mode(0o751)).unwrap();
    let inputs = Workspace::new(&root, None, &serde_json::Value::Null).unwrap();
    let baseline = inputs.snapshot().unwrap();
    let index = inputs.index().unwrap();
    assert!(inputs.index().unwrap() == index);
    assert_eq!(baseline.read(path).unwrap(), b"old");
    let mut host = baseline.clone();
    host.edit(path).unwrap().extend_from_slice(b"+host");
    let host_path = tmp.0.join("host");
    write_tree(&host_path, &host).unwrap();
    assert_eq!(fs::read(host_path.join(path)).unwrap(), b"old+host");
    assert_eq!(
        fs::metadata(host_path.join(path)).unwrap().mode() & 0o777,
        0o751
    );
    let old_time = fs::metadata(&file).unwrap().modified().unwrap();
    fs::write(&file, b"new").unwrap();
    fs::File::options()
        .write(true)
        .open(&file)
        .unwrap()
        .set_modified(old_time)
        .unwrap();
    let next = inputs.index().unwrap().read().unwrap();
    assert_eq!(baseline.read(path).unwrap(), b"old");
    assert_eq!(next.read(path).unwrap(), b"new");
    assert!(baseline.matches_except(&next, |p| p == path));
    assert!(!baseline.matches_except(&next, |_| false));
    fs::set_permissions(&file, fs::Permissions::from_mode(0o644)).unwrap();
    let changed = inputs.snapshot().unwrap();
    assert!(!next.matches_except(&changed, |_| true));
    assert_ne!(changed, next);
}

#[test]
fn internal_links_are_rebased_and_directory_cycles_and_escapes_fail() {
    let tmp = scratch();
    let root = tmp.0.join("workspace");
    fs::create_dir_all(root.join("tools")).unwrap();
    fs::create_dir(root.join("app")).unwrap();
    let script = root.join("tools/run");
    fs::write(&script, "#!/bin/sh\nexit 0\n").unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
    symlink(&script, root.join("app/absolute")).unwrap();
    symlink("../tools", root.join("app/tools")).unwrap();
    let inputs = snapshot(&root).unwrap();
    assert!(inputs.contains_key(Path::new("app/tools/run")));
    assert_eq!(
        inputs.read(Path::new("app/tools/run")).unwrap(),
        inputs.read(Path::new("app/absolute")).unwrap()
    );
    let private = tmp.0.join("private");
    write_tree(&private, &inputs).unwrap();
    for alias in ["app/absolute", "app/tools/run"] {
        assert_eq!(
            private.join(alias).canonicalize().unwrap(),
            private.join("tools/run")
        );
        assert_eq!(
            fs::metadata(private.join(alias)).unwrap().mode() & 0o777,
            0o755
        );
    }
    fs::write(private.join("app/absolute"), "private").unwrap();
    assert_ne!(fs::read(&script).unwrap(), b"private");
    symlink("../app", root.join("tools/back")).unwrap();
    assert!(snapshot(&root).is_err());
    fs::remove_file(root.join("tools/back")).unwrap();
    symlink("../../private", root.join("tools/outside")).unwrap();
    assert!(snapshot(&root).is_err());
}

#[test]
fn late_replacement_cannot_redirect_source_reads() {
    let tmp = scratch();
    let root = tmp.0.join("workspace");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(root.join("src/main.rs"), b"fn main() {}").unwrap();
    let inputs = snapshot(&root).unwrap();
    fs::rename(root.join("src"), tmp.0.join("other")).unwrap();
    symlink("../other", root.join("src")).unwrap();
    assert!(inputs.read(Path::new("src/main.rs")).is_err());
    assert!(write_tree(&tmp.0.join("private"), &inputs).is_err());
}

#[test]
fn custom_output_is_excluded_without_dropping_generated_inputs() {
    let tmp = scratch();
    let root = &tmp.0;
    let target = root.join("build/cache");
    fs::create_dir_all(&target).unwrap();
    symlink("/", target.join("do-not-visit")).unwrap();
    fs::create_dir_all(root.join("build/generated")).unwrap();
    fs::write(root.join("build/generated/input.rs"), b"include").unwrap();
    let inputs = Workspace::new(root, Some(&target), &serde_json::Value::Null).unwrap();
    let before = inputs.snapshot().unwrap();
    assert_eq!(before.len(), 1);
    fs::write(target.join("artifact"), b"new").unwrap();
    assert_eq!(before, inputs.snapshot().unwrap());
    fs::write(root.join("build/generated/input.rs"), b"changed").unwrap();
    assert_ne!(before, inputs.snapshot().unwrap());
}

#[test]
fn git_ignored_assets_under_packages_and_frontends_are_kept() {
    let tmp = scratch();
    let root = &tmp.0;
    let init = Command::new("git")
        .current_dir(root)
        .args(["init", "-q"])
        .status();
    match init {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return,
        result => assert!(result.unwrap().success()),
    }
    fs::write(root.join(".gitignore"), "node_modules/\nresources/\n").unwrap();
    fs::create_dir_all(root.join("shared/resources")).unwrap();
    fs::write(root.join("shared/resources/input"), b"shared").unwrap();
    fs::create_dir_all(root.join("frontend/native/resources")).unwrap();
    fs::create_dir_all(root.join("frontend/node_modules/icons")).unwrap();
    fs::create_dir_all(root.join("other/node_modules")).unwrap();
    fs::write(root.join("frontend/package.json"), "{}").unwrap();
    let manifest = root.join("frontend/native/Cargo.toml");
    fs::write(&manifest, "[package]").unwrap();
    let asset = Path::new("frontend/native/resources/ignored.bin");
    let icon = Path::new("frontend/node_modules/icons/generated.svg");
    fs::write(root.join(asset), b"sidecar").unwrap();
    fs::write(root.join(icon), b"icon").unwrap();
    symlink("/", root.join("other/node_modules/outside")).unwrap();
    let meta = serde_json::json!({"packages":[{"manifest_path":manifest}]});
    let files = Workspace::new(root, None, &meta)
        .unwrap()
        .snapshot()
        .unwrap();
    assert_eq!(files.read(asset).unwrap(), b"sidecar");
    assert_eq!(files.read(icon).unwrap(), b"icon");
    assert_eq!(
        files.read(Path::new("shared/resources/input")).unwrap(),
        b"shared"
    );
}

#[test]
fn parallel_verification_and_rotating_poll_cover_every_asset() {
    let tmp = scratch();
    let root = &tmp.0;
    for i in 0..1030 {
        fs::write(root.join(i.to_string()), i.to_string()).unwrap();
    }
    let inputs = Workspace::new(root, None, &serde_json::Value::Null).unwrap();
    let before = inputs.snapshot().unwrap();
    let index = inputs.index().unwrap();
    fs::write(root.join("1029"), "edited").unwrap();
    assert!((0..2).any(|_| inputs.index().unwrap() != index));
    let after = inputs.snapshot().unwrap();
    assert_ne!(before, after);
    assert_eq!(after.read(Path::new("1029")).unwrap(), b"edited");
}

#[test]
fn build_worker_shares_verified_sources_but_owns_its_edits() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Files>();
    assert_send_sync::<Workspace>();

    let tmp = scratch();
    let path = Path::new("main.rs");
    let file = tmp.0.join(path);
    fs::write(&file, b"original").unwrap();
    let base = snapshot(&tmp.0).unwrap();
    let mut build = base.clone();
    let candidate = std::thread::spawn(move || {
        build.edit(path).unwrap().extend_from_slice(b"+worker");
        build
    })
    .join()
    .unwrap();

    fs::write(file, b"modified").unwrap();
    assert_eq!(base.read(path).unwrap(), b"original");
    assert_eq!(candidate.read(path).unwrap(), b"original+worker");
}

#[test]
fn cow_clone_or_fallback_preserves_modes_empty_files_and_isolated_inodes() {
    let tmp = scratch();
    let root = tmp.0.join("workspace");
    fs::create_dir_all(root.join("src")).unwrap();
    let payload = vec![0xA5u8; 64 * 1024];
    fs::write(root.join("src/data.bin"), &payload).unwrap();
    fs::write(root.join("src/empty.rs"), b"").unwrap();
    let script = root.join("src/tool.sh");
    fs::write(&script, b"#!/bin/sh\necho ok\n").unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

    let snap = snapshot(&root).unwrap();
    let staged = tmp.0.join("staged");
    write_tree(&staged, &snap).unwrap();

    assert_eq!(fs::read(staged.join("src/data.bin")).unwrap(), payload);
    assert_eq!(fs::read(staged.join("src/empty.rs")).unwrap(), b"");
    assert_eq!(
        fs::metadata(staged.join("src/tool.sh")).unwrap().mode() & 0o777,
        0o755
    );
    // Staged copy must never alias the source checkout inode (never hard-linked).
    assert_ne!(
        fs::metadata(staged.join("src/data.bin")).unwrap().ino(),
        fs::metadata(root.join("src/data.bin")).unwrap().ino()
    );
    fs::write(staged.join("src/data.bin"), b"mutated").unwrap();
    assert_eq!(fs::read(root.join("src/data.bin")).unwrap(), payload);
}
