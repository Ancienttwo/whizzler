//! Wave 4B (`TS-1602`) integration tests for:
//! 1. `whizzler pgo <record|import|info|clear>` CLI end-to-end flows with depot storage.
//! 2. Hard exclusion of proc-macros & build scripts (`line.makes_macro_lib() || line.is_setup_script()`)
//!    from both child env (`WHIZZLER_PGO*` stripped) and `key_unit` (100% cache key preservation).
//! 3. Auto-apply (`WHIZZLER_PGO=auto`) on release builds (`-C opt-level=2|3|s|z`) with `pgo-profile-sha`
//!    cache keying, and zero-overhead exclusion on debug builds (`-O0` / no opt-level) and when no
//!    stored profile exists.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use whizzler_conductor::chores::pgo_cmd::canonical_workspace_key;
use whizzler_conductor::envplan::child::ConductorEnv;
use whizzler_conductor::envplan::names;
use whizzler_conductor::rustcwrap::UnitJob;
use whizzler_conductor::rustcwrap::backend_choice::{
    UnitPgoPlan, UnitPlace, host_side, resolve_unit_pgo, unit_target,
};
use whizzler_conductor::rustcwrap::depot_route::key_unit;
use whizzler_conductor::rustcwrap::inject::{DressInputs, dress_unit};
use whizzler_conductor::rustcwrap::invocation::{RustcLine, read_rustc_line};
use whizzler_conductor::rustcwrap::remap::UnitRelocation;
use whizzler_conductor::rustcwrap::route::{Handoff, read_handoff};
use whizzler_depot::{Depot, claim_root_dir};
#[cfg(unix)]
use wz_runtime::pgo::WzPgoKind;
use wz_runtime::pgo::{WzPgoInstrRecord, WzPgoProfile};

const BIN: &str = env!("CARGO_BIN_EXE_whizzler");

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let base = if cfg!(windows) { std::env::temp_dir() } else { PathBuf::from("/tmp") };
        let path = base.join(format!("wz-w4b-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        let path = std::fs::canonicalize(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn run_whizzler<I, S>(cwd: &Path, home: &Path, store: &Path, args: I) -> Output
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let mut cmd = Command::new(BIN);
    cmd.args(args).current_dir(cwd);
    for (k, _) in std::env::vars_os() {
        let name = k.to_string_lossy();
        if name.starts_with("WHIZZLER") || name.starts_with("__WHIZZLER") {
            cmd.env_remove(&k);
        }
    }
    cmd.env("WHIZZLER_HOME", home);
    cmd.env("WHIZZLER_STORE", store);
    cmd.output().expect("whizzler binary executes")
}

fn make_instr_profile(target: &str, sym: &str, count: u64) -> WzPgoProfile {
    let mut prof = WzPgoProfile::new_instr(target);
    prof.instr_records.push(WzPgoInstrRecord {
        normalized_symbol: sym.to_owned(),
        cfg_hash: 0xABCD_1234,
        entry_count: count,
        block_counts: vec![(0, count), (1, count / 2)],
        edge_counts: vec![(0, 1, count / 2)],
    });
    prof
}

fn env_of(pairs: &[(&str, &str)]) -> ConductorEnv {
    ConductorEnv::seeded_with(pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))))
}

fn make_handoff(store: &Path, ws: &Path) -> Handoff {
    let pairs = [
        ("__WHIZZLER_GEN_ENGINE", "whizzler-v2:aa"),
        ("__WHIZZLER_GEN_DYLIB", "/p/libplugin.dylib"),
        ("__WHIZZLER_TC_HOST", "aarch64-apple-darwin"),
        ("__WHIZZLER_TC_FINGERPRINT", "rustc-1.99.0"),
        ("__WHIZZLER_GEN_MACRO_EPOCH", "1"),
        ("__WHIZZLER_TC_BOOTSTRAP", "1"),
        ("__WHIZZLER_CACHE_ROOT", store.to_str().unwrap()),
        ("__WHIZZLER_TREE_TOP", ws.to_str().unwrap()),
        ("__WHIZZLER_TREE_YARD", ws.to_str().unwrap()),
    ];
    read_handoff(&env_of(&pairs)).unwrap()
}

fn parse_line(args: &str) -> RustcLine {
    read_rustc_line(args.split_whitespace().map(str::to_string).collect()).unwrap()
}

fn build_key(handoff: &Handoff, line: &RustcLine, base_env: &ConductorEnv, cwd: &Path) -> whizzler_depot::HexKey {
    let target = unit_target(handoff, line).to_string();
    let place = UnitPlace { target: &target, host_side: host_side(handoff, line) };
    let relocation = UnitRelocation::default();
    let inputs = DressInputs {
        handoff,
        line,
        place: &place,
        plugin_unit: true,
        relocation: &relocation,
        timings_tag: None,
    };
    let dress = dress_unit(&inputs, base_env);
    let programs = [PathBuf::from("/usr/bin/rustc")];
    let job = UnitJob {
        handoff,
        line,
        programs: &programs,
        cwd: cwd.to_path_buf(),
        base_env,
        dress,
        relocation,
        krate: line.crate_name.clone().unwrap_or_else(|| "demo".into()),
        engine: handoff.engine_id.clone(),
        rustc_id: "rustc-1.99.0".into(),
        target,
        plugin_unit: true,
    };
    key_unit(&job).expect("unit key").primary
}

#[test]
fn cli_pgo_import_info_clear_and_corrupt_rejection() {
    let tmp = TempDir::new("cli-import");
    let home = tmp.path.join("home");
    let store = tmp.path.join("depot");
    let ws = tmp.path.join("ws");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&ws).unwrap();

    // Read-only `pgo info` on missing depot succeeds without creating the depot.
    let info0 = run_whizzler(&ws, &home, &store, ["pgo", "info", "--format", "json"]);
    assert!(info0.status.success(), "stderr: {}", String::from_utf8_lossy(&info0.stderr));
    let doc0: serde_json::Value = serde_json::from_slice(&info0.stdout).unwrap();
    assert_eq!(doc0["profiles"].as_array().unwrap().len(), 0);
    assert!(!store.exists(), "pgo info must stay read-only");

    // Import a valid `.wzpgo` binary profile.
    let prof = make_instr_profile("aarch64-apple-darwin", "hot_search", 10_000);
    let prof_file = tmp.path.join("in.wzpgo");
    prof.write_file(&prof_file).unwrap();
    let imp1 = run_whizzler(
        &ws,
        &home,
        &store,
        ["pgo", "import", prof_file.to_str().unwrap(), "--target", "aarch64-apple-darwin"],
    );
    assert!(imp1.status.success(), "stderr: {}", String::from_utf8_lossy(&imp1.stderr));
    let imp1_out = String::from_utf8_lossy(&imp1.stdout);
    assert!(imp1_out.contains("imported PGO profile (instr, target=aarch64-apple-darwin"), "{imp1_out}");

    // Import raw macOS `sample` text output.
    let sample_file = tmp.path.join("macos.sample.txt");
    std::fs::write(
        &sample_file,
        "Call graph:\n    350 _fast_lex  (in app) + 24  [0x1000]  src/lex.rs:88\n",
    )
    .unwrap();
    let imp2 = run_whizzler(
        &ws,
        &home,
        &store,
        ["pgo", "import", sample_file.to_str().unwrap(), "--target", "aarch64-apple-darwin"],
    );
    assert!(imp2.status.success(), "stderr: {}", String::from_utf8_lossy(&imp2.stderr));

    // Import raw Linux `perf script` text output.
    let perf_file = tmp.path.join("perf.script.txt");
    std::fs::write(
        &perf_file,
        "app 4242 1.234567: 50000 cycles:u:\n    55555100 parse_block+0x14 (/bin/app)\n",
    )
    .unwrap();
    let imp3 = run_whizzler(
        &ws,
        &home,
        &store,
        ["pgo", "import", perf_file.to_str().unwrap(), "--target", "x86_64-unknown-linux-gnu"],
    );
    assert!(imp3.status.success(), "stderr: {}", String::from_utf8_lossy(&imp3.stderr));

    // Corrupt `.wzpgo` is rejected fail-closed.
    let mut bad_bytes = prof.encode();
    let last = bad_bytes.len() - 1;
    bad_bytes[last] ^= 0xFF;
    let bad_file = tmp.path.join("bad.wzpgo");
    std::fs::write(&bad_file, &bad_bytes).unwrap();
    let bad_imp = run_whizzler(&ws, &home, &store, ["pgo", "import", bad_file.to_str().unwrap()]);
    assert!(!bad_imp.status.success(), "corrupt .wzpgo must be rejected");

    // `pgo info --format json` lists all 3 profiles with accurate metadata.
    let info = run_whizzler(&ws, &home, &store, ["pgo", "info", "--format", "json"]);
    assert!(info.status.success());
    let doc: serde_json::Value = serde_json::from_slice(&info.stdout).unwrap();
    let list = doc["profiles"].as_array().unwrap();
    assert_eq!(list.len(), 3);
    assert!(list.iter().any(|p| p["mode"] == "instr" && p["digest"] == prof.blake3_hex()));
    assert!(list.iter().any(|p| p["mode"] == "sample" && p["target"] == "x86_64-unknown-linux-gnu"));

    // `depot audit` and `depot doctor` accept `ed1/pgo` with 0 corrupt items!
    let audit = run_whizzler(&ws, &home, &store, ["depot", "audit", "--report-only"]);
    assert!(audit.status.success(), "depot audit stderr: {}", String::from_utf8_lossy(&audit.stderr));
    let doctor = run_whizzler(&ws, &home, &store, ["depot", "doctor", "--format", "json"]);
    assert!(doctor.status.success(), "depot doctor stderr: {}", String::from_utf8_lossy(&doctor.stderr));
    let doc_json: serde_json::Value = serde_json::from_slice(&doctor.stdout).unwrap();
    assert_eq!(doc_json["healthy"], true);

    // `pgo clear` clears the current workspace's profiles cleanly.
    let cleared = run_whizzler(&ws, &home, &store, ["pgo", "clear"]);
    assert!(cleared.status.success());
    assert_eq!(String::from_utf8_lossy(&cleared.stdout), "removed 3 PGO profile(s)\n");

    let info_after = run_whizzler(&ws, &home, &store, ["pgo", "info", "--format", "json"]);
    let doc_after: serde_json::Value = serde_json::from_slice(&info_after.stdout).unwrap();
    assert_eq!(doc_after["profiles"].as_array().unwrap().len(), 0);
}

#[cfg(unix)]
#[test]
fn cli_pgo_record_merges_multiple_shards_and_stores_in_depot() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new("cli-record");
    let home = tmp.path.join("home");
    let store = tmp.path.join("depot");
    let ws = tmp.path.join("ws");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&ws).unwrap();

    // Prepare two valid `.wzpgo` shards that our simulated workload copies into `$WHIZZLER_PGO_OUT`.
    let shard_a = make_instr_profile("aarch64-apple-darwin", "hot_a", 100);
    let shard_b = make_instr_profile("aarch64-apple-darwin", "hot_a", 250);
    let src_a = tmp.path.join("a.wzpgo");
    let src_b = tmp.path.join("b.wzpgo");
    shard_a.write_file(&src_a).unwrap();
    shard_b.write_file(&src_b).unwrap();

    let script = tmp.path.join("emit_shards.sh");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\nset -e\ntest \"$WHIZZLER_PGO\" = \"record\"\ntest -n \"$WHIZZLER_PGO_OUT\"\ncp '{}' \"${{WHIZZLER_PGO_OUT}}shard_a.wzpgo\"\ncp '{}' \"${{WHIZZLER_PGO_OUT}}shard_b.wzpgo\"\n",
            src_a.display(),
            src_b.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

    let rec = run_whizzler(
        &ws,
        &home,
        &store,
        ["pgo", "record", "--target", "aarch64-apple-darwin", "--", script.to_str().unwrap()],
    );
    assert!(
        rec.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&rec.stdout),
        String::from_utf8_lossy(&rec.stderr)
    );
    let depot = Depot::at(&store);
    let latest = depot
        .latest_pgo(&canonical_workspace_key(&ws), "aarch64-apple-darwin")
        .expect("merged profile stored in depot");
    assert_eq!(latest.kind, WzPgoKind::Instr);
    let merged = depot.read_pgo(&latest.digest).unwrap();
    assert_eq!(merged.instr_records.len(), 1);
    assert_eq!(merged.instr_records[0].entry_count, 350, "counters summed across shards");
}

#[test]
fn proc_macros_build_scripts_and_debug_builds_are_hard_excluded_from_pgo_env_and_keys() {
    let tmp = TempDir::new("exclusion");
    let store = tmp.path.join("depot");
    let ws = tmp.path.join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    claim_root_dir(&store).unwrap();
    let depot = Depot::at(&store);
    let prof = make_instr_profile("aarch64-apple-darwin", "hot_core", 5000);
    let entry = depot.write_pgo(&canonical_workspace_key(&ws), "aarch64-apple-darwin", &prof).unwrap();
    let handoff = make_handoff(&store, &ws);

    let pgo_envs = [
        env_of(&[]),
        env_of(&[("WHIZZLER_PGO", "auto")]),
        env_of(&[("WHIZZLER_PGO", "record"), ("WHIZZLER_PGO_OUT", "/tmp/out/")]),
        env_of(&[
            ("WHIZZLER_PGO", "use"),
            ("WHIZZLER_PGO_PROFILE", entry.path.to_str().unwrap()),
        ]),
    ];

    // 1. Proc-macro (`--crate-type proc-macro`, even at `-C opt-level=3`):
    let pm = parse_line(
        "--crate-name my_macro src/lib.rs --crate-type proc-macro --emit=dep-info,link --out-dir /w/out -C opt-level=3",
    );
    let pm_base_key = build_key(&handoff, &pm, &pgo_envs[0], &ws);
    for base in &pgo_envs {
        let place = UnitPlace { target: unit_target(&handoff, &pm), host_side: host_side(&handoff, &pm) };
        assert_eq!(resolve_unit_pgo(&handoff, &pm, &place, base, &ws).unwrap(), UnitPgoPlan::Off);
        let dress = dress_unit(
            &DressInputs {
                handoff: &handoff,
                line: &pm,
                place: &place,
                plugin_unit: true,
                relocation: &UnitRelocation::default(),
                timings_tag: None,
            },
            base,
        );
        assert_eq!(dress.env.get(names::PGO), None, "proc-macro must strip WHIZZLER_PGO");
        assert_eq!(dress.env.get(names::PGO_PROFILE), None, "proc-macro must strip WHIZZLER_PGO_PROFILE");
        assert_eq!(dress.env.get(names::PGO_OUT), None, "proc-macro must strip WHIZZLER_PGO_OUT");
        assert_eq!(
            build_key(&handoff, &pm, base, &ws),
            pm_base_key,
            "proc-macro cache key must stay 100% identical across all PGO modes"
        );
    }

    // 2. Build script (`--crate-name build_script_build`, even at `-C opt-level=3`):
    let bs = parse_line(
        "--crate-name build_script_build build.rs --crate-type bin --emit=dep-info,link --out-dir /w/out -C opt-level=3",
    );
    let bs_base_key = build_key(&handoff, &bs, &pgo_envs[0], &ws);
    for base in &pgo_envs {
        let place = UnitPlace { target: unit_target(&handoff, &bs), host_side: host_side(&handoff, &bs) };
        assert_eq!(resolve_unit_pgo(&handoff, &bs, &place, base, &ws).unwrap(), UnitPgoPlan::Off);
        let dress = dress_unit(
            &DressInputs {
                handoff: &handoff,
                line: &bs,
                place: &place,
                plugin_unit: true,
                relocation: &UnitRelocation::default(),
                timings_tag: None,
            },
            base,
        );
        assert_eq!(dress.env.get(names::PGO), None, "build script must strip WHIZZLER_PGO");
        assert_eq!(dress.env.get(names::PGO_PROFILE), None, "build script must strip WHIZZLER_PGO_PROFILE");
        assert_eq!(dress.env.get(names::PGO_OUT), None, "build script must strip WHIZZLER_PGO_OUT");
        assert_eq!(
            build_key(&handoff, &bs, base, &ws),
            bs_base_key,
            "build script cache key must stay 100% identical across all PGO modes"
        );
    }

    // 3. Debug crate (`-O0` / no opt-level): never activates PGO, strips env, preserves cache key!
    for dbg_args in [
        "--crate-name app src/lib.rs --crate-type rlib --emit=dep-info,link --out-dir /w/out",
        "--crate-name app src/lib.rs --crate-type rlib --emit=dep-info,link --out-dir /w/out -C opt-level=0",
    ] {
        let dbg = parse_line(dbg_args);
        let dbg_base_key = build_key(&handoff, &dbg, &pgo_envs[0], &ws);
        for base in &pgo_envs {
            let place = UnitPlace { target: unit_target(&handoff, &dbg), host_side: host_side(&handoff, &dbg) };
            assert_eq!(resolve_unit_pgo(&handoff, &dbg, &place, base, &ws).unwrap(), UnitPgoPlan::Off);
            let dress = dress_unit(
                &DressInputs {
                    handoff: &handoff,
                    line: &dbg,
                    place: &place,
                    plugin_unit: true,
                    relocation: &UnitRelocation::default(),
                    timings_tag: None,
                },
                base,
            );
            assert_eq!(dress.env.get(names::PGO), None);
            assert_eq!(dress.env.get(names::PGO_PROFILE), None);
            assert_eq!(dress.env.get(names::PGO_OUT), None);
            assert_eq!(build_key(&handoff, &dbg, base, &ws), dbg_base_key);
        }
    }
}

#[test]
fn release_auto_apply_resolves_depot_profile_rewrites_env_and_folds_profile_sha() {
    let tmp = TempDir::new("auto-apply");
    let store = tmp.path.join("depot");
    let ws = tmp.path.join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    claim_root_dir(&store).unwrap();
    let depot = Depot::at(&store);
    let handoff = make_handoff(&store, &ws);

    let rel = parse_line(
        "--crate-name app src/main.rs --crate-type bin --emit=dep-info,link --out-dir /w/out -C opt-level=3",
    );
    let place = UnitPlace { target: unit_target(&handoff, &rel), host_side: host_side(&handoff, &rel) };
    let base_off = env_of(&[]);
    let base_auto = env_of(&[("WHIZZLER_PGO", "auto")]);

    // When no stored profile exists yet, `WHIZZLER_PGO=auto` stays Off and matches non-PGO cache key!
    assert_eq!(resolve_unit_pgo(&handoff, &rel, &place, &base_auto, &ws).unwrap(), UnitPgoPlan::Off);
    let key_off = build_key(&handoff, &rel, &base_off, &ws);
    let key_auto_empty = build_key(&handoff, &rel, &base_auto, &ws);
    assert_eq!(key_auto_empty, key_off, "auto without profile must not perturb release cache key");

    // Once a profile is stored in the depot, `WHIZZLER_PGO=auto` resolves to `Use`,
    // rewrites child env to `WHIZZLER_PGO=use` + `WHIZZLER_PGO_PROFILE=<path>`, and folds `pgo-profile-sha`.
    let prof1 = make_instr_profile("aarch64-apple-darwin", "hot_fn", 1000);
    // Keep the OS path in the handoff, but index profiles as the CLI does, including on Windows.
    let ws_key = canonical_workspace_key(&ws);
    let entry1 = depot.write_pgo(&ws_key, "aarch64-apple-darwin", &prof1).unwrap();
    let plan1 = resolve_unit_pgo(&handoff, &rel, &place, &base_auto, &ws).unwrap();
    assert_eq!(
        plan1,
        UnitPgoPlan::Use {
            profile_path: entry1.path.clone(),
            profile_sha: entry1.digest.clone(),
        }
    );
    let dress1 = dress_unit(
        &DressInputs {
            handoff: &handoff,
            line: &rel,
            place: &place,
            plugin_unit: true,
            relocation: &UnitRelocation::default(),
            timings_tag: None,
        },
        &base_auto,
    );
    assert_eq!(dress1.env.text(names::PGO), Some("use"));
    assert_eq!(dress1.env.present_value(names::PGO_PROFILE), Some(entry1.path.as_os_str()));

    let key_auto_1 = build_key(&handoff, &rel, &base_auto, &ws);
    assert_ne!(key_auto_1, key_off, "active PGO profile must separate cache key from non-PGO release");

    // Explicit `WHIZZLER_PGO=use` with the same `.wzpgo` produces the EXACT same cache key as `auto`!
    let base_explicit = env_of(&[
        ("WHIZZLER_PGO", "use"),
        ("WHIZZLER_PGO_PROFILE", entry1.path.to_str().unwrap()),
    ]);
    assert_eq!(build_key(&handoff, &rel, &base_explicit, &ws), key_auto_1);

    // Updating the depot with a new profile changes `pgo-profile-sha` and invalidates the old key.
    let prof2 = make_instr_profile("aarch64-apple-darwin", "hot_fn", 99_999);
    let entry2 = depot.write_pgo(&ws_key, "aarch64-apple-darwin", &prof2).unwrap();
    assert_ne!(entry1.digest, entry2.digest);
    let key_auto_2 = build_key(&handoff, &rel, &base_auto, &ws);
    assert_ne!(key_auto_2, key_auto_1, "new profile digest must produce a distinct cache key");

    // All release opt levels (`2`, `3`, `s`, `z`) activate `auto`.
    for opt in ["2", "3", "s", "z"] {
        let cmd = format!(
            "--crate-name libfoo src/lib.rs --crate-type rlib --emit=dep-info,link --out-dir /w/out -C opt-level={opt}"
        );
        let l = parse_line(&cmd);
        let p = UnitPlace { target: unit_target(&handoff, &l), host_side: host_side(&handoff, &l) };
        assert!(matches!(
            resolve_unit_pgo(&handoff, &l, &p, &base_auto, &ws).unwrap(),
            UnitPgoPlan::Use { .. }
        ));
    }
}

#[test]
fn rustflags_profile_use_and_profile_generate_fold_content_sha_and_preserve_exclusions() {
    let tmp = TempDir::new("rustc-flags");
    let store = tmp.path.join("depot");
    let ws = tmp.path.join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    claim_root_dir(&store).unwrap();
    let handoff = make_handoff(&store, &ws);
    let empty_env = env_of(&[]);

    let prof_path = tmp.path.join("explicit.wzpgo");
    let prof1 = make_instr_profile("aarch64-apple-darwin", "hot_loop", 100);
    prof1.write_file(&prof_path).unwrap();

    // Release unit with `-C profile-use=<path>` (no WHIZZLER_PGO env): resolves Use + BLAKE3 SHA.
    let rel_use_line = parse_line(&format!(
        "--crate-name app src/lib.rs --crate-type rlib --emit=dep-info,link --out-dir /w/out -C opt-level=3 -C profile-use={}",
        prof_path.display()
    ));
    let rel_place = UnitPlace {
        target: unit_target(&handoff, &rel_use_line),
        host_side: host_side(&handoff, &rel_use_line),
    };
    let plan1 = resolve_unit_pgo(&handoff, &rel_use_line, &rel_place, &empty_env, &ws).unwrap();
    assert_eq!(
        plan1,
        UnitPgoPlan::Use {
            profile_path: prof_path.clone(),
            profile_sha: prof1.blake3_hex(),
        }
    );
    let key1 = build_key(&handoff, &rel_use_line, &empty_env, &ws);

    // Overwrite the SAME path with a different profile: key_unit MUST change!
    let prof2 = make_instr_profile("aarch64-apple-darwin", "hot_loop", 99_999);
    prof2.write_file(&prof_path).unwrap();
    let plan2 = resolve_unit_pgo(&handoff, &rel_use_line, &rel_place, &empty_env, &ws).unwrap();
    assert_eq!(
        plan2,
        UnitPgoPlan::Use {
            profile_path: prof_path.clone(),
            profile_sha: prof2.blake3_hex(),
        }
    );
    let key2 = build_key(&handoff, &rel_use_line, &empty_env, &ws);
    assert_ne!(key1, key2, "overwriting -C profile-use file in place must invalidate key_unit");

    // Corrupting/removing the profile file fails closed (Err -> uncacheable).
    std::fs::remove_file(&prof_path).unwrap();
    assert!(resolve_unit_pgo(&handoff, &rel_use_line, &rel_place, &empty_env, &ws).is_err());

    // `-C profile-generate` resolves to Record on release crates and differs from non-PGO key.
    let rel_gen_line = parse_line(
        "--crate-name app src/lib.rs --crate-type rlib --emit=dep-info,link --out-dir /w/out -C opt-level=3 -C profile-generate",
    );
    let rel_gen_place = UnitPlace {
        target: unit_target(&handoff, &rel_gen_line),
        host_side: host_side(&handoff, &rel_gen_line),
    };
    assert_eq!(
        resolve_unit_pgo(&handoff, &rel_gen_line, &rel_gen_place, &empty_env, &ws).unwrap(),
        UnitPgoPlan::Record
    );

    // Proc-macros, build scripts, and -O0 debug crates STILL stay Off even with `-C profile-*`!
    prof1.write_file(&prof_path).unwrap();
    for excluded_cmd in [
        format!(
            "--crate-name my_macro src/lib.rs --crate-type proc-macro --emit=dep-info,link --out-dir /w/out -C opt-level=3 -C profile-use={}",
            prof_path.display()
        ),
        format!(
            "--crate-name build_script_build build.rs --crate-type bin --emit=dep-info,link --out-dir /w/out -C opt-level=3 -C profile-use={}",
            prof_path.display()
        ),
        format!(
            "--crate-name app src/lib.rs --crate-type rlib --emit=dep-info,link --out-dir /w/out -C opt-level=0 -C profile-use={}",
            prof_path.display()
        ),
        "--crate-name my_macro src/lib.rs --crate-type proc-macro --emit=dep-info,link --out-dir /w/out -C opt-level=3 -C profile-generate".to_owned(),
    ] {
        let line = parse_line(&excluded_cmd);
        let place = UnitPlace {
            target: unit_target(&handoff, &line),
            host_side: host_side(&handoff, &line),
        };
        assert_eq!(
            resolve_unit_pgo(&handoff, &line, &place, &empty_env, &ws).unwrap(),
            UnitPgoPlan::Off,
            "must stay Off for {excluded_cmd}"
        );
    }
}

#[test]
fn cast_whole_tree_invalidates_on_pgo_auto_import_update_profile_overwrite_and_bypasses_record() {
    let tmp = TempDir::new("cast-pgo-e2e");
    let home = tmp.path.join("home");
    let store = tmp.path.join("depot");
    let ws = tmp.path.join("repo");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(ws.join("src")).unwrap();

    std::fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"castpgo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    std::fs::write(ws.join("src/main.rs"), "fn main() { println!(\"ok\"); }\n").unwrap();
    std::fs::write(ws.join(".gitignore"), "/target\n").unwrap();
    let gen_lock = Command::new("cargo")
        .args(["generate-lockfile", "--offline"])
        .current_dir(&ws)
        .output()
        .expect("cargo generate-lockfile");
    assert!(
        gen_lock.status.success(),
        "cargo generate-lockfile failed: {}",
        String::from_utf8_lossy(&gen_lock.stderr)
    );

    // Initialize clean git repository so whole-tree Cast applies.
    let git = |args: &[&str]| {
        let out = Command::new("git")
            .args(args)
            .current_dir(&ws)
            .env("GIT_AUTHOR_NAME", "test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .output()
            .expect("git runs");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    };
    git(&["init", "-q"]);
    git(&["add", "."]);
    git(&["commit", "-q", "-m", "init"]);

    let run_build = |extra_env: &[(&str, &str)]| -> Output {
        let mut cmd = Command::new(BIN);
        cmd.args(["build", "--codegen", "llvm", "--release"]).current_dir(&ws);
        for (k, _) in std::env::vars_os() {
            let name = k.to_string_lossy();
            if name.starts_with("WHIZZLER")
                || name.starts_with("__WHIZZLER")
                || matches!(
                    name.as_ref(),
                    "CARGO_TARGET_DIR" | "CARGO_BUILD_TARGET_DIR" | "RUSTFLAGS" | "CARGO_ENCODED_RUSTFLAGS" | "RUSTC_WRAPPER" | "RUSTC_WORKSPACE_WRAPPER"
                )
            {
                cmd.env_remove(&k);
            }
        }
        cmd.env("WHIZZLER_HOME", &home);
        cmd.env("WHIZZLER_STORE", &store);
        cmd.env("WHIZZLER_REPLAY_SYNC", "1");
        cmd.env("WHIZZLER_REPLAY_TRACE", "1");
        for (k, v) in extra_env {
            cmd.env(k, v);
        }
        let out = cmd.output().expect("whizzler build runs");
        assert!(
            out.status.success(),
            "build failed ({extra_env:?}):\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        out
    };

    let restored_cast = |out: &Output| -> bool {
        let stderr = String::from_utf8_lossy(&out.stderr);
        stderr.contains("whole tree restored from the whizzler depot")
    };

    // 1. First `WHIZZLER_PGO=auto` build (no profile stored yet): compiles and records Cast (`none`).
    let first = run_build(&[("WHIZZLER_PGO", "auto")]);
    assert!(!restored_cast(&first), "first build must compile fresh");

    // 2. Clean `target/` and rebuild with `WHIZZLER_PGO=auto` (still no profile): MUST hit Cast!
    let _ = std::fs::remove_dir_all(ws.join("target"));
    let second = run_build(&[("WHIZZLER_PGO", "auto")]);
    assert!(
        restored_cast(&second),
        "unchanged WHIZZLER_PGO=auto build should hit Cast; stderr:\n{}",
        String::from_utf8_lossy(&second.stderr)
    );

    // 3. Import profile #1 into depot for this workspace (host target).
    let host_target = whizzler_conductor::toolfacts::host_triple();
    let prof1 = make_instr_profile(host_target, "main", 1000);
    let prof1_file = tmp.path.join("prof1.wzpgo");
    prof1.write_file(&prof1_file).unwrap();
    let imp1 = run_whizzler(&ws, &home, &store, ["pgo", "import", prof1_file.to_str().unwrap()]);
    assert!(imp1.status.success(), "pgo import 1 failed: {}", String::from_utf8_lossy(&imp1.stderr));

    // 4. Clean `target/` and rebuild with `WHIZZLER_PGO=auto` on the SAME commit:
    //    MUST MISS stale unprofiled Cast and record a new Cast keyed to prof1!
    let _ = std::fs::remove_dir_all(ws.join("target"));
    let third = run_build(&[("WHIZZLER_PGO", "auto")]);
    assert!(
        !restored_cast(&third),
        "importing a depot profile must invalidate the stale unprofiled Cast; stderr:\n{}",
        String::from_utf8_lossy(&third.stderr)
    );

    // 5. Clean `target/` and rebuild again with unchanged prof1: MUST HIT Cast!
    let _ = std::fs::remove_dir_all(ws.join("target"));
    let fourth = run_build(&[("WHIZZLER_PGO", "auto")]);
    assert!(
        restored_cast(&fourth),
        "repeat WHIZZLER_PGO=auto with same profile should hit Cast; stderr:\n{}",
        String::from_utf8_lossy(&fourth.stderr)
    );

    // 6. Import profile #2 (new digest) -> MUST MISS stale prof1 Cast!
    let prof2 = make_instr_profile(host_target, "main", 99_999);
    let prof2_file = tmp.path.join("prof2.wzpgo");
    prof2.write_file(&prof2_file).unwrap();
    let imp2 = run_whizzler(&ws, &home, &store, ["pgo", "import", prof2_file.to_str().unwrap()]);
    assert!(imp2.status.success());
    let _ = std::fs::remove_dir_all(ws.join("target"));
    let fifth = run_build(&[("WHIZZLER_PGO", "auto")]);
    assert!(
        !restored_cast(&fifth),
        "updating depot profile must invalidate prior Cast; stderr:\n{}",
        String::from_utf8_lossy(&fifth.stderr)
    );

    // 7. Overwriting explicit `WHIZZLER_PGO_PROFILE` file in place MUST invalidate Cast!
    let explicit = tmp.path.join("live.wzpgo");
    prof1.write_file(&explicit).unwrap();
    let _ = std::fs::remove_dir_all(ws.join("target"));
    let exp1 = run_build(&[("WHIZZLER_PGO", "use"), ("WHIZZLER_PGO_PROFILE", explicit.to_str().unwrap())]);
    assert!(!restored_cast(&exp1));
    prof2.write_file(&explicit).unwrap();
    let _ = std::fs::remove_dir_all(ws.join("target"));
    let exp2 = run_build(&[("WHIZZLER_PGO", "use"), ("WHIZZLER_PGO_PROFILE", explicit.to_str().unwrap())]);
    assert!(
        !restored_cast(&exp2),
        "overwriting WHIZZLER_PGO_PROFILE in place must invalidate Cast; stderr:\n{}",
        String::from_utf8_lossy(&exp2.stderr)
    );

    // 8. `WHIZZLER_PGO=record` MUST bypass Cast restore & record completely!
    let _ = std::fs::remove_dir_all(ws.join("target"));
    let rec1 = run_build(&[("WHIZZLER_PGO", "record")]);
    assert!(!restored_cast(&rec1));
    let _ = std::fs::remove_dir_all(ws.join("target"));
    let rec2 = run_build(&[("WHIZZLER_PGO", "record")]);
    assert!(
        !restored_cast(&rec2),
        "WHIZZLER_PGO=record must never restore or record Casts; stderr:\n{}",
        String::from_utf8_lossy(&rec2.stderr)
    );
}
