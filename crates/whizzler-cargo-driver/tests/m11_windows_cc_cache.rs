//! Milestone 11A integration tests: Windows `nativecc` / `whizzler-cc` MSVC `cl.exe` &
//! `clang-cl` argument scanning, `@response.rsp` unfolding, `/showIncludes` header discovery,
//! shadow alias materialization, and end-to-end object caching & invalidation.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::time::Duration;

use whizzler_conductor::envplan::child::ConductorEnv;
use whizzler_conductor::envplan::names;
use whizzler_conductor::nativecc::argscan::CcLang;
use whizzler_conductor::nativecc::msvc::{
    decode_response_file, drive_msvc_cached, read_msvc_line, should_bypass_msvc_cache, split_show_includes,
    tokenize_msvc_rsp, unfold_response_files, CcCall, CcOutcome, CcStreams,
};
use whizzler_conductor::routing::{classify_role, Role, CC_ALIAS_LEAVES, CC_ARGV0_HANDOFF, IDENTITY_PROBE_ALIAS};
use whizzler_conductor::seams::RunCode;

fn os(words: &[&str]) -> Vec<OsString> {
    words.iter().map(OsString::from).collect()
}

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let base = std::env::temp_dir().join(format!("wz-m11a-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    std::fs::canonicalize(&base).unwrap_or(base)
}

#[test]
fn m11_routing_recognizes_cl_and_clang_cl_aliases_and_handoff() {
    assert!(CC_ALIAS_LEAVES.contains(&"cl"));
    assert!(CC_ALIAS_LEAVES.contains(&"clang-cl"));

    let empty = |_: &str| -> Option<OsString> { None };
    let role_cc = |name: &str| (name == names::ROLE_CC).then(|| OsString::from("1"));
    for leaf in ["cl", "clang-cl", "/shadow/cc-alias-1/cl", "/shadow/cc-alias-1/clang-cl"] {
        assert_eq!(classify_role(&os(&[leaf, "/c", "a.c"]), &empty), Role::NativeCompiler, "{leaf}");
    }
    assert_eq!(
        classify_role(&os(&[IDENTITY_PROBE_ALIAS, "cl"]), &empty),
        Role::UserCommand
    );
    assert_eq!(
        classify_role(&os(&[IDENTITY_PROBE_ALIAS, "cl"]), &role_cc),
        Role::CompilerIdentity
    );

    // Delegated handoff from `whizzler-cc` via `__WHIZZLER_CC_ARGV0`.
    let handoff_cl = |name: &str| (name == CC_ARGV0_HANDOFF).then(|| OsString::from("cl"));
    assert_eq!(
        classify_role(&os(&["whizzler", "/c", "a.c"]), &handoff_cl),
        Role::NativeCompiler
    );
    let handoff_clang_cl = |name: &str| (name == CC_ARGV0_HANDOFF).then(|| OsString::from("clang-cl"));
    assert_eq!(
        classify_role(&os(&["whizzler", "/c", "a.c"]), &handoff_clang_cl),
        Role::NativeCompiler
    );
    let handoff_id = |name: &str| match name {
        n if n == CC_ARGV0_HANDOFF => Some(OsString::from(IDENTITY_PROBE_ALIAS)),
        n if n == names::ROLE_CC => Some(OsString::from("1")),
        _ => None,
    };
    assert_eq!(
        classify_role(&os(&["whizzler", "cl"]), &handoff_id),
        Role::CompilerIdentity
    );

    #[cfg(windows)]
    {
        for win_leaf in [
            "cl.exe",
            "CL.EXE",
            r"C:\shadow\cc-alias-0123\cl.exe",
            "clang-cl.exe",
            "CLANG-CL.EXE",
            r"C:\shadow\cc-alias-0123\CLANG-CL.EXE",
        ] {
            assert_eq!(classify_role(&os(&[win_leaf, "/c", "a.c"]), &empty), Role::NativeCompiler, "{win_leaf}");
        }
        assert_eq!(
            classify_role(&os(&[r"C:\shadow\whizzler-cc-id.exe", "cl.exe"]), &role_cc),
            Role::CompilerIdentity
        );
        let win_handoff = |name: &str| (name == CC_ARGV0_HANDOFF).then(|| OsString::from(r"C:\shadow\CL.EXE"));
        assert_eq!(
            classify_role(&os(&["whizzler.exe", "/c", "a.c"]), &win_handoff),
            Role::NativeCompiler
        );
    }
}

#[test]
fn m11_msvc_flag_parsing_fo_z7_zi_pch_and_rsp_unfolding() {
    let dir = fresh_temp_dir("flags-rsp");
    let obj_dir = dir.join("obj_out");
    std::fs::create_dir_all(&obj_dir).unwrap();

    // Standard `cl.exe` compile-only with `/Z7`, `/I`, `/external:I`, `/D`, `/U`, `/FI`, `/GL`, `/FS`.
    let parsed = read_msvc_line(
        "cl.exe",
        &os(&[
            "/nologo",
            "/MD",
            "/O2",
            "/Z7",
            "/W4",
            "/EHsc",
            "/GR-",
            "/Gy",
            "/Gw",
            "/GL",
            "/FS",
            "/Brepro",
            "/utf-8",
            "/std:c++20",
            "/arch:AVX2",
            "/Zc:inline",
            "/Iinc",
            "/I",
            "inc2",
            "/external:Iext_inc",
            "/DFOO=1",
            "/D",
            "BAR",
            "/UOLD",
            "/FIforce.h",
            "/c",
            "src/unit.cpp",
            "/Foout/unit.obj",
        ]),
        &dir,
    )
    .expect("cacheable cl.exe line");
    assert_eq!(parsed.cc.source, "src/unit.cpp");
    assert_eq!(parsed.cc.object, "out/unit.obj");
    assert_eq!(parsed.cc.lang, CcLang::Cxx);
    assert!(parsed.cc.debug);
    assert!(!parsed.user_requested_show_includes);
    assert_eq!(parsed.cc.roots.len(), 3);
    assert_eq!(parsed.external_roots, vec!["ext_inc".to_string()]);
    assert_eq!(parsed.cc.forced, vec!["force.h".to_string()]);

    // Dash-prefixed flags (as emitted by `cc-rs`) and `clang-cl` extensions.
    let ccl = read_msvc_line(
        "clang-cl.exe",
        &os(&[
            "-nologo",
            "-MDd",
            "-Od",
            "-Z7",
            "-imsvc",
            "sysinc",
            "--target=x86_64-pc-windows-msvc",
            "-Wno-unused-parameter",
            "-fno-strict-aliasing",
            "-c",
            "src/mod.c",
            "-o",
            "out/mod.obj",
        ]),
        &dir,
    )
    .expect("cacheable clang-cl line");
    assert_eq!(ccl.cc.lang, CcLang::C);
    assert_eq!(ccl.cc.object, "out/mod.obj");
    assert!(ccl.is_clang_cl);
    assert!(ccl.cc.debug);

    // `/Fo` directory forms: trailing `\`, trailing `/`, existing directory, and omitted default.
    let fo_backslash = read_msvc_line("cl", &os(&["/c", "src/alpha.c", r"/Foout\"]), &dir).unwrap();
    assert_eq!(fo_backslash.cc.object, r"out\alpha.obj");
    let fo_slash = read_msvc_line("cl", &os(&["/c", "src/alpha.c", "/Foout/"]), &dir).unwrap();
    assert_eq!(fo_slash.cc.object, "out/alpha.obj");
    let fo_existing_dir = read_msvc_line("cl", &os(&["/c", "src/beta.c", "/Fo", "obj_out"]), &dir).unwrap();
    assert_eq!(Path::new(&fo_existing_dir.cc.object), Path::new("obj_out").join("beta.obj"));
    let fo_omitted = read_msvc_line("cl", &os(&["/c", "src/gamma.c"]), &dir).unwrap();
    assert_eq!(fo_omitted.cc.object, "gamma.obj");

    // `/TC`, `/TP`, `/Tc<file>`, `/Tp<file>` language overrides.
    let forced_c = read_msvc_line("cl", &os(&["/c", "/TC", "src/code.cxx"]), &dir).unwrap();
    assert_eq!(forced_c.cc.lang, CcLang::C);
    let forced_cpp = read_msvc_line("cl", &os(&["/c", "/Tp", "src/code.c"]), &dir).unwrap();
    assert_eq!(forced_cpp.cc.lang, CcLang::Cxx);

    // Soundness fail-closed cases: external PDBs (`/Zi`, `/ZI`, `/Fd`), PCH (`/Yc`, `/Yu`, `/Fp`),
    // preprocess (`/P`, `/E`, `/EP`), multiprocess (`/MP`), listings (`/FA*`), `/link`, multi-source.
    for bad in [
        &["/c", "/Zi", "src/a.c", "/Foout/a.obj"][..],
        &["/c", "/ZI", "src/a.c", "/Foout/a.obj"],
        &["/c", "/Z7", "/Fdvc140.pdb", "src/a.c", "/Foout/a.obj"],
        &["/c", "/Ycstdafx.h", "src/a.c"],
        &["/c", "/Yustdafx.h", "src/a.c"],
        &["/c", "/Fpout/pch.pch", "src/a.c"],
        &["/c", "/P", "src/a.c"],
        &["/c", "/E", "src/a.c"],
        &["/c", "/EP", "src/a.c"],
        &["/c", "/MP", "src/a.c"],
        &["/c", "/MP8", "src/a.c"],
        &["/c", "/FA", "src/a.c"],
        &["/c", "/FAsc", "src/a.c"],
        &["/c", "src/a.c", "/link", "user32.lib"],
        &["/c", "src/a.c", "src/b.c"],
        &["/O2", "src/a.c"],
        &["/c", "/D__DATE__=1", "src/a.c"],
        &["/c", "/someFutureSideOutputFlag", "src/a.c"],
    ] {
        assert!(read_msvc_line("cl", &os(bad), &dir).is_err(), "expected fail-closed for {bad:?}");
    }

    // UTF-8 (with BOM) and UTF-16LE (with BOM) nested `@response.rsp` unfolding.
    let inner_rsp = dir.join("inner.rsp");
    std::fs::write(&inner_rsp, b"\xEF\xBB\xBF/DFROM_INNER=\"hello \\\"world\\\"\" /Z7\r\n").unwrap();
    let outer_text = "/nologo /c /O2 @inner.rsp /I\"dir with spaces\\\\\" \"src/rsp unit.c\" /Fo\"out/rsp unit.obj\"\r\n";
    let mut utf16le = vec![0xFFu8, 0xFEu8];
    for unit in outer_text.encode_utf16() {
        utf16le.extend_from_slice(&unit.to_le_bytes());
    }
    let outer_rsp = dir.join("outer.rsp");
    std::fs::write(&outer_rsp, &utf16le).unwrap();

    assert!(!should_bypass_msvc_cache(&os(&["@outer.rsp"])));
    assert!(should_bypass_msvc_cache(&os(&["@outer.rsp", "/Zi"])));

    let decoded = decode_response_file(&utf16le).unwrap();
    let tokens = tokenize_msvc_rsp(&decoded).unwrap();
    assert!(tokens.contains(&"/Idir with spaces\\".to_string()), "{tokens:?}");
    let unfolded = unfold_response_files(&os(&["@outer.rsp"]), &dir).unwrap();
    assert!(unfolded.contains(&"/DFROM_INNER=hello \"world\"".to_string()), "{unfolded:?}");

    let from_rsp = read_msvc_line("cl", &os(&["@outer.rsp"]), &dir).unwrap();
    assert_eq!(from_rsp.cc.source, "src/rsp unit.c");
    assert_eq!(from_rsp.cc.object, "out/rsp unit.obj");
    assert!(from_rsp.cc.debug);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m11_show_includes_parsing_and_stripping_modes() {
    let sample = concat!(
        "unit.c\r\n",
        "Note: including file: C:\\proj\\inc\\top.h\r\n",
        "Note: including file:  C:\\proj\\inc\\nested.h\r\n",
        "Note: including file:   C:\\Program Files (x86)\\Windows Kits\\10\\Include\\10.0.22621.0\\ucrt\\stdio.h\r\n",
        "Note: including file: C:\\proj\\inc\\top.h\r\n",
        "unit.c(12): warning C4244: conversion from 'double' to 'int'\r\n",
    );

    let stripped = split_show_includes(sample.as_bytes(), false);
    assert!(!stripped.saw_non_utf8);
    assert_eq!(
        stripped.includes,
        vec![
            r"C:\proj\inc\top.h",
            r"C:\proj\inc\nested.h",
            r"C:\Program Files (x86)\Windows Kits\10\Include\10.0.22621.0\ucrt\stdio.h",
        ]
    );
    assert_eq!(
        String::from_utf8(stripped.forwarded).unwrap(),
        "unit.c\r\nunit.c(12): warning C4244: conversion from 'double' to 'int'\r\n"
    );

    let kept = split_show_includes(sample.as_bytes(), true);
    assert_eq!(kept.includes, stripped.includes);
    assert_eq!(String::from_utf8(kept.forwarded).unwrap(), sample);

    // Localized Visual Studio `/showIncludes` prefixes.
    for (line, want) in [
        ("Hinweis: Einlesen der Datei:  C:\\inc\\de.h\r\n", r"C:\inc\de.h"),
        ("Remarque\u{a0}: inclusion du fichier\u{a0}:  C:\\inc\\fr.h\r\n", r"C:\inc\fr.h"),
        ("メモ: インクルード ファイル:  C:\\inc\\ja.h\r\n", r"C:\inc\ja.h"),
        ("注意: 包含文件:  C:\\inc\\zh.h\r\n", r"C:\inc\zh.h"),
        ("Примечание: включение файла: C:\\inc\\ru.h\r\n", r"C:\inc\ru.h"),
    ] {
        let s = split_show_includes(line.as_bytes(), false);
        assert_eq!(s.includes, vec![want]);
        assert!(s.forwarded.is_empty());
    }
}

fn write_fake_cl(bin_dir: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        let script_path = bin_dir.join("cl.cmd");
        let body = concat!(
            "@echo off\r\n",
            "setlocal enabledelayedexpansion\r\n",
            "if \"%~1\"==\"\" goto :banner\r\n",
            ">> \"%WZ_FAKE_CL_LOG%\" echo %*\r\n",
            "set \"OUT=\"\r\n",
            "set \"SHOW=\"\r\n",
            "for %%A in (%*) do (\r\n",
            "  set \"ARG=%%~A\"\r\n",
            "  if /i \"!ARG!\"==\"/showIncludes\" set \"SHOW=1\"\r\n",
            "  if /i \"!ARG:~0,3!\"==\"/Fo\" set \"OUT=!ARG:~3!\"\r\n",
            "  if /i \"!ARG:~0,3!\"==\"-Fo\" set \"OUT=!ARG:~3!\"\r\n",
            ")\r\n",
            "set \"OUT=!OUT:/=\\!\"\r\n",
            "set \"HDR=%WZ_FAKE_CL_HDR%\"\r\n",
            "if defined WZ_FAKE_CL_SHADOW if exist \"%WZ_FAKE_CL_SHADOW%\" set \"HDR=%WZ_FAKE_CL_SHADOW%\"\r\n",
            "echo a.c\r\n",
            "if defined SHOW echo Note: including file: !HDR!\r\n",
            "echo a.c(2): warning C4101: fake warning\r\n",
            "> \"!OUT!\" echo OBJ-FROM-CL\r\n",
            "type \"!HDR!\" >> \"!OUT!\"\r\n",
            "exit /b 0\r\n",
            ":banner\r\n",
            "echo Microsoft (R) C/C++ Optimizing Compiler Version 19.38.33130 for x64 1>&2\r\n",
            "echo Copyright (C) Microsoft Corporation.  All rights reserved. 1>&2\r\n",
            "echo usage: cl [ option... ] filename... [ /link linkoption... ] 1>&2\r\n",
            "exit /b 0\r\n",
        );
        std::fs::write(&script_path, body).unwrap();
        script_path
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let script_path = bin_dir.join("cl");
        let body = concat!(
            "#!/bin/sh\n",
            "if [ \"$#\" -eq 0 ]; then\n",
            "  printf 'Microsoft (R) C/C++ Optimizing Compiler Version 19.38.33130 for x64\\n' >&2\n",
            "  printf 'usage: cl [ option... ] filename... [ /link linkoption... ]\\n' >&2\n",
            "  exit 0\n",
            "fi\n",
            "printf '%s\\n' \"$*\" >> \"$WZ_FAKE_CL_LOG\"\n",
            "out=\"\"; show=\"\"\n",
            "for a in \"$@\"; do\n",
            "  case \"$a\" in\n",
            "    /showIncludes|-showIncludes) show=1 ;;\n",
            "    /Fo*|-Fo*) out=\"${a#???}\" ;;\n",
            "  esac\n",
            "done\n",
            "hdr=\"$WZ_FAKE_CL_HDR\"\n",
            "if [ -n \"$WZ_FAKE_CL_SHADOW\" ] && [ -f \"$WZ_FAKE_CL_SHADOW\" ]; then hdr=\"$WZ_FAKE_CL_SHADOW\"; fi\n",
            "printf 'a.c\\n'\n",
            "if [ -n \"$show\" ]; then printf 'Note: including file: %s\\n' \"$hdr\"; fi\n",
            "printf 'a.c(2): warning C4101: fake warning\\n'\n",
            "printf 'OBJ-FROM-CL\\n' > \"$out\"\n",
            "cat \"$hdr\" >> \"$out\"\n",
            "exit 0\n",
        );
        std::fs::write(&script_path, body).unwrap();
        std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755)).unwrap();
        script_path
    }
}

#[test]
fn m11_end_to_end_fake_msvc_miss_hit_header_invalidation_and_zi_passthrough() {
    let dir = fresh_temp_dir("fake-msvc-e2e");
    let bin = dir.join("bin");
    let src = dir.join("src");
    let inc = dir.join("inc");
    let early = dir.join("early");
    let out = dir.join("out");
    let home = dir.join("home");
    let depot_root = dir.join("depot");
    for d in [&bin, &src, &inc, &early, &out, &home] {
        std::fs::create_dir_all(d).unwrap();
    }
    whizzler_depot::claim_root_dir(&depot_root).unwrap();
    let depot = whizzler_depot::Depot::natives_at(&depot_root);

    let fake_cl = write_fake_cl(&bin);
    std::fs::write(src.join("a.c"), b"#include \"hdr.h\"\nint f(void) { return VAL; }\n").unwrap();
    let hdr_path = inc.join("hdr.h");
    std::fs::write(&hdr_path, b"#define VAL 101\n").unwrap();
    let shadow_hdr = early.join("hdr.h");
    let log_path = dir.join("calls.log");

    // Allow filesystem timestamps to settle past the quiescence guard.
    std::thread::sleep(Duration::from_millis(1200));

    let mut base_env = ConductorEnv::inherit();
    base_env.set(names::HOME, &home);
    base_env.remove("CL");
    base_env.remove("_CL_");
    base_env.remove("INCLUDE");
    base_env.remove("EXTERNAL_INCLUDE");
    base_env.remove(names::OUT_DIR);
    base_env.set("WZ_FAKE_CL_LOG", &log_path);
    base_env.set("WZ_FAKE_CL_HDR", &hdr_path);
    base_env.set("WZ_FAKE_CL_SHADOW", &shadow_hdr);

    let call_with = |words: &[&str]| CcCall {
        driver: "cl".into(),
        real: fake_cl.clone(),
        args: os(words),
        env: base_env.clone(),
        cwd: dir.clone(),
        stderr_tty: false,
    };

    let obj_file = out.join("a.obj");
    let base_args = ["/nologo", "/MD", "/O2", "/Z7", "/Iearly", "/Iinc", "/c", "src/a.c", "/Foout/a.obj"];

    // 1. Cold miss: injects `/showIncludes`, strips `Note: including file:`, stores `.obj` + stdout.
    let (mut out1, mut err1) = (Vec::new(), Vec::new());
    let r1 = drive_msvc_cached(&call_with(&base_args), &depot, &mut CcStreams { out: &mut out1, err: &mut err1 });
    assert!(
        matches!(r1, CcOutcome::Compiled { code: RunCode::OK, stored: Ok(_), .. }),
        "expected stored compile, got {r1:?}, out={}, err={}",
        String::from_utf8_lossy(&out1),
        String::from_utf8_lossy(&err1)
    );
    let out1_text = String::from_utf8_lossy(&out1);
    assert!(out1_text.contains("warning C4101"), "{out1_text}");
    assert!(!out1_text.contains("Note: including file:"), "injected /showIncludes must be stripped: {out1_text}");
    let obj_v1 = std::fs::read(&obj_file).unwrap();
    assert!(String::from_utf8_lossy(&obj_v1).contains("VAL 101"));
    assert_eq!(std::fs::read_to_string(&log_path).unwrap().lines().count(), 1);

    // 2. Warm hit: removes `.obj`, restores from depot without spawning `cl`, replays exact stdout.
    std::fs::remove_file(&obj_file).unwrap();
    let (mut out2, mut err2) = (Vec::new(), Vec::new());
    let r2 = drive_msvc_cached(&call_with(&base_args), &depot, &mut CcStreams { out: &mut out2, err: &mut err2 });
    assert!(matches!(r2, CcOutcome::Hit { .. }), "expected cache hit, got {r2:?}");
    assert_eq!(std::fs::read(&obj_file).unwrap(), obj_v1);
    assert_eq!(out2, out1);
    assert_eq!(err2, err1);
    assert_eq!(std::fs::read_to_string(&log_path).unwrap().lines().count(), 1, "hit must not spawn cl");

    // 3. Explicit user `/showIncludes`: separate cache key and keeps `Note: including file:` on miss & hit.
    let show_args = [
        "/nologo", "/MD", "/O2", "/Z7", "/showIncludes", "/Iearly", "/Iinc", "/c", "src/a.c", "/Foout/a.obj",
    ];
    std::fs::remove_file(&obj_file).unwrap();
    let (mut out_si1, mut err_si1) = (Vec::new(), Vec::new());
    let r_si1 = drive_msvc_cached(&call_with(&show_args), &depot, &mut CcStreams { out: &mut out_si1, err: &mut err_si1 });
    assert!(matches!(r_si1, CcOutcome::Compiled { code: RunCode::OK, stored: Ok(_), .. }), "{r_si1:?}");
    assert!(
        String::from_utf8_lossy(&out_si1).contains("Note: including file:"),
        "user-requested /showIncludes must be preserved"
    );
    std::fs::remove_file(&obj_file).unwrap();
    let (mut out_si2, mut err_si2) = (Vec::new(), Vec::new());
    let r_si2 = drive_msvc_cached(&call_with(&show_args), &depot, &mut CcStreams { out: &mut out_si2, err: &mut err_si2 });
    assert!(matches!(r_si2, CcOutcome::Hit { .. }), "{r_si2:?}");
    assert_eq!(out_si2, out_si1);
    assert_eq!(std::fs::read_to_string(&log_path).unwrap().lines().count(), 2);

    // 4. Header edit invalidates cache and recompiles with updated content.
    std::fs::write(&hdr_path, b"#define VAL 202\n").unwrap();
    std::thread::sleep(Duration::from_millis(1200));
    std::fs::remove_file(&obj_file).unwrap();
    let (mut out3, mut err3) = (Vec::new(), Vec::new());
    let r3 = drive_msvc_cached(&call_with(&base_args), &depot, &mut CcStreams { out: &mut out3, err: &mut err3 });
    assert!(matches!(r3, CcOutcome::Compiled { code: RunCode::OK, stored: Ok(_), .. }), "header edit must miss: {r3:?}");
    let obj_v2 = std::fs::read(&obj_file).unwrap();
    assert!(String::from_utf8_lossy(&obj_v2).contains("VAL 202"));
    assert_eq!(std::fs::read_to_string(&log_path).unwrap().lines().count(), 3);

    // 5. Shadow header appearing in earlier `/Iearly` directory invalidates cache cleanly.
    std::fs::write(&shadow_hdr, b"#define VAL 303\n").unwrap();
    std::thread::sleep(Duration::from_millis(1200));
    std::fs::remove_file(&obj_file).unwrap();
    let (mut out4, mut err4) = (Vec::new(), Vec::new());
    let r4 = drive_msvc_cached(&call_with(&base_args), &depot, &mut CcStreams { out: &mut out4, err: &mut err4 });
    assert!(matches!(r4, CcOutcome::Compiled { code: RunCode::OK, stored: Ok(_), .. }), "shadow header must miss: {r4:?}");
    assert!(String::from_utf8_lossy(&std::fs::read(&obj_file).unwrap()).contains("VAL 303"));
    assert_eq!(std::fs::read_to_string(&log_path).unwrap().lines().count(), 4);

    // 6. `/Zi` external PDB fails closed with Passthrough without spawning compiler.
    let zi_args = ["/nologo", "/MD", "/Zi", "/Iinc", "/c", "src/a.c", "/Foout/a.obj"];
    let (mut out_zi, mut err_zi) = (Vec::new(), Vec::new());
    let r_zi = drive_msvc_cached(&call_with(&zi_args), &depot, &mut CcStreams { out: &mut out_zi, err: &mut err_zi });
    assert!(matches!(r_zi, CcOutcome::Passthrough(ref why) if why.contains("Zi")), "{r_zi:?}");
    assert!(out_zi.is_empty() && err_zi.is_empty());
    assert_eq!(std::fs::read_to_string(&log_path).unwrap().lines().count(), 4);

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(windows)]
#[test]
fn m11_windows_shadow_alias_install_and_real_tool_discovery() {
    use whizzler_conductor::envplan::knobs::Knobs;
    use whizzler_conductor::nativecc::{alias, prepare};
    use whizzler_conductor::seams::Ctx;
    use whizzler_conductor::voice::Voice;

    let dir = fresh_temp_dir("win-shadow");
    let home = dir.join("home");
    let bin_dir = dir.join("bin");
    let real_vc = dir.join("msvc-bin");
    let depot_root = dir.join("depot");
    for d in [&home, &bin_dir, &real_vc] {
        std::fs::create_dir_all(d).unwrap();
    }
    whizzler_depot::claim_root_dir(&depot_root).unwrap();
    let depot = whizzler_depot::Depot::natives_at(&depot_root);

    let fake_self = bin_dir.join("whizzler.exe");
    std::fs::write(&fake_self, b"fake-whizzler-driver").unwrap();
    std::fs::write(real_vc.join("cl.exe"), b"fake-real-cl").unwrap();
    std::fs::write(real_vc.join("clang-cl.exe"), b"fake-real-clang-cl").unwrap();

    // Materialize Windows shadow bin aliases via hard-link/copy (zero symlink privileges needed).
    let aliases = alias::ready_alias_dir(&home, &fake_self).expect("ready_alias_dir on Windows");
    for leaf in CC_ALIAS_LEAVES {
        let p = aliases.join(format!("{leaf}.exe"));
        let meta = std::fs::symlink_metadata(&p).unwrap_or_else(|e| panic!("missing {}: {e}", p.display()));
        assert!(meta.is_file() && !meta.file_type().is_symlink(), "{} should be a regular file/hardlink", p.display());
    }
    let id_alias = aliases.join(format!("{IDENTITY_PROBE_ALIAS}.exe"));
    assert!(id_alias.is_file());

    // `nativecc::prepare` installs aliases onto PATH and sets routing/cache env vars.
    let ctx = Ctx {
        voice: Voice::for_stderr(),
        knobs: Knobs::default(),
        home: home.clone(),
        cwd: dir.clone(),
        self_exe: fake_self.clone(),
        toolchain_arg: None,
    };
    let mut env = ConductorEnv::seeded_with([
        (OsString::from(names::PATH), real_vc.clone().into_os_string()),
        (OsString::from(names::PATHEXT), OsString::from(".COM;.EXE;.BAT;.CMD")),
    ]);
    prepare(&ctx, Some(&depot), &mut env);
    assert_eq!(env.text(names::ROLE_CC), Some("1"));
    assert!(env.get(names::NATIVE_WRAPPERS).is_some());
    assert!(env.get(names::CC_OBJDIR).is_some());
    assert!(env.get(names::CC_DRIVER).is_some());

    // `seek_real_tool` skips the shadow alias dir and finds real `cl.exe` & `clang-cl.exe`.
    assert_eq!(alias::seek_real_tool("cl", &env, &fake_self), Some(real_vc.join("cl.exe")));
    assert_eq!(alias::seek_real_tool("clang-cl", &env, &fake_self), Some(real_vc.join("clang-cl.exe")));

    // `WHIZZLER_CC_OFF` and external wrappers (`sccache.exe`) skip shadow installation cleanly.
    let off_ctx = Ctx { knobs: Knobs { cc_off: true, ..Knobs::default() }, ..ctx };
    let mut off_env = ConductorEnv::seeded_with([(OsString::from(names::PATH), real_vc.clone().into_os_string())]);
    prepare(&off_ctx, Some(&depot), &mut off_env);
    assert_eq!(off_env.get(names::NATIVE_WRAPPERS), None);

    let ext_ctx = Ctx { knobs: Knobs::default(), ..off_ctx };
    let mut ext_env = ConductorEnv::seeded_with([
        (OsString::from(names::PATH), real_vc.into_os_string()),
        (OsString::from("CC"), OsString::from("sccache.exe cl.exe")),
    ]);
    prepare(&ext_ctx, Some(&depot), &mut ext_env);
    assert_eq!(ext_env.get(names::NATIVE_WRAPPERS), None);

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(windows)]
#[test]
fn m11_windows_whizzler_bin_handoff_and_alias_exec() {
    use std::process::Command;
    use whizzler_conductor::nativecc::alias;

    let whizzler_bin = PathBuf::from(env!("CARGO_BIN_EXE_whizzler"));
    let dir = fresh_temp_dir("win-bin-exec");
    let home = dir.join("home");
    let real_vc = dir.join("real-vc");
    let src = dir.join("src");
    let inc = dir.join("inc");
    let out = dir.join("out");
    let depot_root = dir.join("depot");
    for d in [&home, &real_vc, &src, &inc, &out] {
        std::fs::create_dir_all(d).unwrap();
    }
    whizzler_depot::claim_root_dir(&depot_root).unwrap();

    let _fake_cl = write_fake_cl(&real_vc);
    std::fs::write(src.join("a.c"), b"#include \"h.h\"\nint main_val(void) { return X; }\n").unwrap();
    let hdr = inc.join("h.h");
    std::fs::write(&hdr, b"#define X 77\n").unwrap();
    let log = dir.join("exec.log");
    std::thread::sleep(Duration::from_millis(1200));

    let aliases = alias::ready_alias_dir(&home, &whizzler_bin).unwrap();
    let cl_alias = aliases.join("cl.exe");
    let mut path_dirs = vec![aliases.clone(), real_vc.clone()];
    if let Some(sys_path) = std::env::var_os("PATH") {
        path_dirs.extend(std::env::split_paths(&sys_path));
    }
    let test_path = std::env::join_paths(path_dirs).unwrap();

    let run_cl = |extra_args: &[&str]| {
        Command::new(&cl_alias)
            .args(extra_args)
            .current_dir(&dir)
            .env("PATH", &test_path)
            .env("PATHEXT", ".COM;.EXE;.BAT;.CMD")
            .env(names::HOME, &home)
            .env(names::NATIVE_WRAPPERS, &aliases)
            .env(names::CC_DRIVER, &whizzler_bin)
            .env(names::CC_OBJDIR, &depot_root)
            .env("WZ_FAKE_CL_LOG", &log)
            .env("WZ_FAKE_CL_HDR", &hdr)
            .env_remove("CL")
            .env_remove("_CL_")
            .env_remove("INCLUDE")
            .env_remove("EXTERNAL_INCLUDE")
            .output()
            .expect("spawn cl alias")
    };

    // Miss -> compile + cache store.
    let miss = run_cl(&["/nologo", "/MD", "/O2", "/Z7", "/Iinc", "/c", r"src\a.c", r"/Foout\a.obj"]);
    assert!(miss.status.success(), "stderr={}", String::from_utf8_lossy(&miss.stderr));
    assert!(!String::from_utf8_lossy(&miss.stdout).contains("Note: including file:"));
    let obj_bytes = std::fs::read(out.join("a.obj")).unwrap();
    assert_eq!(std::fs::read_to_string(&log).unwrap().lines().count(), 1);

    // Hit -> restored without spawning `cl.cmd`.
    std::fs::remove_file(out.join("a.obj")).unwrap();
    let hit = run_cl(&["/nologo", "/MD", "/O2", "/Z7", "/Iinc", "/c", r"src\a.c", r"/Foout\a.obj"]);
    assert!(hit.status.success());
    assert_eq!(std::fs::read(out.join("a.obj")).unwrap(), obj_bytes);
    assert_eq!(hit.stdout, miss.stdout);
    assert_eq!(std::fs::read_to_string(&log).unwrap().lines().count(), 1);

    // Delegated `whizzler.exe` + `__WHIZZLER_CC_ARGV0=cl.exe` handoff also serves cache hit.
    std::fs::remove_file(out.join("a.obj")).unwrap();
    let handoff_hit = Command::new(&whizzler_bin)
        .args(["/nologo", "/MD", "/O2", "/Z7", "/Iinc", "/c", r"src\a.c", r"/Foout\a.obj"])
        .current_dir(&dir)
        .env("PATH", &test_path)
        .env("PATHEXT", ".COM;.EXE;.BAT;.CMD")
        .env(names::HOME, &home)
        .env(names::NATIVE_WRAPPERS, &aliases)
        .env(names::CC_DRIVER, &whizzler_bin)
        .env(names::CC_OBJDIR, &depot_root)
        .env(CC_ARGV0_HANDOFF, &cl_alias)
        .env("WZ_FAKE_CL_LOG", &log)
        .env("WZ_FAKE_CL_HDR", &hdr)
        .env_remove("CL")
        .env_remove("_CL_")
        .env_remove("INCLUDE")
        .env_remove("EXTERNAL_INCLUDE")
        .output()
        .expect("spawn whizzler with handoff");
    assert!(handoff_hit.status.success(), "stderr={}", String::from_utf8_lossy(&handoff_hit.stderr));
    assert_eq!(std::fs::read(out.join("a.obj")).unwrap(), obj_bytes);
    assert_eq!(handoff_hit.stdout, miss.stdout);
    assert_eq!(std::fs::read_to_string(&log).unwrap().lines().count(), 1);

    // `/Zi` passthrough -> runs `cl.cmd` directly without caching.
    std::fs::remove_file(out.join("a.obj")).unwrap();
    let pass = run_cl(&["/nologo", "/MD", "/Zi", "/Iinc", "/c", r"src\a.c", r"/Foout\a.obj"]);
    assert!(pass.status.success());
    assert!(out.join("a.obj").is_file());
    assert_eq!(std::fs::read_to_string(&log).unwrap().lines().count(), 2);

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(windows)]
#[test]
fn m11_real_msvc_cl_end_to_end_when_installed() {
    use whizzler_conductor::nativecc::toolid;

    let env = ConductorEnv::inherit();
    let me = std::env::current_exe().unwrap_or_default();
    let Some(real_cl) = whizzler_conductor::nativecc::alias::seek_real_tool("cl", &env, &me) else {
        return; // No `cl.exe` on PATH on this host.
    };
    if env.present_value("INCLUDE").is_none() {
        return; // Not inside an MSVC Developer environment.
    }

    let dir = fresh_temp_dir("real-cl-e2e");
    let src = dir.join("src");
    let inc = dir.join("inc");
    let out = dir.join("out");
    let home = dir.join("home");
    let depot_root = dir.join("depot");
    for d in [&src, &inc, &out, &home] {
        std::fs::create_dir_all(d).unwrap();
    }
    whizzler_depot::claim_root_dir(&depot_root).unwrap();
    let depot = whizzler_depot::Depot::natives_at(&depot_root);

    std::fs::write(src.join("real.c"), b"#include \"helper.h\"\nint wz_add(int x) { return x + MAGIC; }\n").unwrap();
    let helper = inc.join("helper.h");
    std::fs::write(&helper, b"#define MAGIC 42\n").unwrap();
    std::thread::sleep(Duration::from_millis(1200));

    let mut clean_env = env;
    clean_env.set(names::HOME, &home);
    clean_env.remove("CL");
    clean_env.remove("_CL_");

    // Verify `toolid::sight_tool_print` identifies real `cl.exe` without `--version`.
    let sighting = toolid::sight_tool_print(&real_cl, &clean_env, None, &dir).expect("sight real cl.exe");
    assert!(sighting.print.is_msvc_cl(), "unexpected tool print: {}", sighting.print.text);

    let make_call = || CcCall {
        driver: "cl".into(),
        real: real_cl.clone(),
        args: os(&["/nologo", "/MD", "/O2", "/Z7", "/Iinc", "/c", r"src\real.c", r"/Foout\real.obj"]),
        env: clean_env.clone(),
        cwd: dir.clone(),
        stderr_tty: false,
    };

    // 1. Real `cl.exe` miss -> compile + store.
    let (mut out1, mut err1) = (Vec::new(), Vec::new());
    let r1 = drive_msvc_cached(&make_call(), &depot, &mut CcStreams { out: &mut out1, err: &mut err1 });
    assert!(
        matches!(r1, CcOutcome::Compiled { code: RunCode::OK, stored: Ok(_), .. }),
        "real cl.exe miss failed: {r1:?}, out={}, err={}",
        String::from_utf8_lossy(&out1),
        String::from_utf8_lossy(&err1)
    );
    assert!(!String::from_utf8_lossy(&out1).contains("Note: including file:"));
    let obj_v1 = std::fs::read(out.join("real.obj")).unwrap();
    assert!(!obj_v1.is_empty());

    // 2. Delete `.obj`, replay -> cache hit with bit-identical `.obj`.
    std::fs::remove_file(out.join("real.obj")).unwrap();
    let (mut out2, mut err2) = (Vec::new(), Vec::new());
    let r2 = drive_msvc_cached(&make_call(), &depot, &mut CcStreams { out: &mut out2, err: &mut err2 });
    assert!(matches!(r2, CcOutcome::Hit { .. }), "expected real cl.exe hit, got {r2:?}");
    assert_eq!(std::fs::read(out.join("real.obj")).unwrap(), obj_v1);
    assert_eq!(out2, out1);
    assert_eq!(err2, err1);

    // 3. Edit header -> invalidates cache and recompiles.
    std::fs::write(&helper, b"#define MAGIC 99\n").unwrap();
    std::thread::sleep(Duration::from_millis(1200));
    std::fs::remove_file(out.join("real.obj")).unwrap();
    let (mut out3, mut err3) = (Vec::new(), Vec::new());
    let r3 = drive_msvc_cached(&make_call(), &depot, &mut CcStreams { out: &mut out3, err: &mut err3 });
    assert!(matches!(r3, CcOutcome::Compiled { code: RunCode::OK, stored: Ok(_), .. }), "expected miss after edit: {r3:?}");
    assert_ne!(std::fs::read(out.join("real.obj")).unwrap(), obj_v1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m11_normalize_driver_leaf_handles_case_and_exe() {
    use whizzler_conductor::nativecc::msvc::{is_clang_cl_driver, is_msvc_driver, normalize_driver_leaf};
    assert_eq!(normalize_driver_leaf(OsStr::new("cl")), "cl");
    assert_eq!(normalize_driver_leaf(OsStr::new("CL.EXE")), "cl");
    assert_eq!(normalize_driver_leaf(OsStr::new("Clang-Cl.exe")), "clang-cl");
    assert!(is_msvc_driver("cl"));
    assert!(is_msvc_driver("CL.EXE"));
    assert!(is_msvc_driver("clang-cl.exe"));
    assert!(is_clang_cl_driver("CLANG-CL.EXE"));
    assert!(!is_clang_cl_driver("cl.exe"));
    assert!(!is_msvc_driver("clang.exe"));
}
