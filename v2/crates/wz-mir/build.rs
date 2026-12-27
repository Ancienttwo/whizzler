//! Build script for the thin `wz-mir` Rust ABI adapter:
//! 1. Embeds portable runtime search paths (`@loader_path` / `$ORIGIN` and `../backend`)
//!    so `whizzlerd-v2` and `librustc_codegen_whizzler_v2` find `libwhizzler_core` in both
//!    Cargo build directories and `$WHIZZLER_HOME/backend/<tc>/` deployments.
//! 2. Queries `$RUSTC -vV` to emit `wz_rustc_*` and semantic `wz_has_*` cfg flags so the
//!    same thin adapter compiles cleanly across `1.99.1`, `1.100.1`, `1.101.0`, and
//!    `nightly-2026-11-13` (`1.102+`).

use std::process::Command;

fn parse_rustc_minor() -> u32 {
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let output = Command::new(rustc)
        .arg("-vV")
        .output()
        .expect("failed to execute rustc -vV");
    let stdout = String::from_utf8_lossy(&output.stdout);
    // Example: `release: 1.101.0` or `release: 1.102.0-nightly`
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("release:") {
            let ver = rest.trim();
            let mut parts = ver.split('.');
            let _major = parts.next();
            if let Some(minor_str) = parts.next() {
                let digits: String = minor_str
                    .chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect();
                if let Ok(minor) = digits.parse::<u32>() {
                    return minor;
                }
            }
        }
    }
    // Fallback to latest known layout if `rustc -vV` output format is unexpected.
    102
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=RUSTC");
    let minor = parse_rustc_minor();
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    if let Some(s) = rustc.to_str()
        && !s.is_empty()
    {
        println!("cargo:rustc-env=WZ_MIR_BUILD_RUSTC={s}");
    }
    if let Ok(out) = std::process::Command::new(&rustc)
        .args(["--print", "sysroot"])
        .output()
        && out.status.success()
    {
        let sysroot = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !sysroot.is_empty() {
            println!("cargo:rustc-env=WZ_MIR_BUILD_SYSROOT={sysroot}");
            if minor <= 99 {
                let lib_dir = std::path::Path::new(&sysroot).join("lib");
                if lib_dir.is_dir() {
                    println!("cargo:rustc-link-search=native={}", lib_dir.display());
                }
            }
        }
    }

    // Declare every custom cfg so rustc's `unexpected_cfgs` lint stays silent.
    for cfg in [
        "wz_rustc_1_99",
        "wz_rustc_1_100",
        "wz_rustc_1_101",
        "wz_rustc_1_100_plus",
        "wz_rustc_1_101_plus",
        "wz_rustc_1_102_plus",
        "wz_has_rustc_structures",
        "wz_has_codegen_backend_init",
        "wz_has_indirect_mode",
        "wz_has_borrowed_incr_comp",
    ] {
        println!("cargo::rustc-check-cfg=cfg({cfg})");
    }

    match minor {
        ..=99 => println!("cargo::rustc-cfg=wz_rustc_1_99"),
        100 => println!("cargo::rustc-cfg=wz_rustc_1_100"),
        101 => println!("cargo::rustc-cfg=wz_rustc_1_101"),
        _ => println!("cargo::rustc-cfg=wz_rustc_1_102_plus"),
    }

    if minor >= 100 {
        println!("cargo::rustc-cfg=wz_rustc_1_100_plus");
        println!("cargo::rustc-cfg=wz_has_rustc_structures");
        println!("cargo::rustc-cfg=wz_has_codegen_backend_init");
        println!("cargo::rustc-cfg=wz_has_indirect_mode");
    }
    if minor >= 101 {
        println!("cargo::rustc-cfg=wz_rustc_1_101_plus");
        println!("cargo::rustc-cfg=wz_has_borrowed_incr_comp");
    }

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    match target_os.as_str() {
        "macos" => {
            println!("cargo:rustc-link-arg-bin=whizzlerd-v2=-Wl,-rpath,@loader_path");
            println!("cargo:rustc-link-arg-bin=whizzlerd-v2=-Wl,-rpath,@loader_path/..");
            println!("cargo:rustc-link-arg-bin=whizzlerd-v2=-Wl,-rpath,@loader_path/../backend");
        }
        "linux" => {
            println!("cargo:rustc-link-arg-bin=whizzlerd-v2=-Wl,-rpath,$ORIGIN");
            println!("cargo:rustc-link-arg-bin=whizzlerd-v2=-Wl,-rpath,$ORIGIN/..");
            println!("cargo:rustc-link-arg-bin=whizzlerd-v2=-Wl,-rpath,$ORIGIN/../backend");
        }
        _ => {}
    }
}
