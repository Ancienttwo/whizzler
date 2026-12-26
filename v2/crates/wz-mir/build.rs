//! Embeds portable runtime search paths into `whizzlerd-v2` so the resident daemon
//! locates `librustc_codegen_whizzler_v2.{dylib,so}` both inside Cargo's
//! `target/{debug,release}` directory and when deployed under `$WHIZZLER_HOME/bin`
//! alongside `$WHIZZLER_HOME/backend` (including across macOS SIP boundaries that
//! strip `DYLD_LIBRARY_PATH`).

fn rustc_minor_version() -> Option<(u32, u32)> {
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let out = std::process::Command::new(rustc).arg("--version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let ver = text.split_whitespace().nth(1)?;
    let mut parts = ver.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor_raw = parts.next()?;
    let minor_digits: String = minor_raw.chars().take_while(|c| c.is_ascii_digit()).collect();
    let minor: u32 = minor_digits.parse().ok()?;
    Some((major, minor))
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=RUSTC");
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
        }
    }
    println!("cargo:rustc-check-cfg=cfg(wz_rustc_ge_1_102)");
    if rustc_minor_version().is_none_or(|(maj, min)| maj > 1 || (maj == 1 && min >= 102)) {
        println!("cargo:rustc-cfg=wz_rustc_ge_1_102");
    }
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    match target_os.as_str() {
        "macos" => {
            println!("cargo:rustc-link-arg-bin=whizzlerd-v2=-Wl,-rpath,@loader_path");
            println!("cargo:rustc-link-arg-bin=whizzlerd-v2=-Wl,-rpath,@loader_path/../backend");
        }
        "linux" => {
            println!("cargo:rustc-link-arg-bin=whizzlerd-v2=-Wl,-rpath,$ORIGIN");
            println!("cargo:rustc-link-arg-bin=whizzlerd-v2=-Wl,-rpath,$ORIGIN/../backend");
        }
        _ => {}
    }
}
