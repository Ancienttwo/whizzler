//! Sets portable shared library install names / SONAMEs on `libwhizzler_core`
//! so thin per-toolchain `librustc_codegen_whizzler_v2` adapters can locate it
//! from any `$WHIZZLER_HOME/backend/<tc>/` slot via `@rpath` / `$ORIGIN`.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    match target_os.as_str() {
        "macos" => {
            println!("cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libwhizzler_core.dylib");
        }
        "linux" => {
            println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libwhizzler_core.so");
        }
        _ => {}
    }
}
