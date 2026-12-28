//! Flexible ELF `DT_INIT` / `DT_INIT_ARRAY` symbol allowlist for Linux `--native` image checks.
//!
//! Kept free of `object` crate types so the allowlist rules are verified by unit tests
//! across all host platforms (including Windows) as well as against synthetic ELF64 images
//! on Unix.

#![cfg_attr(not(unix), allow(dead_code))]

/// Returns `true` for standard CRT `DT_INIT` entry symbols (`_init`, `__libc_csu_init`).
pub(super) fn is_benign_elf_init_symbol(name: &str) -> bool {
    matches!(name, "_init" | "__libc_csu_init" | "__init")
}

fn is_rust_std_symbol(name: &str) -> bool {
    // Legacy Rust mangling: `_ZN...3std3sys...` / `_ZN...3std2rt...`
    // Rust v0 mangling: `_R...3std...3sys...` / `_R...3std...2rt...`
    // Unmangled/plain: `std::sys::...` / `std::rt::...`
    if name.starts_with("_ZN") {
        name.contains("3std3sys") || name.contains("3std2rt")
    } else if name.starts_with("_R") {
        name.contains("3std") && (name.contains("3sys") || name.contains("2rt"))
    } else {
        name.starts_with("std::sys::") || name.starts_with("std::rt::")
    }
}

/// Returns `true` for known-benign glibc, musl, GCC, Clang, LLD, and Rust `std`
/// `.init_array` entries, while rejecting linker boundary symbols and arbitrary user
/// constructors.
pub(super) fn is_benign_elf_init_array_symbol(name: &str) -> bool {
    if matches!(
        name,
        "__frame_dummy_init_array_entry"
            | "frame_dummy"
            | "__libc_csu_init"
            | "__do_global_ctors_aux"
            | "register_tm_clones"
            | "__gmon_start__"
            | "_init"
            | "__init_cpu_features"
            | "__cpu_indicator_init"
            | "__pthread_initialize_minimal"
            | "__rust_init"
            | "__rustc_init"
    ) {
        return true;
    }
    // Standard Rust std/runtime `.init_array` hooks across Rust releases & manglings
    // (e.g. `std::sys::args::unix::imp::ARGV_INIT_ARRAY`,
    // `std::sys::pal::unix::args::imp::ARGV_INIT_ARRAY`, `argv_init` / `init_wrapper`).
    is_rust_std_symbol(name)
        && (name.contains("INIT_ARRAY")
            || name.contains("argv_init")
            || name.contains("init_wrapper"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elf_init_allowlist_accepts_benign_crt_and_rust_hooks_and_rejects_user_ctors() {
        for init in ["_init", "__libc_csu_init", "__init"] {
            assert!(is_benign_elf_init_symbol(init), "must allow DT_INIT {init}");
        }
        assert!(!is_benign_elf_init_symbol("my_custom_init"));

        for benign in [
            "__frame_dummy_init_array_entry",
            "frame_dummy",
            "__libc_csu_init",
            "__do_global_ctors_aux",
            "register_tm_clones",
            "__cpu_indicator_init",
            "_ZN3std3sys4args4unix3imp15ARGV_INIT_ARRAY17h0123456789abcdefE",
            "_ZN3std3sys3pal4unix4args3imp15ARGV_INIT_ARRAY17h0123456789abcdefE",
            "_RNvNtNtNtNtC3std3sys4args4unix3imp15ARGV_INIT_ARRAY",
            "_ZN3std3sys4args4unix3imp12init_wrapper17h1234E",
            "std::sys::pal::unix::args::imp::ARGV_INIT_ARRAY",
            "__rust_init",
            "__rustc_init",
        ] {
            assert!(
                is_benign_elf_init_array_symbol(benign),
                "must allow benign init_array symbol {benign}"
            );
        }

        for rejected in [
            "my_user_constructor",
            "__init_array_start",
            "__init_array_end",
            "_ZN8my_crate10INIT_ARRAY17h1234E",
            "_ZN4ctor4init17h1234E",
            "evil_init_wrapper",
        ] {
            assert!(
                !is_benign_elf_init_array_symbol(rejected),
                "must reject non-allowlisted constructor {rejected}"
            );
        }
    }
}
