# Shell Sort

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/shell_sort.blood](src/shell_sort.blood).

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `shell_sort` | 600.6 µs | 570.7 µs | **557.0 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.23 --release --opt 3`, Whizzler `v1.0.6` preview). Category: **Sorting & Selection**.

## Run with the suite runner

```sh
python3 bench/paired200 --case shell_sort --trials 6
python3 bench/paired200 --case shell_sort --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/shell_sort/main.rs -o /tmp/shell_sort_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/shell_sort/main.rs -o /tmp/shell_sort_llvm

# Blood
(cd bench/paired200/shell_sort && blood build --release --opt 3 -o /tmp/shell_sort_blood)

/tmp/shell_sort_whizzler 17 1
/tmp/shell_sort_llvm 17 1
/tmp/shell_sort_blood 17 1
```
