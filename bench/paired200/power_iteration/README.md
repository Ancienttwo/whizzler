# Power Iteration

Self-contained paired Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with Whizzler and stock LLVM) against the equivalent Blood program in [src/power_iteration.blood](src/power_iteration.blood).

Dominant eigenvector of a positive matrix by normalized iteration.

| Field | Value |
| --- | --- |
| Suite | Suite B (case #90) |
| Category | Numerical Methods |
| Split | `tuning` |
| Inputs | `[seed] [repeat]` (defaults: `17 1`) |
| Output | `<checksum> <elapsed_ns>` |

## Run with the suite harness

From the repository root:

```sh
python3 bench/paired200 --case power_iteration --trials 6
python3 bench/paired200 --case power_iteration --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept an optional starting seed and repeat count (`17` and `1` by default) and print a deterministic 32-bit checksum followed by single-threaded CPU nanoseconds:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/power_iteration/main.rs -o /tmp/power_iteration_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/power_iteration/main.rs -o /tmp/power_iteration_llvm

# Blood
(cd bench/paired200/power_iteration && blood build --release --opt 3 -o /tmp/power_iteration_blood)

/tmp/power_iteration_whizzler 17 1
/tmp/power_iteration_llvm 17 1
/tmp/power_iteration_blood 17 1
```
