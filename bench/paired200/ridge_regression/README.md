# Ridge Regression

Self-contained paired Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with Whizzler and stock LLVM) against the equivalent Blood program in [src/ridge_regression.blood](src/ridge_regression.blood).

Batch gradient descent on a regularized multivariate regression.

| Field | Value |
| --- | --- |
| Suite | Suite B (case #74) |
| Category | Machine Learning |
| Split | `tuning` |
| Inputs | `[seed] [repeat]` (defaults: `17 1`) |
| Output | `<checksum> <elapsed_ns>` |

## Run with the suite harness

From the repository root:

```sh
python3 bench/paired200 --case ridge_regression --trials 6
python3 bench/paired200 --case ridge_regression --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept an optional starting seed and repeat count (`17` and `1` by default) and print a deterministic 32-bit checksum followed by single-threaded CPU nanoseconds:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/ridge_regression/main.rs -o /tmp/ridge_regression_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/ridge_regression/main.rs -o /tmp/ridge_regression_llvm

# Blood
(cd bench/paired200/ridge_regression && blood build --release --opt 3 -o /tmp/ridge_regression_blood)

/tmp/ridge_regression_whizzler 17 1
/tmp/ridge_regression_llvm 17 1
/tmp/ridge_regression_blood 17 1
```
