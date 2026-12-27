# FIR

Self-contained paired Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with Whizzler and stock LLVM) against the equivalent Blood program in [src/fir.blood](src/fir.blood).

Causal 31-tap low-pass filter with a triangular impulse response.

| Field | Value |
| --- | --- |
| Suite | Suite B (case #51) |
| Category | Signal Processing |
| Split | `tuning` |
| Inputs | `[seed] [repeat]` (defaults: `17 1`) |
| Output | `<checksum> <elapsed_ns>` |

## Run with the suite harness

From the repository root:

```sh
python3 bench/paired200 --case fir --trials 6
python3 bench/paired200 --case fir --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept an optional starting seed and repeat count (`17` and `1` by default) and print a deterministic 32-bit checksum followed by single-threaded CPU nanoseconds:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/fir/main.rs -o /tmp/fir_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/fir/main.rs -o /tmp/fir_llvm

# Blood
(cd bench/paired200/fir && blood build --release --opt 3 -o /tmp/fir_blood)

/tmp/fir_whizzler 17 1
/tmp/fir_llvm 17 1
/tmp/fir_blood 17 1
```
