# Double Pendulum

Self-contained paired Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with Whizzler and stock LLVM) against the equivalent Blood program in [src/double_pendulum.blood](src/double_pendulum.blood).

| Field | Value |
| --- | --- |
| Suite | Suite A (case #49) |
| Category | Physics |
| Split | `tuning` |
| Inputs | `[seed] [repeat]` (defaults: `17 1`) |
| Output | `<checksum> <elapsed_ns>` |

## Run with the suite harness

From the repository root:

```sh
python3 bench/paired200 --case double_pendulum --trials 6
python3 bench/paired200 --case double_pendulum --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept an optional starting seed and repeat count (`17` and `1` by default) and print a deterministic 32-bit checksum followed by single-threaded CPU nanoseconds:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/double_pendulum/main.rs -o /tmp/double_pendulum_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/double_pendulum/main.rs -o /tmp/double_pendulum_llvm

# Blood
(cd bench/paired200/double_pendulum && blood build --release --opt 3 -o /tmp/double_pendulum_blood)

/tmp/double_pendulum_whizzler 17 1
/tmp/double_pendulum_llvm 17 1
/tmp/double_pendulum_blood 17 1
```
