# Ray Marching

Self-contained paired Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with Whizzler and stock LLVM) against the equivalent Blood program in [src/ray_marching.blood](src/ray_marching.blood).

| Field | Value |
| --- | --- |
| Suite | Suite A (case #53) |
| Category | Graphics & Geometry |
| Split | `tuning` |
| Inputs | `[seed] [repeat]` (defaults: `17 1`) |
| Output | `<checksum> <elapsed_ns>` |

## Run with the suite harness

From the repository root:

```sh
python3 bench/paired200 --case ray_marching --trials 6
python3 bench/paired200 --case ray_marching --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept an optional starting seed and repeat count (`17` and `1` by default) and print a deterministic 32-bit checksum followed by single-threaded CPU nanoseconds:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/ray_marching/main.rs -o /tmp/ray_marching_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/ray_marching/main.rs -o /tmp/ray_marching_llvm

# Blood
(cd bench/paired200/ray_marching && blood build --release --opt 3 -o /tmp/ray_marching_blood)

/tmp/ray_marching_whizzler 17 1
/tmp/ray_marching_llvm 17 1
/tmp/ray_marching_blood 17 1
```
