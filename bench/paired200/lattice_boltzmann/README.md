# Lattice Boltzmann

Self-contained paired Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with Whizzler and stock LLVM) against the equivalent Blood program in [src/lattice_boltzmann.blood](src/lattice_boltzmann.blood).

D2Q9 lattice with relaxation time one and periodic boundaries.

| Field | Value |
| --- | --- |
| Suite | Suite A (case #45) |
| Category | Physics |
| Split | `tuning` |
| Inputs | `[seed] [repeat]` (defaults: `17 1`) |
| Output | `<checksum> <elapsed_ns>` |

## Run with the suite harness

From the repository root:

```sh
python3 bench/paired200 --case lattice_boltzmann --trials 6
python3 bench/paired200 --case lattice_boltzmann --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept an optional starting seed and repeat count (`17` and `1` by default) and print a deterministic 32-bit checksum followed by single-threaded CPU nanoseconds:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/lattice_boltzmann/main.rs -o /tmp/lattice_boltzmann_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/lattice_boltzmann/main.rs -o /tmp/lattice_boltzmann_llvm

# Blood
(cd bench/paired200/lattice_boltzmann && blood build --release --opt 3 -o /tmp/lattice_boltzmann_blood)

/tmp/lattice_boltzmann_whizzler 17 1
/tmp/lattice_boltzmann_llvm 17 1
/tmp/lattice_boltzmann_blood 17 1
```
