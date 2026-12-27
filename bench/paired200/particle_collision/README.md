# Particle Collision

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/particle_collision.blood](src/particle_collision.blood).

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `particle_collision` | 298.6 µs | 182.7 µs | **144.1 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.23 --release --opt 3`, Whizzler `v1.0.6` preview). Category: **Physics**.

## Run with the suite runner

```sh
python3 bench/paired200 --case particle_collision --trials 6
python3 bench/paired200 --case particle_collision --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/particle_collision/main.rs -o /tmp/particle_collision_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/particle_collision/main.rs -o /tmp/particle_collision_llvm

# Blood
(cd bench/paired200/particle_collision && blood build --release --opt 3 -o /tmp/particle_collision_blood)

/tmp/particle_collision_whizzler 17 1
/tmp/particle_collision_llvm 17 1
/tmp/particle_collision_blood 17 1
```
