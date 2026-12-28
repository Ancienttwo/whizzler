# Monte Carlo Pi

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/monte_carlo_pi.blood](src/monte_carlo_pi.blood).

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `monte_carlo_pi` | 1,182.3 µs | 1,708.3 µs | **221.3 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.23 --release --opt 3`, Whizzler `v1.0.6` preview). Category: **Numerics & Linear Algebra**.

## Run with the suite runner

```sh
python3 bench/paired200 --case monte_carlo_pi --trials 6
python3 bench/paired200 --case monte_carlo_pi --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/monte_carlo_pi/main.rs -o /tmp/monte_carlo_pi_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/monte_carlo_pi/main.rs -o /tmp/monte_carlo_pi_llvm

# Blood
(cd bench/paired200/monte_carlo_pi && blood build --release --opt 3 -o /tmp/monte_carlo_pi_blood)

/tmp/monte_carlo_pi_whizzler 17 1
/tmp/monte_carlo_pi_llvm 17 1
/tmp/monte_carlo_pi_blood 17 1
```
