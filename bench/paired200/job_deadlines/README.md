# Job Deadlines

Self-contained paired Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with Whizzler and stock LLVM) against the equivalent Blood program in [src/job_deadlines.blood](src/job_deadlines.blood).

Unit-duration jobs ordered by descending profit. Fill each latest available slot.

| Field | Value |
| --- | --- |
| Suite | Suite B (case #39) |
| Category | Planning & Scheduling |
| Split | `tuning` |
| Inputs | `[seed] [repeat]` (defaults: `17 1`) |
| Output | `<checksum> <elapsed_ns>` |

## Run with the suite harness

From the repository root:

```sh
python3 bench/paired200 --case job_deadlines --trials 6
python3 bench/paired200 --case job_deadlines --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept an optional starting seed and repeat count (`17` and `1` by default) and print a deterministic 32-bit checksum followed by single-threaded CPU nanoseconds:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/job_deadlines/main.rs -o /tmp/job_deadlines_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/job_deadlines/main.rs -o /tmp/job_deadlines_llvm

# Blood
(cd bench/paired200/job_deadlines && blood build --release --opt 3 -o /tmp/job_deadlines_blood)

/tmp/job_deadlines_whizzler 17 1
/tmp/job_deadlines_llvm 17 1
/tmp/job_deadlines_blood 17 1
```
