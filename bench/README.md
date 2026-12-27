# Whizzler Benchmark Suite

Reproducible compile-time, runtime, SIMD, and conformance benchmarks for Whizzler.

## Paired Rust & Blood Runtime Benchmarks

- **[`paired200/`](paired200/)** — **200 standalone Rust & Blood workloads**, each in its own folder (`bench/paired200/<name>/`) with `main.rs`, `package.blood`, `src/<name>.blood`, and measured timings rendered directly in [`bench/paired200/README.md`](paired200/README.md) (`49.36 ms` Whizzler vs `66.68 ms` Rust/LLVM and `71.80 ms` Blood; `195/200` faster than Rust, `200/200` faster than Blood).
  ```sh
  python3 bench/paired200 --list
  python3 bench/paired200 --case mandelbrot --trials 6
  python3 bench/paired200 --verify-only
  ```
- **[`mandelbrot/`](mandelbrot/)** — 180-frame 4,096× Mandelbrot zoom comparing Rust + Whizzler, Rust + LLVM, and Blood, with an independent C++ checksum verifier.
- **[`hex_pair/`](hex_pair/)** & `hex*.py` — Matched Rust vs. Blood Hex CLI and desktop release size/runtime comparisons (`hex.py`, `hex_size.py`, `hex_tract.py`, `test_hex_size.py`).

## SIMD, Conformance & Track B Runtime Harnesses

- **[`assembly/`](assembly/)** — Native SIMD auto-vectorization suite (`30,312` bit-identical checks across 7 vector kernels). Run with `python3 bench/assembly`.
- **[`asm_conformance/`](asm_conformance/)** — Inline-assembly (`asm!`/`global_asm!`) conformance harness comparing Whizzler against the system assembler oracle.
- **[`runtime_arena.py`](runtime_arena.py)** & **[`levenshtein.py`](levenshtein.py)** — Track B generated-code races (`bfs_maze` and `bddicken/languages` Levenshtein across 7,656 word pairs) on macOS ARM64 and Linux x86-64.

## Build-Time, Worktree & Hot-Reload Harnesses

- **[`multi_tool.py`](multi_tool.py)** — Track A cold debug/release and worktree scaling (`omp-diff`, `ripgrep`, `just`, `helix`).
- **[`crates.py`](crates.py)** — Flagship crate build, binary size, replay, and runtime suite (`ripgrep`, `just`, `bat`, `serde_json`).
- **[`bevy.py`](bevy.py)** — Bevy `3d_scene` cold debug, incremental edit, replay, and binary size harness.
- **[`edit_paths.py`](edit_paths.py)** — Paired warm-edit latency comparisons.
- **[`live_reload.py`](live_reload.py)** — In-process hot-reload latency and state preservation checks against [`workloads/`](workloads/).
- **[`large.py`](large.py)** & **[`lto_reachability.py`](lto_reachability.py)** — Locked release build and LTO reachability benchmarks.
- **[`baselines.json`](baselines.json)**, **[`build_report.py`](build_report.py)**, **[`generate_readme_charts.py`](generate_readme_charts.py)** & **[`report/`](report/)** — Checked-in baselines and report/chart generators (all ephemeral run outputs go to git-ignored `bench/out/`).
