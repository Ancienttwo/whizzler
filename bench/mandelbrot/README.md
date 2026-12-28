# Mandelbrot

![A view of the Mandelbrot set at 1×, a detail at 64×, and a spiral at 4,096×](zoom.jpg)

We compiled [the same Rust program](main.rs) with two backends and compared
it with [an equivalent Blood program](src/dive.blood). On one Apple M4 Pro,
Rust compiled with Whizzler finished 180 frames in **1.32 seconds**.
At that point the median playback curves put Blood at frame 40 and Rust
compiled with LLVM at frame 39.

| Build | Median for 180 frames | Range across six runs | Time relative to Whizzler |
| --- | ---: | ---: | ---: |
| Rust + Whizzler (local build) | 1.317390 s | 1.279–1.336 s | 1.00× |
| Blood 0.0.23 | 4.921376 s | 4.795–5.076 s | 3.74× |
| Rust + LLVM 23.1.8 | 4.955298 s | 4.832–5.254 s | 3.76× |

These are **single-threaded CPU times** for the Mandelbrot calculation
and checksum. Compilation, startup, input parsing, printing, coloring and
video encoding are outside the timers. The Blood and LLVM ranges overlap.
Results apply to this workload and machine.

## Check the video numbers

Python 3.9+ with the standard library is enough to check the recording.

```sh
git clone --depth 1 --branch TS-1721-mandelbrot https://github.com/WhizzleWhizzle/whizzler.git
cd whizzler
python3 bench/mandelbrot
```

The [checker](__main__.py) verifies the source and data hashes, all six
execution orders, and all **3,240 frame measurements**. To recompute the
180 expected checksums from the camera coordinates with an independent
[C++17 implementation](verify.cpp), run `python3 bench/mandelbrot --reference`.

* [Raw timings](recorded/trials.csv) give the trial, order, program, frame,
  checksum and nanoseconds. `W` is Rust + Whizzler, `R` is Rust + LLVM and
  `B` is Blood.
* [Camera inputs and checksums](recorded/views.csv) fix the exact path from
  1× to 4,096×. Each program divides the center coordinates and pixel spacing
  by 10¹⁷ to obtain double-precision values.
* [Build details](recorded/build.json) include the original compiler and
  executable SHA-256 hashes. Whizzler used a local development snapshot based
  on `8c60c63`. The benchmark branch contains the measured programs and data.
  Building the current compiler can produce different binaries and timings.

## Run a new measurement

Use a matching Whizzler v2 installation and rustc 1.101.0, plus Blood 0.0.23.
The [runner](measure.py) looks for rustc through rustup, the Whizzler backend
in `~/.whizzler/backend`, and `blood` on PATH or in `~/.blood/bin`.
For a custom installation, set absolute paths with `RUSTC`, `BLOOD`,
`WHIZZLER_BACKEND_PLUGIN`, `WHIZZLER_CORE_LIB` and `WHIZZLER_DAEMON_BIN`
as needed. Run from the repository root on an idle machine.

```sh
python3 bench/mandelbrot --rerun bench/out/mandelbrot.csv
python3 bench/mandelbrot --csv bench/out/mandelbrot.csv
```

The first command builds in a temporary directory, prints the tool versions
and executable hashes, runs all three programs, and writes a **new** CSV.
Use a fresh filename each time. The second command checks a saved run
without recompiling.

## How the comparison works

1. Both Rust builds use the same rustc, edition 2024 and `-Copt-level=3`.
   One selects Whizzler with LLVM fallback forbidden. The other uses rustc’s
   default LLVM backend. Blood uses `build --release --opt 3`.
2. Each frame samples 640 × 360 pixel centers. For each point, the loop starts
   at zero and iterates `z = z² + c` until the squared magnitude exceeds 4 or
   it reaches 192 iterations. Each program folds the counts in row order
   into a 32-bit checksum. All 180 checksums matched in every run.
3. Each executable warms up on every ninth frame. The harness then runs one
   program at a time in all six possible orders. Each program times each
   frame internally. A run total is the sum of its 180 frame times.
4. The video replays the median cumulative time at each frame at half speed.
   The final times above are medians of the six run totals. Ratios use the
   unrounded medians. The colored views interpolate between measurements.
