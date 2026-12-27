# Parenthesis Span

Self-contained paired Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with Whizzler and stock LLVM) against the equivalent Blood program in [src/parenthesis_span.blood](src/parenthesis_span.blood).

Longest balanced suffix ending at each position.

| Field | Value |
| --- | --- |
| Suite | Suite B (case #20) |
| Category | Text & Compression |
| Split | `tuning` |
| Inputs | `[seed] [repeat]` (defaults: `17 1`) |
| Output | `<checksum> <elapsed_ns>` |

## Run with the suite harness

From the repository root:

```sh
python3 bench/paired200 --case parenthesis_span --trials 6
python3 bench/paired200 --case parenthesis_span --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept an optional starting seed and repeat count (`17` and `1` by default) and print a deterministic 32-bit checksum followed by single-threaded CPU nanoseconds:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/parenthesis_span/main.rs -o /tmp/parenthesis_span_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/parenthesis_span/main.rs -o /tmp/parenthesis_span_llvm

# Blood
(cd bench/paired200/parenthesis_span && blood build --release --opt 3 -o /tmp/parenthesis_span_blood)

/tmp/parenthesis_span_whizzler 17 1
/tmp/parenthesis_span_llvm 17 1
/tmp/parenthesis_span_blood 17 1
```
