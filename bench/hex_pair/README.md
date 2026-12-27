# Matched Hex component benchmark

This macOS ARM64 experiment compares the same two small pieces of work in Rust
and Blood. Each implementation quotes search terms for SQLite FTS5 and converts
signed PCM16 samples to floating point. Whizzler and stock rustc compile the
same Rust source. The Rust library uses `core` with a panic handler that aborts
at the C boundary. Both libraries use caller-owned slices and keep bounds checks.

All three executables link one copy of the same C driver object, SQLite library,
Parakeet shim, transcribe.cpp and ggml archives with the same Apple linker
options. Each build has a separate correctness executable for all 65,536 sample
values, short buffers and all 256 query byte values. The measured host performs
the same database reads, model loading, transcription and output formatting.

These results describe **component CLIs**. They say little about optimizing the
desktop UI, inference kernels or compiler performance in general. Most of the
code and work is shared. Compare the Rust desktop with itself when measuring
changes to the Rust compiler. Keep app bundle, executable and machine code
sizes separate.

## Build

Use matching release builds of the Whizzler core and backend, Rust 1.101.0,
Blood 0.0.23 and macOS 15 or later. Set `WHIZZLER_CORE_LIB`, `WHIZZLER_V2_PLUGIN`,
`RUSTC` and `BLOOD` to absolute paths. Use the native inputs from
[`hex_cli.sh`](../hex_cli.sh), including its pinned transcribe archive and
`libhex_host.a`. The SQLite 3.55.0 header and bundled library come from the same
`libsqlite3-sys` 0.41.0 build with FTS5 enabled. Run from the repository root
with a fresh output directory.

```sh
bash bench/hex_pair/build.sh "$OUT" "$TRANSCRIBE_DIR" "$SQLITE_INCLUDE" \
    "$SQLITE_ARCHIVE" "$HEX_HOST_ARCHIVE"

python3 bench/hex.py --indexed --cli --runs 24 \
    --blood "$BLOOD_APP/Contents/MacOS/blood-hex" --paired-blood "$OUT/blood" \
    --rust "$OUT/whizzler" --reference "$OUT/stock" \
    --model "$PARAKEET_GGUF" --synthetic > "$OUT/results.json"
```

The original Blood app imports a generated history once. It supplies the query
reference, DSP library and Metal resources. Only the three matched programs
enter the timed loop. The runner verifies all nine queries against the app,
compares each hit and miss, checks each audio transcript for exact equality
and rotates through all six orders. Timings include process launch and model
load with warm filesystem caches. WAV extraction happens before timing.

The output directory includes one link map per program and a checksum manifest
for the shared inputs. Keep these local since they contain filesystem paths.
Measure code by summing `__TEXT,__text` and `__TEXT,__text_cold` where present.
