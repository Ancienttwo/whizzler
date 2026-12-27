# AArch64 assembler conformance

Run from the repository root. Python 3.9+, rustup and Rust 1.101.0 are required.
The default run builds only the Cargo example and its dependencies, then compares
Whizzler against the checked-in little-endian LLVM encodings in `regressions.tsv`.
This works offline with a populated Cargo cache. The production compiler has no
dependency on the suite, LLVM MC or the upstream test sources.

| Command | Scope |
|---|---|
| `python3 bench/asm_conformance` | Offline regression cases |
| `python3 bench/asm_conformance --live` | Also verify every cached expectation against LLVM |
| `python3 bench/asm_conformance --full` | Cache plus the pinned LLVM and GNU inputs |
| `python3 bench/asm_conformance --generated 2000000 --seed 42` | Cache plus seeded transfers and boundary mutations |
| `python3 bench/asm_conformance --generated 1 --start 734 --seed 42` | Cache plus the exact case at zero-based index 734 |
| `python3 bench/asm_conformance --native` | Cache plus strict macOS ARM64 Rust probes |
| `python3 bench/asm_conformance --weekly --full` | Full corpus, native probes and Rust dependencies |
| `python3 -m unittest discover -s bench/asm_conformance` | Offline harness self-tests |

Live runs use `llvm-mc` from PATH or Homebrew. Pass `--llvm-mc PATH` to override.
The full run also uses the adjacent `llvm-objcopy` and `llvm-readobj`. The reference baseline was
measured with LLVM 23.1.2. Source downloads are SHA-256 checked and cached under
`bench/out/asm-conformance/sources`. Source pins are in `sources.txt` for
[LLVM MC AArch64](https://github.com/llvm/llvm-project/tree/llvmorg-20.1.8/llvm/test/MC/AArch64)
and [GNU GAS AArch64](https://github.com/RTEMS/sourceware-mirror-binutils-gdb/tree/binutils-2_44/gas/testsuite/gas/aarch64).
Upstream files stay in ignored output. LLVM is the only reference assembler.

## Reading a result

The job summary and `bench/out/asm-conformance/results/summary.md` report
**case coverage**. The denominator includes LLVM-accepted inputs that can be
compared or that Whizzler rejects. Identical and equivalent encodings count as covered. The sample
depends on the selected files and generator mix. It cannot estimate a percentage
of the entire ISA. Negative passes, invalid forms accepted by Whizzler, unresolved
fixups, unavailable features and importer exclusions have separate counts.
Use `--out DIR` to retain multiple runs.

- `report.json` records the oracle version, feature matrix, counts, seed, start,
  native results and errors.
- `failures.jsonl` gives source locations or seed/index, assembly, reference,
  observed bytes and diagnostic. Generated failures always fail the gate.
  The `--strict` option also fails for any existing baseline discrepancy.
- `new.tsv` contains reproducible regression rows for new concrete failures.
  Keep the failing row in `regressions.tsv` with the compiler fix. Deduplicate
  repeated discoveries and recheck with `--full`. CI archives the rows and
  leaves source control changes to the contributor.

The normal gate fails on new missing forms, incorrect encodings, newly accepted
invalid inputs, cache drift and tool failures. `gaps.json` records one-based
positions of existing missing inputs **in input order per file**, bound to
the ordered family, LLVM result and assembly by a digest. `observed.json` is the
candidate snapshot. When adding inputs or retiring gaps, review the full-run
failure records and snapshot diff before replacing the baseline. An earlier
baseline cannot be applied to changed inputs. Keep the suite green by fixing
new defects. Never blindly refresh the snapshot after a regression.

The pinned corpus has no allowed missing forms or accepted invalid inputs.
Register post-indexed transfers, negative arithmetic immediates and read-only
system register checks run without exemptions. The system register corpus
uses LLVM's default flags except for the `CCSIDR2_EL1` case, which uses
`+ccidx` as in LLVM's separate CHECK-V83 group.

## Comparison boundaries

- The test executable in `v2/crates/wz-arm64/examples/asm_probe.rs` uses a fresh
  `Module` per line and calls `assemble_global_asm_full`, which uses the fixed
  operand parser and emitter. Each LLVM batch has explicit row labels and
  line-numbered diagnostics. Missing rows and crashes fail the run. `movprfx`
  runs in isolation to avoid affecting the following instruction.
- Inputs use little-endian AArch64 ELF. The runner sets FP16 and LSE on both
  sides. SVE, SME and CCIDX are oracle features only where the target model
  lacks the corresponding flag. The suite probes positive feature support.
  The fixed parser currently ignores target flags, so disabled-feature
  enforcement remains unverified. The importer reads standalone instructions
  and expands the GAS macros used in the pinned fixtures. It skips directives
  and context-dependent source. Upstream RUN commands are never executed.
- Symbolic branches, literal loads, prefetches and ADR use a common next local
  label at PC+4. LLVM resolves those words in an object. For symbolic ADRP the
  suite compares the word, ELF relocation type, offset, target and addend
  before linking. Verified relocations are reported separately. Operands with different spellings are
  compared by bytes. Reviewed equivalents are `b.al` lowered to `b` at the
  same target and the redundant zero shift on integer or SIMD byte register-offset loads/stores.
  See [Arm's LDRB register encoding](https://support.arm.com/documentation/ddi0602/2022-12/Base-Instructions/LDRB--register---Load-Register-Byte--register--).
- The indexed generator covers 5,812,224 distinct structure transfer spellings
  before repeating, including SP, wrapped lists, ranges, lanes and writebacks.
  Every eighth generated input is a seeded mutation around a constraint. These
  mutations can repeat. Only the hand-written Rust fixture executes on hardware.

## Native checks and CI

Use the pinned toolchain with `rustc-dev`, `llvm-tools-preview` and `rust-src`.
Build the shared core and adapter from the same checkout.

```sh
cargo +1.101.0 build --locked --release -p wz-core
RUSTC_BOOTSTRAP=1 cargo +1.101.0 build --locked --release --lib --manifest-path v2/crates/wz-mir/Cargo.toml
python3 bench/asm_conformance --native
```

Override the artifacts with `WHIZZLER_CORE_LIB` and `WHIZZLER_BACKEND_PLUGIN`.
Direct rustc selects the Whizzler backend with strict mode, fallback forbidden
and no conductor retry. The runner checks Mach-O BRANCH26 targets, links an
external object and executes a bounded operand, local-branch, global assembly,
naked-function and NEON copy fixture with immediate and register writeback. Weekly compile-only probes instantiate
the AArch64 math module from libm and a portable-atomic compare-exchange caller.
They check disassembly for expected instructions. Crate build scripts are never run.

The assembler workflow checks the cache at each pushed commit that contains
the suite, runs the full corpus on push and PR tips, exercises two million
cases nightly and runs the dependency checks weekly. The existing macOS ARM64
backend job also runs the native fixture. The self-hosted runner needs LLVM MC
and objcopy. Local commit and pre-push benchmark hooks are unchanged.
