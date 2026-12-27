#!/usr/bin/env python3
"""Measure final-crate release compilation with 20 of 10,000 library functions live.

Run with a matching rustc and Whizzler plugin, for example
python3 bench/lto_reachability.py --plugin "$WHIZZLER_V2_PLUGIN" \
    --before /path/to/old/libwhizzler_core.dylib --after "$WHIZZLER_CORE_LIB"
Both compilers read the same single-member archive. The dependency build and
execution checks are outside the timed interval. On macOS, time -l also reports
the compiler's peak memory footprint and instructions retired.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time


def sources(root):
    (root / "lib.rs").write_text("".join(
        f"#[inline(never)] pub fn f{i}(x:u64)->u64 {{"
        f"x.wrapping_add({i + 2}).rotate_right({i % 60 + 1}).wrapping_mul({3*i + 1})}}\n"
        for i in range(10_000)
    ))
    calls = "".join(f"x = biglib::f{487*i}(x);\n" for i in range(20))
    (root / "main.rs").write_text(
        "fn main() { let mut x = std::hint::black_box(42u64);\n"
        "for _ in 0..1_000_000 {\n" + calls + '} println!("{x}"); }\n'
    )


def measure(root, command, env, expected):
    log = root / "lto.log"
    log.unlink(missing_ok=True)
    timer = ["/usr/bin/time", "-l"] if sys.platform == "darwin" else []
    start = time.perf_counter_ns()
    result = subprocess.run(timer + command, cwd=root, env=env, stderr=subprocess.PIPE, text=True)
    elapsed = time.perf_counter_ns() - start
    if result.returncode:
        raise SystemExit(result.stderr)
    if subprocess.check_output([root / "fanout"], cwd=root) != expected:
        raise SystemExit("Output differs from stock rustc")
    trace = log.read_text()
    stats = dict(re.findall(r"\b(\w+)=(\d+)\b", trace))
    if "retry=" in trace or stats.get("rlib_total") != "1" or stats.get("rlib_pruned") != "0":
        raise SystemExit(f"Expected one live archive member and no retry, got {trace}")
    row = {"compile_ms": elapsed / 1e6}
    for key, label in [("instructions", "instructions retired"), ("peak_bytes", "peak memory footprint")]:
        count = re.search(rf"(\d+)\s+{label}", result.stderr)
        if count:
            row[key] = int(count[1])
    for key in ("input_funcs", "bodies_skipped", "reachable_funcs", "live_funcs"):
        if key in stats:
            row[key] = int(stats[key])
    row["sha256"] = hashlib.sha256((root / "fanout").read_bytes()).hexdigest()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin", type=Path, required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--rustc", default=os.environ.get("RUSTC", "rustc"))
    parser.add_argument("--runs", type=int, default=12)
    args = parser.parse_args()
    if args.runs < 2 or args.runs % 2:
        parser.error("--runs must be positive and even for balanced order")
    plugin = args.plugin.resolve(strict=True)
    cores = {"before": args.before.resolve(strict=True), "after": args.after.resolve(strict=True)}
    samples = {name: [] for name in cores}
    with tempfile.TemporaryDirectory(prefix="wz-reach-") as directory:
        root = Path(directory)
        sources(root)
        env = dict(os.environ, RUSTC_BOOTSTRAP="1", WHIZZLER_LTO="auto", WHIZZLER_LAZY_LIBS="1",
                   WHIZZLER_LTO_LOG=str(root / "lto.log"), WHIZZLER_CORE_LIB=str(cores["before"]))
        stock = [args.rustc, "--edition=2024", "-Copt-level=3", "-Ccodegen-units=1"]
        wz = stock + [f"-Zcodegen-backend={plugin}"]
        lib = ["--crate-name=biglib", "--crate-type=rlib", "lib.rs"]
        exe = ["--crate-name=fanout", "--extern=biglib=libbiglib.rlib", "main.rs"]
        subprocess.run(stock + lib, cwd=root, check=True)
        subprocess.run(stock + exe, cwd=root, check=True)
        expected = subprocess.check_output([root / "fanout"])
        subprocess.run(wz + lib, cwd=root, env=env, check=True)
        # Warm both compilers, then alternate the order in each pair.
        for i in range(args.runs + 1):
            for name in (list(cores) if i % 2 == 0 else list(reversed(cores))):
                env["WHIZZLER_CORE_LIB"] = str(cores[name])
                row = measure(root, wz + exe, env, expected)
                if name == "after" and row.get("bodies_skipped", 0) < 9980:
                    raise SystemExit(f"Expected at least 9,980 unused bodies to be skipped, got {row}")
                if i:
                    samples[name].append(row)
    medians = {
        name: {k: statistics.median(r[k] for r in rows)
               for k in rows[0] if k != "sha256" and all(k in r for r in rows)}
        for name, rows in samples.items()
    }
    identical = len({r["sha256"] for rows in samples.values() for r in rows}) == 1
    print(json.dumps({"identical": identical, "medians": medians, "samples": samples}, indent=2))


if __name__ == "__main__":
    main()
