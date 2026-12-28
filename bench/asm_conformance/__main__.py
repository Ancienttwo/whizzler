"""Differential test runner. Run as python3 bench/asm_conformance."""
import argparse
import json
import shutil
import subprocess
import tempfile
import sys
from pathlib import Path

import native
import oracle
from compare import Baseline, Report, compare
from corpus import Case, HERE, OUT, cached, upstream
from generate import generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="include pinned LLVM MC and GAS files")
    parser.add_argument("--live", action="store_true", help="recheck cached reference bytes with LLVM")
    parser.add_argument("--llvm-mc", help="path to LLVM's llvm-mc")
    parser.add_argument("--generated", type=int, default=0, metavar="COUNT")
    parser.add_argument("--start", type=int, default=0, help="first generated index (zero-based)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--native", action="store_true", help="strict ARM64 macOS Rust execution")
    parser.add_argument("--weekly", action="store_true", help="include native and real crate probes")
    parser.add_argument("--v12", action="store_true", help="verify clean-room x86-64 & ARM64 v1.2 ISA tables and conformance suites")
    parser.add_argument("--strict", action="store_true", help="fail for existing gaps too")
    parser.add_argument("--out", type=Path, default=OUT / "results")
    args = parser.parse_args()
    if args.generated < 0 or args.start < 0:
        parser.error("count and start must be nonnegative")
    args.out.mkdir(parents=True, exist_ok=True)
    report = Report()
    version = "Cached LLVM MC encodings"
    try:
        probe = oracle.build_probe()
        mc = None
        if args.live or args.full or args.generated:
            mc = oracle.find_mc(args.llvm_mc)
            version = subprocess.check_output([mc, "--version"], text=True, timeout=10).splitlines()[0]
        baseline = Baseline(json.loads((HERE / "gaps.json").read_text()))
        streams = [cached()]
        if args.full:
            streams.append(upstream(report.skipped, streams[0]))
        if args.generated:
            streams.append((Case(f, asm, f"generated:{args.seed}:{i}")
                            for i, (f, asm) in enumerate(generated(args.generated, args.seed, args.start),
                                                        args.start)))
        # Cargo can replace its example between batches in a shared target directory.
        # Keep the exact same executable for the entire differential run.
        with tempfile.TemporaryDirectory(prefix="asm-probe-") as temp:
            probe = shutil.copy2(probe, temp)
            with (args.out / "failures.jsonl").open("w") as failures, \
                    (args.out / "new.tsv").open("w") as regressions:
                for cases in streams:
                    for row in compare(probe, mc, cases):
                        known = baseline.observe(row[0], row[1], row[2], row[4])
                        report.record(row, known, failures, regressions, args.strict)
        (args.out / "observed.json").write_text(
            json.dumps(baseline.snapshot(), sort_keys=True, indent=2) + "\n")
        baseline.verify(args.full)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report.errors.append(str(error))
    if args.v12:
        try:
            gen_script = HERE.parent.parent / "tools" / "isa_gen" / "gen_isa.py"
            gen_cmd = [sys.executable, str(gen_script), "--check"]
            if args.live or args.llvm_mc or shutil.which("llvm-mc") or Path("/opt/homebrew/opt/llvm/bin/llvm-mc").is_file():
                gen_cmd.append("--verify-llvm-mc")
                if args.llvm_mc:
                    gen_cmd.extend(["--llvm-mc", args.llvm_mc])
            subprocess.run(gen_cmd, check=True)
            cargo = oracle.tool("cargo")
            env = oracle.build_env()
            for pkg in ("wz-x86_64", "wz-arm64"):
                subprocess.run(
                    [cargo, "test", "-p", pkg, "--test", "isa_conformance", "--locked"],
                    cwd=HERE.parent.parent,
                    env=env,
                    check=True,
                )
        except (OSError, subprocess.SubprocessError) as error:
            report.errors.append(f"v1.2 ISA conformance failed: {error}")
    if args.native or args.weekly:
        try:
            report.native = native.run(args.weekly)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            report.errors.append(str(error))
    return report.finish(args.out, args, version)


if __name__ == "__main__":
    sys.exit(main())
