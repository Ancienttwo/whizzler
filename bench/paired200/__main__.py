#!/usr/bin/env python3
"""Build, verify, and time standalone Rust (Whizzler & LLVM) and Blood benchmarks in bench/paired200/."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "manifest.json"
DEFAULT_ENGINES = ("whizzler", "llvm", "blood")
ENGINE_LABELS = {
    "whizzler": "Rust + Whizzler",
    "llvm": "Rust + LLVM",
    "blood": "Blood",
}


def load_manifest():
    return json.loads(MANIFEST_PATH.read_text())


def select_cases(manifest, suite="all", split="tuning", case=None):
    if case is not None:
        by_name = {e["name"]: e for e in manifest}
        if case not in by_name:
            raise SystemExit(f"Unknown case {case!r}. Run --list to see all 200 cases.")
        return [by_name[case]]
    selected = []
    for entry in manifest:
        if suite != "all" and entry["suite"].lower() != suite.lower():
            continue
        if split != "all" and entry["split"] != split:
            continue
        selected.append(entry)
    return selected


def find_rustc():
    if os.environ.get("RUSTC"):
        return os.environ["RUSTC"]
    for toolchain in ("1.101.0", "nightly-2026-11-13", "stable"):
        proc = subprocess.run(
            ["rustup", "which", "--toolchain", toolchain, "rustc"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    found = shutil.which("rustc")
    if not found:
        raise FileNotFoundError("rustc not found; set RUSTC or install via rustup.")
    return found


def find_blood():
    cand = os.environ.get("BLOOD") or shutil.which("blood") or str(Path.home() / ".blood/bin/blood")
    if not Path(cand).is_file():
        raise FileNotFoundError(f"blood compiler not found at {cand}; set BLOOD.")
    return str(cand)


def find_whizzler_plugin():
    home = Path.home() / ".whizzler"
    ext = "dylib" if sys.platform == "darwin" else "so"
    plugin = os.environ.get("WHIZZLER_BACKEND_PLUGIN") or str(
        home / "backend" / f"librustc_codegen_whizzler_v2.{ext}"
    )
    if not Path(plugin).is_file():
        raise FileNotFoundError(
            f"Missing Whizzler backend plugin at {plugin}; set WHIZZLER_BACKEND_PLUGIN."
        )
    return plugin


def run_build(cmd, cwd, env):
    res = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if res.returncode == 0:
        return
    sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk")
    err = res.stdout + res.stderr
    if (
        sys.platform == "darwin"
        and "libSystem" in err
        and "unknown architecture" in err
        and sdk.is_dir()
        and env.get("SDKROOT") != str(sdk)
    ):
        retry_env = dict(env, SDKROOT=str(sdk))
        retry = subprocess.run(cmd, cwd=cwd, env=retry_env, capture_output=True, text=True)
        if retry.returncode == 0:
            return
        err = retry.stdout + retry.stderr
    raise RuntimeError(f"Build failed ({' '.join(map(str, cmd))}):\n{err}")


def build_case(case_name, engines, work_root, tool_cfg):
    src_dir = HERE / case_name
    case_work = work_root / case_name
    case_work.mkdir(parents=True, exist_ok=True)
    binaries = {}

    if "whizzler" in engines:
        out_bin = case_work / "whizzler"
        cmd = [
            tool_cfg["rustc"],
            "--edition=2024",
            "-Copt-level=3",
            f"-Zcodegen-backend={tool_cfg['plugin']}",
            str(src_dir / "main.rs"),
            "-o",
            str(out_bin),
        ]
        run_build(cmd, cwd=case_work, env=tool_cfg["whizzler_env"])
        binaries["whizzler"] = out_bin

    if "llvm" in engines:
        out_bin = case_work / "llvm"
        cmd = [
            tool_cfg["rustc"],
            "--edition=2024",
            "-Copt-level=3",
            str(src_dir / "main.rs"),
            "-o",
            str(out_bin),
        ]
        run_build(cmd, cwd=case_work, env=tool_cfg["base_env"])
        binaries["llvm"] = out_bin

    if "blood" in engines:
        shutil.copyfile(src_dir / "package.blood", case_work / "package.blood")
        shutil.copytree(src_dir / "src", case_work / "src")
        out_bin = case_work / "blood"
        cmd = [
            tool_cfg["blood"],
            "build",
            "--release",
            "--opt",
            "3",
            "-o",
            str(out_bin),
        ]
        run_build(cmd, cwd=case_work, env=tool_cfg["base_env"])
        binaries["blood"] = out_bin

    return binaries


def run_binary(binary, seed, repeat):
    out = subprocess.check_output([str(binary), str(seed), str(repeat)], text=True, timeout=120).strip()
    parts = out.split()
    if len(parts) != 2:
        raise ValueError(f"Unexpected output from {binary}: {out!r}")
    return int(parts[0]), int(parts[1])


def prepare_tools(engines):
    base_env = os.environ.copy()
    cfg = {"base_env": base_env}
    if "whizzler" in engines or "llvm" in engines:
        rustc = find_rustc()
        cfg["rustc"] = rustc
    if "whizzler" in engines:
        plugin = find_whizzler_plugin()
        cfg["plugin"] = plugin
        home = Path.home() / ".whizzler"
        sysroot = subprocess.check_output([cfg["rustc"], "--print", "sysroot"], text=True).strip()
        lib_dir = str(Path(sysroot) / "lib")
        lib_key = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
        w_env = dict(
            base_env,
            RUSTC_BOOTSTRAP="1",
            WHIZZLER_BACKEND_PLUGIN=plugin,
            WHIZZLER_PLUGIN=plugin,
            WHIZZLER_POOL_OFF="1",
            WHIZZLER_STRICT="1",
            WHIZZLER_FALLBACK="forbid",
        )
        w_env.setdefault("WHIZZLER_DAEMON_BIN", str(home / "bin" / "whizzlerd-v2"))
        w_env[lib_key] = os.pathsep.join(filter(None, (lib_dir, base_env.get(lib_key))))
        cfg["whizzler_env"] = w_env
    if "blood" in engines:
        cfg["blood"] = find_blood()
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Run standalone paired200 Rust & Blood benchmarks.")
    parser.add_argument("--list", action="store_true", help="List matching cases and exit.")
    parser.add_argument("--case", help="Run a single case by folder name (e.g. mandelbrot, sandpile).")
    parser.add_argument("--suite", choices=("A", "B", "all"), default="all", help="Filter by suite.")
    parser.add_argument(
        "--split",
        choices=("tuning", "validation", "all"),
        default=None,
        help="Filter by split (default: all for --list, tuning for timing).",
    )
    parser.add_argument(
        "--engines",
        default="whizzler,llvm,blood",
        help="Comma-separated engines to compare (whizzler,llvm,blood).",
    )
    parser.add_argument("--seed", nargs="+", type=int, default=[17], help="Starting seed(s).")
    parser.add_argument("--repeat", type=int, default=1, help="Consecutive seeds per timed call.")
    parser.add_argument("--trials", type=int, default=4, help="Alternating trials per seed.")
    parser.add_argument("--verify-only", action="store_true", help="Build and check checksum parity only.")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4), help="Parallel build jobs.")
    args = parser.parse_args()

    manifest = load_manifest()
    if args.list:
        split = args.split or "all"
        cases = select_cases(manifest, suite=args.suite, split=split, case=args.case)
        for e in cases:
            print(f"{e['suite']}{e['suite_id']:03d}  {e['split']:10s}  {e['name']:24s}  {e['category']}")
        return

    split = args.split or ("all" if args.verify_only else "tuning")
    if args.case is None and split == "all" and not args.verify_only:
        raise SystemExit("Timing both tuning and validation together is disabled; pass --split tuning, --split validation, or --verify-only.")

    engines = tuple(e.strip() for e in args.engines.split(",") if e.strip())
    for e in engines:
        if e not in ENGINE_LABELS:
            raise SystemExit(f"Unknown engine {e!r}; choose from {', '.join(ENGINE_LABELS)}.")

    cases = select_cases(manifest, suite=args.suite, split=split, case=args.case)
    tool_cfg = prepare_tools(engines)

    with tempfile.TemporaryDirectory(prefix="wz-paired200-") as tmp:
        work_root = Path(tmp)
        built = {}
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futs = {
                pool.submit(build_case, entry["name"], engines, work_root, tool_cfg): entry["name"]
                for entry in cases
            }
            for fut in as_completed(futs):
                name = futs[fut]
                built[name] = fut.result()

        header = f"{'case':24s} {'seed':>5s} {'checksum':>12s} " + " ".join(
            f"{e + '_us':>12s}" for e in engines
        )
        print(header)
        print("-" * len(header))

        for entry in cases:
            name = entry["name"]
            bins = built[name]
            for seed in args.seed:
                if args.verify_only:
                    checksums = {}
                    times = {}
                    for eng in engines:
                        chk, ns = run_binary(bins[eng], seed, args.repeat)
                        checksums[eng] = chk
                        times[eng] = ns
                    if len(set(checksums.values())) != 1:
                        raise SystemExit(f"Checksum mismatch on {name} seed {seed}: {checksums}")
                    chk = next(iter(checksums.values()))
                    row = f"{name:24s} {seed:5d} {chk:12d} " + " ".join(
                        f"{times[e] / 1000.0:12.1f}" for e in engines
                    )
                    print(row, flush=True)
                else:
                    # Warmup + checksum check
                    expected = None
                    for eng in engines:
                        chk, _ = run_binary(bins[eng], seed, args.repeat)
                        if expected is None:
                            expected = chk
                        elif chk != expected:
                            raise SystemExit(f"Checksum mismatch on {name} seed {seed}: {eng} got {chk} != {expected}")
                    samples = {eng: [] for eng in engines}
                    for trial in range(args.trials):
                        order = engines[trial % len(engines) :] + engines[: trial % len(engines)]
                        for eng in order:
                            chk, ns = run_binary(bins[eng], seed, args.repeat)
                            if chk != expected:
                                raise SystemExit(f"Checksum drift on {name} seed {seed} trial {trial}: {eng}")
                            samples[eng].append(ns)
                    row = f"{name:24s} {seed:5d} {expected:12d} " + " ".join(
                        f"{statistics.median(samples[e]) / 1000.0 / args.repeat:12.1f}" for e in engines
                    )
                    print(row, flush=True)


if __name__ == "__main__":
    main()
