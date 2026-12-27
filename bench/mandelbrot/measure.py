"""Build and time the three standalone programs, one process at a time."""

import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ORDERS = ("WRB", "BRW", "RBW", "WBR", "BWR", "RWB")
HEADER = ("trial", "order", "engine", "frame", "checksum", "ns")
NAMES = {"W": "Rust + Whizzler", "B": "Blood", "R": "Rust + LLVM"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(work):
    # Build in isolation so neither compiler can leave files in the checkout.
    for source in ("main.rs", "package.blood"):
        shutil.copyfile(HERE / source, work / source)
    shutil.copytree(HERE / "src", work / "src")
    rustc = os.getenv("RUSTC") or subprocess.check_output(
        ["rustup", "which", "--toolchain", "1.101.0", "rustc"], text=True
    ).strip()
    blood = os.getenv("BLOOD") or shutil.which("blood") or Path.home() / ".blood/bin/blood"
    home = Path.home() / ".whizzler"
    ext = "dylib" if sys.platform == "darwin" else "so"
    plugin = os.getenv("WHIZZLER_BACKEND_PLUGIN") or str(
        home / "backend" / f"librustc_codegen_whizzler_v2.{ext}"
    )
    if not Path(plugin).is_file():
        raise FileNotFoundError(f"Set WHIZZLER_BACKEND_PLUGIN to the rustc backend. Missing {plugin}")

    subprocess.run([rustc, "-vV"], check=True)
    subprocess.run([blood, "--version"], check=True)
    env = dict(
        os.environ,
        RUSTC_BOOTSTRAP="1",
        WHIZZLER_STRICT="1",
        WHIZZLER_FALLBACK="forbid",
        WHIZZLER_POOL_OFF="1",
        WHIZZLER_PLUGIN=plugin,
    )
    env.setdefault("WHIZZLER_DAEMON_BIN", str(home / "bin/whizzlerd-v2"))
    if sys.platform == "darwin":
        sysroot = subprocess.check_output([rustc, "--print", "sysroot"], text=True).strip()
        env["DYLD_LIBRARY_PATH"] = str(Path(sysroot) / "lib")

    rust = [rustc, "--edition=2024", "-Copt-level=3", "main.rs"]
    whizzler = [*rust, f"-Zcodegen-backend={plugin}"]
    subprocess.run([*whizzler, "-o", work / "W"], cwd=work, env=env, check=True)
    subprocess.run([*rust, "-o", work / "R"], cwd=work, check=True)
    subprocess.run(
        [blood, "build", "--release", "--opt", "3", "-o", work / "B"], cwd=work, check=True
    )


def render(binary, views):
    args = [v[field] for v in views for field in ("cx", "cy", "step")]
    lines = subprocess.check_output([binary, *args], timeout=100, text=True).splitlines()
    if len(lines) != len(views):
        raise ValueError(f"{binary.name} returned {len(lines)} rows for {len(views)} views")
    for view, line in zip(views, lines):
        checksum, ns = line.split()
        if checksum != view["checksum"] or int(ns) <= 0:
            raise ValueError(f"{binary.name} failed at frame {view['frame']}: {line}")
        yield view["frame"], checksum, int(ns)


def measure(output, views):
    if output.exists():
        raise FileExistsError(f"Choose a new CSV path. {output} already exists.")
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        build(work)
        hashes = {k: digest(work / k) for k in "WRB"}
        for key, value in hashes.items():
            print(f"{NAMES[key]} SHA-256 {value}", flush=True)
            list(render(work / key, views[::9]))  # Warm up and check every ninth frame.

        rows = []
        for trial, order in enumerate(ORDERS, 1):
            for key in order:
                frames = list(render(work / key, views))
                rows.extend((trial, order, key, *frame) for frame in frames)
                seconds = sum(frame[2] for frame in frames) / 1e9
                print(f"{trial} {order} {NAMES[key]:16} {seconds:.6f} s", flush=True)
        if hashes != {k: digest(work / k) for k in hashes}:
            raise ValueError("The benchmark executables changed during measurement")

    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(rows)
