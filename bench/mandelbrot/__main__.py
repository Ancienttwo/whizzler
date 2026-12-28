"""Check the Mandelbrot data and recover the timing curves shown in the video."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile

from measure import HEADER, HERE, NAMES, ORDERS, digest, measure

RECORDED = HERE / "recorded"


def check_reference(views):
    with tempfile.TemporaryDirectory() as folder:
        exe = Path(folder) / "reference"
        subprocess.run(["c++", "-std=c++17", "-ffp-contract=off", "-O3",
                        HERE / "verify.cpp", "-o", exe], check=True)
        triples = "".join("{cx} {cy} {step}\n".format(**v) for v in views)
        out = subprocess.check_output([exe], input=triples, text=True)
        if out.splitlines() != [v["checksum"] for v in views]:
            raise ValueError("C++ reference disagrees with the recorded checksums")
    print(f"Verified {len(views)} frames independently with C++")


def review(path, views):
    # Each curve consists of medians of cumulative times, never a sum of medians.
    runs = {key: [] for key in NAMES}
    with path.open(newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != list(HEADER):
            raise ValueError(f"Unexpected CSV header in {path}")
        for trial, order in enumerate(ORDERS, 1):
            for key in order:
                times = []
                elapsed = 0
                for view in views:
                    row = next(rows, [])
                    expected = [str(trial), order, key, view["frame"], view["checksum"]]
                    if len(row) != 6 or row[:5] != expected or int(row[5]) <= 0:
                        raise ValueError(f"{path}:{rows.line_num} expected {expected} and positive ns, got {row}")
                    elapsed += int(row[5])
                    times.append(elapsed)
                runs[key].append(times)
        if next(rows, None) is not None:
            raise ValueError(f"Unexpected extra row in {path}")

    curves = {key: list(map(median, zip(*trials))) for key, trials in runs.items()}
    finish = curves["W"][-1]
    print(f"Verified {len(ORDERS) * len(NAMES) * len(views):,} measurements in {path}")
    print("Build             Median time   Time / W   Frames at W finish")
    for key, name in NAMES.items():
        total = curves[key][-1]
        completed = sum(ns <= finish for ns in curves[key])
        print(f"{name:16} {total / 1e9:10.6f} s   {total / finish:6.2f}×   {completed:3d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rerun", type=Path, metavar="NEW.csv",
                       help="build all three programs, measure and check a new CSV")
    group.add_argument("--csv", type=Path, help="check an existing rerun instead of the video data")
    parser.add_argument("--reference", action="store_true",
                        help="independently recompute the checksums with a C++17 compiler")
    args = parser.parse_args()
    with (RECORDED / "views.csv").open(newline="") as stream:
        views = list(csv.DictReader(stream))
    if [v["frame"] for v in views] != [str(i) for i in range(1, 181)]:
        raise ValueError("Expected frames 1 through 180")
    if args.reference:
        check_reference(views)
    if args.rerun:
        measure(args.rerun, views)
    if not (args.csv or args.rerun):
        hashes = json.loads((RECORDED / "build.json").read_text())["file_sha256"]
        for name, sha in hashes.items():
            if digest(HERE / name) != sha:
                raise ValueError(f"{name} differs from the recorded benchmark")
    review(args.rerun or args.csv or RECORDED / "trials.csv", views)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise SystemExit(str(exc))
