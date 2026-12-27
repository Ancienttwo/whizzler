#!/usr/bin/env python3
"""Compare release Hex executables on macOS without touching personal data.

Build anomalyco/hex v3.9.1 (26e54a836bad1398b825bccd436b67eb573004b5) with
    whizzler build --release --locked --bin hex --codegen whizzler-v2 --uncached
Use the same transcribe.cpp build for both Rust compilers. On macOS set
SCRAWL_HELPER_PLIST to the absolute path of packaging/macos/scrawl-helper-Info.plist
and MACOSX_DEPLOYMENT_TARGET=15.0 in the Hex checkout.
Run with --rust path/to/hex --blood path/to/blood-hex. Add --model pointing
at parakeet-unified-en-0.6b-Q8_0.gguf and --synthetic for the 11.8s and 58.8s
tests, or use --wav FILE (repeatable) for your own speech.
An optional --reference path/to/cargo-built-hex checks compiler parity.
For the shared FTS5 comparison, apply bench/hex_index.patch in a second
v3.9.1 checkout before building BOTH Rust binaries and pass --indexed.
The patch adds an opt-in read-only CLI path. Blood imports the fixture once,
then all executables query the same file with SQLite 3.55.0. Blood also
checks/migrates its schema on open. Rust requires an existing v3 schema.
The desktop comparison also times each Rust executable's original JSON
search on the same fixture. --cli selects the smaller search/ASR harness.

For matched native components use --indexed --cli --paired-blood PATH. Supply
the original Blood app via --blood only for setup, resources and verification.
The measured binaries must all be produced by hex_pair/build.sh.

For desktop code attribution, save both linker maps and use hex_size.py.
The optional hex_tract.py overlay and hex_tract_probe.rs are specific to
the three pinned ONNX models shipped for the macOS release configuration.

Measures process wall time with warm filesystem caches, including model load
and any embedded service. Default Rust search uses fuzzy BM25 over JSON.
The indexed mode and Blood use SQLite FTS5. The synthetic hit and miss must agree.
"""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time
import wave


MODEL = "parakeet-unified-en-0.6b-Q8_0.gguf"
MODEL_SHA = "4b50b6dd862bf6e346929aaf4f5eaacec003bfa3f56462d6c874b41ef2f38795"
HIT = 8675
ROWS = 10_000
SPEECH = ("We checked the schedule before lunch and decided to move our meeting to Friday. "
          "Please bring the final report and the notes from last week.")


def clips(root):
    """Match the published durations, not the vendor's undisclosed recordings."""
    aiff, wav = root / "voice.aiff", root / "voice.wav"
    subprocess.run(["say", "-v", "Samantha", "-r", "165", "-o", aiff, SPEECH], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, wav],
                   check=True)
    with wave.open(str(wav), "rb") as f:
        speech = f.readframes(f.getnframes())
        if f.getparams()[:3] != (1, 2, 16000) or not speech:
            raise ValueError("Expected mono 16-bit speech at 16 kHz")
    for ms, repeats in [(11800, 1), (58800, 5)]:
        path = root / f"{ms}.wav"
        slot_bytes = ms * 32 // repeats
        if len(speech) > slot_bytes:
            raise ValueError("Generated speech is too long for the test clip")
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            out.writeframes(speech.ljust(slot_bytes, bytes(1)) * repeats)
        yield path


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def sentence(i):
    text = (f"Today we reviewed the monthly sales report for project {i} "
            "and revised our plans for Friday.")
    return text + (" Starling." if i == HIT else "")


def seed(folder):
    now = time.time_ns() // 1_000_000
    entries = []
    for i in range(1, ROWS + 1):
        entries.append(dict(id=i, timestamp_ms=now - (ROWS - i) * 30_000,
                            kind="dictation", raw_text=sentence(i), final_text=sentence(i),
                            application="Mail", audio_ms=4800, inference_ms=193,
                            total_ms=680, model="Parakeet Unified English"))
    (folder / "history.json").write_text(json.dumps(
        dict(version=1, next_id=ROWS + 1, entries=entries), separators=(",", ":")))


def run(command, env, require_hooks=False):
    start = time.perf_counter_ns()
    proc = subprocess.run(command, env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=90)
    ms = (time.perf_counter_ns() - start) / 1e6
    if proc.returncode:
        raise RuntimeError(f"{command} exited {proc.returncode}: {proc.stderr[-1200:]}")
    if require_hooks and "parakeet_hooks mel=blood-par decoder=blood-i8" not in proc.stderr:
        raise RuntimeError(f"Expected the Blood Parakeet hooks: {proc.stderr[-300:]}")
    return ms, proc.stdout.strip()


def check_search(output, blood, hit):
    if blood:
        if f"{ROWS} dictations" not in output:
            raise ValueError("Missing Blood history or incomplete import")
        rows = re.findall(r"^[ \t]*#\d+ .*?\| (.*)$", output, re.MULTILINE)
        if len(rows) != len(output.splitlines()) - 1:
            raise ValueError("Unexpected Blood history format")
    else:
        if output == "No history matches.":
            rows = []
        elif len(output.splitlines()) == 2 and " · Mail" in output.splitlines()[0]:
            rows = output.splitlines()[1:]
        else:
            raise ValueError("Unexpected Rust history format")
    if rows != ([sentence(HIT)] if hit else []):
        raise ValueError(f"Unexpected history results: {rows[:2]}")


def history_args(name, db, query, indexed):
    if name == "blood":
        return ["--history", query, "--db", db]
    return ["history", "--search", query] + (["--indexed-db", db] if indexed else [])


def indexed_rows(output):
    # Ignore only the product name. Check totals, IDs, metadata, text and order.
    first, *rows = output.splitlines()
    first = first.removeprefix("Blood ")
    if not first.startswith(f"Hex history: {ROWS} dictations, "):
        raise ValueError("Unexpected indexed history summary")
    return [first, *rows]


def check_index(bins, db, env):
    cases = {"starling": 1, "tuliptree": 0, "STARL": 1, "starl, MaIl": 1,
             "project": 25, "Mail": 25, "...": 25, "starl tulip": 0,
             'starling" OR "tuliptree': 0}
    for query, count in cases.items():
        outputs = [indexed_rows(run([path, *history_args(name, db, query, True)], env)[1])
                   for name, path in bins.items()]
        if len(outputs[0]) != count + 1 or any(rows != outputs[0] for rows in outputs):
            raise ValueError(f"Indexed results disagree for {query!r}")
    return cases


def benchmark(args, root):
    data = root / "data"
    data.mkdir()
    seed(data)
    db = root / "history.db"
    env = dict(os.environ, HOME=str(root), HEX_APPLICATION_SUPPORT_DIR=str(data),
               BLOOD_HEX_HOME=str(root), BLOOD_HEX_MODEL=str(data / "models" / MODEL))
    if args.model:
        model = args.model.resolve()
        stat = model.stat()
        sha = digest(model)
        if sha != MODEL_SHA or model.stat().st_mtime_ns != stat.st_mtime_ns:
            raise ValueError("Expected the Parakeet Unified English model pinned by Hex 3.9.1")
        (data / "models").mkdir()
        local = data / "models" / MODEL
        local.symlink_to(model)
        # Hex 3.9.1's transcription/models.rs checks this after verifying the bytes.
        local.with_suffix(".gguf.verified.json").write_text(json.dumps(
            dict(bytes=stat.st_size, sha256=sha, modified_ns=stat.st_mtime_ns)))
    bins = {"whizzler": args.rust.resolve(), "blood": args.blood.resolve()}
    if args.reference:
        bins["reference"] = args.reference.resolve()
    report = {
        "host": platform.platform(),
        "cpu": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                       text=True).strip(),
        "measurement": "fresh CLI process, warm filesystem, main executable bytes",
        "runs": args.runs, "warmups": 1, "synthetic_speech": args.synthetic,
        "binaries": {}, "history_rows": ROWS, "cases": {},
    }
    if args.cli:
        contents = bins["blood"].parents[1]
        dsp = contents / "Frameworks" / "libhex_dsp.dylib"
        resources = contents / "Resources"
        env.update(BLOOD_HEX_DSP_DYLIB=str(dsp), GGML_METAL_PATH_RESOURCES=str(resources))
        report["shared_runtime"] = {
            path.name: {"bytes": path.stat().st_size, "sha256": digest(path)}
            for path in [dsp, resources / "default.metallib", resources / "ggml-tensor.metallib"]
        }
    importer = bins["blood"]
    if args.paired_blood:
        bins["blood"] = args.paired_blood.resolve()
        report["measurement"] = "shared host and libraries, FTS prefix and PCM conversion components"
        report["importer_sha256"] = digest(importer)
    for name, path in bins.items():
        report["binaries"][name] = dict(bytes=path.stat().st_size, sha256=digest(path),
                                        version=run([path, "--version"], env)[1])
    import_ms, _ = run([importer, "--import-hex", data, "--db", db], env)
    report["history"] = {
        "rust_search": "shared FTS5" if args.indexed else "JSON fuzzy BM25",
        "blood_import_ms": import_ms,
        "imported_bytes": sum(p.stat().st_size for p in root.glob("history.db*")),
    }
    if args.indexed:
        verify = bins.copy()
        if args.paired_blood:
            verify["paired"] = bins["blood"]
            verify["blood"] = importer
        report["history"]["verified_queries"] = check_index(verify, db, env)
    jobs = [("hit", "starling"), ("miss", "tuliptree")]
    wavs = clips(root) if args.synthetic else args.wav
    jobs.extend((f"audio_{i}", wav) for i, wav in enumerate(wavs))
    for case, value in jobs:
        audio = isinstance(value, Path)
        if audio:
            wav_sha = digest(value)
            with wave.open(str(value), "rb") as wav:
                duration = wav.getnframes() / wav.getframerate()
                if args.paired_blood:
                    if wav.getparams()[:3] != (1, 2, 16000) or wav.getcomptype() != "NONE":
                        raise ValueError("Components require mono 16 kHz PCM16")
                    pcm = root / f"{case}.pcm"
                    pcm.write_bytes(wav.readframes(wav.getnframes()))
                    pcm_sha = digest(pcm)
        times = {name: [] for name in bins}
        json_times = {name: [] for name in bins if name != "blood"}
        transcripts = {}
        expected_rows = None
        order = list(bins)
        for trial in range(-1, args.runs):
            # Rotate first position, reversing each full cycle for three executables.
            shift = trial % len(order)
            cycle = order[shift:] + order[:shift]
            if len(order) == 3 and trial // 3 % 2:
                cycle.reverse()
            # Run the classic Hex search outside the indexed block, alternating
            # before/after it. Blood has no equivalent JSON search command.
            baseline = args.indexed and not args.cli and not audio
            if baseline:
                classic = [(name, False) for name in cycle if name != "blood"]
            jobs_this_round = [(name, args.indexed) for name in cycle]
            if baseline:
                jobs_this_round = (classic + jobs_this_round if trial % 2
                                   else jobs_this_round + classic)
            for name, indexed in jobs_this_round:
                blood = name == "blood" and not args.paired_blood
                if audio:
                    # Blood persists a transcript only with an explicit --db.
                    flags = ["--transcribe-wav" if blood else "transcribe",
                             pcm if args.paired_blood else value]
                    if not blood and not args.cli:
                        flags.extend(["--model", "parakeet_unified_en"])
                else:
                    flags = history_args("paired" if args.paired_blood else name, db, value, indexed)
                ms, output = run([bins[name], *flags], env, args.cli and audio)
                if audio:
                    text = output
                    if blood:
                        if args.cli and "backend=metal mode=offline" not in output:
                            raise ValueError("Expected offline Metal inference")
                        text = next((s.removeprefix("transcript: ") for s in output.splitlines()
                                     if s.startswith("transcript: ")), "")
                    if not text or transcripts.setdefault(name, text) != text:
                        raise ValueError(f"Empty or unstable transcript for {name} on {value}")
                else:
                    check_search(output, blood or indexed, case == "hit")
                    if indexed:
                        rows = indexed_rows(output)
                        if expected_rows is not None and rows != expected_rows:
                            raise ValueError(f"Indexed rows changed for {case} on {name}")
                        expected_rows = rows
                if trial >= 0:
                    samples = json_times if baseline and not indexed else times
                    samples[name].append(ms)
        result = dict(samples_ms=times, median_ms={
            name: statistics.median(samples) for name, samples in times.items()})
        if baseline:
            result["original_json"] = dict(samples_ms=json_times, median_ms={
                name: statistics.median(samples) for name, samples in json_times.items()})
        if audio:
            if digest(value) != wav_sha:
                raise ValueError(f"Audio changed during measurement: {value}")
            if args.paired_blood:
                if digest(pcm) != pcm_sha or len(set(transcripts.values())) != 1:
                    raise ValueError(f"Component PCM changed or transcript mismatch on {value}")
                result["pcm_sha256"] = pcm_sha
            if args.reference and transcripts["whizzler"] != transcripts["reference"]:
                raise ValueError(f"Rust compiler transcript mismatch on {value}")
            words = {key: re.findall(r"\w+", text.lower()) for key, text in transcripts.items()}
            if args.synthetic:
                expected = re.findall(r"\w+", SPEECH.lower()) * (1 if case == "audio_0" else 5)
                result["matches_spoken_words"] = {
                    name: tokens == expected for name, tokens in words.items()}
            result.update(wav_sha256=wav_sha, audio_seconds=duration, model_sha256=MODEL_SHA,
                          exact_match=len(set(transcripts.values())) == 1,
                          words_match=all(tokens == words["blood"] for tokens in words.values()),
                          transcript_sha256={k: hashlib.sha256(v.encode()).hexdigest()
                                             for k, v in transcripts.items()})
        report["cases"][case] = result
    if args.model and digest(model) != MODEL_SHA:
        raise ValueError("Speech model changed during measurement")
    for name, path in bins.items():
        if digest(path) != report["binaries"][name]["sha256"]:
            raise ValueError(f"Executable changed during measurement: {path}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rust", required=True, type=Path)
    parser.add_argument("--blood", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--paired-blood", type=Path,
                        help="use the matched Blood component in place of the app for timing")
    parser.add_argument("--indexed", action="store_true",
                        help="use the opt-in SQLite reader from hex_index.patch")
    parser.add_argument("--cli", action="store_true",
                        help="compare two-operation Rust CLIs built by hex_cli.sh")
    parser.add_argument("--model", type=Path)
    audio = parser.add_mutually_exclusive_group()
    audio.add_argument("--wav", type=Path, action="append", default=[])
    audio.add_argument("--synthetic", action="store_true")
    parser.add_argument("--runs", type=int, default=12)
    args = parser.parse_args()
    if args.paired_blood and not args.cli:
        parser.error("--paired-blood requires --cli")
    if args.cli and not args.indexed:
        parser.error("--cli requires --indexed")
    if bool(args.wav or args.synthetic) != bool(args.model):
        parser.error("use --model with --synthetic or --wav for transcription")
    cycle = 6 if args.reference else 2
    if args.runs <= 0 or args.runs % cycle:
        parser.error(f"use a positive multiple of {cycle} runs for balanced ordering")
    with tempfile.TemporaryDirectory(prefix="hex-bench-") as temp:
        # SQLITE_OPEN_NOFOLLOW also checks ancestors. macOS aliases /var to /private/var.
        print(json.dumps(benchmark(args, Path(temp).resolve()), indent=2))


if __name__ == "__main__":
    main()
