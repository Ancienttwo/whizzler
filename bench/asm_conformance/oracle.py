"""Run the two assemblers independently, in bounded, line-addressable batches."""
import json
import os
import re
import sys
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLCHAIN = "1.101.0"
FEATURES = {
    "Base": "", "Branch": "", "System": "", "CCIDX": "+ccidx", "NEON": "+neon",
    "FP16": "+neon,+fullfp16", "Atomics": "+lse", "SVE": "+sve", "SME": "+sme",
}
# Single instructions only. No directives, labels, comments or statement separators.
INSTRUCTION = re.compile(r"[a-zA-Z][a-zA-Z0-9.]*([ \t]+[a-zA-Z0-9_ \t,{}#.\[\]!+\-()/]+)?")
WORD = re.compile(r"(?:[0-9a-f]{8})+")
ENCODING = re.compile(r"encoding:\s*\[(.*?)\]")
ERROR = re.compile(r"^<stdin>:(\d+):\d+: error: (.*)")


def tool(name):
    return subprocess.check_output(
        ["rustup", "which", "--toolchain", TOOLCHAIN, name], text=True
    ).strip()


def build_env():
    env = dict(os.environ, RUSTC=tool("rustc"))
    # Apple's Python launcher can inject the unversioned Command Line Tools
    # SDK even when xcode-select points to a different developer toolchain.
    if sys.platform == "darwin" and env.get("SDKROOT", "") in (
        "", "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
    ):
        developer = subprocess.check_output(["xcode-select", "-p"], text=True).strip()
        sdk = Path(developer) / "Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"
        if sdk.is_dir():
            env["SDKROOT"] = str(sdk)
    return env


def build_probe():
    result = subprocess.run(
        [tool("cargo"), "build", "--locked", "-p", "wz-arm64", "--example", "asm_probe",
         "--message-format=json-render-diagnostics"],
        cwd=ROOT, env=build_env(), stdout=subprocess.PIPE,
        text=True, check=True,
    )
    for line in result.stdout.splitlines():
        msg = json.loads(line)
        if msg.get("executable") and msg["target"]["name"] == "asm_probe":
            return msg["executable"]
    raise RuntimeError("cargo did not build asm_probe")


def find_mc(path=None):
    if path:
        return path
    for name in ("llvm-mc", "/opt/homebrew/opt/llvm/bin/llvm-mc", "/usr/local/opt/llvm/bin/llvm-mc"):
        if shutil.which(name):
            return name
    raise RuntimeError("need llvm-mc for live comparisons (use --llvm-mc PATH)")


def validate(line):
    if not INSTRUCTION.fullmatch(line) or "//" in line or "/*" in line:
        raise ValueError(f"not a standalone instruction: {line!r}")


def whizzler(probe, lines, family):
    flags = [f for f in FEATURES[family].split(",") if f in ("+lse", "+fullfp16")]
    data = "".join(line + "\n" for line in lines)
    result = subprocess.run([probe, *flags], input=data, capture_output=True, text=True, timeout=90)
    rows = result.stdout.splitlines()
    if result.returncode or len(rows) != len(lines):
        raise RuntimeError(f"probe failed or lost rows: {result.stderr[-1000:]}")
    for line, row in zip(lines, rows):
        if row.startswith("reject "):
            yield "-", row[7:]
        elif WORD.fullmatch(row):
            yield row, ""
        elif re.fullmatch(r"page21:[0-9]+:[^:\s]+:-?[0-9]+:[0-9a-f]{8}", row):
            yield row, ""
        elif row in ("panic", "relocation"):
            yield row, f"unexpected {row} for {line}"
        else:
            raise RuntimeError(f"malformed probe result {row!r}")


def llvm(mc, family, lines):
    """Labels bind each encoding to one input even when adjacent cases fail."""
    for line in lines:
        validate(line)
    if len(lines) > 1 and any(s.lower().startswith("movprfx ") for s in lines):
        raise ValueError("movprfx must be run alone")
    data = "".join(f"wz{i}:\n{line}\n" for i, line in enumerate(lines))
    if any(s.endswith(" 2f") for s in lines):
        # A cached local-label case must have a definition even in text mode.
        # Actual byte comparison uses a fresh PC+4 target per instruction.
        data += "2:\n"
    cmd = [mc, "-triple=aarch64-unknown-linux-gnu", "-show-encoding"]
    if FEATURES[family]:
        cmd.append("-mattr=" + FEATURES[family])
    p = subprocess.run(cmd, input=data, capture_output=True, text=True, timeout=90)
    return parse_mc(p, len(lines))


def parse_mc(p, size):
    errors = {}
    for line in p.stderr.splitlines():
        match = ERROR.match(line)
        if match:
            n = int(match[1])
            if n % 2 or not 2 <= n <= 2 * size:
                raise RuntimeError(line)
            errors[n // 2 - 1] = match[2]
        elif "error:" in line or "not a recognized" in line or "ignoring" in line:
            raise RuntimeError(line)
    if p.returncode != int(bool(errors)):
        raise RuntimeError(f"llvm-mc failed ({p.returncode}): {p.stderr[-800:]}")
    rows = []
    for line in p.stdout.splitlines():
        label = re.fullmatch(r"wz(\d+):", line.strip())
        if label:
            if int(label[1]) != len(rows):
                raise RuntimeError(f"out of order: {line}")
            rows.append("")
        match = ENCODING.search(line)
        if match:
            if not rows:
                raise RuntimeError("encoding without a label")
            values = match[1].split(",")
            if not all(re.fullmatch(r"\s*0x[0-9a-fA-F]{2}\s*", v) for v in values):
                # Symbolic fixups need a relocation test, not a byte comparison.
                if "A" not in match[1] or len(values) != 4:
                    raise RuntimeError(f"malformed encoding: {line}")
                rows[-1] = "fixup"
            else:
                rows[-1] += bytes(int(v, 16) for v in values).hex()
    if len(rows) != size:
        raise RuntimeError(f"lost llvm-mc labels: expected {size}, got {len(rows)}")
    for i, row in enumerate(rows):
        if i in errors:
            if row:
                raise RuntimeError(f"llvm-mc emitted bytes and an error at {i}")
            rows[i] = "feature" if "instruction requires:" in errors[i] else "-"
        elif row != "fixup" and not WORD.fullmatch(row):
            raise RuntimeError(f"missing or incomplete llvm-mc encoding at {i}: {row!r}")
    return rows


def local_words(mc, lines):
    """Resolve the next numeric local label at PC+4 in each assembly unit."""
    for line in lines:
        validate(line)
        if not line.endswith(" 2f"):
            raise ValueError(f"expected a local target: {line!r}")
    source = "".join(f"{line}\n2:\n" for line in lines)
    obj = subprocess.check_output(
        [mc, "-triple=aarch64-unknown-linux-gnu", "-filetype=obj", "-o", "-"],
        input=source.encode(), timeout=30,
    )
    objcopy = Path(shutil.which(mc)).with_name("llvm-objcopy")
    data = subprocess.check_output(
        [objcopy, "-O", "binary", "--only-section=.text", "-", "-"], input=obj, timeout=30,
    )
    if len(data) != 4 * len(lines):
        raise RuntimeError("expected one resolved A64 word per local instruction")
    return [data[i:i+4].hex() for i in range(0, len(data), 4)]


def page_reference(mc, line):
    """Compare a symbolic ADRP's bytes and ELF relocation before linking."""
    validate(line)
    obj = subprocess.check_output(
        [mc, "-triple=aarch64-unknown-linux-gnu", "-filetype=obj", "-o", "-"],
        input=(line + "\n").encode(), timeout=30,
    )
    readobj = Path(shutil.which(mc)).with_name("llvm-readobj")
    dump = subprocess.check_output(
        [readobj, "-r", "-x", ".text", "-"], input=obj, timeout=30,
    ).decode()
    relocations = re.findall(r"^\s*(0x\w+) (R_AARCH64_\w+) (\S+) (0x\w+)\s*$", dump, re.M)
    words = re.findall(r"^0x0+\s+([a-fA-F0-9]{8})\s+", dump, re.M)
    if len(relocations) != 1 or len(words) != 1:
        raise RuntimeError(f"expected one ADRP word and relocation for {line}")
    offset, kind, symbol, addend = relocations[0]
    if kind != "R_AARCH64_ADR_PREL_PG_HI21":
        raise RuntimeError(f"unexpected ADRP relocation {kind}")
    return f"page21:{int(offset, 16)}:{symbol}:{int(addend, 16)}:{words[0].lower()}"
