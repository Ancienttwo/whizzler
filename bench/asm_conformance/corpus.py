"""Pinned standalone MC/GAS cases. No test directives or imported code are executed."""
import hashlib
import re
import urllib.request
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from oracle import FEATURES, INSTRUCTION, ROOT, WORD, validate

HERE = Path(__file__).resolve().parent
OUT = ROOT / "bench/out/asm-conformance"
BASES = {
    "llvm": "https://raw.githubusercontent.com/llvm/llvm-project/llvmorg-20.1.8/llvm/test/MC/AArch64/",
    "gas": "https://raw.githubusercontent.com/RTEMS/sourceware-mirror-binutils-gdb/binutils-2_44/gas/testsuite/gas/aarch64/",
}
Case = namedtuple("Case", "family asm source expected", defaults=[None])


def fetch(url, path, digest):
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=45) as stream:
            data = stream.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected checksum for {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def cached(path=HERE / "regressions.tsv"):
    cases = []
    for n, row in enumerate(path.read_text().splitlines(), 1):
        if row.startswith("#") or not row:
            continue
        family, expected, asm = row.split("\t")
        validate(asm)
        if family not in FEATURES or (expected != "-" and not WORD.fullmatch(expected)):
            raise ValueError(f"bad cached row {n}: {row!r}")
        cases.append(Case(family, asm, f"{path.name}:{n}", expected))
    if not cases:
        raise ValueError("empty regression cache")
    return cases


def statements(text):
    # Preserve line numbers, including in GAS copyright blocks.
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m[0].count("\n"), text, flags=re.S)
    for n, line in enumerate(text.splitlines(), 1):
        line = " ".join(re.split(r"//|;", line)[0].split())
        if line and not line.startswith("#") and not line.endswith(":"):
            yield n, line


def gas(lines, skipped):
    """Interpret the small .macro/.irp/.ifc subset in the pinned GAS tests."""
    macros = {}

    def block(lines, end):
        body = []
        for n, line in lines:
            if line == end:
                return body
            body.append((n, line))
        raise ValueError(f"unterminated GAS block, expected {end}")

    def expand(rows, args, origin=None, depth=0):
        if depth > 12:
            raise ValueError("nested GAS macro limit exceeded")
        active = [True]
        rows = iter(rows)
        for n, template in rows:
            line = re.sub(r"\\(\w+)", lambda m: args.get(m[1], m[0]), template)
            line = line.replace(r"\()", "")
            name, _, tail = line.partition(" ")
            if name in (".ifc", ".ifnc"):
                left, right = tail.split(", ")
                active.append(active[-1] and ((left == right) == (name == ".ifc")))
            elif name == ".else":
                active[-1] = active[-2] and not active[-1]
            elif name == ".endif":
                active.pop()
            elif not active[-1]:
                continue
            elif name == ".macro":
                key, params = tail.split(" ", 1)
                macros[key.rstrip(",")] = (params.split(", "), block(rows, ".endm"))
            elif name == ".irp":
                key, *values = tail.split(", ")
                body = block(rows, ".endr")
                for v in values:
                    yield from expand(body, {**args, key: v}, origin, depth + 1)
            elif name in macros:
                params, body = macros[name]
                values = tail.split(", ")
                local = {}
                for i, param in enumerate(params):
                    key, _, default = param.partition("=")
                    local[key] = values[i] if i < len(values) else default
                yield from expand(body, local, origin or n, depth + 1)
            elif "\\" in line:
                skipped["macro"] += 1
            else:
                yield origin or n, line
        if len(active) != 1:
            raise ValueError("unbalanced GAS condition")

    yield from expand(lines, {})


def extract(text, path, family, skipped):
    lines = statements(text)
    if path.startswith("gas/"):
        lines = gas(lines, skipped)
    for n, asm in lines:
        if asm.startswith("."):
            skipped["directive"] += 1
            continue
        if not INSTRUCTION.fullmatch(asm) or re.search(r"(?<!\.)\b\d+[fb]\b", asm):
            skipped["context"] += 1
            continue
        # Some NEON test files also exercise FEAT_FP16 with floating-point ops.
        group = family
        lower = asm.lower()
        half = re.search(r"\.[48]h\b|\bh\d+\b", lower)
        if family == "FP16" and not half and path.startswith("gas/"):
            group = "NEON" if re.search(r"\bv\d+\.", lower) else "Base"
        if family == "NEON" and lower.startswith(("f", "ucvtf", "scvtf")) and half:
            group = "FP16"
        # LLVM arm64-system-encoding.s uses CHECK-V83 for CCSIDR2 only.
        # Keep the remaining system registers under its ordinary CHECK flags.
        if family == "System" and re.search(r"\bccsidr2_el1\b", lower):
            group = "CCIDX"
        yield Case(group, asm, f"{path}:{n}")


def upstream(skipped, existing=()):
    def load(row):
        family, path, digest = row.split()
        source, name = path.split("/", 1)
        data = fetch(BASES[source] + name, OUT / "sources" / path, digest)
        return family, path, data.decode()

    rows = (HERE / "sources.txt").read_text().splitlines()
    seen = {(case.family, case.asm) for case in existing}
    with ThreadPoolExecutor(5) as pool:
        for family, path, text in pool.map(load, rows):
            cases = list(extract(text, path, family, skipped))
            if not cases:
                raise ValueError(f"no cases extracted from {path}")
            for case in cases:
                key = (case.family, case.asm)
                if key in seen:
                    skipped["duplicate"] += 1
                else:
                    seen.add(key)
                    yield case
    if not rows:
        raise ValueError("empty upstream corpus")
