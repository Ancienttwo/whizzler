#!/usr/bin/env python3
"""Account for linked ARM64 Hex machine code, including unmapped bytes.

Use HEX_LINK_MAP=/absolute/path/wz.map with hex_link.sh. For the same stock
release pass -Clink-arg=-Wl,-map,/absolute/path/stock.map to cargo rustc
after --. Then run python3 bench/hex_size.py stock.map wz.map --out results.
Do not distribute raw link maps, which may contain local paths.

Each address is counted once. Identical demangled names are summed, including
multiple instantiations or copies in different objects. The family view also
collapses generic arguments. Inlining, outlining, folding and differences in
reachability can move code between rows. A missing symbol alone isn't a saving.
"""
import argparse
import collections
import csv
import re
import subprocess
from pathlib import Path

SYMBOL = re.compile(r"^(0x\w+)\s+(0x\w+)\s+\[\s*(\d+)\]\s+(.+)")
PADDING = "[unattributed bytes including alignment]"


def object_group(path):
    """Keep compiler partitions separate from identifiable crate objects."""
    crate = re.search(r"/build/([^/]+)/[0-9a-f]{16}/", path)
    if not crate:
        crate = re.search(r"lib([\w-]+)-[0-9a-f]{16}\.rlib", path)
    if crate:
        return crate[1]
    return Path(path).name.partition(".a(")[0]


def read_map(path):
    """Extract live code intervals only. Apple ld and LLD may list aliases."""
    sections = {}
    symbols = []
    objects = {}
    area = None
    with path.open(errors="replace") as lines:
        for line in lines:
            if line.startswith("# Dead Stripped Symbols:"):
                break
            if line.startswith(("# Sections:", "# Symbols:")):
                area = line.split()[1]
            if line.startswith("["):
                index, obj = line[1:].split("]", 1)
                objects[int(index)] = object_group(obj.strip())
                continue
            if not line.startswith("0x"):
                continue
            if area == "Sections:":
                addr, size, seg, sec = line.split()
                if seg == "__TEXT" and sec in ("__text", "__text_cold"):
                    a = int(addr, 16)
                    sections[sec] = (a, a + int(size, 16))
            elif area == "Symbols:":
                match = SYMBOL.match(line)
                if not match:
                    continue
                addr, size, index, name = match.groups()
                start, length = int(addr, 16), int(size, 16)
                if length and any(a <= start < b for a, b in sections.values()):
                    symbols.append((start, start + length, name, int(index)))
    if "__text" not in sections or not symbols:
        raise ValueError(f"No live __text symbols in {path}")
    sizes = {key: b - a for key, (a, b) in sections.items()}
    covered = 0
    end = 0
    rows = []
    origins = collections.Counter()
    for start, stop, name, index in sorted(symbols, key=lambda s: (s[0], -s[1], s[2])):
        limit = next(b for a, b in sections.values() if a <= start < b)
        start, stop = max(end, start), min(stop, limit)
        if stop > start:
            rows.append((start, stop - start, name))
            origins[objects.get(index, "[unknown object]")] += stop - start
            covered += stop - start
            end = stop
    return sizes, rows, sum(sizes.values()) - covered, origins


def symbol_name(name, renames):
    # Mach-O uses a leading underscore for external symbols and Whizzler's
    # private labels begin with l_. Strip the object prefix before Rust's _R.
    if name.startswith(("l__R", "l__Z", "l___wz")):
        name = name[2:]
    elif name.startswith(("__R", "__Z", "___wz")):
        name = name[1:]
    name = renames.get(name, name)
    # Local Rust symbols are disambiguated by module before the final link.
    # Match the suffix recognized by wz-core's strip_wzm_suffix.
    if name.startswith(("_R", "_ZN")):
        return re.sub(r"__wzm[0-9]+_f[0-9]+(?:_[0-9]+)?$", "", name)
    return name


def demangle(rows, renames):
    # Remove Mach-O's extra leading underscore. Do not pass a several hundred
    # MB symbol table on argv or buffer its entire demangled form in a pipe.
    for first in range(0, len(rows), 4096):
        batch = rows[first:first + 4096]
        names = [symbol_name(s, renames) for _, _, s in batch]
        out = subprocess.run(
            ["xcrun", "llvm-cxxfilt", "-n"], input="\n".join(names) + "\n",
            check=True, stdout=subprocess.PIPE, text=True,
        ).stdout
        decoded = out.removesuffix("\n").split("\n")
        if len(decoded) != len(batch):
            raise ValueError("Unexpected number of names from llvm-cxxfilt")
        for (addr, size, _), name in zip(batch, decoded):
            yield addr, size, re.sub(r"(\.llvm\.\d+|::h[0-9a-f]{16})$", "", name)


def family(name):
    # Keep the outer <Type as Trait> qualifier and drop nested type arguments.
    if "<" not in name:
        return name
    depth = 0
    keep = int(name.startswith("<"))
    result = []
    for i, char in enumerate(name):
        if char == "<":
            depth += 1
        if depth <= keep:
            result.append(char)
        if char == ">" and name[i - 1] != "-":
            depth = max(0, depth - 1)
            if not depth:
                keep = 0
    return "".join(result).replace("::::", "::").removesuffix("::")


def summarize(path, inventory, renames=None):
    sizes, rows, padding, origins = read_map(path)
    print(path.name, sizes, "total", sum(sizes.values()), "unassigned", padding)
    detail = collections.Counter()
    groups = collections.Counter()
    with inventory.open("w") as output:
        writer = csv.writer(output)
        writer.writerow(("address", "bytes", "function"))
        for addr, length, name in demangle(rows, renames or {}):
            writer.writerow((hex(addr), length, name))
            detail[name] += length
            groups[family(name)] += length
    for table in (detail, groups):
        table[PADDING] += padding
        assert sum(table.values()) == sum(sizes.values())
    with inventory.with_suffix(".objects.csv").open("w") as output:
        writer = csv.writer(output)
        writer.writerow(("object_group", "bytes"))
        writer.writerows(origins.most_common())
        writer.writerow((PADDING, padding))
    return detail, groups


def compare(dest, reference, candidate, limit):
    names = reference.keys() | candidate.keys()
    ordered = sorted(names, key=lambda n: (reference[n] - candidate[n], n))
    print(dest.name, "net bytes", sum(candidate.values()) - sum(reference.values()))
    common = (reference.keys() & candidate.keys()) - {PADDING}
    print("Shared names", len(common),
          "net bytes", sum(candidate[k] - reference[k] for k in common),
          "reference only", sum(reference[k] for k in reference.keys() - candidate.keys()),
          "candidate only", sum(candidate[k] for k in candidate.keys() - reference.keys()),
          "alignment and unattributed delta", candidate[PADDING] - reference[PADDING])
    with dest.open("w") as output:
        writer = csv.writer(output)
        writer.writerow(("delta_bytes", "reference", "candidate", "name"))
        for i, name in enumerate(ordered):
            delta = candidate[name] - reference[name]
            writer.writerow((delta, reference[name], candidate[name], name))
            if i < limit:
                print(f"{delta:+10,} {reference[name]:10,} {candidate[name]:10,} {name[:140]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--names", type=Path, help="TSV of promoted name and original Rust symbol")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    a = summarize(args.reference, args.out / "reference.csv")
    renames = {}
    if args.names:
        with args.names.open() as f:
            for line in f:
                short, original = line.rstrip("\n").split("\t")
                if renames.setdefault(short, original) != original:
                    raise ValueError(f"Conflicting name for {short}")
    b = summarize(args.candidate, args.out / "candidate.csv", renames)
    for label, before, after in zip(("functions", "families"), a, b):
        compare(args.out / (label + ".csv"), before, after, args.top)


if __name__ == "__main__":
    main()
