"""Conformance outcomes and a bounded-memory regression gate."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import islice

import oracle


FAILURES = ("missing", "mismatch", "invalid", "error", "cache_drift")


def equivalent(asm, ref, got):
    if len(ref) != 8 or len(got) != 8:
        return False
    a, b = (int.from_bytes(bytes.fromhex(word), "little") for word in (ref, got))
    op = asm.split()[0].lower()
    # In LDRB/STRB register-offset mode, S selects shift 0 or log2(1) = 0.
    if op in ("ldrb", "strb"):
        return a & 0xffa00c00 == 0x38200800 and a ^ b == 0x1000
    # SIMD&FP byte register offsets use the same zero scale, with V set.
    if op in ("ldr", "str") and re.match(r"(?i)(ldr|str) b\d+,", asm):
        return a & 0xffa00c00 == 0x3c200800 and a ^ b == 0x1000
    # enc::Assembler lowers B.AL to B. Compare signed PC-relative offsets.
    if op in ("b.al", "bal") and a & 0xff00001f == 0x5400000e:
        imm19 = (a >> 5) & 0x7ffff
        offset = imm19 - (1 << 19) if imm19 & 0x40000 else imm19
        return b == 0x14000000 | (offset & 0x03ffffff)
    return False


def classify(case, ref, got):
    if got == "panic":
        return "error"
    if case.expected is not None and case.expected != ref:
        return "cache_drift"
    if ref.startswith("page21:"):
        if got == "-":
            return "missing"
        return "verified_relocation" if got == ref else "mismatch"
    if got.startswith("page21:"):
        return "invalid" if ref == "-" else "error"
    if ref == "fixup":
        if got == "-":
            return "missing"
        return "fixup" if got == "relocation" else "error"
    if ref == "feature":
        return "feature" if got == "-" else "error"
    if got == "relocation":
        return "error"
    if ref == "-":
        return "negative" if got == "-" else "invalid"
    if got == "-":
        return "missing"
    if got == ref:
        return "identical"
    return "equivalent" if equivalent(case.asm, ref, got) else "mismatch"


def batches(chunk):
    # MOVPRFX affects validation of its successor, even across a label.
    groups = defaultdict(list)
    for i, case in enumerate(chunk):
        if case.asm.lower().startswith("movprfx "):
            yield [i]
        else:
            groups[case.family].append(i)
    yield from groups.values()


def compare(probe, mc, cases, size=8192):
    # Batch order is an implementation detail. Report and baseline in input order.
    cases = iter(cases)
    while chunk := list(islice(cases, size)):
        ordered = [None] * len(chunk)
        for indices in batches(chunk):
            batch = [chunk[i] for i in indices]
            for i, result in zip(indices, compare_batch(probe, mc, batch)):
                ordered[i] = result
        if None in ordered:
            raise RuntimeError("missing comparison result")
        yield from ordered


def compare_batch(probe, mc, batch):
    family = batch[0].family
    lines = [case.asm for case in batch]
    refs = oracle.llvm(mc, family, lines) if mc else [c.expected for c in batch]
    # A single standalone input has no original label definitions. Give both
    # sides the same forward local target, excluding page-relative ADRP.
    local = [i for i, ref in enumerate(refs) if ref == "fixup" and
             re.fullmatch(r"(?:b[a-z.]*|cbn?z|tbn?z|adr|ldr|ldrsw|prfm) .+",
                          lines[i], re.I)]
    if local:
        for i in local:
            lines[i] = lines[i].rsplit(" ", 1)[0] + " 2f"
            batch[i] = batch[i]._replace(asm=lines[i])
        for i, word in zip(local, oracle.local_words(mc, [lines[i] for i in local])):
            refs[i] = word
    for i, ref in enumerate(refs):
        if ref == "fixup" and lines[i].lower().startswith("adrp "):
            refs[i] = oracle.page_reference(mc, lines[i])
    results = oracle.whizzler(probe, lines, family)
    for case, ref, (got, reason) in zip(batch, refs, results):
        yield case, ref, got, reason, classify(case, ref, got)


def ranges(numbers):
    """One-based positions in each pinned input's extracted, deduplicated cases."""
    parts = []
    for n in numbers:
        if parts and parts[-1][1] == n - 1:
            parts[-1][1] = n
        else:
            parts.append([n, n])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in parts)


def expand(spec):
    result = set()
    for part in filter(None, spec.split(",")):
        ends = part.split("-")
        result.update(range(int(ends[0]), int(ends[-1]) + 1))
    return result


class Baseline:
    """Bind each missing form to its input and exact LLVM result, never to a count."""

    def __init__(self, known):
        self.known = known
        self.allowed = {k: expand(v["missing"]) for k, v in known.items()}
        self.missing = defaultdict(list)
        self.invalid = defaultdict(dict)
        self.index = Counter()
        self.digest = defaultdict(hashlib.sha256)

    def observe(self, case, ref, got, status):
        if case.source.startswith("generated:"):
            return False
        name = case.source.split(":")[0]
        self.index[name] += 1
        self.digest[name].update(f"{case.family}\t{ref}\t{case.asm}\n".encode())
        if status == "missing":
            self.missing[name].append(self.index[name])
            return self.index[name] in self.allowed.get(name, ())
        if status == "invalid":
            key = str(self.index[name])
            self.invalid[name][key] = got
            return self.known.get(name, {}).get("invalid", {}).get(key) == got
        return False

    def snapshot(self):
        result = {}
        for name, h in self.digest.items():
            result[name] = {"sha256": h.hexdigest(), "missing": ranges(self.missing[name])}
            if name in self.invalid:
                result[name]["invalid"] = self.invalid[name]
        return result

    def verify(self, full):
        files = set(self.known) if full else {"regressions.tsv"}
        if set(self.digest) != files:
            raise ValueError("baseline input set differs from the selected corpus")
        for name in files:
            if self.digest[name].hexdigest() != self.known[name]["sha256"]:
                raise ValueError(f"source selection or oracle changed for {name}")


def coverage(counts):
    matches = counts["identical"] + counts["equivalent"]
    valid = matches + counts["missing"] + counts["mismatch"]
    return f"{100 * matches / valid:.2f}%" if valid else "—"


class Report:
    def __init__(self):
        self.groups = defaultdict(Counter)
        self.skipped = Counter()
        self.new = 0
        self.examples = []
        self.known_invalid = []
        self.native = None
        self.errors = []

    def record(self, row, known, failures, regressions, strict):
        case, ref, got, reason, status = row
        self.groups[case.family][status] += 1
        if status not in FAILURES:
            return
        if not known:
            self.new += 1
            if ref == "-" or oracle.WORD.fullmatch(ref):
                regressions.write(f"{case.family}\t{ref}\t{case.asm}\n")
        if not known or strict or not case.source.startswith("generated:"):
            entry = dict(case=case.source, family=case.family, asm=case.asm, llvm=ref,
                         whizzler=got, outcome=status, known=bool(known), reason=reason)
            failures.write(json.dumps(entry) + "\n")
            if known and status == "invalid":
                self.known_invalid.append(entry)
            elif (not known or strict) and len(self.examples) < 8:
                self.examples.append(entry)

    def finish(self, dest, args, version):
        total = sum(self.groups.values(), Counter())
        failed = sum(total[k] for k in FAILURES)
        if not total:
            self.errors.append("no cases tested")
        lines = ["## ARM64 assembler conformance", "", version, "",
                 "| Family | Coverage | Identical | Equivalent | Missing | Mismatch | Invalid accepted | Negative pass |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for group, counts in [*sorted(self.groups.items()), ("Total", total)]:
            lines.append(f"| {group} | {coverage(counts)} | {counts['identical']} | "
                         f"{counts['equivalent']} | {counts['missing']} | {counts['mismatch']} | "
                         f"{counts['invalid']} | {counts['negative']} |")
        lines += ["", f"**{self.new:,} new failures** · {failed:,} total discrepancies · "
                  f"{total['verified_relocation']} verified relocations · {total['fixup']} deferred relocations · {total['feature']} unavailable features",
                  "", "Coverage counts identical and equivalent results among LLVM-accepted concrete cases."]
        if self.native:
            lines += ["", f"Native Rust execution {self.native['execution']} · "
                      f"{self.native['branch_relocations']} branch relocations verified · "
                      f"{self.native['llvm_fallbacks']} LLVM fallbacks"]
            if self.native["dependencies"]:
                lines.append("Dependency probes passed for " + ", ".join(self.native["dependencies"]))
        else:
            lines += ["", "Native Rust checks did not run to completion." if args.native or args.weekly
                      else "Native Rust checks were not requested."]
        if self.skipped:
            lines += ["", "Importer exclusions — " + ", ".join(
                f"{n} {label}" for label, n in sorted(self.skipped.items()))]
        if self.known_invalid:
            lines += ["", "**Known invalid forms accepted**"]
            lines.extend(f"- `{e['asm']}` emitted `{e['whizzler']}`" for e in self.known_invalid)
        lines.extend(f"\n- {e['outcome']} at {e['case']}  \n  {e['asm']} "
                     f"(LLVM {e['llvm']}, Whizzler {e['whizzler']})" for e in self.examples)
        lines.extend(f"\n**Error** {error}" for error in self.errors)
        summary = "\n".join(lines) + "\n"
        print(summary)
        (dest / "summary.md").write_text(summary)
        report = dict(groups=self.groups, total=total, skipped=self.skipped, new=self.new,
                      coverage={group: coverage(counts) for group, counts in self.groups.items()},
                      native=self.native, errors=self.errors, oracle=version, features=oracle.FEATURES,
                      generated=args.generated, seed=args.seed, start=args.start)
        (dest / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        return int(bool(self.errors or self.new or (args.strict and failed)))
