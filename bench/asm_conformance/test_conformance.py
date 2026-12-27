"""Offline tests for the test harness, including failures that must fail CI."""
from collections import Counter
from pathlib import Path
from subprocess import CompletedProcess
import json
import math
import tempfile
import unittest
from unittest.mock import patch

import compare
import corpus
import generate
import native
import oracle
from corpus import Case


class OracleTests(unittest.TestCase):
    def test_line_mapping_and_fixup(self):
        out = """wz0:
 nop // encoding: [0x1f,0x20,0x03,0xd5]
wz1:
wz2:
 b symbol // encoding: [A,A,A,0b000101AA]
wz3:
wz4:
 ret // encoding: [0xc0,0x03,0x5f,0xd6]
"""
        err = "<stdin>:4:1: error: bad operand\n<stdin>:8:4: error: instruction requires: sve\n"
        result = oracle.parse_mc(CompletedProcess([], 1, out, err), 5)
        self.assertEqual(result, ["1f2003d5", "-", "fixup", "feature", "c0035fd6"])

    def test_oracle_loss_never_counts_as_rejection(self):
        for code, out, error in [
            (0, "wz0:\n", ""), (1, "", "tool error"), (-9, "", ""),
            (0, "wz1:\n", ""), (1, "wz0:\n", "<stdin>:1:1: error: label"),
            (0, "wz0:\n", "'+fake' is not a recognized feature for this target (ignoring feature)"),
        ]:
            with self.assertRaises(RuntimeError):
                oracle.parse_mc(CompletedProcess([], code, out, error), 1)

    def test_probe_lost_line(self):
        with patch("oracle.subprocess.run", return_value=CompletedProcess([], 0, "reject bad\n", "")):
            with self.assertRaises(RuntimeError):
                list(oracle.whizzler("probe", ["bad", "nop"], "Base"))

    def test_no_directives_or_statements(self):
        for line in ['.include "path"', 'nop; ret', '1: nop', 'nop\nret', 'nop // comment', 'nop /*']:
            with self.assertRaises(ValueError):
                oracle.validate(line)

    def test_movprfx_isolation(self):
        cases = [Case("SVE", s, "test") for s in ("movprfx z1, z2", "ptrue p0.b", "ptrue p1.b")]
        self.assertEqual(list(compare.batches(cases)), [[0], [1, 2]])

    def test_resolve_local_branch_on_both_sides(self):
        case = Case("Branch", "b.eq foo", "fixture:1")
        with patch("oracle.llvm", return_value=["fixup"]), \
                patch("oracle.local_words", return_value=["20000054"]) as local, \
                patch("oracle.whizzler", return_value=[("20000054", "")]) as probe:
            row, = compare.compare("probe", "mc", [case])
        local.assert_called_once_with("mc", ["b.eq 2f"])
        probe.assert_called_once_with("probe", ["b.eq 2f"], "Branch")
        self.assertEqual(row[-1], "identical")


class ComparisonTests(unittest.TestCase):
    def test_truth_table(self):
        c = Case("Base", "mov x1, x2", "test")
        word = "e10302aa"
        for ref, got, expected in [
            (word, word, "identical"), (word, "00000000", "mismatch"),
            (word, "-", "missing"), ("-", word, "invalid"), ("-", "-", "negative"),
            ("-", "panic", "error"), (word, "relocation", "error"),
            ("fixup", "relocation", "fixup"), ("feature", "-", "feature"),
            ("fixup", "-", "missing"), ("fixup", word, "error"), ("feature", word, "error"),
        ]:
            self.assertEqual(compare.classify(c, ref, got), expected)
        self.assertEqual(compare.classify(c._replace(expected=word), "-", "-"), "cache_drift")

    def test_symbolic_adrp_requires_the_same_word_and_relocation(self):
        c = Case("Base", "adrp x29, loc", "test")
        ref = "page21:0:loc:0:1d000090"
        self.assertEqual(compare.classify(c, ref, ref), "verified_relocation")
        for bad in ("page21:0:loc:0:1e000090", "page21:0:other:0:1d000090",
                    "page21:4:loc:0:1d000090", "page21:0:loc:4:1d000090", "relocation"):
            self.assertEqual(compare.classify(c, ref, bad), "mismatch")

    def test_only_zero_scale_byte_access_is_equivalent(self):
        self.assertTrue(compare.equivalent("ldrb w9, [x27, x6, lsl #0]", "697b6638", "696b6638"))
        self.assertTrue(compare.equivalent("strb w12, [x28, xzr, sxtx #0]", "8cfb3f38", "8ceb3f38"))
        self.assertFalse(compare.equivalent("ldrb w9, [x27, x6]", "697b6638", "686b6638"))
        self.assertFalse(compare.equivalent("ldr x9, [x27, x6]", "697b66f8", "696b66f8"))

        self.assertTrue(compare.equivalent("ldr b7, [sp, x7, lsl #0]", "e77b673c", "e76b673c"))
        self.assertFalse(compare.equivalent("ldr q7, [sp, x7, lsl #0]", "e77be73c", "e76be73c"))

    def test_batch_order_never_changes_positions(self):
        cases = [Case(fam, "nop", f"file:{n}", "1f2003d5")
                 for n, fam in enumerate(["Base", "NEON", "Base", "FP16"])]
        with patch("oracle.whizzler", side_effect=lambda _, lines, fam: [("1f2003d5", "")] * len(lines)):
            for size in (1, 2, 3, 8):
                result = list(compare.compare("probe", None, cases, size))
                self.assertEqual([row[0] for row in result], cases)

    def test_always_branch_requires_same_target(self):
        self.assertTrue(compare.equivalent("b.al 2f", "2e000054", "01000014"))
        self.assertTrue(compare.equivalent("bal 2b", "eeffff54", "ffffff17"))
        self.assertFalse(compare.equivalent("b.al 2f", "2e000054", "02000014"))
        self.assertFalse(compare.equivalent("b.eq 2f", "20000054", "01000014"))

    def test_regression_is_not_cancelled_by_an_improvement(self):
        a, b = Case("Base", "nop", "test:1"), Case("Base", "ret", "test:2")
        first = compare.Baseline({})
        first.observe(a, "1f2003d5", "-", "missing")
        first.observe(b, "c0035fd6", "c0035fd6", "identical")
        gate = compare.Baseline(first.snapshot())
        gate.observe(a, "1f2003d5", "1f2003d5", "identical")
        self.assertFalse(gate.observe(b, "c0035fd6", "-", "missing"))
        gate.verify(True)
        gate.observe(b, "c0035fd6", "-", "missing")
        with self.assertRaises(ValueError):
            gate.verify(True)

    def test_cached_inputs_bound_to_oracle(self):
        gate = compare.Baseline(json.loads((corpus.HERE / "gaps.json").read_text()))
        cases = corpus.cached()
        self.assertSetEqual({c.family for c in cases}, set(oracle.FEATURES))
        for c in cases:
            gate.observe(c, c.expected, c.expected, "identical")
        gate.verify(False)

    def test_generated_forms_have_no_exceptions(self):
        gate = compare.Baseline({})
        c = Case("NEON", "ld1 {v0.16b}, [x1], x2", "generated:42:0")
        self.assertFalse(gate.observe(c, "2070c24c", "-", "missing"))
        self.assertFalse(gate.observe(c, "2070c24c", "00000000", "mismatch"))
        self.assertFalse(gate.observe(c, "-", "2070c24c", "invalid"))
        self.assertFalse(gate.observe(c._replace(asm="ld1 {v0.16b}, [x1]"), "2070404c", "-", "missing"))

    def test_negative_cases_do_not_inflate_coverage(self):
        counts = Counter(negative=500, identical=1, equivalent=1, missing=1, mismatch=1)
        self.assertEqual(compare.coverage(counts), "50.00%")

    def test_relocation_type_and_symbol(self):
        rows = "\n".join("0000000a ARM64_RELOC_BRANCH26 _" + s
                         for s in ("wz_tail", "wz_global_add", "wz_external"))
        native.check_relocations(rows)
        for bad in (rows.replace("BRANCH26", "UNSIGNED"), rows.replace("wz_tail", "wz_tail2")):
            with self.assertRaises(RuntimeError):
                native.check_relocations(bad)


class InputTests(unittest.TestCase):
    def test_system_register_features_are_local(self):
        text = "mrs x3, TTBR0_EL2\nmrs x3, CCSIDR2_EL1\nmsr VTTBR_EL2, x3"
        cases = corpus.extract(text, "llvm/arm64-system-encoding.s", "System", Counter())
        self.assertEqual([oracle.FEATURES[c.family] for c in cases], ["", "+ccidx", ""])

    def test_extract(self):
        raw = """// RUN: do not execute
        .text
        entry:
        ld1 {v0.16b}, [x13] // encoding: [0x00]
        b 1b
        ; CHECK: bogus
        fcmge v0.8h, v1.8h, #0.0
        """
        got = list(corpus.extract(raw, "llvm/test.s", "NEON", Counter()))
        self.assertEqual(got, [Case("NEON", "ld1 {v0.16b}, [x13]", "llvm/test.s:4"),
                               Case("FP16", "fcmge v0.8h, v1.8h, #0.0", "llvm/test.s:7")])

    def test_gas_expansion(self):
        raw = "/* comment */\n.macro op1 op\n\\op x1, [x2]\n.endm\n.irp op, ldar, ldxr\nop1 \\op\n.endr"
        got = list(corpus.extract(raw, "gas/test.s", "Atomics", Counter()))
        self.assertEqual([c.asm for c in got], ["ldar x1, [x2]", "ldxr x1, [x2]"])

    def test_nested_gas_macros(self):
        raw = r"""
        .macro load op, ext, amount=-1
        .ifnc \amount, -1
        \op b7, [sp, w7, \ext #\amount]
        .else
        \op b7, [sp, w7, \ext]
        .endif
        .endm
        .macro loads op
        .irp ext, uxtw, sxtw
        load \op, \ext
        load \op, \ext, 0
        .endr
        .endm
        loads ldr
        """
        got = list(corpus.extract(raw, "gas/test.s", "Base", Counter()))
        self.assertEqual(len(got), 4)
        self.assertEqual(got[0].asm, "ldr b7, [sp, w7, uxtw]")
        self.assertEqual(got[-1].asm, "ldr b7, [sp, w7, sxtw #0]")

    def test_corrupt_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "in.s"
            p.write_text("nop")
            with self.assertRaises(ValueError):
                corpus.fetch("unused", p, "00" * 32)

    def test_direct_replay_and_permutation(self):
        self.assertEqual(math.gcd(104729, generate.PERIOD), 1)
        self.assertGreater(generate.PERIOD, 5_000_000)
        seq = list(generate.generated(2048, 7))
        self.assertEqual(seq[129:153], list(generate.generated(24, 7, start=129)))
        self.assertNotEqual(seq[:2], list(generate.generated(2, 42)))
        self.assertEqual(generate.transfer(0), "ld1 {v0.8b}, [x0]")
        self.assertEqual(generate.transfer(generate.PERIOD-1), "st1 {v31.d}[1], [sp], x30")
        for _, line in seq:
            oracle.validate(line)


if __name__ == "__main__":
    unittest.main()
