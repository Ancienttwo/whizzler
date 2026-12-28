# Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
"""Clean-room AArch64 SVE, SVE2, SVE2-Crypto/BitPerm, F32MM/F64MM/I8MM/BF16 & SME ISA encoding forms."""

from __future__ import annotations
from typing import List
from arm64_model import A64Form, f, o, A64_TIED_0_1, A64_TIED_0_2


def build_forms() -> List[A64Form]:
    F: List[A64Form] = []

    z_all = [(0, "Zb"), (1, "Zh"), (2, "Zs"), (3, "Zd")]
    z_hsd = [(1, "Zh"), (2, "Zs"), (3, "Zd")]
    z_sd = [(2, "Zs"), (3, "Zd")]
    p_all = [(0, "Pb"), (1, "Ph"), (2, "Ps"), (3, "Pd")]

    # ------------------------------------------------------------------
    # SVE predicate / count / index / dup / movprfx / sel
    # ------------------------------------------------------------------
    for sz, pk in p_all:
        F.append(f("ptrue", 0x2518E000 | (sz << 22), [o(pk, 0, 4), o("SvePat", 5, 5)]))
        F.append(f("ptrue", 0x2518E3E0 | (sz << 22), [o(pk, 0, 4)]))
        F.append(f("ptrues", 0x2519E000 | (sz << 22), [o(pk, 0, 4), o("SvePat", 5, 5)]))
        F.append(f("whilelt", 0x25201400 | (sz << 22), [o(pk, 0, 4), o("X", 5, 5), o("X", 16, 5)]))
        F.append(f("whilele", 0x25201410 | (sz << 22), [o(pk, 0, 4), o("X", 5, 5), o("X", 16, 5)]))
        F.append(f("whilelo", 0x25201C00 | (sz << 22), [o(pk, 0, 4), o("X", 5, 5), o("X", 16, 5)]))
        F.append(f("whilels", 0x25201C10 | (sz << 22), [o(pk, 0, 4), o("X", 5, 5), o("X", 16, 5)]))
    F.append(f("pfalse", 0x2518E400, [o("Pb", 0, 4)]))
    F.append(f("ptest", 0x2550C000, [o("PRawLow8", 10, 4), o("Pb", 5, 4)]))

    for mnem, base in [("cntb", 0x0420E000), ("cnth", 0x0460E000), ("cntw", 0x04A0E000), ("cntd", 0x04E0E000)]:
        F.append(f(mnem, base | (31 << 5) | (0 << 16), [o("X", 0, 5)]))
    F.append(f("rdvl", 0x04BF5000, [o("X", 0, 5), o("SImm(6)", 5, 6)]))
    F.append(f("addvl", 0x04205000, [o("Xsp", 0, 5), o("Xsp", 16, 5), o("SImm(6)", 5, 6)]))
    F.append(f("addpl", 0x04605000, [o("Xsp", 0, 5), o("Xsp", 16, 5), o("SImm(6)", 5, 6)]))

    F.append(f("movprfx", 0x0420BC00, [o("ZRaw", 0, 5), o("ZRaw", 5, 5)]))
    for sz, zk in z_all:
        F.append(f("movprfx", 0x04102000 | (sz << 22), [o(zk, 0, 5), o("PZero", 10, 3), o(zk, 5, 5)]))
        F.append(f("movprfx", 0x04112000 | (sz << 22), [o(zk, 0, 5), o("PMerge", 10, 3), o(zk, 5, 5)]))
        F.append(f("sel", 0x0520C000 | (sz << 22), [o(zk, 0, 5), o("PRaw", 10, 4), o(zk, 5, 5), o(zk, 16, 5)]))
        rk = "X" if sz == 3 else "W"
        F.append(f("dup", 0x05203800 | (sz << 22), [o(zk, 0, 5), o(rk, 5, 5)]))
        F.append(f("index", 0x04204C00 | (sz << 22), [o(zk, 0, 5), o(rk, 5, 5), o(rk, 16, 5)]))
        F.append(f("index", 0x04204000 | (sz << 22), [o(zk, 0, 5), o("SImm(5)", 5, 5), o("SImm(5)", 16, 5)]))

    # ------------------------------------------------------------------
    # SVE unpredicated integer & bitwise (Z, Z, Z)
    # ------------------------------------------------------------------
    for mnem, base in [
        ("add", 0x04200000), ("sub", 0x04200400),
        ("sqadd", 0x04201000), ("uqadd", 0x04201400),
        ("sqsub", 0x04201800), ("uqsub", 0x04201C00),
    ]:
        for sz, zk in z_all:
            F.append(f(mnem, base | (sz << 22), [o(zk, 0, 5), o(zk, 5, 5), o(zk, 16, 5)]))

    for mnem, base in [("and", 0x04203000), ("orr", 0x04603000), ("eor", 0x04A03000), ("bic", 0x04E03000)]:
        F.append(f(mnem, base, [o("Zd", 0, 5), o("Zd", 5, 5), o("Zd", 16, 5)]))

    # SVE predicated destructive integer (Zd, Pg/m, Zd, Zm)
    for mnem, base in [
        ("add", 0x04000000), ("sub", 0x04010000), ("subr", 0x04030000),
        ("smax", 0x04080000), ("umax", 0x04090000), ("smin", 0x040A0000), ("umin", 0x040B0000),
        ("sabd", 0x040C0000), ("uabd", 0x040D0000), ("mul", 0x04100000),
        ("smulh", 0x04120000), ("umulh", 0x04130000),
        ("orr", 0x04180000), ("eor", 0x04190000), ("and", 0x041A0000), ("bic", 0x041B0000),
        ("asr", 0x04108000), ("lsr", 0x04118000), ("lsl", 0x04138000),
    ]:
        for sz, zk in z_all:
            F.append(f(mnem, base | (sz << 22), [o(zk, 0, 5), o("PMerge", 10, 3), o(zk), o(zk, 5, 5)], flags=A64_TIED_0_2))

    # SVE predicated unary (Zd, Pg/m, Zn)
    for mnem, base in [
        ("abs", 0x0416A000), ("neg", 0x0417A000), ("not", 0x041EA000),
        ("clz", 0x0419A000), ("cnt", 0x041AA000), ("rbit", 0x05278000),
    ]:
        for sz, zk in z_all:
            F.append(f(mnem, base | (sz << 22), [o(zk, 0, 5), o("PMerge", 10, 3), o(zk, 5, 5)]))

    # SVE FP unpredicated (fadd, fsub, fmul) & predicated (fadd/fsub/fmul/fdiv/fmin/fmax/fmla/fmls/fabs/fneg/fsqrt)
    for mnem, base in [("fadd", 0x65000000), ("fsub", 0x65000400), ("fmul", 0x65000800)]:
        for sz, zk in z_hsd:
            F.append(f(mnem, base | (sz << 22), [o(zk, 0, 5), o(zk, 5, 5), o(zk, 16, 5)]))

    for mnem, base in [
        ("fadd", 0x65008000), ("fsub", 0x65018000), ("fmul", 0x65028000),
        ("fmaxnm", 0x65048000), ("fminnm", 0x65058000),
        ("fmax", 0x65068000), ("fmin", 0x65078000), ("fdiv", 0x650D8000),
    ]:
        for sz, zk in z_hsd:
            F.append(f(mnem, base | (sz << 22), [o(zk, 0, 5), o("PMerge", 10, 3), o(zk), o(zk, 5, 5)], flags=A64_TIED_0_2))

    for mnem, base in [("fmla", 0x65200000), ("fmls", 0x65202000), ("fmad", 0x65208000), ("fmsb", 0x6520A000)]:
        for sz, zk in z_hsd:
            F.append(f(mnem, base | (sz << 22), [o(zk, 0, 5), o("PMerge", 10, 3), o(zk, 5, 5), o(zk, 16, 5)]))

    for mnem, base in [("fabs", 0x041CA000), ("fneg", 0x041DA000), ("fsqrt", 0x650DA000)]:
        if mnem == "fsqrt":
            for sz, zk in z_hsd:
                F.append(f(mnem, base | (sz << 22), [o(zk, 0, 5), o("PMerge", 10, 3), o(zk, 5, 5)]))

    # SVE permutes (zip1/zip2/uzp1/uzp2/trn1/trn2/tbl/rev/compact)
    for mnem, base in [
        ("zip1", 0x05206000), ("zip2", 0x05206400),
        ("uzp1", 0x05206800), ("uzp2", 0x05206C00),
        ("trn1", 0x05207000), ("trn2", 0x05207400),
        ("tbl", 0x05203000),
    ]:
        for sz, zk in z_all:
            F.append(f(mnem, base | (sz << 22), [o(zk, 0, 5), o(zk, 5, 5), o(zk, 16, 5)]))
    for sz, zk in z_all:
        F.append(f("rev", 0x05383800 | (sz << 22), [o(zk, 0, 5), o(zk, 5, 5)]))
    for sz, zk in z_sd:
        F.append(f("compact", 0x05218000 | (sz << 22), [o(zk, 0, 5), o("PRawLow8", 10, 3), o(zk, 5, 5)]))

    # SVE reductions & dotprod
    for mnem, base, outk in [
        ("saddv", 0x04002000, "D"), ("uaddv", 0x04012000, "D"),
    ]:
        for sz, zk in z_all[:3]:  # b/h/s for saddv; uaddv also d
            F.append(f(mnem, base | (sz << 22), [o(outk, 0, 5), o("PRawLow8", 10, 3), o(zk, 5, 5)]))
    F.append(f("uaddv", 0x04C12000, [o("D", 0, 5), o("PRawLow8", 10, 3), o("Zd", 5, 5)]))
    F.append(f("sdot", 0x44800000, [o("Zs", 0, 5), o("Zb", 5, 5), o("Zb", 16, 5)]))
    F.append(f("udot", 0x44800400, [o("Zs", 0, 5), o("Zb", 5, 5), o("Zb", 16, 5)]))

    # SVE contiguous loads / stores (base [xN])
    for mnem, base, zk in [
        ("ld1b", 0xA400A000, "Zb"), ("ld1h", 0xA4A0A000, "Zh"),
        ("ld1w", 0xA540A000, "Zs"), ("ld1d", 0xA5E0A000, "Zd"),
        ("st1b", 0xE400E000, "Zb"), ("st1h", 0xE4A0E000, "Zh"),
        ("st1w", 0xE540E000, "Zs"), ("st1d", 0xE5E0E000, "Zd"),
    ]:
        pkind = "PZero" if mnem.startswith("ld") else "PRawLow8"
        F.append(f(mnem, base, [o(zk, 0, 5), o(pkind, 10, 3), o("MemBase", 5, 5)]))

    # ------------------------------------------------------------------
    # SVE2 / SVE2-AES / SVE2-SM4 / SVE2-SHA3 / SVE2-BitPerm / MatMul / BF16
    # ------------------------------------------------------------------
    for mnem, base in [
        ("bsl", 0x04203C00), ("bsl1n", 0x04603C00), ("bsl2n", 0x04A03C00), ("nbsl", 0x04E03C00),
        ("eor3", 0x04203800), ("bcax", 0x04603800),
    ]:
        F.append(f(mnem, base, [o("Zd", 0, 5), o("Zd"), o("Zd", 16, 5), o("Zd", 5, 5)], flags=A64_TIED_0_1))

    for mnem, base in [("saba", 0x4500F800), ("uaba", 0x4500FC00)]:
        for sz, zk in z_all:
            F.append(f(mnem, base | (sz << 22), [o(zk, 0, 5), o(zk, 5, 5), o(zk, 16, 5)]))

    for mnem, base in [("adclb", 0x4500D000), ("adclt", 0x4500D400), ("sbclb", 0x4580D000), ("sbclt", 0x4580D400)]:
        for sz, zk in z_sd:
            F.append(f(mnem, base | ((sz - 2) << 22), [o(zk, 0, 5), o(zk, 5, 5), o(zk, 16, 5)]))

    for mnem, base in [("tbx", 0x05202C00), ("eorbt", 0x45009000), ("eortb", 0x45009400)]:
        for sz, zk in z_all:
            F.append(f(mnem, base | (sz << 22), [o(zk, 0, 5), o(zk, 5, 5), o(zk, 16, 5)]))

    for mnem, base in [("bdep", 0x4500B400), ("bext", 0x4500B000), ("bgrp", 0x4500B800)]:
        for sz, zk in z_all:
            F.append(f(mnem, base | (sz << 22), [o(zk, 0, 5), o(zk, 5, 5), o(zk, 16, 5)]))

    # SVE2-AES / SM4 / SHA3
    F.append(f("aese", 0x4522E000, [o("Zb", 0, 5), o("Zb"), o("Zb", 5, 5)], flags=A64_TIED_0_1))
    F.append(f("aesd", 0x4522E400, [o("Zb", 0, 5), o("Zb"), o("Zb", 5, 5)], flags=A64_TIED_0_1))
    F.append(f("aesmc", 0x4520E000, [o("Zb", 0, 5), o("Zb")], flags=A64_TIED_0_1))
    F.append(f("aesimc", 0x4520E400, [o("Zb", 0, 5), o("Zb")], flags=A64_TIED_0_1))
    F.append(f("rax1", 0x4520F400, [o("Zd", 0, 5), o("Zd", 5, 5), o("Zd", 16, 5)]))
    F.append(f("sm4e", 0x4523E000, [o("Zs", 0, 5), o("Zs"), o("Zs", 5, 5)], flags=A64_TIED_0_1))
    F.append(f("sm4ekey", 0x4520F000, [o("Zs", 0, 5), o("Zs", 5, 5), o("Zs", 16, 5)]))
    F.append(f("pmullb", 0x45006800, [o("Zq", 0, 5), o("Zd", 5, 5), o("Zd", 16, 5)]))
    F.append(f("pmullt", 0x45006C00, [o("Zq", 0, 5), o("Zd", 5, 5), o("Zd", 16, 5)]))

    # SVE F32MM / F64MM / I8MM / BF16
    F.append(f("fmmla", 0x64A0E400, [o("Zs", 0, 5), o("Zs", 5, 5), o("Zs", 16, 5)]))
    F.append(f("fmmla", 0x64E0E400, [o("Zd", 0, 5), o("Zd", 5, 5), o("Zd", 16, 5)]))
    F.append(f("smmla", 0x45009800, [o("Zs", 0, 5), o("Zb", 5, 5), o("Zb", 16, 5)]))
    F.append(f("ummla", 0x45C09800, [o("Zs", 0, 5), o("Zb", 5, 5), o("Zb", 16, 5)]))
    F.append(f("usmmla", 0x45809800, [o("Zs", 0, 5), o("Zb", 5, 5), o("Zb", 16, 5)]))
    F.append(f("bfmmla", 0x6460E400, [o("Zs", 0, 5), o("Zh", 5, 5), o("Zh", 16, 5)]))
    F.append(f("bfdot", 0x64608000, [o("Zs", 0, 5), o("Zh", 5, 5), o("Zh", 16, 5)]))
    F.append(f("bfmlalb", 0x64E08000, [o("Zs", 0, 5), o("Zh", 5, 5), o("Zh", 16, 5)]))
    F.append(f("bfmlalt", 0x64E08400, [o("Zs", 0, 5), o("Zh", 5, 5), o("Zh", 16, 5)]))

    # ------------------------------------------------------------------
    # SME (Scalable Matrix Extension)
    # ------------------------------------------------------------------
    F.append(f("smstart", 0xD503477F, []))
    F.append(f("smstart", 0xD503437F, [o("SmToken")]))
    F.append(f("smstart", 0xD503457F, [o("ZaToken")]))
    F.append(f("smstop", 0xD503467F, []))
    F.append(f("smstop", 0xD503427F, [o("SmToken")]))
    F.append(f("smstop", 0xD503447F, [o("ZaToken")]))
    F.append(f("zero", 0xC0080000, [o("ZaAll", 0, 8)]))
    F.append(f("rdsvl", 0x04BF5800, [o("X", 0, 5), o("SImm(6)", 5, 6)]))
    F.append(f("addsvl", 0x04205800, [o("Xsp", 0, 5), o("Xsp", 16, 5), o("SImm(6)", 5, 6)]))

    # SME outer products (fmopa/fmops/bfmopa/bfmops/smopa/smops/umopa/umops/sumopa/sumops/usmopa/usmops)
    for mnem, base, zak, zk in [
        ("fmopa", 0x80800000, "ZaS", "Zs"),
        ("fmops", 0x80800010, "ZaS", "Zs"),
        ("fmopa", 0x80C00000, "ZaD", "Zd"),
        ("fmops", 0x80C00010, "ZaD", "Zd"),
        ("bfmopa", 0x81800000, "ZaS", "Zh"),
        ("bfmops", 0x81800010, "ZaS", "Zh"),
        ("smopa", 0xA0800000, "ZaS", "Zb"),
        ("smops", 0xA0800010, "ZaS", "Zb"),
        ("umopa", 0xA1A00000, "ZaS", "Zb"),
        ("umops", 0xA1A00010, "ZaS", "Zb"),
        ("sumopa", 0xA0A00000, "ZaS", "Zb"),
        ("sumops", 0xA0A00010, "ZaS", "Zb"),
        ("usmopa", 0xA1800000, "ZaS", "Zb"),
        ("usmops", 0xA1800010, "ZaS", "Zb"),
        ("smopa", 0xA0C00000, "ZaD", "Zh"),
        ("smops", 0xA0C00010, "ZaD", "Zh"),
        ("umopa", 0xA1E00000, "ZaD", "Zh"),
        ("umops", 0xA1E00010, "ZaD", "Zh"),
    ]:
        zw = 2 if zak == "ZaS" else 3
        F.append(f(mnem, base, [o(zak, 0, zw), o("PMerge", 10, 3), o("PMerge", 13, 3), o(zk, 5, 5), o(zk, 16, 5)]))

    # SME addha / addva
    for mnem, base, zak, zk in [
        ("addha", 0xC0900000, "ZaS", "Zs"), ("addva", 0xC0910000, "ZaS", "Zs"),
        ("addha", 0xC0D00000, "ZaD", "Zd"), ("addva", 0xC0D10000, "ZaD", "Zd"),
    ]:
        zw = 2 if zak == "ZaS" else 3
        F.append(f(mnem, base, [o(zak, 0, zw), o("PMerge", 10, 3), o("PMerge", 13, 3), o(zk, 5, 5)]))

    return F
