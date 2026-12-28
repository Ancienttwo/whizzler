# Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
"""Clean-room AArch64 base, LSE, LSE2/RCPC, LSE128, PAC, MTE, MOPS, CSSC, FLAGM, CRC32, barriers & system ISA forms."""

from __future__ import annotations
from typing import List
from arm64_model import A64Form, f, o, A64_PAIR_0_1, A64_PAIR_2_3


def build_forms() -> List[A64Form]:
    F: List[A64Form] = []

    # ------------------------------------------------------------------
    # Base integer, bit-manip, mul/div, CRC32, conditional select
    # ------------------------------------------------------------------
    for mnem, b32, b64 in [
        ("udiv", 0x1AC00800, 0x9AC00800), ("sdiv", 0x1AC00C00, 0x9AC00C00),
        ("lslv", 0x1AC02000, 0x9AC02000), ("lsrv", 0x1AC02400, 0x9AC02400),
        ("asrv", 0x1AC02800, 0x9AC02800), ("rorv", 0x1AC02C00, 0x9AC02C00),
        ("lsl", 0x1AC02000, 0x9AC02000), ("lsr", 0x1AC02400, 0x9AC02400),
        ("asr", 0x1AC02800, 0x9AC02800), ("ror", 0x1AC02C00, 0x9AC02C00),
        ("mul", 0x1B007C00, 0x9B007C00), ("mneg", 0x1B00FC00, 0x9B00FC00),
        ("add", 0x0B000000, 0x8B000000), ("adds", 0x2B000000, 0xAB000000),
        ("sub", 0x4B000000, 0xCB000000), ("subs", 0x6B000000, 0xEB000000),
        ("adc", 0x1A000000, 0x9A000000), ("adcs", 0x3A000000, 0xBA000000),
        ("sbc", 0x5A000000, 0xDA000000), ("sbcs", 0x7A000000, 0xFA000000),
        ("and", 0x0A000000, 0x8A000000), ("bic", 0x0A200000, 0x8A200000),
        ("orr", 0x2A000000, 0xAA000000), ("orn", 0x2A200000, 0xAA200000),
        ("eor", 0x4A000000, 0xCA000000), ("eon", 0x4A200000, 0xCA200000),
        ("ands", 0x6A000000, 0xEA000000), ("bics", 0x6A200000, 0xEA200000),
    ]:
        F.append(f(mnem, b32, [o("W", 0, 5), o("W", 5, 5), o("W", 16, 5)]))
        F.append(f(mnem, b64, [o("X", 0, 5), o("X", 5, 5), o("X", 16, 5)]))

    # 3-op wide mul / mul-high / madd / msub
    F.append(f("smulh", 0x9B407C00, [o("X", 0, 5), o("X", 5, 5), o("X", 16, 5)]))
    F.append(f("umulh", 0x9BC07C00, [o("X", 0, 5), o("X", 5, 5), o("X", 16, 5)]))
    F.append(f("smull", 0x9B207C00, [o("X", 0, 5), o("W", 5, 5), o("W", 16, 5)]))
    F.append(f("umull", 0x9BA07C00, [o("X", 0, 5), o("W", 5, 5), o("W", 16, 5)]))
    F.append(f("smnegl", 0x9B20FC00, [o("X", 0, 5), o("W", 5, 5), o("W", 16, 5)]))
    F.append(f("umnegl", 0x9BA0FC00, [o("X", 0, 5), o("W", 5, 5), o("W", 16, 5)]))
    for mnem, b32, b64 in [("madd", 0x1B000000, 0x9B000000), ("msub", 0x1B008000, 0x9B008000)]:
        F.append(f(mnem, b32, [o("W", 0, 5), o("W", 5, 5), o("W", 16, 5), o("W", 10, 5)]))
        F.append(f(mnem, b64, [o("X", 0, 5), o("X", 5, 5), o("X", 16, 5), o("X", 10, 5)]))
    for mnem, base in [("smaddl", 0x9B200000), ("smsubl", 0x9B208000), ("umaddl", 0x9BA00000), ("umsubl", 0x9BA08000)]:
        F.append(f(mnem, base, [o("X", 0, 5), o("W", 5, 5), o("W", 16, 5), o("X", 10, 5)]))

    # 1-src data processing: rbit, rev16, rev32, rev, clz, cls
    for mnem, b32, b64 in [
        ("rbit", 0x5AC00000, 0xDAC00000), ("rev16", 0x5AC00400, 0xDAC00400),
        ("rev", 0x5AC00800, 0xDAC00C00), ("clz", 0x5AC01000, 0xDAC01000),
        ("cls", 0x5AC01400, 0xDAC01400),
    ]:
        F.append(f(mnem, b32, [o("W", 0, 5), o("W", 5, 5)]))
        F.append(f(mnem, b64, [o("X", 0, 5), o("X", 5, 5)]))
    F.append(f("rev32", 0xDAC00800, [o("X", 0, 5), o("X", 5, 5)]))

    # Conditional select
    for mnem, b32, b64 in [
        ("csel", 0x1A800000, 0x9A800000), ("csinc", 0x1A800400, 0x9A800400),
        ("csinv", 0x5A800000, 0xDA800000), ("csneg", 0x5A800400, 0xDA800400),
    ]:
        F.append(f(mnem, b32, [o("W", 0, 5), o("W", 5, 5), o("W", 16, 5), o("Cond", 12, 4)]))
        F.append(f(mnem, b64, [o("X", 0, 5), o("X", 5, 5), o("X", 16, 5), o("Cond", 12, 4)]))
    F.append(f("cset", 0x1A9F07E0, [o("W", 0, 5), o("InvCond", 12, 4)]))
    F.append(f("cset", 0x9A9F07E0, [o("X", 0, 5), o("InvCond", 12, 4)]))
    F.append(f("csetm", 0x5A9F03E0, [o("W", 0, 5), o("InvCond", 12, 4)]))
    F.append(f("csetm", 0xDA9F03E0, [o("X", 0, 5), o("InvCond", 12, 4)]))

    # CRC32
    for mnem, opc, regk in [
        ("crc32b", 0x1AC04000, "W"), ("crc32h", 0x1AC04400, "W"),
        ("crc32w", 0x1AC04800, "W"), ("crc32x", 0x9AC04C00, "X"),
        ("crc32cb", 0x1AC05000, "W"), ("crc32ch", 0x1AC05400, "W"),
        ("crc32cw", 0x1AC05800, "W"), ("crc32cx", 0x9AC05C00, "X"),
    ]:
        F.append(f(mnem, opc, [o("W", 0, 5), o("W", 5, 5), o(regk, 16, 5)]))

    # ------------------------------------------------------------------
    # CSSC (Common Short Sequence Compression, ARMv8.9)
    # ------------------------------------------------------------------
    for mnem, b32, b64 in [
        ("smax", 0x1AC06000, 0x9AC06000), ("umax", 0x1AC06400, 0x9AC06400),
        ("smin", 0x1AC06800, 0x9AC06800), ("umin", 0x1AC06C00, 0x9AC06C00),
    ]:
        F.append(f(mnem, b32, [o("W", 0, 5), o("W", 5, 5), o("W", 16, 5)]))
        F.append(f(mnem, b64, [o("X", 0, 5), o("X", 5, 5), o("X", 16, 5)]))
    for mnem, b32, b64 in [
        ("abs", 0x5AC02000, 0xDAC02000), ("cnt", 0x5AC01C00, 0xDAC01C00),
        ("ctz", 0x5AC01800, 0xDAC01800),
    ]:
        F.append(f(mnem, b32, [o("W", 0, 5), o("W", 5, 5)]))
        F.append(f(mnem, b64, [o("X", 0, 5), o("X", 5, 5)]))
    for mnem, b32, b64 in [
        ("smax", 0x11C00000, 0x91C00000), ("smin", 0x11C80000, 0x91C80000),
    ]:
        F.append(f(mnem, b32, [o("W", 0, 5), o("W", 5, 5), o("SImm(8)", 10, 8)]))
        F.append(f(mnem, b64, [o("X", 0, 5), o("X", 5, 5), o("SImm(8)", 10, 8)]))
    for mnem, b32, b64 in [
        ("umax", 0x11C40000, 0x91C40000), ("umin", 0x11CC0000, 0x91CC0000),
    ]:
        F.append(f(mnem, b32, [o("W", 0, 5), o("W", 5, 5), o("UImm(8)", 10, 8)]))
        F.append(f(mnem, b64, [o("X", 0, 5), o("X", 5, 5), o("UImm(8)", 10, 8)]))

    # ------------------------------------------------------------------
    # LSE Atomics (ldadd/ldclr/ldeor/ldset/ldsmax/ldsmin/ldumax/ldumin/swp + st* + cas + casp)
    # ------------------------------------------------------------------
    lse_ops = [
        ("ldadd", 0), ("ldclr", 1), ("ldeor", 2), ("ldset", 3),
        ("ldsmax", 4), ("ldsmin", 5), ("ldumax", 6), ("ldumin", 7),
        ("swp", 8),
    ]
    for stem, opc in lse_ops:
        opc_bits = (0x8000 if opc == 8 else (opc << 12))
        for ord_s, ar in [("", 0), ("a", 2), ("l", 1), ("al", 3)]:
            ar_bits = ar << 22
            # 32-bit & 64-bit
            F.append(f(f"{stem}{ord_s}", 0xB8200000 | ar_bits | opc_bits, [o("W", 16, 5), o("W", 0, 5), o("MemBase", 5, 5)]))
            F.append(f(f"{stem}{ord_s}", 0xF8200000 | ar_bits | opc_bits, [o("X", 16, 5), o("X", 0, 5), o("MemBase", 5, 5)]))
            # Byte & halfword
            F.append(f(f"{stem}{ord_s}b", 0x38200000 | ar_bits | opc_bits, [o("W", 16, 5), o("W", 0, 5), o("MemBase", 5, 5)]))
            F.append(f(f"{stem}{ord_s}h", 0x78200000 | ar_bits | opc_bits, [o("W", 16, 5), o("W", 0, 5), o("MemBase", 5, 5)]))

    # Store-only LSE aliases (stadd/stclr/steor/stset/stsmax/stsmin/stumax/stumin with Rt=31)
    for stem, opc in lse_ops[:8]:
        st_stem = "st" + stem[2:]
        opc_bits = (opc << 12) | 31
        for ord_s, ar in [("", 0), ("l", 1)]:
            ar_bits = ar << 22
            F.append(f(f"{st_stem}{ord_s}", 0xB8200000 | ar_bits | opc_bits, [o("W", 16, 5), o("MemBase", 5, 5)]))
            F.append(f(f"{st_stem}{ord_s}", 0xF8200000 | ar_bits | opc_bits, [o("X", 16, 5), o("MemBase", 5, 5)]))
            F.append(f(f"{st_stem}{ord_s}b", 0x38200000 | ar_bits | opc_bits, [o("W", 16, 5), o("MemBase", 5, 5)]))
            F.append(f(f"{st_stem}{ord_s}h", 0x78200000 | ar_bits | opc_bits, [o("W", 16, 5), o("MemBase", 5, 5)]))

    # CAS / CASP
    for ord_s, lbit, o0bit in [("", 0, 0), ("a", 1, 0), ("l", 0, 1), ("al", 1, 1)]:
        ar = (lbit << 22) | (o0bit << 15)
        F.append(f(f"cas{ord_s}", 0x88A07C00 | ar, [o("W", 16, 5), o("W", 0, 5), o("MemBase", 5, 5)]))
        F.append(f(f"cas{ord_s}", 0xC8A07C00 | ar, [o("X", 16, 5), o("X", 0, 5), o("MemBase", 5, 5)]))
        F.append(f(f"cas{ord_s}b", 0x08A07C00 | ar, [o("W", 16, 5), o("W", 0, 5), o("MemBase", 5, 5)]))
        F.append(f(f"cas{ord_s}h", 0x48A07C00 | ar, [o("W", 16, 5), o("W", 0, 5), o("MemBase", 5, 5)]))
        F.append(f(f"casp{ord_s}", 0x08207C00 | ar,
                   [o("WEven", 16, 5), o("WNext"), o("WEven", 0, 5), o("WNext"), o("MemBase", 5, 5)],
                   flags=A64_PAIR_0_1 | A64_PAIR_2_3))
        F.append(f(f"casp{ord_s}", 0x48207C00 | ar,
                   [o("XEven", 16, 5), o("XNext"), o("XEven", 0, 5), o("XNext"), o("MemBase", 5, 5)],
                   flags=A64_PAIR_0_1 | A64_PAIR_2_3))

    # LSE2 / RCPC / Load-Acquire / Store-Release / Exclusive
    for mnem, base, rk in [
        ("ldaprb", 0x38BFC000, "W"), ("ldaprh", 0x78BFC000, "W"),
        ("ldapr", 0xB8BFC000, "W"), ("ldapr", 0xF8BFC000, "X"),
        ("ldarb", 0x08DFFC00, "W"), ("ldarh", 0x48DFFC00, "W"),
        ("ldar", 0x88DFFC00, "W"), ("ldar", 0xC8DFFC00, "X"),
        ("stlrb", 0x089FFC00, "W"), ("stlrh", 0x489FFC00, "W"),
        ("stlr", 0x889FFC00, "W"), ("stlr", 0xC89FFC00, "X"),
        ("ldxrb", 0x085F7C00, "W"), ("ldxrh", 0x485F7C00, "W"),
        ("ldxr", 0x885F7C00, "W"), ("ldxr", 0xC85F7C00, "X"),
        ("ldaxrb", 0x085FFC00, "W"), ("ldaxrh", 0x485FFC00, "W"),
        ("ldaxr", 0x885FFC00, "W"), ("ldaxr", 0xC85FFC00, "X"),
    ]:
        F.append(f(mnem, base, [o(rk, 0, 5), o("MemBase", 5, 5)]))

    for mnem, base, rk in [
        ("stxrb", 0x08007C00, "W"), ("stxrh", 0x48007C00, "W"),
        ("stxr", 0x88007C00, "W"), ("stxr", 0xC8007C00, "X"),
        ("stlxrb", 0x0800FC00, "W"), ("stlxrh", 0x4800FC00, "W"),
        ("stlxr", 0x8800FC00, "W"), ("stlxr", 0xC800FC00, "X"),
    ]:
        F.append(f(mnem, base, [o("W", 16, 5), o(rk, 0, 5), o("MemBase", 5, 5)]))

    # Exclusive pair (ldxp/ldaxp/stxp/stlxp)
    F.append(f("ldxp", 0x887F0000, [o("W", 0, 5), o("W", 10, 5), o("MemBase", 5, 5)]))
    F.append(f("ldxp", 0xC87F0000, [o("X", 0, 5), o("X", 10, 5), o("MemBase", 5, 5)]))
    F.append(f("ldaxp", 0x887F8000, [o("W", 0, 5), o("W", 10, 5), o("MemBase", 5, 5)]))
    F.append(f("ldaxp", 0xC87F8000, [o("X", 0, 5), o("X", 10, 5), o("MemBase", 5, 5)]))
    F.append(f("stxp", 0x88200000, [o("W", 16, 5), o("W", 0, 5), o("W", 10, 5), o("MemBase", 5, 5)]))
    F.append(f("stxp", 0xC8200000, [o("W", 16, 5), o("X", 0, 5), o("X", 10, 5), o("MemBase", 5, 5)]))
    F.append(f("stlxp", 0x88208000, [o("W", 16, 5), o("W", 0, 5), o("W", 10, 5), o("MemBase", 5, 5)]))
    F.append(f("stlxp", 0xC8208000, [o("W", 16, 5), o("X", 0, 5), o("X", 10, 5), o("MemBase", 5, 5)]))

    # LSE128 (ldclrp, ldsetp, swpp)
    for stem, base in [("ldclrp", 0x19201000), ("ldsetp", 0x19203000), ("swpp", 0x19208000)]:
        for ord_s, ar in [("", 0), ("a", 2), ("l", 1), ("al", 3)]:
            F.append(f(f"{stem}{ord_s}", base | (ar << 22), [o("X", 0, 5), o("X", 16, 5), o("MemBase", 5, 5)]))

    # ------------------------------------------------------------------
    # PAC (Pointer Authentication) & BTI
    # ------------------------------------------------------------------
    for mnem, opc in [
        ("pacia", 0xDAC10000), ("pacib", 0xDAC10400),
        ("pacda", 0xDAC10800), ("pacdb", 0xDAC10C00),
        ("autia", 0xDAC11000), ("autib", 0xDAC11400),
        ("autda", 0xDAC11800), ("autdb", 0xDAC11C00),
    ]:
        F.append(f(mnem, opc, [o("X", 0, 5), o("Xsp", 5, 5)]))
    for mnem, opc in [
        ("paciza", 0xDAC123E0), ("pacizb", 0xDAC127E0),
        ("pacdza", 0xDAC12BE0), ("pacdzb", 0xDAC12FE0),
        ("autiza", 0xDAC133E0), ("autizb", 0xDAC137E0),
        ("autdza", 0xDAC13BE0), ("autdzb", 0xDAC13FE0),
        ("xpaci", 0xDAC143E0), ("xpacd", 0xDAC147E0),
    ]:
        F.append(f(mnem, opc, [o("X", 0, 5)]))
    F.append(f("pacga", 0x9AC03000, [o("X", 0, 5), o("X", 5, 5), o("Xsp", 16, 5)]))

    # PAC hint-space & BTI
    for mnem, word in [
        ("pacia1716", 0xD503211F), ("pacib1716", 0xD503215F),
        ("autia1716", 0xD503219F), ("autib1716", 0xD50321DF),
        ("paciaz", 0xD503231F), ("paciasp", 0xD503233F),
        ("pacibz", 0xD503235F), ("pacibsp", 0xD503237F),
        ("autiaz", 0xD503239F), ("autiasp", 0xD50323BF),
        ("autibz", 0xD50323DF), ("autibsp", 0xD50323FF),
        ("xpaclri", 0xD50320FF),
    ]:
        F.append(f(mnem, word, []))
    F.append(f("bti", 0xD503241F, []))
    F.append(f("bti", 0xD503241F, [o("BtiTarget", 6, 2)]))

    # ------------------------------------------------------------------
    # MTE (Memory Tagging Extension)
    # ------------------------------------------------------------------
    F.append(f("irg", 0x9AC01000, [o("Xsp", 0, 5), o("Xsp", 5, 5), o("X", 16, 5)]))
    F.append(f("irg", 0x9ADF1000, [o("Xsp", 0, 5), o("Xsp", 5, 5)]))
    F.append(f("gmi", 0x9AC01400, [o("X", 0, 5), o("Xsp", 5, 5), o("X", 16, 5)]))
    F.append(f("subp", 0x9AC00000, [o("X", 0, 5), o("Xsp", 5, 5), o("Xsp", 16, 5)]))
    F.append(f("subps", 0xBAC00000, [o("X", 0, 5), o("Xsp", 5, 5), o("Xsp", 16, 5)]))
    F.append(f("cmpp", 0xBAC0001F, [o("Xsp", 5, 5), o("Xsp", 16, 5)]))
    F.append(f("addg", 0x91800000, [o("Xsp", 0, 5), o("Xsp", 5, 5), o("UImmShift(6, 4)", 16, 6), o("UImm(4)", 10, 4)]))
    F.append(f("subg", 0xD1800000, [o("Xsp", 0, 5), o("Xsp", 5, 5), o("UImmShift(6, 4)", 16, 6), o("UImm(4)", 10, 4)]))
    for mnem, base in [
        ("stg", 0xD9200800), ("stzg", 0xD9600800),
        ("st2g", 0xD9A00800), ("stz2g", 0xD9E00800),
        ("ldg", 0xD9600000),
    ]:
        F.append(f(mnem, base, [o("X", 0, 5), o("MemBase", 5, 5)]))
        F.append(f(mnem, base, [o("X", 0, 5), o("MemBaseSimm9Sh4")]))

    # ------------------------------------------------------------------
    # MOPS (Memory Operations: cpyp/cpym/cpye, cpyfp/cpyfm/cpyfe, setp/setm/sete, setgp/setgm/setge)
    # ------------------------------------------------------------------
    for mnem, base in [
        ("cpyfp", 0x19000400), ("cpyfm", 0x19400400), ("cpyfe", 0x19800400),
        ("cpyp", 0x1D000400), ("cpym", 0x1D400400), ("cpye", 0x1D800400),
        ("cpyfprt", 0x19002400), ("cpyfmrt", 0x19402400), ("cpyfert", 0x19802400),
    ]:
        F.append(f(mnem, base, [o("MemBaseBang", 0, 5), o("MemBaseBang", 16, 5), o("XBang", 5, 5)]))
    for mnem, base in [
        ("setp", 0x19C00400), ("setm", 0x19C04400), ("sete", 0x19C08400),
        ("setgp", 0x1DC00400), ("setgm", 0x1DC04400), ("setge", 0x1DC08400),
    ]:
        F.append(f(mnem, base, [o("MemBaseBang", 0, 5), o("XBang", 5, 5), o("X", 16, 5)]))

    # ------------------------------------------------------------------
    # FLAGM / FLAGM2
    # ------------------------------------------------------------------
    F.append(f("cfinv", 0xD500401F, []))
    F.append(f("axflag", 0xD500405F, []))
    F.append(f("xaflag", 0xD500403F, []))
    F.append(f("setf8", 0x3A00080D, [o("W", 5, 5)]))
    F.append(f("setf16", 0x3A00480D, [o("W", 5, 5)]))
    F.append(f("rmif", 0xBA000400, [o("X", 5, 5), o("UImm(6)", 15, 6), o("UImm(4)", 0, 4)]))

    # ------------------------------------------------------------------
    # Barriers, hints, exceptions, system instructions & sysregs (incl. RNG)
    # ------------------------------------------------------------------
    for mnem, word in [
        ("nop", 0xD503201F), ("yield", 0xD503203F), ("wfe", 0xD503205F),
        ("wfi", 0xD503207F), ("sev", 0xD503209F), ("sevl", 0xD50320BF),
        ("esb", 0xD503221F), ("csdb", 0xD503229F),
        ("ssbb", 0xD503309F), ("pssbb", 0xD503349F), ("sb", 0xD50330FF),
        ("isb", 0xD5033FDF), ("clrex", 0xD5033F5F),
        ("eret", 0xD69F03E0), ("eretaa", 0xD69F0BFF), ("eretab", 0xD69F0FFF),
        ("drps", 0xD6BF03E0),
    ]:
        F.append(f(mnem, word, []))

    F.append(f("psb", 0xD503223F, [o("CsyncToken")]))
    F.append(f("dmb", 0xD50330BF, [o("BarrierOpt", 8, 4)]))
    F.append(f("dsb", 0xD503309F, [o("BarrierOpt", 8, 4)]))
    F.append(f("isb", 0xD50330DF, [o("IsbOpt", 8, 4)]))
    F.append(f("clrex", 0xD503305F, [o("UImm(4)", 8, 4)]))
    F.append(f("svc", 0xD4000001, [o("UImm(16)", 5, 16)]))
    F.append(f("hvc", 0xD4000002, [o("UImm(16)", 5, 16)]))
    F.append(f("smc", 0xD4000003, [o("UImm(16)", 5, 16)]))
    F.append(f("brk", 0xD4200000, [o("UImm(16)", 5, 16)]))
    F.append(f("hlt", 0xD4400000, [o("UImm(16)", 5, 16)]))
    F.append(f("udf", 0x00000000, [o("UImm(16)", 0, 16)]))
    F.append(f("mrs", 0xD5200000, [o("X", 0, 5), o("SysReg", 5, 16)]))
    F.append(f("msr", 0xD5000000, [o("SysRegRw", 5, 16), o("X", 0, 5)]))

    return F
