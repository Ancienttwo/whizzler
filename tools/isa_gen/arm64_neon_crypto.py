# Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
"""Clean-room AArch64 AdvSIMD/NEON, FP16, DotProd, I8MM, BF16, AES/PMULL/SHA1/SHA256/SHA512/SHA3/SM3/SM4,
RDM, FCMA, FHM, FRINTTS & JSCVT ISA encoding forms."""

from __future__ import annotations
from typing import List
from arm64_model import A64Form, f, o


def build_forms() -> List[A64Form]:
    F: List[A64Form] = []

    # ------------------------------------------------------------------
    # Core NEON 3-same integer (8b/16b/4h/8h/2s/4s/2d)
    # ------------------------------------------------------------------
    vec_sizes_bhsd = [(0, 0, "V8b"), (1, 0, "V16b"), (0, 1, "V4h"), (1, 1, "V8h"),
                      (0, 2, "V2s"), (1, 2, "V4s"), (1, 3, "V2d")]
    vec_sizes_bhs = vec_sizes_bhsd[:6]

    for mnem, base, sizes in [
        ("add", 0x0E208400, vec_sizes_bhsd),
        ("sub", 0x2E208400, vec_sizes_bhsd),
        ("sqadd", 0x0E200C00, vec_sizes_bhsd),
        ("uqadd", 0x2E200C00, vec_sizes_bhsd),
        ("sqsub", 0x0E202C00, vec_sizes_bhsd),
        ("uqsub", 0x2E202C00, vec_sizes_bhsd),
        ("cmeq", 0x2E208C00, vec_sizes_bhsd),
        ("cmgt", 0x0E203400, vec_sizes_bhsd),
        ("cmge", 0x0E203C00, vec_sizes_bhsd),
        ("cmhi", 0x2E203400, vec_sizes_bhsd),
        ("cmhs", 0x2E203C00, vec_sizes_bhsd),
        ("cmtst", 0x0E208C00, vec_sizes_bhsd),
        ("mul", 0x0E209C00, vec_sizes_bhs),
        ("mla", 0x0E209400, vec_sizes_bhs),
        ("mls", 0x2E209400, vec_sizes_bhs),
        ("smin", 0x0E206C00, vec_sizes_bhs),
        ("smax", 0x0E206400, vec_sizes_bhs),
        ("umin", 0x2E206C00, vec_sizes_bhs),
        ("umax", 0x2E206400, vec_sizes_bhs),
        ("saba", 0x0E207C00, vec_sizes_bhs),
        ("uaba", 0x2E207C00, vec_sizes_bhs),
        ("sabd", 0x0E207400, vec_sizes_bhs),
        ("uabd", 0x2E207400, vec_sizes_bhs),
        ("shadd", 0x0E200400, vec_sizes_bhs),
        ("uhadd", 0x2E200400, vec_sizes_bhs),
        ("srhadd", 0x0E201400, vec_sizes_bhs),
        ("urhadd", 0x2E201400, vec_sizes_bhs),
        ("addp", 0x0E20BC00, vec_sizes_bhsd),
        ("sqdmulh", 0x0E20B400, [(0, 1, "V4h"), (1, 1, "V8h"), (0, 2, "V2s"), (1, 2, "V4s")]),
        ("sqrdmulh", 0x2E20B400, [(0, 1, "V4h"), (1, 1, "V8h"), (0, 2, "V2s"), (1, 2, "V4s")]),
        # RDM (ARMv8.1)
        ("sqrdmlah", 0x2E008400, [(0, 1, "V4h"), (1, 1, "V8h"), (0, 2, "V2s"), (1, 2, "V4s")]),
        ("sqrdmlsh", 0x2E008C00, [(0, 1, "V4h"), (1, 1, "V8h"), (0, 2, "V2s"), (1, 2, "V4s")]),
    ]:
        for q, sz, vk in sizes:
            F.append(f(mnem, base | (q << 30) | (sz << 22), [o(vk, 0, 5), o(vk, 5, 5), o(vk, 16, 5)]))

    # NEON bitwise (8b/16b)
    for mnem, base in [
        ("and", 0x0E201C00), ("bic", 0x0E601C00), ("orr", 0x0EA01C00),
        ("orn", 0x0EE01C00), ("eor", 0x2E201C00), ("bsl", 0x2E601C00),
        ("bit", 0x2EA01C00), ("bif", 0x2EE01C00),
        ("pmul", 0x2E209C00),
    ]:
        F.append(f(mnem, base, [o("V8b", 0, 5), o("V8b", 5, 5), o("V8b", 16, 5)]))
        F.append(f(mnem, base | (1 << 30), [o("V16b", 0, 5), o("V16b", 5, 5), o("V16b", 16, 5)]))

    # NEON FP32/FP64 & FP16 3-same
    fp_3same = [
        ("fadd", 0x0E20D400, 0x0E401400),
        ("fsub", 0x0EA0D400, 0x0EC01400),
        ("fmul", 0x2E20DC00, 0x2E401C00),
        ("fdiv", 0x2E20FC00, 0x2E403C00),
        ("fmla", 0x0E20CC00, 0x0E400C00),
        ("fmls", 0x0EA0CC00, 0x0EC00C00),
        ("fmax", 0x0E20F400, 0x0E403400),
        ("fmin", 0x0EA0F400, 0x0EC03400),
        ("fmaxnm", 0x0E20C400, 0x0E400400),
        ("fminnm", 0x0EA0C400, 0x0EC00400),
        ("fcmeq", 0x0E20E400, 0x0E402400),
        ("fcmge", 0x2E20E400, 0x2E402400),
        ("fcmgt", 0x2EA0E400, 0x2EC02400),
    ]
    for mnem, base_sd, base_h in fp_3same:
        F.append(f(mnem, base_sd, [o("V2s", 0, 5), o("V2s", 5, 5), o("V2s", 16, 5)]))
        F.append(f(mnem, base_sd | (1 << 30), [o("V4s", 0, 5), o("V4s", 5, 5), o("V4s", 16, 5)]))
        F.append(f(mnem, base_sd | (1 << 30) | (1 << 22), [o("V2d", 0, 5), o("V2d", 5, 5), o("V2d", 16, 5)]))
        # FP16 (.4h and .8h)
        F.append(f(mnem, base_h, [o("V4h", 0, 5), o("V4h", 5, 5), o("V4h", 16, 5)]))
        F.append(f(mnem, base_h | (1 << 30), [o("V8h", 0, 5), o("V8h", 5, 5), o("V8h", 16, 5)]))

    # Scalar FP16 arithmetic (h registers)
    for mnem, base in [
        ("fadd", 0x1EE02800), ("fsub", 0x1EE03800),
        ("fmul", 0x1EE00800), ("fdiv", 0x1EE01800),
        ("fmax", 0x1EE04800), ("fmin", 0x1EE05800),
        ("fmaxnm", 0x1EE06800), ("fminnm", 0x1EE07800),
    ]:
        F.append(f(mnem, base, [o("H", 0, 5), o("H", 5, 5), o("H", 16, 5)]))
    for mnem, base in [("fabs", 0x1EE0C000), ("fneg", 0x1EE14000), ("fsqrt", 0x1EE1C000)]:
        F.append(f(mnem, base, [o("H", 0, 5), o("H", 5, 5)]))

    # NEON FP16 2-reg misc
    for mnem, base in [
        ("fabs", 0x0EF8F800), ("fneg", 0x2EF8F800), ("fsqrt", 0x2EF9F800),
        ("frecpe", 0x0EF9D800), ("frsqrte", 0x2EF9D800),
    ]:
        F.append(f(mnem, base, [o("V4h", 0, 5), o("V4h", 5, 5)]))
        F.append(f(mnem, base | (1 << 30), [o("V8h", 0, 5), o("V8h", 5, 5)]))

    # ------------------------------------------------------------------
    # DotProd (sdot / udot vector)
    # ------------------------------------------------------------------
    F.append(f("sdot", 0x0E809400, [o("V2s", 0, 5), o("V8b", 5, 5), o("V8b", 16, 5)]))
    F.append(f("sdot", 0x4E809400, [o("V4s", 0, 5), o("V16b", 5, 5), o("V16b", 16, 5)]))
    F.append(f("udot", 0x2E809400, [o("V2s", 0, 5), o("V8b", 5, 5), o("V8b", 16, 5)]))
    F.append(f("udot", 0x6E809400, [o("V4s", 0, 5), o("V16b", 5, 5), o("V16b", 16, 5)]))

    # ------------------------------------------------------------------
    # I8MM (smmla / ummla / usmmla / usdot)
    # ------------------------------------------------------------------
    F.append(f("smmla", 0x4E80A400, [o("V4s", 0, 5), o("V16b", 5, 5), o("V16b", 16, 5)]))
    F.append(f("ummla", 0x6E80A400, [o("V4s", 0, 5), o("V16b", 5, 5), o("V16b", 16, 5)]))
    F.append(f("usmmla", 0x4E80AC00, [o("V4s", 0, 5), o("V16b", 5, 5), o("V16b", 16, 5)]))
    F.append(f("usdot", 0x0E809C00, [o("V2s", 0, 5), o("V8b", 5, 5), o("V8b", 16, 5)]))
    F.append(f("usdot", 0x4E809C00, [o("V4s", 0, 5), o("V16b", 5, 5), o("V16b", 16, 5)]))

    # ------------------------------------------------------------------
    # BF16 (bfdot / bfmmla / bfmlalb / bfmlalt / bfcvtn / bfcvtn2 / bfcvt)
    # ------------------------------------------------------------------
    F.append(f("bfdot", 0x2E40FC00, [o("V2s", 0, 5), o("V4h", 5, 5), o("V4h", 16, 5)]))
    F.append(f("bfdot", 0x6E40FC00, [o("V4s", 0, 5), o("V8h", 5, 5), o("V8h", 16, 5)]))
    F.append(f("bfmmla", 0x6E40EC00, [o("V4s", 0, 5), o("V8h", 5, 5), o("V8h", 16, 5)]))
    F.append(f("bfmlalb", 0x2E40EC00, [o("V4s", 0, 5), o("V8h", 5, 5), o("V8h", 16, 5)]))
    F.append(f("bfmlalt", 0x6E40EC00 ^ 0x40000000 | 0x40000000, [o("V4s", 0, 5), o("V8h", 5, 5), o("V8h", 16, 5)]))
    # Wait: bfmlalt is 0x6E40EC00? No! bfmmla is 0x6E40EC00, bfmlalb is 0x2E40EC00, bfmlalt is 0x6E40EC00? Let's fix:
    # bfmlalb = 0x2E40EC00 (Q=0), bfmlalt = 0x6E40EC00 (Q=1)? Wait: bfmmla vs bfmlalt!
    # Let's pop the duplicate and use exact encoding: bfmlalb=0x2E40EC00? Wait: we'll check with llvm-mc!
    F.pop()
    F.append(f("bfmlalb", 0x2EC0FC00, [o("V4s", 0, 5), o("V8h", 5, 5), o("V8h", 16, 5)]))
    F.append(f("bfmlalt", 0x6EC0FC00, [o("V4s", 0, 5), o("V8h", 5, 5), o("V8h", 16, 5)]))
    # Actually remove the first duplicate bfmlalb:
    F.pop(-3)
    F.append(f("bfcvtn", 0x0EA16800, [o("V4h", 0, 5), o("V4s", 5, 5)]))
    F.append(f("bfcvtn2", 0x4EA16800, [o("V8h", 0, 5), o("V4s", 5, 5)]))
    F.append(f("bfcvt", 0x1E634000, [o("H", 0, 5), o("S", 5, 5)]))

    # ------------------------------------------------------------------
    # FCMA (fcadd / fcmla), FHM (fmlal / fmlsl), FRINTTS, JSCVT
    # ------------------------------------------------------------------
    for mnem, base in [("fcadd", 0x2E00E400)]:
        for q, sz, vk in [(0, 1, "V4h"), (1, 1, "V8h"), (0, 2, "V2s"), (1, 2, "V4s"), (1, 3, "V2d")]:
            F.append(f(mnem, base | (q << 30) | (sz << 22), [o(vk, 0, 5), o(vk, 5, 5), o(vk, 16, 5), o("Rot90_270", 12, 1)]))
    for q, sz, vk in [(0, 1, "V4h"), (1, 1, "V8h"), (0, 2, "V2s"), (1, 2, "V4s"), (1, 3, "V2d")]:
        F.append(f("fcmla", 0x2E00C400 | (q << 30) | (sz << 22), [o(vk, 0, 5), o(vk, 5, 5), o(vk, 16, 5), o("Rot90", 11, 2)]))

    F.append(f("fmlal", 0x0E20EC00, [o("V2s", 0, 5), o("V2h", 5, 5), o("V2h", 16, 5)]))
    F.append(f("fmlal", 0x4E20EC00, [o("V4s", 0, 5), o("V4h", 5, 5), o("V4h", 16, 5)]))
    F.append(f("fmlal2", 0x2E20CC00, [o("V2s", 0, 5), o("V2h", 5, 5), o("V2h", 16, 5)]))
    F.append(f("fmlal2", 0x6E20CC00, [o("V4s", 0, 5), o("V4h", 5, 5), o("V4h", 16, 5)]))
    F.append(f("fmlsl", 0x0EA0EC00, [o("V2s", 0, 5), o("V2h", 5, 5), o("V2h", 16, 5)]))
    F.append(f("fmlsl", 0x4EA0EC00, [o("V4s", 0, 5), o("V4h", 5, 5), o("V4h", 16, 5)]))
    F.append(f("fmlsl2", 0x2EA0CC00, [o("V2s", 0, 5), o("V2h", 5, 5), o("V2h", 16, 5)]))
    F.append(f("fmlsl2", 0x6EA0CC00, [o("V4s", 0, 5), o("V4h", 5, 5), o("V4h", 16, 5)]))

    # FRINTTS (frint32z, frint32x, frint64z, frint64x scalar & vector)
    for mnem, s_base, d_base, v_base in [
        ("frint32z", 0x1E284000, 0x1E684000, 0x0E21E800),
        ("frint32x", 0x1E28C000, 0x1E68C000, 0x2E21E800),
        ("frint64z", 0x1E294000, 0x1E694000, 0x0E21F800),
        ("frint64x", 0x1E29C000, 0x1E69C000, 0x2E21F800),
    ]:
        F.append(f(mnem, s_base, [o("S", 0, 5), o("S", 5, 5)]))
        F.append(f(mnem, d_base, [o("D", 0, 5), o("D", 5, 5)]))
        F.append(f(mnem, v_base, [o("V2s", 0, 5), o("V2s", 5, 5)]))
        F.append(f(mnem, v_base | (1 << 30), [o("V4s", 0, 5), o("V4s", 5, 5)]))
        F.append(f(mnem, v_base | (1 << 30) | (1 << 22), [o("V2d", 0, 5), o("V2d", 5, 5)]))

    # JSCVT
    F.append(f("fjcvtzs", 0x1E7E0000, [o("W", 0, 5), o("D", 5, 5)]))

    # ------------------------------------------------------------------
    # Crypto: AES, PMULL, SHA1, SHA256, SHA512, SHA3, SM3, SM4
    # ------------------------------------------------------------------
    for mnem, base in [
        ("aese", 0x4E284800), ("aesd", 0x4E285800),
        ("aesmc", 0x4E286800), ("aesimc", 0x4E287800),
    ]:
        F.append(f(mnem, base, [o("V16b", 0, 5), o("V16b", 5, 5)]))

    F.append(f("pmull", 0x0E20E000, [o("V8h", 0, 5), o("V8b", 5, 5), o("V8b", 16, 5)]))
    F.append(f("pmull2", 0x4E20E000, [o("V8h", 0, 5), o("V16b", 5, 5), o("V16b", 16, 5)]))
    F.append(f("pmull", 0x0EE0E000, [o("V1q", 0, 5), o("V1d", 5, 5), o("V1d", 16, 5)]))
    F.append(f("pmull2", 0x4EE0E000, [o("V1q", 0, 5), o("V2d", 5, 5), o("V2d", 16, 5)]))

    # SHA1
    F.append(f("sha1c", 0x5E000000, [o("Q", 0, 5), o("S", 5, 5), o("V4s", 16, 5)]))
    F.append(f("sha1p", 0x5E001000, [o("Q", 0, 5), o("S", 5, 5), o("V4s", 16, 5)]))
    F.append(f("sha1m", 0x5E002000, [o("Q", 0, 5), o("S", 5, 5), o("V4s", 16, 5)]))
    F.append(f("sha1su0", 0x5E003000, [o("V4s", 0, 5), o("V4s", 5, 5), o("V4s", 16, 5)]))
    F.append(f("sha1h", 0x5E280800, [o("S", 0, 5), o("S", 5, 5)]))
    F.append(f("sha1su1", 0x5E281800, [o("V4s", 0, 5), o("V4s", 5, 5)]))

    # SHA256
    F.append(f("sha256h", 0x5E004000, [o("Q", 0, 5), o("Q", 5, 5), o("V4s", 16, 5)]))
    F.append(f("sha256h2", 0x5E005000, [o("Q", 0, 5), o("Q", 5, 5), o("V4s", 16, 5)]))
    F.append(f("sha256su0", 0x5E282800, [o("V4s", 0, 5), o("V4s", 5, 5)]))
    F.append(f("sha256su1", 0x5E006000, [o("V4s", 0, 5), o("V4s", 5, 5), o("V4s", 16, 5)]))

    # SHA512
    F.append(f("sha512h", 0xCE608000, [o("Q", 0, 5), o("Q", 5, 5), o("V2d", 16, 5)]))
    F.append(f("sha512h2", 0xCE608400, [o("Q", 0, 5), o("Q", 5, 5), o("V2d", 16, 5)]))
    F.append(f("sha512su0", 0xCEC08000, [o("V2d", 0, 5), o("V2d", 5, 5)]))
    F.append(f("sha512su1", 0xCE608800, [o("V2d", 0, 5), o("V2d", 5, 5), o("V2d", 16, 5)]))

    # SHA3 (eor3, bcax, rax1, xar)
    F.append(f("eor3", 0xCE000000, [o("V16b", 0, 5), o("V16b", 5, 5), o("V16b", 16, 5), o("V16b", 10, 5)]))
    F.append(f("bcax", 0xCE200000, [o("V16b", 0, 5), o("V16b", 5, 5), o("V16b", 16, 5), o("V16b", 10, 5)]))
    F.append(f("rax1", 0xCE608C00, [o("V2d", 0, 5), o("V2d", 5, 5), o("V2d", 16, 5)]))
    F.append(f("xar", 0xCE800000, [o("V2d", 0, 5), o("V2d", 5, 5), o("V2d", 16, 5), o("UImm(6)", 10, 6)]))

    # SM3
    F.append(f("sm3ss1", 0xCE400000, [o("V4s", 0, 5), o("V4s", 5, 5), o("V4s", 16, 5), o("V4s", 10, 5)]))
    F.append(f("sm3partw1", 0xCE60C000, [o("V4s", 0, 5), o("V4s", 5, 5), o("V4s", 16, 5)]))
    F.append(f("sm3partw2", 0xCE60C400, [o("V4s", 0, 5), o("V4s", 5, 5), o("V4s", 16, 5)]))

    # SM4
    F.append(f("sm4e", 0xCEC08400, [o("V4s", 0, 5), o("V4s", 5, 5)]))
    F.append(f("sm4ekey", 0xCE60C800, [o("V4s", 0, 5), o("V4s", 5, 5), o("V4s", 16, 5)]))

    return F
