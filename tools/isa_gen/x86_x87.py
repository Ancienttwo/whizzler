# Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
"""Clean-room x86-64 x87 FPU ISA encoding forms."""

from __future__ import annotations
from typing import List
from x86_model import X86Form, legacy, op


def build_forms() -> List[X86Form]:
    F: List[X86Form] = []

    # 0-operand x87 instructions
    zero_x87 = [
        ("fchs", 0xD9, 0xE0), ("fabs", 0xD9, 0xE1), ("ftst", 0xD9, 0xE4),
        ("fxam", 0xD9, 0xE5), ("fld1", 0xD9, 0xE8), ("fldl2t", 0xD9, 0xE9),
        ("fldl2e", 0xD9, 0xEA), ("fldpi", 0xD9, 0xEB), ("fldlg2", 0xD9, 0xEC),
        ("fldln2", 0xD9, 0xED), ("fldz", 0xD9, 0xEE), ("f2xm1", 0xD9, 0xF0),
        ("fyl2x", 0xD9, 0xF1), ("fptan", 0xD9, 0xF2), ("fpatan", 0xD9, 0xF3),
        ("fxtract", 0xD9, 0xF4), ("fprem1", 0xD9, 0xF5), ("fdecstp", 0xD9, 0xF6),
        ("fincstp", 0xD9, 0xF7), ("fprem", 0xD9, 0xF8), ("fyl2xp1", 0xD9, 0xF9),
        ("fsqrt", 0xD9, 0xFA), ("fsincos", 0xD9, 0xFB), ("frndint", 0xD9, 0xFC),
        ("fscale", 0xD9, 0xFD), ("fsin", 0xD9, 0xFE), ("fcos", 0xD9, 0xFF),
        ("fnop", 0xD9, 0xD0),
        ("fnclex", 0xDB, 0xE2), ("fninit", 0xDB, 0xE3),
        ("fcompp", 0xDE, 0xD9), ("fucompp", 0xDA, 0xE9),
        # 0-operand register-stack aliases (default st(1))
        ("fxch", 0xD9, 0xC9), ("fcom", 0xD8, 0xD1), ("fcomp", 0xD8, 0xD9),
        ("fucom", 0xDD, 0xE1), ("fucomp", 0xDD, 0xE9),
        ("faddp", 0xDE, 0xC1), ("fmulp", 0xDE, 0xC9),
        ("fsubp", 0xDE, 0xE9), ("fsubrp", 0xDE, 0xE1),
        ("fdivp", 0xDE, 0xF9), ("fdivrp", 0xDE, 0xF1),
    ]
    for mnem, opc, b2 in zero_x87:
        F.append(legacy(mnem, "Legacy1", opc, ("Fixed", b2), []))

    # fwait / wait (9B)
    F.append(legacy("fwait", "Legacy1", 0x9B, ("None",), []))
    F.append(legacy("wait", "Legacy1", 0x9B, ("None",), []))

    # Memory loads / stores / integer loads / stores
    F.append(legacy("fld", "Legacy1", 0xD9, ("Ext", 0), [op("M32", "Rm")]))
    F.append(legacy("fld", "Legacy1", 0xDD, ("Ext", 0), [op("M64", "Rm")]))
    F.append(legacy("fld", "Legacy1", 0xDB, ("Ext", 5), [op("M80", "Rm")]))
    F.append(legacy("fld", "Legacy1", 0xD9, ("Ext", 0), [op("St", "Rm")]))  # D9 C0+i

    F.append(legacy("fst", "Legacy1", 0xD9, ("Ext", 2), [op("M32", "Rm")]))
    F.append(legacy("fst", "Legacy1", 0xDD, ("Ext", 2), [op("M64", "Rm")]))
    F.append(legacy("fst", "Legacy1", 0xDD, ("Ext", 2), [op("St", "Rm")]))  # DD D0+i

    F.append(legacy("fstp", "Legacy1", 0xD9, ("Ext", 3), [op("M32", "Rm")]))
    F.append(legacy("fstp", "Legacy1", 0xDD, ("Ext", 3), [op("M64", "Rm")]))
    F.append(legacy("fstp", "Legacy1", 0xDB, ("Ext", 7), [op("M80", "Rm")]))
    F.append(legacy("fstp", "Legacy1", 0xDD, ("Ext", 3), [op("St", "Rm")]))  # DD D8+i

    F.append(legacy("fild", "Legacy1", 0xDF, ("Ext", 0), [op("M16", "Rm")]))
    F.append(legacy("fild", "Legacy1", 0xDB, ("Ext", 0), [op("M32", "Rm")]))
    F.append(legacy("fild", "Legacy1", 0xDF, ("Ext", 5), [op("M64", "Rm")]))

    F.append(legacy("fist", "Legacy1", 0xDF, ("Ext", 2), [op("M16", "Rm")]))
    F.append(legacy("fist", "Legacy1", 0xDB, ("Ext", 2), [op("M32", "Rm")]))

    F.append(legacy("fistp", "Legacy1", 0xDF, ("Ext", 3), [op("M16", "Rm")]))
    F.append(legacy("fistp", "Legacy1", 0xDB, ("Ext", 3), [op("M32", "Rm")]))
    F.append(legacy("fistp", "Legacy1", 0xDF, ("Ext", 7), [op("M64", "Rm")]))

    F.append(legacy("fisttp", "Legacy1", 0xDF, ("Ext", 1), [op("M16", "Rm")]))
    F.append(legacy("fisttp", "Legacy1", 0xDB, ("Ext", 1), [op("M32", "Rm")]))
    F.append(legacy("fisttp", "Legacy1", 0xDD, ("Ext", 1), [op("M64", "Rm")]))

    # Control / status word
    F.append(legacy("fldcw", "Legacy1", 0xD9, ("Ext", 5), [op("M16", "Rm")]))
    F.append(legacy("fnstcw", "Legacy1", 0xD9, ("Ext", 7), [op("M16", "Rm")]))
    F.append(legacy("fnstsw", "Legacy1", 0xDD, ("Ext", 7), [op("M16", "Rm")]))
    F.append(legacy("fnstsw", "Legacy1", 0xDF, ("Fixed", 0xE0), [op("Ax", "Implicit")]))

    # Arithmetic (mem32 / mem64 / st(0), st(i) / st(i), st(0) / popping st(i), st(0))
    # Note Intel x87 sub/subr/div/divr register encoding:
    # D8: /0 fadd, /1 fmul, /4 fsub, /5 fsubr, /6 fdiv, /7 fdivr (st(0), st(i))
    # DC: /0 fadd, /1 fmul, /4 fsubr, /5 fsub, /6 fdivr, /7 fdiv (st(i), st(0))
    # DE: /0 faddp, /1 fmulp, /4 fsubrp, /5 fsubp, /6 fdivrp, /7 fdivp (st(i), st(0))
    for mnem, ext_d8, ext_dc in [
        ("fadd", 0, 0), ("fmul", 1, 1),
        ("fsub", 4, 5), ("fsubr", 5, 4),
        ("fdiv", 6, 7), ("fdivr", 7, 6),
    ]:
        F.append(legacy(mnem, "Legacy1", 0xD8, ("Ext", ext_d8), [op("M32", "Rm")]))
        F.append(legacy(mnem, "Legacy1", 0xDC, ("Ext", ext_d8), [op("M64", "Rm")]))
        F.append(legacy(mnem, "Legacy1", 0xD8, ("Ext", ext_d8), [op("St0", "Implicit"), op("St", "Rm")]))
        F.append(legacy(mnem, "Legacy1", 0xDC, ("Ext", ext_dc), [op("St", "Rm"), op("St0", "Implicit")]))

    for mnem, ext_de in [
        ("faddp", 0), ("fmulp", 1),
        ("fsubp", 5), ("fsubrp", 4),
        ("fdivp", 7), ("fdivrp", 6),
    ]:
        F.append(legacy(mnem, "Legacy1", 0xDE, ("Ext", ext_de), [op("St", "Rm"), op("St0", "Implicit")]))
        F.append(legacy(mnem, "Legacy1", 0xDE, ("Ext", ext_de), [op("St", "Rm")]))

    # Integer memory arithmetic
    for mnem, ext in [
        ("fiadd", 0), ("fimul", 1), ("ficom", 2), ("ficomp", 3),
        ("fisub", 4), ("fisubr", 5), ("fidiv", 6), ("fidivr", 7),
    ]:
        F.append(legacy(mnem, "Legacy1", 0xDE, ("Ext", ext), [op("M16", "Rm")]))
        F.append(legacy(mnem, "Legacy1", 0xDA, ("Ext", ext), [op("M32", "Rm")]))

    # Compare / fxch / ffree / fcmov* / fcomi*
    F.append(legacy("fcom", "Legacy1", 0xD8, ("Ext", 2), [op("M32", "Rm")]))
    F.append(legacy("fcom", "Legacy1", 0xDC, ("Ext", 2), [op("M64", "Rm")]))
    F.append(legacy("fcom", "Legacy1", 0xD8, ("Ext", 2), [op("St", "Rm")]))
    F.append(legacy("fcomp", "Legacy1", 0xD8, ("Ext", 3), [op("M32", "Rm")]))
    F.append(legacy("fcomp", "Legacy1", 0xDC, ("Ext", 3), [op("M64", "Rm")]))
    F.append(legacy("fcomp", "Legacy1", 0xD8, ("Ext", 3), [op("St", "Rm")]))
    F.append(legacy("fucom", "Legacy1", 0xDD, ("Ext", 4), [op("St", "Rm")]))
    F.append(legacy("fucomp", "Legacy1", 0xDD, ("Ext", 5), [op("St", "Rm")]))
    F.append(legacy("fxch", "Legacy1", 0xD9, ("Ext", 1), [op("St", "Rm")]))
    F.append(legacy("ffree", "Legacy1", 0xDD, ("Ext", 0), [op("St", "Rm")]))

    for mnem, opc, ext in [
        ("fcmovb", 0xDA, 0), ("fcmove", 0xDA, 1), ("fcmovbe", 0xDA, 2), ("fcmovu", 0xDA, 3),
        ("fcmovnb", 0xDB, 0), ("fcmovne", 0xDB, 1), ("fcmovnbe", 0xDB, 2), ("fcmovnu", 0xDB, 3),
        ("fucomi", 0xDB, 5), ("fcomi", 0xDB, 6),
        ("fucomip", 0xDF, 5), ("fcomip", 0xDF, 6),
    ]:
        F.append(legacy(mnem, "Legacy1", opc, ("Ext", ext), [op("St0", "Implicit"), op("St", "Rm")]))

    return F
