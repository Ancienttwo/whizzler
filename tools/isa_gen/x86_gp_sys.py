# Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
"""Clean-room x86-64 GP64/32/16/8, BMI1/2, ADX, bit-manip, string, atomic, CET & system ISA forms."""

from __future__ import annotations
from typing import List
from x86_model import X86Form, legacy, vex, op


def build_forms() -> List[X86Form]:
    F: List[X86Form] = []

    # ------------------------------------------------------------------
    # 0-operand system / flag / conversion / string / CET / barrier ops
    # ------------------------------------------------------------------
    zero_ops = [
        ("nop", "Legacy", "Legacy1", 0x90, ("None",)),
        ("pause", "LegacyF3", "Legacy1", 0x90, ("None",)),
        ("int3", "Legacy", "Legacy1", 0xCC, ("None",)),
        ("ud2", "Legacy", "M0F", 0x0B, ("None",)),
        ("syscall", "Legacy", "M0F", 0x05, ("None",)),
        ("sysret", "Legacy", "M0F", 0x07, ("None",)),
        ("sysretq", "RexW", "M0F", 0x07, ("None",)),
        ("cpuid", "Legacy", "M0F", 0xA2, ("None",)),
        ("rdtsc", "Legacy", "M0F", 0x31, ("None",)),
        ("rdtscp", "Legacy", "M0F", 0x01, ("Fixed", 0xF9)),
        ("xgetbv", "Legacy", "M0F", 0x01, ("Fixed", 0xD0)),
        ("xsetbv", "Legacy", "M0F", 0x01, ("Fixed", 0xD1)),
        ("xend", "Legacy", "M0F", 0x01, ("Fixed", 0xD5)),
        ("xtest", "Legacy", "M0F", 0x01, ("Fixed", 0xD6)),
        ("serialize", "Legacy", "M0F", 0x01, ("Fixed", 0xE8)),
        ("clzero", "Legacy", "M0F", 0x01, ("Fixed", 0xFC)),
        ("rdpru", "Legacy", "M0F", 0x01, ("Fixed", 0xFD)),
        ("lfence", "Legacy", "M0F", 0xAE, ("Fixed", 0xE8)),
        ("mfence", "Legacy", "M0F", 0xAE, ("Fixed", 0xF0)),
        ("sfence", "Legacy", "M0F", 0xAE, ("Fixed", 0xF8)),
        ("endbr64", "LegacyF3", "M0F", 0x1E, ("Fixed", 0xFA)),
        ("endbr32", "LegacyF3", "M0F", 0x1E, ("Fixed", 0xFB)),
        ("wbinvd", "Legacy", "M0F", 0x09, ("None",)),
        ("invd", "Legacy", "M0F", 0x08, ("None",)),
        ("xlatb", "Legacy", "Legacy1", 0xD7, ("None",)),
        ("lahf", "Legacy", "Legacy1", 0x9F, ("None",)),
        ("sahf", "Legacy", "Legacy1", 0x9E, ("None",)),
        ("clc", "Legacy", "Legacy1", 0xF8, ("None",)),
        ("stc", "Legacy", "Legacy1", 0xF9, ("None",)),
        ("cmc", "Legacy", "Legacy1", 0xF5, ("None",)),
        ("cld", "Legacy", "Legacy1", 0xFC, ("None",)),
        ("std", "Legacy", "Legacy1", 0xFD, ("None",)),
        ("cbw", "Legacy66", "Legacy1", 0x98, ("None",)),
        ("cwde", "Legacy", "Legacy1", 0x98, ("None",)),
        ("cdqe", "RexW", "Legacy1", 0x98, ("None",)),
        ("cwd", "Legacy66", "Legacy1", 0x99, ("None",)),
        ("cdq", "Legacy", "Legacy1", 0x99, ("None",)),
        ("cqo", "RexW", "Legacy1", 0x99, ("None",)),
        ("leave", "Legacy", "Legacy1", 0xC9, ("None",)),
        ("ret", "Legacy", "Legacy1", 0xC3, ("None",)),
        ("hlt", "Legacy", "Legacy1", 0xF4, ("None",)),
        ("clac", "Legacy", "M0F", 0x01, ("Fixed", 0xCA)),
        ("stac", "Legacy", "M0F", 0x01, ("Fixed", 0xCB)),
        ("swapgs", "Legacy", "M0F", 0x01, ("Fixed", 0xF8)),
        # String instructions
        ("movsb", "Legacy", "Legacy1", 0xA4, ("None",)),
        ("movsw", "Legacy66", "Legacy1", 0xA5, ("None",)),
        ("movsd", "Legacy", "Legacy1", 0xA5, ("None",)),
        ("movsq", "RexW", "Legacy1", 0xA5, ("None",)),
        ("stosb", "Legacy", "Legacy1", 0xAA, ("None",)),
        ("stosw", "Legacy66", "Legacy1", 0xAB, ("None",)),
        ("stosd", "Legacy", "Legacy1", 0xAB, ("None",)),
        ("stosq", "RexW", "Legacy1", 0xAB, ("None",)),
        ("cmpsb", "Legacy", "Legacy1", 0xA6, ("None",)),
        ("cmpsw", "Legacy66", "Legacy1", 0xA7, ("None",)),
        ("cmpsd", "Legacy", "Legacy1", 0xA7, ("None",)),
        ("cmpsq", "RexW", "Legacy1", 0xA7, ("None",)),
        ("scasb", "Legacy", "Legacy1", 0xAE, ("None",)),
        ("scasw", "Legacy66", "Legacy1", 0xAF, ("None",)),
        ("scasd", "Legacy", "Legacy1", 0xAF, ("None",)),
        ("scasq", "RexW", "Legacy1", 0xAF, ("None",)),
        ("lodsb", "Legacy", "Legacy1", 0xAC, ("None",)),
        ("lodsw", "Legacy66", "Legacy1", 0xAD, ("None",)),
        ("lodsd", "Legacy", "Legacy1", 0xAD, ("None",)),
        ("lodsq", "RexW", "Legacy1", 0xAD, ("None",)),
    ]
    for mnem, pref, omap, opc, mrm in zero_ops:
        F.append(legacy(mnem, omap, opc, mrm, [], prefix=pref))

    # ------------------------------------------------------------------
    # Standard GP ALU (add/or/adc/sbb/and/sub/xor/cmp) r/m, r and r, r/m and r/m, imm
    # ------------------------------------------------------------------
    alu_ops = [
        ("add", 0x00, 0), ("or", 0x08, 1), ("adc", 0x10, 2), ("sbb", 0x18, 3),
        ("and", 0x20, 4), ("sub", 0x28, 5), ("xor", 0x30, 6), ("cmp", 0x38, 7),
    ]
    for mnem, base, ext in alu_ops:
        F.append(legacy(mnem, "Legacy1", base, ("Reg",), [op("Rm8", "Rm"), op("R8", "Reg")]))
        F.append(legacy(mnem, "Legacy1", base + 1, ("Reg",), [op("Rm16", "Rm"), op("R16", "Reg")], prefix="Legacy66"))
        F.append(legacy(mnem, "Legacy1", base + 1, ("Reg",), [op("Rm32", "Rm"), op("R32", "Reg")]))
        F.append(legacy(mnem, "Legacy1", base + 1, ("Reg",), [op("Rm64", "Rm"), op("R64", "Reg")], prefix="RexW"))
        F.append(legacy(mnem, "Legacy1", base + 2, ("Reg",), [op("R8", "Reg"), op("M8", "Rm")]))
        F.append(legacy(mnem, "Legacy1", base + 3, ("Reg",), [op("R16", "Reg"), op("M16", "Rm")], prefix="Legacy66"))
        F.append(legacy(mnem, "Legacy1", base + 3, ("Reg",), [op("R32", "Reg"), op("M32", "Rm")]))
        F.append(legacy(mnem, "Legacy1", base + 3, ("Reg",), [op("R64", "Reg"), op("M64", "Rm")], prefix="RexW"))
        F.append(legacy(mnem, "Legacy1", 0x80, ("Ext", ext), [op("Rm8", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
        F.append(legacy(mnem, "Legacy1", 0x83, ("Ext", ext), [op("Rm16", "Rm"), op("Imm8", "Imm8")], prefix="Legacy66", disp_imm="Imm8"))
        F.append(legacy(mnem, "Legacy1", 0x83, ("Ext", ext), [op("Rm32", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
        F.append(legacy(mnem, "Legacy1", 0x83, ("Ext", ext), [op("Rm64", "Rm"), op("Imm8", "Imm8")], prefix="RexW", disp_imm="Imm8"))
        F.append(legacy(mnem, "Legacy1", 0x81, ("Ext", ext), [op("Rm32", "Rm"), op("Imm32", "Imm32")], disp_imm="Imm32"))
        F.append(legacy(mnem, "Legacy1", 0x81, ("Ext", ext), [op("Rm64", "Rm"), op("Imm32", "Imm32")], prefix="RexW", disp_imm="Imm32"))

    # test
    F.append(legacy("test", "Legacy1", 0x84, ("Reg",), [op("Rm8", "Rm"), op("R8", "Reg")]))
    F.append(legacy("test", "Legacy1", 0x85, ("Reg",), [op("Rm16", "Rm"), op("R16", "Reg")], prefix="Legacy66"))
    F.append(legacy("test", "Legacy1", 0x85, ("Reg",), [op("Rm32", "Rm"), op("R32", "Reg")]))
    F.append(legacy("test", "Legacy1", 0x85, ("Reg",), [op("Rm64", "Rm"), op("R64", "Reg")], prefix="RexW"))
    F.append(legacy("test", "Legacy1", 0xF6, ("Ext", 0), [op("Rm8", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(legacy("test", "Legacy1", 0xF7, ("Ext", 0), [op("Rm32", "Rm"), op("Imm32", "Imm32")], disp_imm="Imm32"))
    F.append(legacy("test", "Legacy1", 0xF7, ("Ext", 0), [op("Rm64", "Rm"), op("Imm32", "Imm32")], prefix="RexW", disp_imm="Imm32"))

    # mov / lea / movzx / movsx / movsxd
    F.append(legacy("mov", "Legacy1", 0x88, ("Reg",), [op("Rm8", "Rm"), op("R8", "Reg")]))
    F.append(legacy("mov", "Legacy1", 0x89, ("Reg",), [op("Rm16", "Rm"), op("R16", "Reg")], prefix="Legacy66"))
    F.append(legacy("mov", "Legacy1", 0x89, ("Reg",), [op("Rm32", "Rm"), op("R32", "Reg")]))
    F.append(legacy("mov", "Legacy1", 0x89, ("Reg",), [op("Rm64", "Rm"), op("R64", "Reg")], prefix="RexW"))
    F.append(legacy("mov", "Legacy1", 0x8A, ("Reg",), [op("R8", "Reg"), op("M8", "Rm")]))
    F.append(legacy("mov", "Legacy1", 0x8B, ("Reg",), [op("R16", "Reg"), op("M16", "Rm")], prefix="Legacy66"))
    F.append(legacy("mov", "Legacy1", 0x8B, ("Reg",), [op("R32", "Reg"), op("M32", "Rm")]))
    F.append(legacy("mov", "Legacy1", 0x8B, ("Reg",), [op("R64", "Reg"), op("M64", "Rm")], prefix="RexW"))
    F.append(legacy("mov", "Legacy1", 0xB0, ("PlusReg",), [op("R8", "OpcodeReg"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(legacy("mov", "Legacy1", 0xB8, ("PlusReg",), [op("R32", "OpcodeReg"), op("Imm32", "Imm32")], disp_imm="Imm32"))
    F.append(legacy("mov", "Legacy1", 0xB8, ("PlusReg",), [op("R64", "OpcodeReg"), op("Imm64", "Imm64")], prefix="RexW", disp_imm="Imm64"))
    F.append(legacy("mov", "Legacy1", 0xC6, ("Ext", 0), [op("M8", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(legacy("mov", "Legacy1", 0xC7, ("Ext", 0), [op("M32", "Rm"), op("Imm32", "Imm32")], disp_imm="Imm32"))
    F.append(legacy("mov", "Legacy1", 0xC7, ("Ext", 0), [op("M64", "Rm"), op("Imm32", "Imm32")], prefix="RexW", disp_imm="Imm32"))
    F.append(legacy("lea", "Legacy1", 0x8D, ("Reg",), [op("R32", "Reg"), op("M", "Rm")]))
    F.append(legacy("lea", "Legacy1", 0x8D, ("Reg",), [op("R64", "Reg"), op("M", "Rm")], prefix="RexW"))
    F.append(legacy("movzx", "M0F", 0xB6, ("Reg",), [op("R32", "Reg"), op("Rm8", "Rm")]))
    F.append(legacy("movzx", "M0F", 0xB6, ("Reg",), [op("R64", "Reg"), op("Rm8", "Rm")], prefix="RexW"))
    F.append(legacy("movzx", "M0F", 0xB7, ("Reg",), [op("R32", "Reg"), op("Rm16", "Rm")]))
    F.append(legacy("movzx", "M0F", 0xB7, ("Reg",), [op("R64", "Reg"), op("Rm16", "Rm")], prefix="RexW"))
    F.append(legacy("movsx", "M0F", 0xBE, ("Reg",), [op("R32", "Reg"), op("Rm8", "Rm")]))
    F.append(legacy("movsx", "M0F", 0xBE, ("Reg",), [op("R64", "Reg"), op("Rm8", "Rm")], prefix="RexW"))
    F.append(legacy("movsx", "M0F", 0xBF, ("Reg",), [op("R32", "Reg"), op("Rm16", "Rm")]))
    F.append(legacy("movsx", "M0F", 0xBF, ("Reg",), [op("R64", "Reg"), op("Rm16", "Rm")], prefix="RexW"))
    F.append(legacy("movsxd", "Legacy1", 0x63, ("Reg",), [op("R64", "Reg"), op("Rm32", "Rm")], prefix="RexW"))

    # Unary ops: inc/dec/not/neg/mul/imul/div/idiv/bswap/push/pop
    for mnem, opc8, opc, ext in [
        ("inc", 0xFE, 0xFF, 0), ("dec", 0xFE, 0xFF, 1),
        ("not", 0xF6, 0xF7, 2), ("neg", 0xF6, 0xF7, 3),
        ("mul", 0xF6, 0xF7, 4), ("imul", 0xF6, 0xF7, 5),
        ("div", 0xF6, 0xF7, 6), ("idiv", 0xF6, 0xF7, 7),
    ]:
        F.append(legacy(mnem, "Legacy1", opc8, ("Ext", ext), [op("Rm8", "Rm")]))
        F.append(legacy(mnem, "Legacy1", opc, ("Ext", ext), [op("Rm16", "Rm")], prefix="Legacy66"))
        F.append(legacy(mnem, "Legacy1", opc, ("Ext", ext), [op("Rm32", "Rm")]))
        F.append(legacy(mnem, "Legacy1", opc, ("Ext", ext), [op("Rm64", "Rm")], prefix="RexW"))

    # 2/3-op imul
    F.append(legacy("imul", "M0F", 0xAF, ("Reg",), [op("R32", "Reg"), op("Rm32", "Rm")]))
    F.append(legacy("imul", "M0F", 0xAF, ("Reg",), [op("R64", "Reg"), op("Rm64", "Rm")], prefix="RexW"))
    F.append(legacy("imul", "Legacy1", 0x6B, ("Reg",), [op("R32", "Reg"), op("Rm32", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(legacy("imul", "Legacy1", 0x6B, ("Reg",), [op("R64", "Reg"), op("Rm64", "Rm"), op("Imm8", "Imm8")], prefix="RexW", disp_imm="Imm8"))
    F.append(legacy("imul", "Legacy1", 0x69, ("Reg",), [op("R32", "Reg"), op("Rm32", "Rm"), op("Imm32", "Imm32")], disp_imm="Imm32"))
    F.append(legacy("imul", "Legacy1", 0x69, ("Reg",), [op("R64", "Reg"), op("Rm64", "Rm"), op("Imm32", "Imm32")], prefix="RexW", disp_imm="Imm32"))

    # push/pop/bswap
    F.append(legacy("push", "Legacy1", 0x50, ("PlusReg",), [op("R64", "OpcodeReg")]))
    F.append(legacy("pop", "Legacy1", 0x58, ("PlusReg",), [op("R64", "OpcodeReg")]))
    F.append(legacy("bswap", "M0F", 0xC8, ("PlusReg",), [op("R32", "OpcodeReg")]))
    F.append(legacy("bswap", "M0F", 0xC8, ("PlusReg",), [op("R64", "OpcodeReg")], prefix="RexW"))

    # Shifts & rotates (cl, imm8, 1)
    for mnem, ext in [("rol", 0), ("ror", 1), ("rcl", 2), ("rcr", 3), ("shl", 4), ("shr", 5), ("sar", 7)]:
        F.append(legacy(mnem, "Legacy1", 0xD2, ("Ext", ext), [op("Rm8", "Rm"), op("Cl", "Implicit")]))
        F.append(legacy(mnem, "Legacy1", 0xD3, ("Ext", ext), [op("Rm32", "Rm"), op("Cl", "Implicit")]))
        F.append(legacy(mnem, "Legacy1", 0xD3, ("Ext", ext), [op("Rm64", "Rm"), op("Cl", "Implicit")], prefix="RexW"))
        F.append(legacy(mnem, "Legacy1", 0xC0, ("Ext", ext), [op("Rm8", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
        F.append(legacy(mnem, "Legacy1", 0xC1, ("Ext", ext), [op("Rm32", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
        F.append(legacy(mnem, "Legacy1", 0xC1, ("Ext", ext), [op("Rm64", "Rm"), op("Imm8", "Imm8")], prefix="RexW", disp_imm="Imm8"))

    # Double-precision shifts: shld / shrd
    for mnem, opc_imm, opc_cl in [("shld", 0xA4, 0xA5), ("shrd", 0xAC, 0xAD)]:
        F.append(legacy(mnem, "M0F", opc_imm, ("Reg",), [op("Rm32", "Rm"), op("R32", "Reg"), op("Imm8", "Imm8")], disp_imm="Imm8"))
        F.append(legacy(mnem, "M0F", opc_imm, ("Reg",), [op("Rm64", "Rm"), op("R64", "Reg"), op("Imm8", "Imm8")], prefix="RexW", disp_imm="Imm8"))
        F.append(legacy(mnem, "M0F", opc_cl, ("Reg",), [op("Rm32", "Rm"), op("R32", "Reg"), op("Cl", "Implicit")]))
        F.append(legacy(mnem, "M0F", opc_cl, ("Reg",), [op("Rm64", "Rm"), op("R64", "Reg"), op("Cl", "Implicit")], prefix="RexW"))

    # Atomics: xchg / xadd / cmpxchg / cmpxchg8b / cmpxchg16b
    F.append(legacy("xchg", "Legacy1", 0x86, ("Reg",), [op("R8", "Reg"), op("Rm8", "Rm")]))
    F.append(legacy("xchg", "Legacy1", 0x87, ("Reg",), [op("R32", "Reg"), op("Rm32", "Rm")]))
    F.append(legacy("xchg", "Legacy1", 0x87, ("Reg",), [op("R64", "Reg"), op("Rm64", "Rm")], prefix="RexW"))
    F.append(legacy("xadd", "M0F", 0xC0, ("Reg",), [op("Rm8", "Rm"), op("R8", "Reg")]))
    F.append(legacy("xadd", "M0F", 0xC1, ("Reg",), [op("Rm16", "Rm"), op("R16", "Reg")], prefix="Legacy66"))
    F.append(legacy("xadd", "M0F", 0xC1, ("Reg",), [op("Rm32", "Rm"), op("R32", "Reg")]))
    F.append(legacy("xadd", "M0F", 0xC1, ("Reg",), [op("Rm64", "Rm"), op("R64", "Reg")], prefix="RexW"))
    F.append(legacy("cmpxchg", "M0F", 0xB0, ("Reg",), [op("Rm8", "Rm"), op("R8", "Reg")]))
    F.append(legacy("cmpxchg", "M0F", 0xB1, ("Reg",), [op("Rm16", "Rm"), op("R16", "Reg")], prefix="Legacy66"))
    F.append(legacy("cmpxchg", "M0F", 0xB1, ("Reg",), [op("Rm32", "Rm"), op("R32", "Reg")]))
    F.append(legacy("cmpxchg", "M0F", 0xB1, ("Reg",), [op("Rm64", "Rm"), op("R64", "Reg")], prefix="RexW"))
    F.append(legacy("cmpxchg8b", "M0F", 0xC7, ("Ext", 1), [op("M64", "Rm")]))
    F.append(legacy("cmpxchg16b", "M0F", 0xC7, ("Ext", 1), [op("M128", "Rm")], prefix="RexW"))

    # Bit test / scan / count: bt, bts, btr, btc, bsf, bsr, tzcnt, lzcnt, popcnt
    for mnem, opc, ext in [("bt", 0xA3, 4), ("bts", 0xAB, 5), ("btr", 0xB3, 6), ("btc", 0xBB, 7)]:
        F.append(legacy(mnem, "M0F", opc, ("Reg",), [op("Rm32", "Rm"), op("R32", "Reg")]))
        F.append(legacy(mnem, "M0F", opc, ("Reg",), [op("Rm64", "Rm"), op("R64", "Reg")], prefix="RexW"))
        F.append(legacy(mnem, "M0F", 0xBA, ("Ext", ext), [op("Rm32", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
        F.append(legacy(mnem, "M0F", 0xBA, ("Ext", ext), [op("Rm64", "Rm"), op("Imm8", "Imm8")], prefix="RexW", disp_imm="Imm8"))

    for mnem, pref32, pref64, opc in [
        ("bsf", "Legacy", "RexW", 0xBC),
        ("bsr", "Legacy", "RexW", 0xBD),
        ("tzcnt", "LegacyF3", "LegacyF3RexW", 0xBC),
        ("lzcnt", "LegacyF3", "LegacyF3RexW", 0xBD),
        ("popcnt", "LegacyF3", "LegacyF3RexW", 0xB8),
    ]:
        F.append(legacy(mnem, "M0F", opc, ("Reg",), [op("R32", "Reg"), op("Rm32", "Rm")], prefix=pref32))
        F.append(legacy(mnem, "M0F", opc, ("Reg",), [op("R64", "Reg"), op("Rm64", "Rm")], prefix=pref64))

    # movbe / crc32 / adcx / adox
    F.append(legacy("movbe", "M0F38", 0xF0, ("Reg",), [op("R16", "Reg"), op("M16", "Rm")], prefix="Legacy66"))
    F.append(legacy("movbe", "M0F38", 0xF0, ("Reg",), [op("R32", "Reg"), op("M32", "Rm")]))
    F.append(legacy("movbe", "M0F38", 0xF0, ("Reg",), [op("R64", "Reg"), op("M64", "Rm")], prefix="RexW"))
    F.append(legacy("movbe", "M0F38", 0xF1, ("Reg",), [op("M16", "Rm"), op("R16", "Reg")], prefix="Legacy66"))
    F.append(legacy("movbe", "M0F38", 0xF1, ("Reg",), [op("M32", "Rm"), op("R32", "Reg")]))
    F.append(legacy("movbe", "M0F38", 0xF1, ("Reg",), [op("M64", "Rm"), op("R64", "Reg")], prefix="RexW"))

    F.append(legacy("crc32", "M0F38", 0xF0, ("Reg",), [op("R32", "Reg"), op("Rm8", "Rm")], prefix="LegacyF2"))
    F.append(legacy("crc32", "M0F38", 0xF0, ("Reg",), [op("R64", "Reg"), op("Rm8", "Rm")], prefix="LegacyF2RexW"))
    F.append(legacy("crc32", "M0F38", 0xF1, ("Reg",), [op("R32", "Reg"), op("Rm32", "Rm")], prefix="LegacyF2"))
    F.append(legacy("crc32", "M0F38", 0xF1, ("Reg",), [op("R64", "Reg"), op("Rm64", "Rm")], prefix="LegacyF2RexW"))

    F.append(legacy("adcx", "M0F38", 0xF6, ("Reg",), [op("R32", "Reg"), op("Rm32", "Rm")], prefix="Legacy66"))
    F.append(legacy("adcx", "M0F38", 0xF6, ("Reg",), [op("R64", "Reg"), op("Rm64", "Rm")], prefix="Legacy66RexW"))
    F.append(legacy("adox", "M0F38", 0xF6, ("Reg",), [op("R32", "Reg"), op("Rm32", "Rm")], prefix="LegacyF3"))
    F.append(legacy("adox", "M0F38", 0xF6, ("Reg",), [op("R64", "Reg"), op("Rm64", "Rm")], prefix="LegacyF3RexW"))

    # BMI1 & BMI2 (VEX.LZ.0F38 / 0F3A)
    F.append(vex("andn", 0, 0, 0, "M0F38", 0xF2, ("Reg",), [op("R32", "Reg"), op("R32", "Vvvv"), op("Rm32", "Rm")]))
    F.append(vex("andn", 0, 0, 1, "M0F38", 0xF2, ("Reg",), [op("R64", "Reg"), op("R64", "Vvvv"), op("Rm64", "Rm")]))
    F.append(vex("bextr", 0, 0, 0, "M0F38", 0xF7, ("Reg",), [op("R32", "Reg"), op("Rm32", "Rm"), op("R32", "Vvvv")]))
    F.append(vex("bextr", 0, 0, 1, "M0F38", 0xF7, ("Reg",), [op("R64", "Reg"), op("Rm64", "Rm"), op("R64", "Vvvv")]))
    F.append(vex("blsi", 0, 0, 0, "M0F38", 0xF3, ("Ext", 3), [op("R32", "Vvvv"), op("Rm32", "Rm")]))
    F.append(vex("blsi", 0, 0, 1, "M0F38", 0xF3, ("Ext", 3), [op("R64", "Vvvv"), op("Rm64", "Rm")]))
    F.append(vex("blsmsk", 0, 0, 0, "M0F38", 0xF3, ("Ext", 2), [op("R32", "Vvvv"), op("Rm32", "Rm")]))
    F.append(vex("blsmsk", 0, 0, 1, "M0F38", 0xF3, ("Ext", 2), [op("R64", "Vvvv"), op("Rm64", "Rm")]))
    F.append(vex("blsr", 0, 0, 0, "M0F38", 0xF3, ("Ext", 1), [op("R32", "Vvvv"), op("Rm32", "Rm")]))
    F.append(vex("blsr", 0, 0, 1, "M0F38", 0xF3, ("Ext", 1), [op("R64", "Vvvv"), op("Rm64", "Rm")]))
    F.append(vex("bzhi", 0, 0, 0, "M0F38", 0xF5, ("Reg",), [op("R32", "Reg"), op("Rm32", "Rm"), op("R32", "Vvvv")]))
    F.append(vex("bzhi", 0, 0, 1, "M0F38", 0xF5, ("Reg",), [op("R64", "Reg"), op("Rm64", "Rm"), op("R64", "Vvvv")]))
    F.append(vex("mulx", 3, 0, 0, "M0F38", 0xF6, ("Reg",), [op("R32", "Reg"), op("R32", "Vvvv"), op("Rm32", "Rm")]))
    F.append(vex("mulx", 3, 0, 1, "M0F38", 0xF6, ("Reg",), [op("R64", "Reg"), op("R64", "Vvvv"), op("Rm64", "Rm")]))
    F.append(vex("pdep", 3, 0, 0, "M0F38", 0xF5, ("Reg",), [op("R32", "Reg"), op("R32", "Vvvv"), op("Rm32", "Rm")]))
    F.append(vex("pdep", 3, 0, 1, "M0F38", 0xF5, ("Reg",), [op("R64", "Reg"), op("R64", "Vvvv"), op("Rm64", "Rm")]))
    F.append(vex("pext", 2, 0, 0, "M0F38", 0xF5, ("Reg",), [op("R32", "Reg"), op("R32", "Vvvv"), op("Rm32", "Rm")]))
    F.append(vex("pext", 2, 0, 1, "M0F38", 0xF5, ("Reg",), [op("R64", "Reg"), op("R64", "Vvvv"), op("Rm64", "Rm")]))
    F.append(vex("rorx", 3, 0, 0, "M0F3A", 0xF0, ("Reg",), [op("R32", "Reg"), op("Rm32", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(vex("rorx", 3, 0, 1, "M0F3A", 0xF0, ("Reg",), [op("R64", "Reg"), op("Rm64", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(vex("sarx", 2, 0, 0, "M0F38", 0xF7, ("Reg",), [op("R32", "Reg"), op("Rm32", "Rm"), op("R32", "Vvvv")]))
    F.append(vex("sarx", 2, 0, 1, "M0F38", 0xF7, ("Reg",), [op("R64", "Reg"), op("Rm64", "Rm"), op("R64", "Vvvv")]))
    F.append(vex("shlx", 1, 0, 0, "M0F38", 0xF7, ("Reg",), [op("R32", "Reg"), op("Rm32", "Rm"), op("R32", "Vvvv")]))
    F.append(vex("shlx", 1, 0, 1, "M0F38", 0xF7, ("Reg",), [op("R64", "Reg"), op("Rm64", "Rm"), op("R64", "Vvvv")]))
    F.append(vex("shrx", 3, 0, 0, "M0F38", 0xF7, ("Reg",), [op("R32", "Reg"), op("Rm32", "Rm"), op("R32", "Vvvv")]))
    F.append(vex("shrx", 3, 0, 1, "M0F38", 0xF7, ("Reg",), [op("R64", "Reg"), op("Rm64", "Rm"), op("R64", "Vvvv")]))

    # CMOVcc / SETcc
    ccs = [
        ("o", 0), ("no", 1), ("b", 2), ("ae", 3), ("e", 4), ("ne", 5), ("be", 6), ("a", 7),
        ("s", 8), ("ns", 9), ("p", 10), ("np", 11), ("l", 12), ("ge", 13), ("le", 14), ("g", 15),
    ]
    for cc, code in ccs:
        F.append(legacy(f"cmov{cc}", "M0F", 0x40 + code, ("Reg",), [op("R32", "Reg"), op("Rm32", "Rm")]))
        F.append(legacy(f"cmov{cc}", "M0F", 0x40 + code, ("Reg",), [op("R64", "Reg"), op("Rm64", "Rm")], prefix="RexW"))
        F.append(legacy(f"set{cc}", "M0F", 0x90 + code, ("Ext", 0), [op("Rm8", "Rm")]))

    # Cache / prefetch / random / FSGSBASE / XSAVE / FXSAVE / MXCSR / CET / MOVNT / ENQCMD / MOVDIR
    F.append(legacy("clflush", "M0F", 0xAE, ("Ext", 7), [op("M", "Rm")]))
    F.append(legacy("clflushopt", "M0F", 0xAE, ("Ext", 7), [op("M", "Rm")], prefix="Legacy66"))
    F.append(legacy("clwb", "M0F", 0xAE, ("Ext", 6), [op("M", "Rm")], prefix="Legacy66"))
    F.append(legacy("cldemote", "M0F", 0x1C, ("Ext", 0), [op("M", "Rm")]))
    F.append(legacy("prefetchnta", "M0F", 0x18, ("Ext", 0), [op("M", "Rm")]))
    F.append(legacy("prefetcht0", "M0F", 0x18, ("Ext", 1), [op("M", "Rm")]))
    F.append(legacy("prefetcht1", "M0F", 0x18, ("Ext", 2), [op("M", "Rm")]))
    F.append(legacy("prefetcht2", "M0F", 0x18, ("Ext", 3), [op("M", "Rm")]))
    F.append(legacy("prefetchw", "M0F", 0x0D, ("Ext", 1), [op("M", "Rm")]))
    F.append(legacy("prefetchwt1", "M0F", 0x0D, ("Ext", 2), [op("M", "Rm")]))

    F.append(legacy("rdrand", "M0F", 0xC7, ("Ext", 6), [op("R16", "Rm")], prefix="Legacy66"))
    F.append(legacy("rdrand", "M0F", 0xC7, ("Ext", 6), [op("R32", "Rm")]))
    F.append(legacy("rdrand", "M0F", 0xC7, ("Ext", 6), [op("R64", "Rm")], prefix="RexW"))
    F.append(legacy("rdseed", "M0F", 0xC7, ("Ext", 7), [op("R16", "Rm")], prefix="Legacy66"))
    F.append(legacy("rdseed", "M0F", 0xC7, ("Ext", 7), [op("R32", "Rm")]))
    F.append(legacy("rdseed", "M0F", 0xC7, ("Ext", 7), [op("R64", "Rm")], prefix="RexW"))
    F.append(legacy("rdpid", "M0F", 0xC7, ("Ext", 7), [op("R64", "Rm")], prefix="LegacyF3"))

    F.append(legacy("ldmxcsr", "M0F", 0xAE, ("Ext", 2), [op("M32", "Rm")]))
    F.append(legacy("stmxcsr", "M0F", 0xAE, ("Ext", 3), [op("M32", "Rm")]))
    F.append(legacy("fxsave", "M0F", 0xAE, ("Ext", 0), [op("M", "Rm")]))
    F.append(legacy("fxsave64", "M0F", 0xAE, ("Ext", 0), [op("M", "Rm")], prefix="RexW"))
    F.append(legacy("fxrstor", "M0F", 0xAE, ("Ext", 1), [op("M", "Rm")]))
    F.append(legacy("fxrstor64", "M0F", 0xAE, ("Ext", 1), [op("M", "Rm")], prefix="RexW"))
    F.append(legacy("xsave", "M0F", 0xAE, ("Ext", 4), [op("M", "Rm")]))
    F.append(legacy("xsave64", "M0F", 0xAE, ("Ext", 4), [op("M", "Rm")], prefix="RexW"))
    F.append(legacy("xrstor", "M0F", 0xAE, ("Ext", 5), [op("M", "Rm")]))
    F.append(legacy("xrstor64", "M0F", 0xAE, ("Ext", 5), [op("M", "Rm")], prefix="RexW"))
    F.append(legacy("xsaveopt", "M0F", 0xAE, ("Ext", 6), [op("M", "Rm")]))
    F.append(legacy("xsaveopt64", "M0F", 0xAE, ("Ext", 6), [op("M", "Rm")], prefix="RexW"))
    F.append(legacy("xsavec", "M0F", 0xC7, ("Ext", 4), [op("M", "Rm")]))
    F.append(legacy("xsavec64", "M0F", 0xC7, ("Ext", 4), [op("M", "Rm")], prefix="RexW"))
    F.append(legacy("xsaves", "M0F", 0xC7, ("Ext", 5), [op("M", "Rm")]))
    F.append(legacy("xsaves64", "M0F", 0xC7, ("Ext", 5), [op("M", "Rm")], prefix="RexW"))
    F.append(legacy("xrstors", "M0F", 0xC7, ("Ext", 3), [op("M", "Rm")]))
    F.append(legacy("xrstors64", "M0F", 0xC7, ("Ext", 3), [op("M", "Rm")], prefix="RexW"))

    F.append(legacy("rdfsbase", "M0F", 0xAE, ("Ext", 0), [op("R32", "Rm")], prefix="LegacyF3"))
    F.append(legacy("rdfsbase", "M0F", 0xAE, ("Ext", 0), [op("R64", "Rm")], prefix="LegacyF3RexW"))
    F.append(legacy("rdgsbase", "M0F", 0xAE, ("Ext", 1), [op("R32", "Rm")], prefix="LegacyF3"))
    F.append(legacy("rdgsbase", "M0F", 0xAE, ("Ext", 1), [op("R64", "Rm")], prefix="LegacyF3RexW"))
    F.append(legacy("wrfsbase", "M0F", 0xAE, ("Ext", 2), [op("R32", "Rm")], prefix="LegacyF3"))
    F.append(legacy("wrfsbase", "M0F", 0xAE, ("Ext", 2), [op("R64", "Rm")], prefix="LegacyF3RexW"))
    F.append(legacy("wrgsbase", "M0F", 0xAE, ("Ext", 3), [op("R32", "Rm")], prefix="LegacyF3"))
    F.append(legacy("wrgsbase", "M0F", 0xAE, ("Ext", 3), [op("R64", "Rm")], prefix="LegacyF3RexW"))

    # CET shadow stack
    F.append(legacy("rdsspd", "M0F", 0x1E, ("Ext", 1), [op("R32", "Rm")], prefix="LegacyF3"))
    F.append(legacy("rdsspq", "M0F", 0x1E, ("Ext", 1), [op("R64", "Rm")], prefix="LegacyF3RexW"))
    F.append(legacy("incsspd", "M0F", 0xAE, ("Ext", 5), [op("R32", "Rm")], prefix="LegacyF3"))
    F.append(legacy("incsspq", "M0F", 0xAE, ("Ext", 5), [op("R64", "Rm")], prefix="LegacyF3RexW"))

    # Non-temporal stores & loads + MOVDIRI / MOVDIR64B / ENQCMD / WAITPKG / RTM
    F.append(legacy("movnti", "M0F", 0xC3, ("Reg",), [op("M32", "Rm"), op("R32", "Reg")]))
    F.append(legacy("movnti", "M0F", 0xC3, ("Reg",), [op("M64", "Rm"), op("R64", "Reg")], prefix="RexW"))
    F.append(legacy("movntdq", "M0F", 0xE7, ("Reg",), [op("M128", "Rm"), op("Xmm", "Reg")], prefix="Legacy66"))
    F.append(legacy("movntps", "M0F", 0x2B, ("Reg",), [op("M128", "Rm"), op("Xmm", "Reg")]))
    F.append(legacy("movntpd", "M0F", 0x2B, ("Reg",), [op("M128", "Rm"), op("Xmm", "Reg")], prefix="Legacy66"))
    F.append(legacy("movntdqa", "M0F38", 0x2A, ("Reg",), [op("Xmm", "Reg"), op("M128", "Rm")], prefix="Legacy66"))
    F.append(legacy("movdiri", "M0F38", 0xF9, ("Reg",), [op("M32", "Rm"), op("R32", "Reg")]))
    F.append(legacy("movdiri", "M0F38", 0xF9, ("Reg",), [op("M64", "Rm"), op("R64", "Reg")], prefix="RexW"))
    F.append(legacy("movdir64b", "M0F38", 0xF8, ("Reg",), [op("R64", "Reg"), op("M", "Rm")], prefix="Legacy66"))
    F.append(legacy("enqcmd", "M0F38", 0xF8, ("Reg",), [op("R64", "Reg"), op("M", "Rm")], prefix="LegacyF2"))
    F.append(legacy("enqcmds", "M0F38", 0xF8, ("Reg",), [op("R64", "Reg"), op("M", "Rm")], prefix="LegacyF3"))
    F.append(legacy("tpause", "M0F", 0xAE, ("Ext", 6), [op("R32", "Rm")], prefix="Legacy66"))
    F.append(legacy("umonitor", "M0F", 0xAE, ("Ext", 6), [op("R64", "Rm")], prefix="LegacyF3"))
    F.append(legacy("umwait", "M0F", 0xAE, ("Ext", 6), [op("R32", "Rm")], prefix="LegacyF2"))
    F.append(legacy("xabort", "Legacy1", 0xC6, ("Fixed", 0xF8), [op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(legacy("int", "Legacy1", 0xCD, ("None",), [op("Imm8", "Imm8")], disp_imm="Imm8"))

    return F
