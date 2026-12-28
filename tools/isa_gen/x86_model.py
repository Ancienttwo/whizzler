# Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
"""Clean-room x86-64 ISA encoding table model and reference encoder for llvm-mc verification."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

# Evex flags bitmask
EVEX_ALLOW_MASK = 1 << 0
EVEX_ALLOW_ZERO = 1 << 1
EVEX_ALLOW_BCST = 1 << 2
EVEX_ALLOW_ROUND = 1 << 3
EVEX_ALLOW_SAE = 1 << 4

EVEX_MASK_Z = EVEX_ALLOW_MASK | EVEX_ALLOW_ZERO
EVEX_MASK_Z_BCST = EVEX_MASK_Z | EVEX_ALLOW_BCST
EVEX_MASK_Z_BCST_RND = EVEX_MASK_Z_BCST | EVEX_ALLOW_ROUND
EVEX_MASK_Z_BCST_SAE = EVEX_MASK_Z_BCST | EVEX_ALLOW_SAE
EVEX_MASK_Z_RND = EVEX_MASK_Z | EVEX_ALLOW_ROUND
EVEX_MASK_Z_SAE = EVEX_MASK_Z | EVEX_ALLOW_SAE

# PrefixKind names matching Rust `isa_tables::PrefixKind`
# Tuple representation:
# ("Legacy",) | ("Legacy66",) | ("LegacyF2",) | ("LegacyF3",)
# ("RexW",) | ("Legacy66RexW",) | ("LegacyF2RexW",) | ("LegacyF3RexW",)
# ("Vex", pp, l, w)
# ("Evex", pp, ll, w, tuple_str, evex_flags)

# OpMap names matching Rust `isa_tables::OpMap`:
# "Legacy1", "M0F", "M0F38", "M0F3A", "Map5", "Map6"

# ModRmMode:
# ("None",) | ("Reg",) | ("Ext", digit) | ("Fixed", byte) | ("PlusReg",) | ("RegFixedRm", rm)


@dataclass(frozen=True)
class OpSpec:
    kind: str  # OpKind variant name
    role: str  # OpRole variant name


@dataclass(frozen=True)
class X86Form:
    mnemonic: str
    prefix: tuple
    opmap: str
    opcode: int
    modrm: tuple
    ops: Tuple[OpSpec, ...]
    disp_imm: str = "None"
    # Optional explicit sample assembly override for llvm-mc verification when needed
    sample_asm: Optional[str] = None


def op(kind: str, role: str) -> OpSpec:
    return OpSpec(kind, role)


# Helpers for compact form declarations
def legacy(mnem: str, opmap: str, opcode: int, modrm: tuple, ops: List[OpSpec],
           prefix: str = "Legacy", disp_imm: str = "None", sample_asm: Optional[str] = None) -> X86Form:
    return X86Form(mnem, (prefix,), opmap, opcode, modrm, tuple(ops), disp_imm, sample_asm)


def vex(mnem: str, pp: int, l: int, w: int, opmap: str, opcode: int, modrm: tuple,
        ops: List[OpSpec], disp_imm: str = "None", sample_asm: Optional[str] = None) -> X86Form:
    return X86Form(mnem, ("Vex", pp, l, w), opmap, opcode, modrm, tuple(ops), disp_imm, sample_asm)


def evex(mnem: str, pp: int, ll: int, w: int, opmap: str, opcode: int, modrm: tuple,
         ops: List[OpSpec], tup: str = "Full4", flags: int = EVEX_MASK_Z,
         disp_imm: str = "None", sample_asm: Optional[str] = None) -> X86Form:
    return X86Form(mnem, ("Evex", pp, ll, w, tup, flags), opmap, opcode, modrm, tuple(ops), disp_imm, sample_asm)


def rust_prefix(p: tuple) -> str:
    tag = p[0]
    if len(p) == 1:
        return f"PrefixKind::{tag}"
    if tag == "Vex":
        _, pp, l, w = p
        return f"PrefixKind::Vex {{ pp: {pp}, l: {l}, w: {w} }}"
    if tag == "Evex":
        _, pp, ll, w, tup, flags = p
        return f"PrefixKind::Evex {{ pp: {pp}, ll: {ll}, w: {w}, tuple: EvexTuple::{tup}, evex_flags: {flags} }}"
    raise ValueError(f"Unknown prefix: {p}")


def rust_modrm(m: tuple) -> str:
    tag = m[0]
    if len(m) == 1:
        return f"ModRmMode::{tag}"
    return f"ModRmMode::{tag}({m[1]:#04x})" if tag == "Fixed" else f"ModRmMode::{tag}({m[1]})"


def rust_form(f: X86Form) -> str:
    padded = list(f.ops) + [OpSpec("None", "None")] * (4 - len(f.ops))
    ops_s = ", ".join(f"OperandSpec::new(OpKind::{o.kind}, OpRole::{o.role})" for o in padded)
    return (
        f'X86EncForm {{ mnemonic: "{f.mnemonic}", prefix: {rust_prefix(f.prefix)}, '
        f'map: OpMap::{f.opmap}, opcode: {f.opcode:#04x}, modrm: {rust_modrm(f.modrm)}, '
        f'ops: [{ops_s}], op_count: {len(f.ops)}, disp_imm: DispImmSpec::{f.disp_imm} }}'
    )


# ---------------------------------------------------------------------------
# Clean-room Python reference encoder (mirrors Rust `table_emit.rs` 1:1)
# Used ONLY by `--verify-llvm-mc` to verify every single generated form.
# ---------------------------------------------------------------------------

_MAP_NUM = {"Legacy1": 0, "M0F": 1, "M0F38": 2, "M0F3A": 3, "Map5": 5, "Map6": 6}

_TUPLE_SCALE = {
    "Full1": (16, 32, 64, 1),
    "Full2": (16, 32, 64, 2),
    "Full4": (16, 32, 64, 4),
    "Full8": (16, 32, 64, 8),
    "Half2": (8, 16, 32, 2),
    "Half4": (8, 16, 32, 4),
    "Half8": (8, 16, 32, 8),
    "FullMem": (16, 32, 64, 0),
    "HalfMem": (8, 16, 32, 0),
    "QuarterMem": (4, 8, 16, 0),
    "EighthMem": (2, 4, 8, 0),
    "Tuple1Scalar1": (1, 1, 1, 1),
    "Tuple1Scalar2": (2, 2, 2, 2),
    "Tuple1Scalar4": (4, 4, 4, 4),
    "Tuple1Scalar8": (8, 8, 8, 8),
    "Tuple1Fixed4": (4, 4, 4, 4),
    "Tuple1Fixed8": (8, 8, 8, 8),
    "Tuple2_4": (8, 8, 8, 8),
    "Tuple2_8": (16, 16, 16, 16),
    "Tuple4_4": (16, 16, 16, 16),
    "Tuple4_8": (32, 32, 32, 32),
    "Tuple8_4": (32, 32, 32, 32),
    "Mem128": (16, 16, 16, 16),
    "Movddup": (8, 32, 64, 0),
}

_GPR64 = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
          "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"]
_GPR32 = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi",
          "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d"]
_GPR16 = ["ax", "cx", "dx", "bx", "sp", "bp", "si", "di",
          "r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w"]
_GPR8 = ["al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil",
         "r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b"]


def _sample_operand(kind: str, slot: int, use_mem: bool = False, is_evex: bool = False,
                    is_vex: bool = False):
    """Returns (asm_text, enc_val_dict) for one operand in `--verify-llvm-mc`."""
    # Pick distinct non-accumulator registers per slot so reg/vvvv/rm swaps are caught
    # and Rm8/Rm32/Rm64 don't trigger AL/EAX/RAX short accumulator encodings.
    g_idx = [3, 1, 2, 9][slot] if slot < 4 else 6
    v_idx = [1, 2, 3, 5][slot] if slot < 4 else 6
    if is_evex and slot == 0:
        v_idx = 1
    k_idx = [1, 2, 3, 4][slot] if slot < 4 else 5
    t_idx = [0, 1, 2, 3][slot] if slot < 4 else 4

    if kind == "R8":
        return _GPR8[g_idx], {"reg": g_idx, "byte_reg": True}
    if kind == "R16":
        return _GPR16[g_idx], {"reg": g_idx}
    if kind == "R32":
        return _GPR32[g_idx], {"reg": g_idx}
    if kind == "R64":
        return _GPR64[g_idx], {"reg": g_idx}
    if kind == "Rm8":
        return _GPR8[g_idx], {"reg": g_idx, "byte_reg": True}
    if kind == "Rm16":
        return _GPR16[g_idx], {"reg": g_idx}
    if kind == "Rm32":
        return _GPR32[g_idx], {"reg": g_idx}
    if kind == "Rm64":
        return _GPR64[g_idx], {"reg": g_idx}
    if kind in ("M", "M8", "M16", "M32", "M64", "M80", "M128", "M256", "M512"):
        ptr_kw = {
            "M": "", "M8": "byte ptr ", "M16": "word ptr ", "M32": "dword ptr ",
            "M64": "qword ptr ", "M80": "tbyte ptr ", "M128": "xmmword ptr ",
            "M256": "ymmword ptr ", "M512": "zmmword ptr ",
        }[kind]
        return f"{ptr_kw}[rax]", {"mem_base": 0, "disp": 0}
    if kind == "SibMem":
        return "[rax + rbx*2 + 16]", {"mem_base": 0, "mem_idx": 3, "scale": 1, "disp": 16, "force_sib": True}
    if kind in ("Xmm", "XmmM16", "XmmM32", "XmmM64", "XmmM128", "XmmM128Bcst", "XmmM32Bcst", "XmmM64Bcst"):
        return f"xmm{v_idx}", {"reg": v_idx}
    if kind in ("Ymm", "YmmM128", "YmmM256", "YmmM128Bcst", "YmmM256Bcst"):
        return f"ymm{v_idx}", {"reg": v_idx}
    if kind in ("Zmm", "ZmmM256", "ZmmM512", "ZmmM256Bcst", "ZmmM512Bcst"):
        return f"zmm{v_idx}", {"reg": v_idx}
    if kind == "KEven":
        ev = (k_idx // 2) * 2
        return f"k{ev}", {"reg": ev}
    if kind in ("K", "KM8", "KM16", "KM32", "KM64"):
        return f"k{k_idx}", {"reg": k_idx}
    if kind == "Tmm":
        return f"tmm{t_idx}", {"reg": t_idx}
    if kind == "St":
        st_i = 1 if slot > 0 else 2
        return f"st({st_i})", {"reg": st_i}
    if kind == "St0":
        return "st(0)", {"reg": 0}
    if kind == "Imm8":
        return "4", {"imm": 4}
    if kind == "Imm16":
        return "0x1234", {"imm": 0x1234}
    if kind == "Imm32":
        return "0x12345678", {"imm": 0x12345678}
    if kind == "Imm64":
        return "0x1122334455667788", {"imm": 0x1122334455667788}
    if kind == "Imm1":
        return "1", {"imm": 1}
    if kind == "Cl":
        return "cl", {"reg": 1}
    if kind == "Al":
        return "al", {"reg": 0}
    if kind == "Ax":
        return "ax", {"reg": 0}
    if kind == "Eax":
        return "eax", {"reg": 0}
    if kind == "Rax":
        return "rax", {"reg": 0}
    if kind == "Dx":
        return "dx", {"reg": 2}
    if kind == "Xmm0":
        return "xmm0", {"reg": 0}
    raise ValueError(f"Unhandled OpKind: {kind}")


def encode_sample_x86(form: X86Form) -> Tuple[str, bytes]:
    """Builds a concrete Intel-syntax sample line AND its expected bytes from `form`."""
    is_evex = form.prefix[0] == "Evex"
    is_vex = form.prefix[0] == "Vex"

    asm_ops = []
    reg_val = 0
    rm_info = None
    vvvv_val = 0
    opreg_val = 0
    imm_bytes = bytearray()
    any_byte_rex = False

    # Avoid dst == src1 or dst == src2 on AMX tdp* (tmm0, tmm1, tmm2 already distinct via slot!)
    for idx, ospec in enumerate(form.ops):
        text, info = _sample_operand(ospec.kind, idx, is_evex=is_evex, is_vex=is_vex)
        asm_ops.append(text)
        if info.get("byte_reg") and info.get("reg", 0) in (4, 5, 6, 7):
            any_byte_rex = True
        role = ospec.role
        if role == "Reg":
            reg_val = info["reg"]
        elif role == "Rm":
            rm_info = info
        elif role == "Vvvv":
            vvvv_val = info["reg"]
        elif role == "OpcodeReg":
            opreg_val = info["reg"]
        elif role == "Imm8":
            imm_bytes.append(info["imm"] & 0xFF)
        elif role == "Imm16":
            imm_bytes.extend((info["imm"] & 0xFFFF).to_bytes(2, "little"))
        elif role == "Imm32":
            imm_bytes.extend((info["imm"] & 0xFFFFFFFF).to_bytes(4, "little"))
        elif role == "Imm64":
            imm_bytes.extend((info["imm"] & 0xFFFFFFFFFFFFFFFF).to_bytes(8, "little"))
        elif role == "Is4":
            imm_bytes.append((info["reg"] & 0xF) << 4)
        elif role == "Implicit":
            pass
        else:
            raise ValueError(f"Unknown role: {role}")

    # Build ModRM + SIB + disp
    modrm_bytes = bytearray()
    rm_b = 0
    rm_x = 0
    rm_vprime = 0  # not used for reg-reg unless ZMM16..31 in rm
    mtag = form.modrm[0]
    if mtag == "None":
        pass
    elif mtag == "Fixed":
        modrm_bytes.append(form.modrm[1])
    elif mtag == "PlusReg":
        rm_b = (opreg_val >> 3) & 1
    elif mtag == "RegFixedRm":
        fixed_rm = form.modrm[1] & 7
        modrm_bytes.append(0xC0 | ((reg_val & 7) << 3) | fixed_rm)
    elif mtag in ("Reg", "Ext"):
        reg_field = form.modrm[1] if mtag == "Ext" else (reg_val & 7)
        if rm_info is None:
            raise ValueError(f"Missing rm operand for {form}")
        if "mem_base" in rm_info:
            base = rm_info["mem_base"]
            rm_b = (base >> 3) & 1
            disp = rm_info.get("disp", 0)
            if rm_info.get("force_sib") or "mem_idx" in rm_info:
                mi = rm_info["mem_idx"]
                sc = rm_info.get("scale", 0)
                rm_x = (mi >> 3) & 1
                sib = ((sc & 3) << 6) | ((mi & 7) << 3) | (base & 7)
                if disp == 0 and (base & 7) != 5:
                    mod = 0
                    disp_b = b""
                elif -128 <= disp <= 127:
                    mod = 1
                    disp_b = (disp & 0xFF).to_bytes(1, "little")
                else:
                    mod = 2
                    disp_b = (disp & 0xFFFFFFFF).to_bytes(4, "little")
                modrm_bytes.append((mod << 6) | (reg_field << 3) | 4)
                modrm_bytes.append(sib)
                modrm_bytes.extend(disp_b)
            else:
                if disp == 0 and (base & 7) != 5:
                    mod = 0
                    disp_b = b""
                elif -128 <= disp <= 127:
                    mod = 1
                    disp_b = (disp & 0xFF).to_bytes(1, "little")
                else:
                    mod = 2
                    disp_b = (disp & 0xFFFFFFFF).to_bytes(4, "little")
                modrm_bytes.append((mod << 6) | (reg_field << 3) | (base & 7))
                if (base & 7) == 4:
                    modrm_bytes.append(0x24)
                modrm_bytes.extend(disp_b)
        else:
            r = rm_info["reg"]
            rm_b = (r >> 3) & 1
            rm_x = (r >> 4) & 1  # EVEX.X holds rm[4] for reg-reg
            modrm_bytes.append(0xC0 | (reg_field << 3) | (r & 7))

    out = bytearray()
    ptag = form.prefix[0]
    op_byte = form.opcode + (opreg_val & 7) if mtag == "PlusReg" else form.opcode

    if ptag in ("Legacy", "Legacy66", "LegacyF2", "LegacyF3",
                "RexW", "Legacy66RexW", "LegacyF2RexW", "LegacyF3RexW"):
        if ptag in ("Legacy66", "Legacy66RexW"):
            out.append(0x66)
        elif ptag in ("LegacyF2", "LegacyF2RexW"):
            out.append(0xF2)
        elif ptag in ("LegacyF3", "LegacyF3RexW"):
            out.append(0xF3)
        rex_w = 1 if ptag in ("RexW", "Legacy66RexW", "LegacyF2RexW", "LegacyF3RexW") else 0
        rex_r = (reg_val >> 3) & 1 if mtag in ("Reg", "RegFixedRm") else 0
        rex = 0x40 | (rex_w << 3) | (rex_r << 2) | (rm_x << 1) | rm_b
        if rex != 0x40 or any_byte_rex:
            out.append(rex)
        if form.opmap == "M0F":
            out.append(0x0F)
        elif form.opmap == "M0F38":
            out.extend((0x0F, 0x38))
        elif form.opmap == "M0F3A":
            out.extend((0x0F, 0x3A))
        out.append(op_byte)
        out.extend(modrm_bytes)
        out.extend(imm_bytes)

    elif ptag == "Vex":
        _, pp, l, w = form.prefix
        mm = _MAP_NUM[form.opmap]
        r_bit = (reg_val >> 3) & 1 if mtag in ("Reg", "RegFixedRm") else 0
        x_bit = rm_x
        b_bit = rm_b
        # Use 2-byte VEX when mm == 1 and w == 0 and x == 0 and b == 0
        if mm == 1 and w == 0 and x_bit == 0 and b_bit == 0:
            out.append(0xC5)
            out.append(((r_bit ^ 1) << 7) | (((~vvvv_val) & 0xF) << 3) | ((l & 1) << 2) | (pp & 3))
        else:
            out.append(0xC4)
            out.append(((r_bit ^ 1) << 7) | ((x_bit ^ 1) << 6) | ((b_bit ^ 1) << 5) | (mm & 0x1F))
            out.append(((w & 1) << 7) | (((~vvvv_val) & 0xF) << 3) | ((l & 1) << 2) | (pp & 3))
        out.append(op_byte)
        out.extend(modrm_bytes)
        out.extend(imm_bytes)

    elif ptag == "Evex":
        _, pp, ll, w, _tup, _flags = form.prefix
        mm = _MAP_NUM[form.opmap]
        r_bit = (reg_val >> 3) & 1 if mtag in ("Reg", "RegFixedRm") else 0
        rp_bit = (reg_val >> 4) & 1 if mtag in ("Reg", "RegFixedRm") else 0
        x_bit = rm_x
        b_bit = rm_b
        vp_bit = (vvvv_val >> 4) & 1
        eff_ll = 0 if ll == 3 else (ll & 3)
        p0 = ((r_bit ^ 1) << 7) | ((x_bit ^ 1) << 6) | ((b_bit ^ 1) << 5) | ((rp_bit ^ 1) << 4) | (mm & 0x7)
        p1 = ((w & 1) << 7) | (((~vvvv_val) & 0xF) << 3) | 0x04 | (pp & 3)
        p2 = (eff_ll << 5) | ((vp_bit ^ 1) << 3)
        out.extend((0x62, p0, p1, p2, op_byte))
        out.extend(modrm_bytes)
        out.extend(imm_bytes)
    else:
        raise ValueError(f"Unknown prefix kind: {form.prefix}")

    if form.sample_asm is not None:
        asm_line = form.sample_asm
    elif asm_ops:
        asm_line = f"{form.mnemonic} {', '.join(asm_ops)}"
    else:
        asm_line = form.mnemonic
    return asm_line, bytes(out)
