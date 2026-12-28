# Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
"""Clean-room AArch64 ISA encoding table model and reference encoder for llvm-mc verification."""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple

# Flags bitmask for Arm64EncForm
A64_TIED_0_1 = 1 << 0        # op[1] must equal op[0] (e.g. destructive SVE)
A64_TIED_0_2 = 1 << 1        # op[2] must equal op[0] (e.g. predicated destructive SVE: add z0.s, p0/m, z0.s, z1.s)
A64_PAIR_0_1 = 1 << 2        # op[0] even, op[1] == op[0] + 1 (e.g. casp / swpp / ldclrp)
A64_PAIR_2_3 = 1 << 3        # op[2] even, op[3] == op[2] + 1 (e.g. casp)
A64_DUP_RD_RN = 1 << 4       # op[0] encoded in both Rd and Rn (if needed)


@dataclass(frozen=True)
class BF:
    lsb: int
    width: int
    lsb2: int = 0
    width2: int = 0

    def rust(self) -> str:
        if self.width2 == 0:
            return f"BF::new({self.lsb}, {self.width})"
        return f"BF::split({self.lsb}, {self.width}, {self.lsb2}, {self.width2})"

    def pack(self, val: int) -> int:
        if self.width == 0:
            return 0
        lo = (val & ((1 << self.width) - 1)) << self.lsb
        if self.width2 == 0:
            return lo
        hi = ((val >> self.width) & ((1 << self.width2) - 1)) << self.lsb2
        return lo | hi


BF_NONE = BF(0, 0)


@dataclass(frozen=True)
class A64Op:
    kind: str  # Arm64OpKind variant (may include parameter like "UImm(6)")
    bf: BF = BF_NONE

    def rust(self) -> str:
        return f"Arm64OpSpec::new(Arm64OpKind::{self.kind}, {self.bf.rust()})"


@dataclass(frozen=True)
class A64Form:
    mnemonic: str
    base: int
    ops: Tuple[A64Op, ...]
    flags: int = 0


def f(mnem: str, base: int, ops: List[A64Op], flags: int = 0) -> A64Form:
    return A64Form(mnem, base, tuple(ops), flags)


def o(kind: str, lsb: int = 0, width: int = 0, lsb2: int = 0, width2: int = 0) -> A64Op:
    return A64Op(kind, BF(lsb, width, lsb2, width2))


def rust_form(form: A64Form) -> str:
    padded = list(form.ops) + [A64Op("None", BF_NONE)] * (5 - len(form.ops))
    ops_s = ", ".join(x.rust() for x in padded)
    return (
        f'Arm64EncForm {{ mnemonic: "{form.mnemonic}", base: {form.base:#010x}, '
        f'ops: [{ops_s}], op_count: {len(form.ops)}, flags: {form.flags} }}'
    )


# ---------------------------------------------------------------------------
# Clean-room Python reference encoder (mirrors Rust `isa_tables/mod.rs` 1:1)
# Used ONLY by `--verify-llvm-mc` to verify every single generated form.
# ---------------------------------------------------------------------------

def _parse_kind(kind: str) -> Tuple[str, Tuple[int, ...]]:
    if "(" not in kind:
        return kind, ()
    name, rest = kind.split("(", 1)
    args = tuple(int(x.strip()) for x in rest.rstrip(")").split(",") if x.strip())
    return name, args


def _sample_a64_op(kind: str, slot: int, prev_vals: List[int], flags: int) -> Tuple[str, int]:
    name, args = _parse_kind(kind)
    # Distinct registers per slot so any bitfield swap is caught immediately!
    r_pool = [2, 4, 6, 8, 10]
    r = r_pool[slot] if slot < len(r_pool) else 12
    # Handle tied operands
    if slot == 1 and (flags & A64_TIED_0_1):
        r = prev_vals[0]
    elif slot == 2 and (flags & A64_TIED_0_2):
        r = prev_vals[0]
    elif slot == 1 and (flags & A64_PAIR_0_1):
        r = prev_vals[0] + 1
    elif slot == 3 and (flags & A64_PAIR_2_3):
        r = prev_vals[2] + 1

    if name == "X":
        return f"x{r}", r
    if name == "W":
        return f"w{r}", r
    if name == "Xsp":
        return f"x{r}", r
    if name == "Wsp":
        return f"w{r}", r
    if name == "XEven":
        r = (r // 2) * 2
        return f"x{r}", r
    if name == "XNext":
        return f"x{prev_vals[slot - 1] + 1}", 0
    if name == "WEven":
        r = (r // 2) * 2
        return f"w{r}", r
    if name == "WNext":
        return f"w{prev_vals[slot - 1] + 1}", 0
    if name == "MemBase":
        return f"[x{r}]", r
    if name == "MemBaseBang":
        return f"[x{r}]!", r
    if name == "XBang":
        return f"x{r}!", r
    if name == "CsyncToken":
        return "csync", 0
    if name == "IsbOpt":
        return "sy", 0xF
    if name == "SysRegRw":
        return "tpidr_el0", 0xDE82  # op0=3,op1=3,crn=13,crm=0,op2=2 -> (3<<14)|(3<<11)|(13<<7)|(0<<3)|2 = 0xDE82
    if name == "SysReg":
        return "rndr", 0xD920  # op0=3,op1=3,crn=2,crm=4,op2=0 -> (3<<14)|(3<<11)|(2<<7)|(4<<3)|0 = 0xD920
    if name == "B":
        return f"b{r}", r
    if name == "H":
        return f"h{r}", r
    if name == "S":
        return f"s{r}", r
    if name == "D":
        return f"d{r}", r
    if name == "Q":
        return f"q{r}", r
    if name == "V8b":
        return f"v{r}.8b", r
    if name == "V16b":
        return f"v{r}.16b", r
    if name == "V2h":
        return f"v{r}.2h", r
    if name == "V4h":
        return f"v{r}.4h", r
    if name == "V8h":
        return f"v{r}.8h", r
    if name == "V2s":
        return f"v{r}.2s", r
    if name == "V4s":
        return f"v{r}.4s", r
    if name == "V1d":
        return f"v{r}.1d", r
    if name == "V2d":
        return f"v{r}.2d", r
    if name == "V1q":
        return f"v{r}.1q", r
    if name == "Zb":
        return f"z{r}.b", r
    if name == "Zh":
        return f"z{r}.h", r
    if name == "Zs":
        return f"z{r}.s", r
    if name == "Zd":
        return f"z{r}.d", r
    if name == "Zq":
        return f"z{r}.q", r
    if name == "ZRaw":
        return f"z{r}", r
    if name == "Pb":
        return f"p{r % 8}.b", r % 8
    if name == "Ph":
        return f"p{r % 8}.h", r % 8
    if name == "Ps":
        return f"p{r % 8}.s", r % 8
    if name == "Pd":
        return f"p{r % 8}.d", r % 8
    if name == "PMerge":
        p = (slot + 1) % 8
        return f"p{p}/m", p
    if name == "PZero":
        p = (slot + 1) % 8
        return f"p{p}/z", p
    if name == "PRaw":
        return f"p{r % 16}", r % 16
    if name == "PRawLow8":
        return f"p{r % 8}", r % 8
    if name == "ZaS":
        return "za2.s", 2
    if name == "ZaD":
        return "za5.d", 5
    if name == "UImm":
        bits = args[0]
        v = min(3, (1 << bits) - 1)
        return f"#{v}", v
    if name == "SImm":
        bits = args[0]
        v = 3 if bits >= 3 else 1
        return f"#{v}", v
    if name == "UImmShift":
        bits, sh = args
        raw = min(2, (1 << bits) - 1)
        return f"#{raw << sh}", raw
    if name == "SubImm":
        width_val, _bits = args
        imm = 3
        return f"#{imm}", width_val - imm
    if name == "BarrierOpt":
        return "ish", 0b1011
    if name == "Cond":
        return "ne", 1
    if name == "InvCond":
        return "ne", 0
    if name == "SvePat":
        return "all", 31
    if name == "Rot90":
        return "#90", 1
    if name == "Rot90_270":
        return "#270", 1
    if name == "BtiTarget":
        return "jc", 3
    if name == "Imm0":
        return "#0", 0
    if name == "FpImm0":
        return "#0.0", 0
    if name == "SmToken":
        return "sm", 0
    if name == "ZaToken":
        return "za", 0
    if name == "ZaAll":
        return "{za}", 0xFF
    if name == "MemBaseSimm9Sh4":
        return f"[x{r}, #32]", (r, 2)  # handled specially below
    raise ValueError(f"Unhandled Arm64OpKind: {kind}")


def encode_sample_a64(form: A64Form) -> Tuple[str, bytes]:
    word = form.base
    asm_ops: List[str] = []
    vals: List[int] = []
    for idx, op_spec in enumerate(form.ops):
        text, val = _sample_a64_op(op_spec.kind, idx, vals, form.flags)
        if isinstance(val, tuple):
            # MemBaseSimm9Sh4: (rn, simm9_raw)
            rn, simm9 = val
            word |= (rn & 31) << 5
            word |= (simm9 & 0x1FF) << 12
            vals.append(rn)
        else:
            word |= op_spec.bf.pack(val)
            vals.append(val)
        asm_ops.append(text)
    if asm_ops:
        asm_line = f"{form.mnemonic} {', '.join(asm_ops)}"
    else:
        asm_line = form.mnemonic
    return asm_line, word.to_bytes(4, "little")
