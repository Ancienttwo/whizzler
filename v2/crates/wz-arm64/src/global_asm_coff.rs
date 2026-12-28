//! ARM64 address and memory instruction relocation modifiers for global assembly.

use super::*;
use crate::enc::{AddSubOp, FpMemSize, LdStOp};

enum RelocModifier {
    Lo12,
    SecRelHi12,
    SecRelLo12,
}

fn parse_reloc_modifier(tok: &str) -> Option<(RelocModifier, String)> {
    let t = tok.trim();
    let t = t.strip_prefix('#').unwrap_or(t).trim();
    let (kind, rest) = if let Some(r) = t
        .strip_prefix(":lo12:")
        .or_else(|| t.strip_prefix(":LO12:"))
    {
        (RelocModifier::Lo12, r)
    } else if let Some(r) = t
        .strip_prefix(":secrel_hi12:")
        .or_else(|| t.strip_prefix(":SECREL_HI12:"))
    {
        (RelocModifier::SecRelHi12, r)
    } else {
        let r = t
            .strip_prefix(":secrel_lo12:")
            .or_else(|| t.strip_prefix(":SECREL_LO12:"))?;
        (RelocModifier::SecRelLo12, r)
    };
    let sym = rest.trim();
    if is_valid_symbol_name(sym) {
        Some((kind, sym.to_owned()))
    } else {
        None
    }
}

fn parse_fp_reg(tok: &str) -> Option<(PhysVReg, FpMemSize)> {
    let t = tok.trim().to_ascii_lowercase();
    let (prefix, sz) = if let Some(r) = t.strip_prefix('b') {
        (r, FpMemSize::B)
    } else if let Some(r) = t.strip_prefix('h') {
        (r, FpMemSize::H)
    } else if let Some(r) = t.strip_prefix('s') {
        (r, FpMemSize::S)
    } else if let Some(r) = t.strip_prefix('d') {
        (r, FpMemSize::D)
    } else {
        let r = t.strip_prefix('q')?;
        (r, FpMemSize::Q)
    };
    let num: u8 = prefix.parse().ok()?;
    (num < 32).then_some((PhysVReg::new(num), sz))
}

/// Attempts to parse an AArch64 instruction carrying a COFF/ELF relocation modifier
/// (`:lo12:`, `:secrel_hi12:`, `:secrel_lo12:`) in `add` or `ldr`/`str` operands.
pub(super) fn try_parse_reloc_inst(
    mnemonic: &str,
    ops: &[&str],
) -> Result<Option<FuncStmt>, CodegenError> {
    // `add xD, xN, #:lo12:sym`
    // `add xD, xN, #:secrel_hi12:sym[, lsl #12]`
    // `add xD, xN, #:secrel_lo12:sym`
    if mnemonic == "add"
        && matches!(ops.len(), 3 | 4)
        && let Some((modifier, sym)) = parse_reloc_modifier(ops[2])
    {
        let (rd, rd_sz) = parse_fixed_gpr(ops[0])?;
        let (rn, rn_sz) = parse_fixed_gpr(ops[1])?;
        if rd_sz != Size::X || rn_sz != Size::X {
            return Err(CodegenError::unsupported(
                "global_asm relocated `add` requires 64-bit registers",
            ));
        }
        let explicit_lsl12 = ops.get(3).is_some_and(|s| {
            let norm: String = s
                .chars()
                .filter(|c| !c.is_ascii_whitespace())
                .map(|c| c.to_ascii_lowercase())
                .collect();
            norm == "lsl#12"
        });
        if ops.len() == 4 && !explicit_lsl12 {
            return Err(CodegenError::unsupported(&format!(
                "global_asm relocated `add` shift `{}`",
                ops[3]
            )));
        }
        let (lsl12, kind) = match modifier {
            RelocModifier::Lo12 => (explicit_lsl12, RelocKind::PageOff12),
            RelocModifier::SecRelHi12 => (true, RelocKind::CoffSecRelHigh12A),
            RelocModifier::SecRelLo12 => (false, RelocKind::CoffSecRelLow12A),
        };
        return Ok(Some(FuncStmt::RelocInst {
            inst: A64Inst::AddSubImm {
                op: AddSubOp::Add,
                size: Size::X,
                rd,
                rn,
                imm12: 0,
                lsl12,
            },
            kind,
            sym,
        }));
    }

    // `ldr`/`str`/`ldrb`/`strb`/`ldrh`/`strh`/`ldrsw`/`ldrsb`/`ldrsh` rt, [xN, #:lo12:sym | #:secrel_lo12:sym]
    if ops.len() == 2
        && ops[1].starts_with('[')
        && ops[1].ends_with(']')
        && matches!(
            mnemonic,
            "ldr" | "str" | "ldrb" | "strb" | "ldrh" | "strh" | "ldrsw" | "ldrsb" | "ldrsh"
        )
    {
        let inner = &ops[1][1..ops[1].len() - 1];
        let mem_ops = split_asm_operands(inner);
        if mem_ops.len() == 2
            && let Some((modifier, sym)) = parse_reloc_modifier(mem_ops[1])
        {
            let (rn, rn_sz) = parse_fixed_gpr(mem_ops[0])?;
            if rn_sz != Size::X {
                return Err(CodegenError::unsupported(
                    "global_asm relocated load/store requires 64-bit base register",
                ));
            }
            if matches!(mnemonic, "ldr" | "str")
                && let Some((rt, fsz)) = parse_fp_reg(ops[0])
            {
                let log2 = fsz.bytes().trailing_zeros();
                let kind = match modifier {
                    RelocModifier::Lo12 => RelocKind::pageoff_ldst(log2),
                    RelocModifier::SecRelLo12 => RelocKind::CoffSecRelLow12L,
                    RelocModifier::SecRelHi12 => {
                        return Err(CodegenError::unsupported(
                            "global_asm `:secrel_hi12:` invalid on load/store",
                        ));
                    }
                };
                return Ok(Some(FuncStmt::RelocInst {
                    inst: A64Inst::LoadStoreFp {
                        load: mnemonic == "ldr",
                        size: fsz,
                        rt,
                        rn,
                        mode: AddrMode::Scaled(0),
                    },
                    kind,
                    sym,
                }));
            }
            let (rt, rt_sz) = parse_fixed_gpr(ops[0])?;
            let ldst_op = match (mnemonic, rt_sz) {
                ("ldr", Size::W) => LdStOp::LdrW,
                ("ldr", Size::X) => LdStOp::LdrX,
                ("str", Size::W) => LdStOp::StrW,
                ("str", Size::X) => LdStOp::StrX,
                ("ldrb", _) => LdStOp::Ldrb,
                ("strb", _) => LdStOp::Strb,
                ("ldrh", _) => LdStOp::Ldrh,
                ("strh", _) => LdStOp::Strh,
                ("ldrsw", _) => LdStOp::Ldrsw,
                ("ldrsb", Size::W) => LdStOp::LdrsbW,
                ("ldrsb", Size::X) => LdStOp::LdrsbX,
                ("ldrsh", Size::W) => LdStOp::LdrshW,
                ("ldrsh", Size::X) => LdStOp::LdrshX,
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "global_asm relocated `{mnemonic}`"
                    )));
                }
            };
            let kind = match modifier {
                RelocModifier::Lo12 => RelocKind::pageoff_ldst(ldst_op.log2()),
                RelocModifier::SecRelLo12 => RelocKind::CoffSecRelLow12L,
                RelocModifier::SecRelHi12 => {
                    return Err(CodegenError::unsupported(
                        "global_asm `:secrel_hi12:` invalid on load/store",
                    ));
                }
            };
            return Ok(Some(FuncStmt::RelocInst {
                inst: A64Inst::ldst(ldst_op, rt, rn, AddrMode::Scaled(0)),
                kind,
                sym,
            }));
        }
    }

    Ok(None)
}
