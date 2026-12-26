//! Exact 1-bit (`TypeId::I1`) integer lowering helpers for x86-64.
//!
//! `wz-ir` defines `TypeId::I1` as a true 1-bit integer (unsigned values `0`/`1`,
//! signed two's-complement values `0`/`-1`), whereas x86-64's narrowest GPR operand
//! is 8-bit (`GprSize::B8`). Keeping all `TypeId::I1` producers canonical (`0` or `1`
//! in bits `0..7`) prevents `not al` (`0x00 -> 0xFF`, `0x01 -> 0xFE`), `neg al`,
//! `add`/`sub`, and signed `cmp` from corrupting boolean comparisons or stores.

use wz_ir::{ICmpPred, Inst, Opcode, TypeId, ValueId};
use wz_regalloc::RegClass;

use crate::CodegenError;
use crate::enc::regs::GprSize;
use crate::vcode::{AluOp, MKind, UnaryOp, def_tied, use_any};

use super::super::LowerCtx;
use super::int_gpr_size;

/// Lowers scalar `Opcode::Neg` and `Opcode::Not`, handling `TypeId::I128` and
/// exact 1-bit `TypeId::I1` semantics (`(!x) & 1`, `(-x) & 1 = x & 1`).
pub(super) fn lower_int_unop(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let ty = ctx.result_ty(inst);
    if ty == TypeId::I128 {
        let (lo, hi) = ctx.val_pair(src_v)?;
        let (dlo, dhi) = ctx.val_pair(inst.result)?;
        if inst.op == Opcode::Not {
            ctx.vcode.push_inst(
                MKind::UnaryR {
                    op: UnaryOp::Not,
                    size: GprSize::B64,
                },
                &[use_any(lo), def_tied(dlo, 0)],
            );
            ctx.vcode.push_inst(
                MKind::UnaryR {
                    op: UnaryOp::Not,
                    size: GprSize::B64,
                },
                &[use_any(hi), def_tied(dhi, 0)],
            );
        } else {
            let z0 = ctx.materialize_const(GprSize::B64, 0);
            let z1 = ctx.materialize_const(GprSize::B64, 0);
            let tok = ctx.vcode.new_flag_token();
            ctx.vcode.push_inst(
                MKind::SubBorrow {
                    size: GprSize::B64,
                    borrow_in: None,
                    borrow_out: Some(tok),
                },
                &[use_any(z0), use_any(lo), def_tied(dlo, 0)],
            );
            ctx.vcode.push_inst(
                MKind::SubBorrow {
                    size: GprSize::B64,
                    borrow_in: Some(tok),
                    borrow_out: None,
                },
                &[use_any(z1), use_any(hi), def_tied(dhi, 0)],
            );
        }
        return Ok(());
    }
    let src = ctx.val_reg(src_v)?;
    let dst = ctx.val_reg(inst.result)?;
    if ty == TypeId::I1 {
        if inst.op == Opcode::Not {
            let inv = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::UnaryR {
                    op: UnaryOp::Not,
                    size: GprSize::B32,
                },
                &[use_any(src), def_tied(inv, 0)],
            );
            ctx.vcode.push_inst(
                MKind::AluRI {
                    op: AluOp::And,
                    size: GprSize::B32,
                    imm: 1,
                },
                &[use_any(inv), def_tied(dst, 0)],
            );
        } else {
            // 1-bit two's-complement negation: `(-0) & 1 == 0`, `(-1) & 1 == 1`.
            ctx.vcode.push_inst(
                MKind::AluRI {
                    op: AluOp::And,
                    size: GprSize::B32,
                    imm: 1,
                },
                &[use_any(src), def_tied(dst, 0)],
            );
        }
        return Ok(());
    }
    let size = int_gpr_size(ty)?;
    let op = if inst.op == Opcode::Neg {
        UnaryOp::Neg
    } else {
        UnaryOp::Not
    };
    ctx.vcode
        .push_inst(MKind::UnaryR { op, size }, &[use_any(src), def_tied(dst, 0)]);
    Ok(())
}

/// Maps binary arithmetic/bitwise opcodes to exact 1-bit (`GF(2)`) `AluOp`s.
pub(super) fn i1_binop_alu(op: Opcode) -> AluOp {
    match op {
        Opcode::Add | Opcode::Sub | Opcode::Xor => AluOp::Xor,
        Opcode::Mul | Opcode::And => AluOp::And,
        Opcode::Or => AluOp::Or,
        _ => unreachable!("non-binop opcode passed to i1_binop_alu"),
    }
}

/// Canonicalizes `ICmpPred` for `TypeId::I1`: in 1-bit two's complement, `0` is `0`
/// and `1` is `-1`, so signed ordering is the reverse of unsigned ordering on `{0, 1}`.
pub(super) fn canonicalize_icmp_pred(ty: TypeId, pred: ICmpPred) -> ICmpPred {
    if ty != TypeId::I1 {
        return pred;
    }
    match pred {
        ICmpPred::Slt => ICmpPred::Ugt,
        ICmpPred::Sle => ICmpPred::Uge,
        ICmpPred::Sgt => ICmpPred::Ult,
        ICmpPred::Sge => ICmpPred::Ule,
        other => other,
    }
}

/// Lowers 1-bit shifts/rotates (the only non-poison count is 0, so result is `lhs & 1`).
pub(super) fn lower_i1_shift_rotate(
    ctx: &mut LowerCtx<'_>,
    lhs_v: ValueId,
    res_v: ValueId,
) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let lhs = ctx.val_reg(lhs_v)?;
    let dst = ctx.val_reg(res_v)?;
    ctx.vcode.push_inst(
        MKind::AluRI {
            op: AluOp::And,
            size: GprSize::B32,
            imm: 1,
        },
        &[use_any(lhs), def_tied(dst, 0)],
    );
    Ok(())
}

/// Masks a raw integer conversion result into canonical `{0, 1}` for `TypeId::I1`.
pub(super) fn mask_i1_result(ctx: &mut LowerCtx<'_>, raw: wz_regalloc::VReg, dst: wz_regalloc::VReg) {
    ctx.flush_carry_before_clobber();
    ctx.vcode.push_inst(
        MKind::AluRI {
            op: AluOp::And,
            size: GprSize::B32,
            imm: 1,
        },
        &[use_any(raw), def_tied(dst, 0)],
    );
}

#[cfg(test)]
mod tests {
    use wz_ir::{ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId};
    use wz_target::{CallingConv, TargetSpec};

    use crate::SymRef;
    use crate::enc::regs::{Cc, GprSize};
    use crate::isel::{ModuleInfo, lower_function};
    use crate::vcode::{AluOp, MKind, UnaryOp};

    fn lower_single_func(
        build: impl FnOnce(&mut wz_ir::FunctionBuilder<'_>, &[wz_ir::ValueId]),
        params: Vec<TypeId>,
        rets: Vec<TypeId>,
    ) -> crate::vcode::VCode {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let n_params = params.len();
        let fid = mb.declare_function("test_i1", params, rets, CallingConv::Win64);
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let ps: Vec<_> = (0..n_params).map(|i| fb.param(i)).collect();
            build(&mut fb, &ps);
            fb.finish();
        }
        let module = mb.finish();
        let mi = ModuleInfo::new(&module, vec![SymRef(0)], Vec::new(), Vec::new(), 1).with_pic(true);
        let func = &module.functions[0];
        lower_function(&mi, func).expect("lower_function").vcode
    }

    #[test]
    fn i1_not_masks_to_single_bit() {
        let vc = lower_single_func(
            |fb, ps| {
                let n = fb.unop(Opcode::Not, InstFlags::NONE, ps[0]);
                fb.ret(&[n]);
            },
            vec![TypeId::I1],
            vec![TypeId::I1],
        );
        assert!(
            !vc.insts.iter().any(|i| matches!(
                i.kind,
                MKind::UnaryR {
                    op: UnaryOp::Not,
                    size: GprSize::B8
                }
            )),
            "Opcode::Not on TypeId::I1 must never emit raw 8-bit `not`"
        );
        assert!(
            vc.insts.iter().any(|i| matches!(
                i.kind,
                MKind::AluRI {
                    op: AluOp::And,
                    size: GprSize::B32,
                    imm: 1
                }
            )),
            "Opcode::Not on TypeId::I1 must mask result to 1 bit"
        );
    }

    #[test]
    fn i1_neg_and_binops_stay_canonical() {
        let vc_neg = lower_single_func(
            |fb, ps| {
                let n = fb.unop(Opcode::Neg, InstFlags::NONE, ps[0]);
                fb.ret(&[n]);
            },
            vec![TypeId::I1],
            vec![TypeId::I1],
        );
        assert!(
            !vc_neg
                .insts
                .iter()
                .any(|i| matches!(i.kind, MKind::UnaryR { op: UnaryOp::Neg, .. })),
            "Opcode::Neg on TypeId::I1 must not emit raw `neg`"
        );

        let vc_add = lower_single_func(
            |fb, ps| {
                let s = fb.binop(Opcode::Add, InstFlags::NONE, ps[0], ps[1]);
                fb.ret(&[s]);
            },
            vec![TypeId::I1, TypeId::I1],
            vec![TypeId::I1],
        );
        assert!(vc_add.insts.iter().any(|i| matches!(
            i.kind,
            MKind::AluRR {
                op: AluOp::Xor,
                size: GprSize::B8
            }
        )));
    }

    #[test]
    fn i1_signed_icmp_inverts_unsigned_ordering() {
        let vc = lower_single_func(
            |fb, ps| {
                let c = fb.icmp(ICmpPred::Slt, ps[0], ps[1]);
                fb.ret(&[c]);
            },
            vec![TypeId::I1, TypeId::I1],
            vec![TypeId::I1],
        );
        assert!(
            vc.insts
                .iter()
                .any(|i| matches!(i.kind, MKind::SetCc { cc: Cc::A })),
            "i1 Slt (-1 < 0 iff 1 > 0) must emit SetCc(Cc::A)"
        );
    }
}
