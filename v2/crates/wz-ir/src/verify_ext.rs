//! WZIR v3 verifier extensions: `MemSize`, `MemGrow`, `AtomicWait`, `AtomicNotify`,
//! `WasmSimd`, `SveOp`, `VaStart`, `InlineAsm`, `InlineAsmBr`, and scalable type rules.

use super::*;
use crate::sve::{SveData, WasmSimdOp};
use crate::types::VecWidth;

/// Returns `true` if `src` and `dst` have equal bit widths (either identical fixed widths
/// or matching scalable SVE vector base widths).
pub(super) fn bitcast_compatible(src: TypeId, dst: TypeId, ptr_bits: u32) -> bool {
    if let (Some(sb), Some(db)) = (src.bit_width(ptr_bits), dst.bit_width(ptr_bits)) {
        return sb == db;
    }
    if src.is_scalable_vec()
        && dst.is_scalable_vec()
        && let (Some((se, sl)), Some((de, dl))) = (src.scalable_info(), dst.scalable_info())
        && let (Some(sb), Some(db)) = (se.bit_width(ptr_bits), de.bit_width(ptr_bits))
    {
        return sb * u32::from(sl) == db * u32::from(dl);
    }
    src.is_pred() && dst.is_pred() && src == dst
}

fn is_v128(ty: TypeId) -> bool {
    ty.vec_info().is_some_and(|(w, _, _)| w == VecWidth::V128)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn verify_v3_inst(
    module: &Module,
    func: &Function,
    bb: BlockId,
    inst_id: InstId,
    inst: &Inst,
    res_ty: TypeId,
    ops: &[u32],
    use_val: &dyn Fn(u32, &mut Vec<VerifyError>) -> Option<TypeId>,
    errors: &mut Vec<VerifyError>,
) {
    let fid = Some(func.id);
    let expect_ops = |n: usize, errs: &mut Vec<VerifyError>| -> bool {
        if ops.len() != n {
            push_err(
                errs,
                fid,
                Some(bb),
                Some(inst_id),
                VerifyErrorKind::TypeMismatch,
                format!("{} expects {n} operand word(s), found {}", inst.op, ops.len()),
            );
            false
        } else {
            true
        }
    };

    match inst.op {
        Opcode::MemSize => {
            expect_ops(0, errors);
            if res_ty != TypeId::I32 {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("mem_size result must be i32, found {res_ty}"),
                );
            }
        }
        Opcode::MemGrow => {
            if expect_ops(1, errors)
                && let Some(td) = use_val(ops[0], errors)
                && td != TypeId::I32
            {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("mem_grow delta must be i32, found {td}"),
                );
            }
            if res_ty != TypeId::I32 {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("mem_grow result must be i32, found {res_ty}"),
                );
            }
        }
        Opcode::AtomicWait => {
            if expect_ops(4, errors) {
                let tp = use_val(ops[0], errors);
                let te = use_val(ops[1], errors);
                let tt = use_val(ops[2], errors);
                let align = ops[3];
                if tp != Some(TypeId::PTR) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("atomic_wait pointer must be ptr, found {tp:?}"),
                    );
                }
                if !matches!(te, Some(TypeId::I32 | TypeId::I64)) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("atomic_wait expected value must be i32 or i64, found {te:?}"),
                    );
                }
                if tt != Some(TypeId::I64) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("atomic_wait timeout must be i64, found {tt:?}"),
                    );
                }
                let min_align = match te {
                    Some(TypeId::I64) => 8,
                    _ => 4,
                };
                if align == 0 || !align.is_power_of_two() || align < min_align {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::InvalidAlignment,
                        format!("atomic_wait alignment {align} must be power-of-two >= {min_align}"),
                    );
                }
            }
            if res_ty != TypeId::I32 {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("atomic_wait result must be i32, found {res_ty}"),
                );
            }
        }
        Opcode::AtomicNotify => {
            if expect_ops(3, errors) {
                let tp = use_val(ops[0], errors);
                let tc = use_val(ops[1], errors);
                let align = ops[2];
                if tp != Some(TypeId::PTR) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("atomic_notify pointer must be ptr, found {tp:?}"),
                    );
                }
                if tc != Some(TypeId::I32) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("atomic_notify count must be i32, found {tc:?}"),
                    );
                }
                if align == 0 || !align.is_power_of_two() || align < 4 {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::InvalidAlignment,
                        format!("atomic_notify alignment {align} must be power-of-two >= 4"),
                    );
                }
            }
            if res_ty != TypeId::I32 {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("atomic_notify result must be i32, found {res_ty}"),
                );
            }
        }
        Opcode::WasmSimd => {
            let Some(sub) = WasmSimdOp::from_u16(inst.aux) else {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("wasm_simd invalid sub-opcode tag {}", inst.aux),
                );
                return;
            };
            let (min_args, max_args) = sub.arg_arity();
            if ops.len() < min_args || ops.len() > max_args {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!(
                        "wasm_simd.{sub} expects {min_args}..={max_args} operands, found {}",
                        ops.len()
                    ),
                );
            }
            for &raw in ops {
                if let Some(ty) = use_val(raw, errors)
                    && !is_v128(ty)
                {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("wasm_simd.{sub} operand must be v128 vector, found {ty}"),
                    );
                }
            }
            let res_ok = match sub {
                WasmSimdOp::AnyTrue | WasmSimdOp::AllTrue | WasmSimdOp::Bitmask => {
                    matches!(res_ty, TypeId::I1 | TypeId::I32)
                }
                _ => is_v128(res_ty),
            };
            if !res_ok {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("wasm_simd.{sub} invalid result type {res_ty}"),
                );
            }
        }
        Opcode::SveOp => {
            let Some(sve) = func.aux_sve.get(inst.aux as usize) else {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::OutOfBounds,
                    format!("sve_op aux_sve index {} out of bounds", inst.aux),
                );
                return;
            };
            if sve.pred_mode > SveData::PRED_DONTCARE {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("sve_op invalid pred_mode {}", sve.pred_mode),
                );
            }
            for &raw in ops {
                if let Some(ty) = use_val(raw, errors)
                    && !ty.is_memory_type()
                {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::InvalidType,
                        format!("sve_op operand has invalid type {ty}"),
                    );
                }
            }
            if inst.result.is_valid() && !res_ty.is_memory_type() && !res_ty.is_pair() && !res_ty.is_multi() {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::InvalidType,
                    format!("sve_op invalid result type {res_ty}"),
                );
            }
        }
        Opcode::VaStart => {
            if expect_ops(1, errors)
                && let Some(tp) = use_val(ops[0], errors)
                && tp != TypeId::PTR
            {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("va_start operand must be ptr, found {tp}"),
                );
            }
        }
        Opcode::InlineAsm | Opcode::InlineAsmBr => {
            let is_br = inst.op == Opcode::InlineAsmBr;
            let Some(asm) = func.aux_asm.get(inst.aux as usize) else {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::OutOfBounds,
                    format!("{} aux index {} out of bounds", inst.op, inst.aux),
                );
                return;
            };
            let label_count = if is_br {
                let Some((&ft, labels)) = ops.split_first() else {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        "inline_asm_br expects at least 1 operand word (fallthrough + labels)"
                            .to_owned(),
                    );
                    return;
                };
                let ft_bb = BlockId::new(ft);
                if asm.options.noreturn && ft_bb.is_valid() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TerminatorRule,
                        "inline_asm_br with noreturn option must have invalid fallthrough block"
                            .to_owned(),
                    );
                }
                if !asm.options.noreturn && ft_bb.is_invalid() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TerminatorRule,
                        "inline_asm_br without noreturn option must specify a valid fallthrough block"
                            .to_owned(),
                    );
                }
                labels.len()
            } else {
                expect_ops(0, errors);
                0
            };
            let output_tys = asm.output_types();
            if inst.result.is_valid() {
                if res_ty.is_token() {
                    if output_tys.len() < 2 {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::InvalidType,
                            format!(
                                "{} cannot produce token result with {} output(s) (requires >= 2)",
                                inst.op,
                                output_tys.len()
                            ),
                        );
                    }
                } else if let Some((t0, t1)) = res_ty.pair_elements() {
                    if output_tys.len() != 2 || output_tys[0] != t0 || output_tys[1] != t1 {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::TypeMismatch,
                            format!(
                                "{} pair result {res_ty} does not match output operand types {output_tys:?}",
                                inst.op
                            ),
                        );
                    }
                } else if !res_ty.is_memory_type() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::InvalidType,
                        format!("{} cannot produce result type {res_ty}", inst.op),
                    );
                }
            }
            for operand in &asm.operands {
                match operand {
                    AsmOperandKind::In { value, .. } => {
                        if let Some(in_ty) = use_val(value.raw(), errors)
                            && !in_ty.is_memory_type()
                        {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::InvalidType,
                                format!("{} input has invalid type {in_ty}", inst.op),
                            );
                        }
                    }
                    AsmOperandKind::InOut {
                        in_value, out_ty, ..
                    }
                    | AsmOperandKind::InLateOut {
                        in_value, out_ty, ..
                    } => {
                        if let Some(in_ty) = use_val(in_value.raw(), errors)
                            && !in_ty.is_memory_type()
                        {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::InvalidType,
                                format!("{} in-out input has invalid type {in_ty}", inst.op),
                            );
                        }
                        if !out_ty.is_memory_type() {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::InvalidType,
                                format!("{} in-out output has invalid type {out_ty}", inst.op),
                            );
                        }
                    }
                    AsmOperandKind::Out { ty, .. } | AsmOperandKind::LateOut { ty, .. } => {
                        if !ty.is_memory_type() {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::InvalidType,
                                format!("{} output has invalid type {ty}", inst.op),
                            );
                        }
                    }
                    AsmOperandKind::Sym(g) => {
                        verify_global_ref(module, *g, fid, Some(bb), Some(inst_id), errors);
                    }
                    AsmOperandKind::Const(_) => {}
                    AsmOperandKind::Label(idx) => {
                        if !is_br {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::TypeMismatch,
                                "inline_asm cannot contain Label operand (use inline_asm_br)"
                                    .to_owned(),
                            );
                        } else if (*idx as usize) >= label_count {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::OutOfBounds,
                                format!(
                                    "inline_asm_br label operand index {idx} out of bounds (labels len={label_count})"
                                ),
                            );
                        }
                    }
                }
            }
        }
        _ => {}
    }
}
