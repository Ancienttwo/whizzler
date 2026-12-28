//! Lowering for Rust compiler scalable-vector tuple intrinsics:
//! `core::intrinsics::simd::scalable::sve_tuple_{create2,create3,create4,get,set}`.

use rustc_codegen_ssa::mir::operand::{OperandRef, OperandValue};
use wz_ir::sve::{SveData, SveOpCode};
use wz_ir::{InstFlags, Opcode, PRED_NONE, TypeId, ValueId};
use wz_target::Os;

use crate::builder::WzBuilder;
use crate::repr::{WzType, WzValue};

use super::read_sve_operand;

/// Lowers `sve_tuple_create2`, `sve_tuple_create3`, `sve_tuple_create4`,
/// `sve_tuple_get`, and `sve_tuple_set` to `wz-ir` [`Opcode::SveOp`] /
/// `ExtractValue` / `InsertValue` operations.
///
/// Fails closed (`None`) on macOS Apple Silicon (`Os::MacOs`).
pub(crate) fn try_lower_sve_tuple_intrinsic<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    const_idx: Option<i32>,
    ret_ty: WzType,
) -> Option<WzValue> {
    if bx.cx.target.os == Os::MacOs {
        return None;
    }

    match name {
        "sve_tuple_create2" if args.len() == 2 => {
            let v0 = read_sve_operand(bx, args[0]);
            let v1 = read_sve_operand(bx, args[1]);
            let ir_ret = resolve_tuple_ret_ir(bx, ret_ty, &[v0, v1]);
            let v = emit_tuple_sve_op(bx, SveOpCode::TupleCreate2, 0, &[v0, v1], ir_ret);
            Some(bx.ssa(v, ir_ret))
        }
        "sve_tuple_create3" if args.len() == 3 => {
            let v0 = read_sve_operand(bx, args[0]);
            let v1 = read_sve_operand(bx, args[1]);
            let v2 = read_sve_operand(bx, args[2]);
            let ir_ret = resolve_tuple_ret_ir(bx, ret_ty, &[v0, v1, v2]);
            let v = emit_tuple_sve_op(bx, SveOpCode::TupleCreate3, 0, &[v0, v1, v2], ir_ret);
            Some(bx.ssa(v, ir_ret))
        }
        "sve_tuple_create4" if args.len() == 4 => {
            let v0 = read_sve_operand(bx, args[0]);
            let v1 = read_sve_operand(bx, args[1]);
            let v2 = read_sve_operand(bx, args[2]);
            let v3 = read_sve_operand(bx, args[3]);
            let ir_ret = resolve_tuple_ret_ir(bx, ret_ty, &[v0, v1, v2, v3]);
            let v = emit_tuple_sve_op(bx, SveOpCode::TupleCreate4, 0, &[v0, v1, v2, v3], ir_ret);
            Some(bx.ssa(v, ir_ret))
        }
        "sve_tuple_get" if !args.is_empty() => {
            let idx = const_idx?;
            if let OperandValue::Immediate(WzValue::Agg(aid)) = args[0].val {
                let elem = bx
                    .cx
                    .state
                    .borrow()
                    .agg_vals
                    .get(aid.0 as usize)
                    .and_then(|a| a.elems.get(idx as usize).copied());
                if let Some(e) = elem {
                    return Some(e);
                }
            }
            let tup = read_sve_operand(bx, args[0]);
            let tup_ty = bx.ir_value_type(tup);
            let ir_ret = match ret_ty {
                WzType::Ir(t) => t,
                _ => tup_ty
                    .pair_elements()
                    .map(|(a, _)| a)
                    .or_else(|| tup_ty.multi_elements().map(|(e, _)| e))
                    .unwrap_or(TypeId::NXV16_I8),
            };
            if tup_ty.pair_elements().is_some() || tup_ty.multi_elements().is_some() {
                let v = bx.emit_inst(
                    Opcode::ExtractResult,
                    ir_ret,
                    &[tup.raw()],
                    idx as u16,
                    InstFlags::NONE,
                );
                return Some(bx.ssa(v, ir_ret));
            }
            let v = emit_tuple_sve_op(bx, SveOpCode::TupleGet, idx, &[tup], ir_ret);
            Some(bx.ssa(v, ir_ret))
        }
        "sve_tuple_set" if args.len() >= 2 => {
            let idx = const_idx? as usize;
            let tup = read_sve_operand(bx, args[0]);
            let elem = read_sve_operand(bx, args[1]);
            let tup_ty = bx.ir_value_type(tup);
            let ir_ret = match ret_ty {
                WzType::Ir(t) => t,
                _ => tup_ty,
            };
            if let Some((t0, t1)) = tup_ty.pair_elements() {
                let mut lanes = [
                    bx.emit_inst(Opcode::ExtractResult, t0, &[tup.raw()], 0, InstFlags::NONE),
                    bx.emit_inst(Opcode::ExtractResult, t1, &[tup.raw()], 1, InstFlags::NONE),
                ];
                if idx < 2 {
                    lanes[idx] = elem;
                }
                let v = emit_tuple_sve_op(bx, SveOpCode::TupleCreate2, 0, &lanes, ir_ret);
                return Some(bx.ssa(v, ir_ret));
            }
            if let Some((et, count)) = tup_ty.multi_elements()
                && matches!(count, 2..=4)
            {
                let mut lanes = Vec::with_capacity(usize::from(count));
                for j in 0..usize::from(count) {
                    if j == idx {
                        lanes.push(elem);
                    } else {
                        lanes.push(bx.emit_inst(
                            Opcode::ExtractResult,
                            et,
                            &[tup.raw()],
                            j as u16,
                            InstFlags::NONE,
                        ));
                    }
                }
                let create_op = match count {
                    2 => SveOpCode::TupleCreate2,
                    3 => SveOpCode::TupleCreate3,
                    _ => SveOpCode::TupleCreate4,
                };
                let v = emit_tuple_sve_op(bx, create_op, 0, &lanes, ir_ret);
                return Some(bx.ssa(v, ir_ret));
            }
            let v = emit_tuple_sve_op(bx, SveOpCode::TupleSet, idx as i32, &[tup, elem], ir_ret);
            Some(bx.ssa(v, ir_ret))
        }
        _ => None,
    }
}

fn resolve_tuple_ret_ir(bx: &WzBuilder<'_, '_>, ret_ty: WzType, elems: &[ValueId]) -> TypeId {
    if let WzType::Ir(t) = ret_ty {
        return t;
    }
    let elem_ty = bx.ir_value_type(elems[0]);
    match elems.len() {
        2 => TypeId::pair(elem_ty, elem_ty).unwrap_or(elem_ty),
        3 | 4 => TypeId::multi(elem_ty, elems.len() as u8).unwrap_or(elem_ty),
        _ => elem_ty,
    }
}

fn emit_tuple_sve_op(
    bx: &mut WzBuilder<'_, '_>,
    op: SveOpCode,
    imm: i32,
    args: &[ValueId],
    ret_ty: TypeId,
) -> ValueId {
    let data = SveData::from_op(op, PRED_NONE, 0, imm);
    let aux = {
        let mut st = bx.cx.state.borrow_mut();
        let func = st.module.defined_func_mut(bx.func).expect("defined func");
        let idx = u16::try_from(func.aux_sve.len()).expect("aux_sve pool overflow");
        func.aux_sve.push(data);
        idx
    };
    let words: Vec<u32> = args.iter().map(|v| v.raw()).collect();
    bx.emit_inst(Opcode::SveOp, ret_ty, &words, aux, InstFlags::NONE)
}
