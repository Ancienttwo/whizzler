//! Extended pre-isel SIMD legalization for `wz-x86_64`:
//! - Wide-vector splitting for `VecSwizzle`, `VecMaskedLoad`, `VecMaskedStore`, `ZExt`, and `SExt`
//! - Pre-split lane-wise lowering for non-`ZExt`/`SExt` vector casts (`Trunc`, `FPTrunc`, `FPExt`,
//!   `SIToFP`, `UIToFP`, `FPToSI`, `FPToUI`, `FPToSISat`, `FPToUISat`)
//! - Post-split lowering for vector `Bswap`, `BitRev`, `Ctz`, `Popcnt`, `Rotl`, `Rotr`, `FCopySign`,
//!   IEEE-754 branchless `FFloor`/`FCeil`/`FTrunc`/`FRound` (fused to hardware `roundps`/`vroundps`/
//!   `vrndscaleps` on SSE4.1+/AVX+/AVX-512), packed `ZExt`/`SExt` widening (fused to `vinserti128`/
//!   `vinserti64x4`), non-FMA vector `Fma` (via scalar `Fma` -> `fmaf`/`fma`), and vector div/rem.
//!
//! Zero `unsafe` code.

use rustc_hash::FxHashMap;
use wz_ir::{
    FCmpPred, Function, ICmpPred, Inst, InstFlags, InstId, LaneType, Opcode, TypeId, ValueId,
    VecWidth as IrVecWidth,
};
use wz_target::X86_64Features;

use crate::CodegenError;

use super::{
    compute_reachable_rpo, emit_const_int_before, emit_const_vec_before, emit_vec_shuffle_before,
    halve_vec_type, insert_inst_with_val, insert_void_inst, is_f16_ty, iter_value_uses,
    resolve_scalar, rewrite_operand,
};

/// Returns `true` if `features` supports native hardware vector FMA at IR width `w`.
pub(super) fn has_hw_vec_fma_ir(w: IrVecWidth, f: X86_64Features) -> bool {
    match w {
        IrVecWidth::V512 => f.supports_avx512(),
        IrVecWidth::V128 | IrVecWidth::V256 => {
            (f.fma && f.supports_avx()) || (f.supports_avx512() && f.avx512vl)
        }
    }
}

fn is_pre_split_vec_cast(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Trunc
            | Opcode::FPTrunc
            | Opcode::FPExt
            | Opcode::SIToFP
            | Opcode::UIToFP
            | Opcode::FPToSI
            | Opcode::FPToUI
            | Opcode::FPToSISat
            | Opcode::FPToUISat
    )
}

fn is_post_split_vec_op(op: Opcode, res_ty: TypeId, features: X86_64Features) -> bool {
    let Some((ir_w, lane, _)) = res_ty.vec_info() else {
        return false;
    };
    if lane == LaneType::F16 {
        return false;
    }
    match op {
        Opcode::Bswap
        | Opcode::BitRev
        | Opcode::Ctz
        | Opcode::Popcnt
        | Opcode::Rotl
        | Opcode::Rotr
        | Opcode::SDiv
        | Opcode::UDiv
        | Opcode::SRem
        | Opcode::URem
        | Opcode::FRem
        | Opcode::FCopySign
        | Opcode::FCeil
        | Opcode::FFloor
        | Opcode::FTrunc
        | Opcode::FRound
        | Opcode::ZExt
        | Opcode::SExt => true,
        Opcode::Fma => !has_hw_vec_fma_ir(ir_w, features),
        _ => false,
    }
}

/// Returns `true` if `func` contains any vector parity op that requires pre-split or post-split
/// legalization before `isel`.
pub(super) fn needs_ext_legalization(func: &Function, features: X86_64Features) -> bool {
    let (rpo, _) = compute_reachable_rpo(func);
    for bb in rpo {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let res_ty = if inst.result.is_valid() {
                func.value_type(inst.result).unwrap_or(TypeId::VOID)
            } else {
                TypeId::VOID
            };
            if is_pre_split_vec_cast(inst.op) && res_ty.is_vec() && !is_f16_ty(res_ty) {
                let raw = func.inst_raw_operands(&inst);
                let src_ok = raw
                    .first()
                    .and_then(|&w| func.value_type(ValueId::new(w)))
                    .is_some_and(|st| st.is_vec() && !is_f16_ty(st));
                if src_ok {
                    return true;
                }
            }
            if is_post_split_vec_op(inst.op, res_ty, features) {
                return true;
            }
        }
    }
    false
}

/// Lowers vector casts other than `ZExt`/`SExt`/`Bitcast` into lane-wise scalar casts BEFORE
/// wide-vector splitting so cross-width casts (`V128 <-> V256 <-> V512`) split automatically.
pub(super) fn pre_split_legalize(func: &mut Function) -> Result<(), CodegenError> {
    let (rpo, _) = compute_reachable_rpo(func);
    let mut remap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut to_unlink: Vec<InstId> = Vec::new();

    for &bb in &rpo {
        let inst_ids: Vec<InstId> = func.block_insts(bb).collect();
        for iid in inst_ids {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                continue;
            }
            if !remap.is_empty() {
                for (site, v) in iter_value_uses(func, &inst) {
                    let nv = resolve_scalar(&remap, v);
                    if nv != v {
                        rewrite_operand(func, iid, site, nv);
                    }
                }
            }
            let inst = func.insts[iid.index()];
            if !is_pre_split_vec_cast(inst.op) || !inst.result.is_valid() {
                continue;
            }
            let res_ty = func.value_type(inst.result).unwrap_or(TypeId::VOID);
            if !res_ty.is_vec() || is_f16_ty(res_ty) {
                continue;
            }
            let raw = func.inst_raw_operands(&inst).to_vec();
            if raw.is_empty() {
                continue;
            }
            let src_v = ValueId::new(raw[0]);
            let src_ty = func.value_type(src_v).unwrap_or(TypeId::VOID);
            if !src_ty.is_vec() || is_f16_ty(src_ty) {
                continue;
            }
            let replacement = lower_lane_wise(func, iid, inst, &[src_v], res_ty)?;
            remap.insert(inst.result, replacement);
            to_unlink.push(iid);
        }
    }

    finish_remap(func, &rpo, &remap, to_unlink);
    Ok(())
}

/// Splits extended wide-vector instructions (`VecSwizzle`, `VecMaskedLoad`, `VecMaskedStore`,
/// `ZExt`, `SExt`) during `split_vec_width`.
#[allow(clippy::too_many_arguments)]
pub(super) fn lower_wide_ext_inst(
    func: &mut Function,
    iid: InstId,
    inst: Inst,
    res_ty: TypeId,
    wide: IrVecWidth,
    half: IrVecWidth,
    split_map: &mut FxHashMap<ValueId, (ValueId, ValueId)>,
    scalar_remap: &mut FxHashMap<ValueId, ValueId>,
) -> Result<(), CodegenError> {
    let raw_ops = func.inst_raw_operands(&inst).to_vec();
    let get_split = |v: ValueId,
                     map: &FxHashMap<ValueId, (ValueId, ValueId)>|
     -> Result<(ValueId, ValueId), CodegenError> {
        map.get(&v).copied().ok_or_else(|| {
            CodegenError::new(format!(
                "wz-x86_64 vec_legalize_ext: missing split value for {v} in {}",
                inst.op.as_str()
            ))
        })
    };

    match inst.op {
        Opcode::VecSwizzle => {
            let half_ty = halve_vec_type(res_ty, wide, half).ok_or_else(|| {
                CodegenError::new("wz-x86_64 vec_legalize_ext: VecSwizzle type mismatch".to_owned())
            })?;
            let (_, lane, half_lanes) = half_ty.vec_info().unwrap();
            let (t_lo, t_hi) = get_split(ValueId::new(raw_ops[0]), split_map)?;
            let (i_lo, i_hi) = get_split(ValueId::new(raw_ops[1]), split_map)?;
            let idx_half_ty = func.value_type(i_lo).unwrap_or(TypeId::vec(half, lane.mask_lane()));
            let (_, idx_lane, _) = idx_half_ty.vec_info().unwrap();
            let c_half = emit_splat_const_vec(func, iid, idx_half_ty, idx_lane, u64::from(half_lanes));

            let mut make_half = |cur_i: ValueId| -> ValueId {
                let p0 = insert_inst_with_val(
                    func,
                    iid,
                    Opcode::VecSwizzle,
                    InstFlags::NONE,
                    half_ty,
                    &[t_lo.raw(), cur_i.raw()],
                    0,
                )
                .1;
                let adj_i = insert_inst_with_val(
                    func,
                    iid,
                    Opcode::Sub,
                    InstFlags::NONE,
                    idx_half_ty,
                    &[cur_i.raw(), c_half.raw()],
                    0,
                )
                .1;
                let p1 = insert_inst_with_val(
                    func,
                    iid,
                    Opcode::VecSwizzle,
                    InstFlags::NONE,
                    half_ty,
                    &[t_hi.raw(), adj_i.raw()],
                    0,
                )
                .1;
                if lane.is_int() {
                    insert_inst_with_val(
                        func,
                        iid,
                        Opcode::Or,
                        InstFlags::NONE,
                        half_ty,
                        &[p0.raw(), p1.raw()],
                        0,
                    )
                    .1
                } else {
                    let int_ty = TypeId::vec(half, lane.mask_lane());
                    let b0 = insert_inst_with_val(
                        func,
                        iid,
                        Opcode::Bitcast,
                        InstFlags::NONE,
                        int_ty,
                        &[p0.raw()],
                        0,
                    )
                    .1;
                    let b1 = insert_inst_with_val(
                        func,
                        iid,
                        Opcode::Bitcast,
                        InstFlags::NONE,
                        int_ty,
                        &[p1.raw()],
                        0,
                    )
                    .1;
                    let bo = insert_inst_with_val(
                        func,
                        iid,
                        Opcode::Or,
                        InstFlags::NONE,
                        int_ty,
                        &[b0.raw(), b1.raw()],
                        0,
                    )
                    .1;
                    insert_inst_with_val(
                        func,
                        iid,
                        Opcode::Bitcast,
                        InstFlags::NONE,
                        half_ty,
                        &[bo.raw()],
                        0,
                    )
                    .1
                }
            };

            let out_lo = make_half(i_lo);
            let out_hi = make_half(i_hi);
            split_map.insert(inst.result, (out_lo, out_hi));
        }

        Opcode::VecMaskedLoad => {
            let half_ty = halve_vec_type(res_ty, wide, half).ok_or_else(|| {
                CodegenError::new(
                    "wz-x86_64 vec_legalize_ext: VecMaskedLoad type mismatch".to_owned(),
                )
            })?;
            let ptr = resolve_scalar(scalar_remap, ValueId::new(raw_ops[0]));
            let (m_lo, m_hi) = get_split(ValueId::new(raw_ops[1]), split_map)?;
            let (p_lo, p_hi) = get_split(ValueId::new(raw_ops[2]), split_map)?;
            let align = raw_ops.get(3).copied().unwrap_or(1);
            let half_bytes = half.bytes();
            let sub_align = align.min(half_bytes).max(1);
            let lo = insert_inst_with_val(
                func,
                iid,
                Opcode::VecMaskedLoad,
                inst.flags,
                half_ty,
                &[ptr.raw(), m_lo.raw(), p_lo.raw(), sub_align],
                inst.aux,
            )
            .1;
            let off = emit_const_int_before(func, iid, TypeId::I64, u128::from(half_bytes));
            let ptr_hi = insert_inst_with_val(
                func,
                iid,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[ptr.raw(), off.raw()],
                0,
            )
            .1;
            let hi = insert_inst_with_val(
                func,
                iid,
                Opcode::VecMaskedLoad,
                inst.flags,
                half_ty,
                &[ptr_hi.raw(), m_hi.raw(), p_hi.raw(), sub_align],
                inst.aux,
            )
            .1;
            split_map.insert(inst.result, (lo, hi));
        }

        Opcode::VecMaskedStore => {
            let ptr = resolve_scalar(scalar_remap, ValueId::new(raw_ops[0]));
            let (m_lo, m_hi) = get_split(ValueId::new(raw_ops[1]), split_map)?;
            let (v_lo, v_hi) = get_split(ValueId::new(raw_ops[2]), split_map)?;
            let align = raw_ops.get(3).copied().unwrap_or(1);
            let half_bytes = half.bytes();
            let sub_align = align.min(half_bytes).max(1);
            insert_void_inst(
                func,
                iid,
                Opcode::VecMaskedStore,
                inst.flags,
                &[ptr.raw(), m_lo.raw(), v_lo.raw(), sub_align],
                inst.aux,
            );
            let off = emit_const_int_before(func, iid, TypeId::I64, u128::from(half_bytes));
            let ptr_hi = insert_inst_with_val(
                func,
                iid,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[ptr.raw(), off.raw()],
                0,
            )
            .1;
            insert_void_inst(
                func,
                iid,
                Opcode::VecMaskedStore,
                inst.flags,
                &[ptr_hi.raw(), m_hi.raw(), v_hi.raw(), sub_align],
                inst.aux,
            );
        }

        Opcode::ZExt | Opcode::SExt => {
            let half_ty = halve_vec_type(res_ty, wide, half).ok_or_else(|| {
                CodegenError::new("wz-x86_64 vec_legalize_ext: ZExt/SExt type mismatch".to_owned())
            })?;
            let (_, dst_lane, _) = half_ty.vec_info().unwrap();
            let src_v = resolve_scalar(scalar_remap, ValueId::new(raw_ops[0]));
            let src_ty = func.value_type(src_v).unwrap_or(TypeId::VOID);
            let (src_w, src_lane, _) = src_ty.vec_info().ok_or_else(|| {
                CodegenError::new(
                    "wz-x86_64 vec_legalize_ext: ZExt/SExt non-vector source".to_owned(),
                )
            })?;
            let signed = inst.op == Opcode::SExt;
            if src_w == half && dst_lane.bits() == src_lane.bits() * 2 {
                let (lo, hi) = emit_punpck_widen_2x(func, iid, src_v, src_w, src_lane, dst_lane, signed)?;
                split_map.insert(inst.result, (lo, hi));
            } else if src_w == IrVecWidth::V128
                && wide == IrVecWidth::V512
                && dst_lane.bits() == src_lane.bits() * 4
            {
                let mid_lane = double_int_lane(src_lane)?;
                let (m_lo, m_hi) =
                    emit_punpck_widen_2x(func, iid, src_v, IrVecWidth::V128, src_lane, mid_lane, signed)?;
                let lo = insert_inst_with_val(
                    func,
                    iid,
                    inst.op,
                    InstFlags::NONE,
                    half_ty,
                    &[m_lo.raw()],
                    0,
                )
                .1;
                let hi = insert_inst_with_val(
                    func,
                    iid,
                    inst.op,
                    InstFlags::NONE,
                    half_ty,
                    &[m_hi.raw()],
                    0,
                )
                .1;
                split_map.insert(inst.result, (lo, hi));
            } else {
                return Err(CodegenError::unsupported(
                    "wide-vector ZExt/SExt lane ratio",
                ));
            }
        }

        other => {
            return Err(CodegenError::unsupported(&format!(
                "wide-vector legalization for {} ({wide})",
                other.as_str()
            )));
        }
    }
    Ok(())
}

/// Lowers remaining hardware-width vector parity ops (`Bswap`, `BitRev`, `Ctz`, `Popcnt`,
/// `Rotl`, `Rotr`, `FCopySign`, `FFloor`/`FCeil`/`FTrunc`/`FRound`, `ZExt`/`SExt`, non-FMA
/// vector `Fma`, and vector div/rem) after wide-vector splitting and `f16` legalization.
pub(super) fn post_split_legalize(
    func: &mut Function,
    features: X86_64Features,
) -> Result<(), CodegenError> {
    let (rpo, _) = compute_reachable_rpo(func);
    let mut remap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut to_unlink: Vec<InstId> = Vec::new();

    for &bb in &rpo {
        let inst_ids: Vec<InstId> = func.block_insts(bb).collect();
        for iid in inst_ids {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                continue;
            }
            if !remap.is_empty() {
                for (site, v) in iter_value_uses(func, &inst) {
                    let nv = resolve_scalar(&remap, v);
                    if nv != v {
                        rewrite_operand(func, iid, site, nv);
                    }
                }
            }
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() {
                continue;
            }
            let res_ty = func.value_type(inst.result).unwrap_or(TypeId::VOID);
            if !is_post_split_vec_op(inst.op, res_ty, features) {
                continue;
            }
            let (ir_w, lane, _) = res_ty.vec_info().unwrap();
            let raw = func.inst_raw_operands(&inst).to_vec();
            let replacement = match inst.op {
                Opcode::Popcnt => insert_inst_with_val(
                    func,
                    iid,
                    Opcode::VecPopcnt,
                    InstFlags::NONE,
                    res_ty,
                    &[raw[0]],
                    0,
                )
                .1,
                Opcode::Ctz => lower_vec_ctz(func, iid, ValueId::new(raw[0]), res_ty, lane),
                Opcode::Bswap => {
                    lower_vec_bswap(func, iid, ValueId::new(raw[0]), ir_w, lane, features)?
                }
                Opcode::BitRev => {
                    lower_vec_bitrev(func, iid, ValueId::new(raw[0]), ir_w, lane, features)?
                }
                Opcode::Rotl | Opcode::Rotr => lower_vec_rotate(
                    func,
                    iid,
                    inst.op == Opcode::Rotl,
                    ValueId::new(raw[0]),
                    ValueId::new(raw[1]),
                    res_ty,
                    lane,
                ),
                Opcode::FCopySign => lower_vec_fcopysign(
                    func,
                    iid,
                    ValueId::new(raw[0]),
                    ValueId::new(raw[1]),
                    ir_w,
                    lane,
                ),
                Opcode::FFloor | Opcode::FCeil | Opcode::FTrunc | Opcode::FRound => {
                    lower_vec_round_ieee754(func, iid, inst.op, ValueId::new(raw[0]), ir_w, lane)?
                }
                Opcode::ZExt | Opcode::SExt => lower_vec_widen_legal(
                    func,
                    iid,
                    ValueId::new(raw[0]),
                    ir_w,
                    lane,
                    inst.op == Opcode::SExt,
                )?,
                Opcode::Fma => lower_lane_wise(
                    func,
                    iid,
                    inst,
                    &[
                        ValueId::new(raw[0]),
                        ValueId::new(raw[1]),
                        ValueId::new(raw[2]),
                    ],
                    res_ty,
                )?,
                Opcode::SDiv | Opcode::UDiv | Opcode::SRem | Opcode::URem | Opcode::FRem => {
                    lower_lane_wise(
                        func,
                        iid,
                        inst,
                        &[ValueId::new(raw[0]), ValueId::new(raw[1])],
                        res_ty,
                    )?
                }
                _ => continue,
            };
            remap.insert(inst.result, replacement);
            to_unlink.push(iid);
        }
    }

    finish_remap(func, &rpo, &remap, to_unlink);
    Ok(())
}

// =============================================================================
// Shared IR Building Helpers
// =============================================================================

fn finish_remap(
    func: &mut Function,
    rpo: &[wz_ir::BlockId],
    remap: &FxHashMap<ValueId, ValueId>,
    to_unlink: Vec<InstId>,
) {
    if !remap.is_empty() {
        for &bb in rpo {
            let phis: Vec<InstId> = func
                .block_insts(bb)
                .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
                .collect();
            for phi_id in phis {
                let inst = func.insts[phi_id.index()];
                let incomings = func.phi_incomings(&inst);
                let mut changed = false;
                let mut words = Vec::with_capacity(incomings.len() * 2);
                for (pred_bb, val) in incomings {
                    let nv = resolve_scalar(remap, val);
                    if nv != val {
                        changed = true;
                    }
                    words.push(pred_bb.raw());
                    words.push(nv.raw());
                }
                if changed {
                    let (s, l) = func.push_operands(&words);
                    func.insts[phi_id.index()].ops_start = s;
                    func.insts[phi_id.index()].ops_len = l;
                }
            }
        }
    }
    for iid in to_unlink {
        let res = func.insts[iid.index()].result;
        if res.is_valid() {
            func.values[res.index()].ty = TypeId::VOID;
        }
        func.unlink_inst(iid);
    }
}

fn emit_splat_const_vec(
    func: &mut Function,
    before: InstId,
    ty: TypeId,
    lane: LaneType,
    val: u64,
) -> ValueId {
    let (ir_w, _, _) = ty.vec_info().expect("expected vector type");
    let total = ir_w.bytes() as usize;
    let step = lane.bytes() as usize;
    let le = val.to_le_bytes();
    let mut bytes = [0u8; 64];
    for chunk in bytes[..total].chunks_exact_mut(step) {
        chunk.copy_from_slice(&le[..step]);
    }
    emit_const_vec_before(func, before, ty, bytes, total as u8)
}

fn double_int_lane(lane: LaneType) -> Result<LaneType, CodegenError> {
    match lane {
        LaneType::I8 => Ok(LaneType::I16),
        LaneType::I16 => Ok(LaneType::I32),
        LaneType::I32 => Ok(LaneType::I64),
        _ => Err(CodegenError::unsupported("cannot double integer lane width")),
    }
}

fn lower_lane_wise(
    func: &mut Function,
    before: InstId,
    orig: Inst,
    operands: &[ValueId],
    res_ty: TypeId,
) -> Result<ValueId, CodegenError> {
    let (_, res_lane, lanes) = res_ty.vec_info().ok_or_else(|| {
        CodegenError::new("wz-x86_64 vec_legalize_ext: expected vector result".to_owned())
    })?;
    let scalar_res_ty = res_lane.scalar_type();
    let mut acc =
        insert_inst_with_val(func, before, Opcode::ConstZero, InstFlags::NONE, res_ty, &[], 0).1;
    let mut scalar_ops = Vec::with_capacity(operands.len());
    for idx in 0..lanes {
        scalar_ops.clear();
        for &op_v in operands {
            let op_ty = func.value_type(op_v).unwrap_or(TypeId::VOID);
            let (_, op_lane, _) = op_ty.vec_info().ok_or_else(|| {
                CodegenError::new("wz-x86_64 vec_legalize_ext: expected vector operand".to_owned())
            })?;
            let ext = insert_inst_with_val(
                func,
                before,
                Opcode::VecExtractLane,
                InstFlags::NONE,
                op_lane.scalar_type(),
                &[op_v.raw()],
                u16::from(idx),
            )
            .1;
            scalar_ops.push(ext.raw());
        }
        let s_res = insert_inst_with_val(
            func,
            before,
            orig.op,
            orig.flags,
            scalar_res_ty,
            &scalar_ops,
            orig.aux,
        )
        .1;
        acc = insert_inst_with_val(
            func,
            before,
            Opcode::VecInsertLane,
            InstFlags::NONE,
            res_ty,
            &[acc.raw(), s_res.raw()],
            u16::from(idx),
        )
        .1;
    }
    Ok(acc)
}

// =============================================================================
// Bitwise & Integer Vector Parity Lowerings (Ctz, Bswap, BitRev, Rotl/Rotr)
// =============================================================================

fn lower_vec_ctz(
    func: &mut Function,
    before: InstId,
    x: ValueId,
    ty: TypeId,
    lane: LaneType,
) -> ValueId {
    let one = emit_splat_const_vec(func, before, ty, lane, 1);
    let xm1 = insert_inst_with_val(
        func,
        before,
        Opcode::Sub,
        InstFlags::NONE,
        ty,
        &[x.raw(), one.raw()],
        0,
    )
    .1;
    let nx = insert_inst_with_val(func, before, Opcode::Not, InstFlags::NONE, ty, &[x.raw()], 0).1;
    let mask = insert_inst_with_val(
        func,
        before,
        Opcode::And,
        InstFlags::NONE,
        ty,
        &[nx.raw(), xm1.raw()],
        0,
    )
    .1;
    insert_inst_with_val(
        func,
        before,
        Opcode::VecPopcnt,
        InstFlags::NONE,
        ty,
        &[mask.raw()],
        0,
    )
    .1
}

fn emit_sse2_bswap_i16_v128(func: &mut Function, before: InstId, x_i16: ValueId) -> ValueId {
    let x32 = insert_inst_with_val(
        func,
        before,
        Opcode::Bitcast,
        InstFlags::NONE,
        TypeId::V128_I32,
        &[x_i16.raw()],
        0,
    )
    .1;
    let c8 = emit_splat_const_vec(func, before, TypeId::V128_I32, LaneType::I32, 8);
    let m00ff = emit_splat_const_vec(func, before, TypeId::V128_I32, LaneType::I32, 0x00FF_00FF);
    let lo_in_hi = insert_inst_with_val(
        func,
        before,
        Opcode::And,
        InstFlags::NONE,
        TypeId::V128_I32,
        &[x32.raw(), m00ff.raw()],
        0,
    )
    .1;
    let shl8 = insert_inst_with_val(
        func,
        before,
        Opcode::Shl,
        InstFlags::NONE,
        TypeId::V128_I32,
        &[lo_in_hi.raw(), c8.raw()],
        0,
    )
    .1;
    let shr8 = insert_inst_with_val(
        func,
        before,
        Opcode::LShr,
        InstFlags::NONE,
        TypeId::V128_I32,
        &[x32.raw(), c8.raw()],
        0,
    )
    .1;
    let hi_in_lo = insert_inst_with_val(
        func,
        before,
        Opcode::And,
        InstFlags::NONE,
        TypeId::V128_I32,
        &[shr8.raw(), m00ff.raw()],
        0,
    )
    .1;
    let swapped = insert_inst_with_val(
        func,
        before,
        Opcode::Or,
        InstFlags::NONE,
        TypeId::V128_I32,
        &[shl8.raw(), hi_in_lo.raw()],
        0,
    )
    .1;
    insert_inst_with_val(
        func,
        before,
        Opcode::Bitcast,
        InstFlags::NONE,
        TypeId::V128_I16,
        &[swapped.raw()],
        0,
    )
    .1
}

fn lower_vec_bswap(
    func: &mut Function,
    before: InstId,
    x: ValueId,
    ir_w: IrVecWidth,
    lane: LaneType,
    features: X86_64Features,
) -> Result<ValueId, CodegenError> {
    if !matches!(lane, LaneType::I16 | LaneType::I32 | LaneType::I64) {
        return Err(CodegenError::unsupported("vector bswap lane"));
    }
    let ty = TypeId::vec(ir_w, lane);
    if features.ssse3 || ir_w != IrVecWidth::V128 {
        let i8_ty = TypeId::vec(ir_w, LaneType::I8);
        let xb = insert_inst_with_val(
            func,
            before,
            Opcode::Bitcast,
            InstFlags::NONE,
            i8_ty,
            &[x.raw()],
            0,
        )
        .1;
        let total = ir_w.bytes() as usize;
        let eb = lane.bytes() as usize;
        let mut mask = Vec::with_capacity(total);
        for base in (0..total).step_by(eb) {
            for k in (0..eb).rev() {
                mask.push((base + k) as u8);
            }
        }
        let shuf = emit_vec_shuffle_before(func, before, i8_ty, xb, xb, &mask)?;
        return Ok(insert_inst_with_val(
            func,
            before,
            Opcode::Bitcast,
            InstFlags::NONE,
            ty,
            &[shuf.raw()],
            0,
        )
        .1);
    }

    // Pure baseline SSE2 `V128`: byte-swap within each 16-bit word, then permute words via `pshuflw`/`pshufhw`.
    let x16 = if lane == LaneType::I16 {
        x
    } else {
        insert_inst_with_val(
            func,
            before,
            Opcode::Bitcast,
            InstFlags::NONE,
            TypeId::V128_I16,
            &[x.raw()],
            0,
        )
        .1
    };
    let w16 = emit_sse2_bswap_i16_v128(func, before, x16);
    match lane {
        LaneType::I16 => Ok(w16),
        LaneType::I32 => {
            let shuf = emit_vec_shuffle_before(
                func,
                before,
                TypeId::V128_I16,
                w16,
                w16,
                &[1, 0, 3, 2, 5, 4, 7, 6],
            )?;
            Ok(insert_inst_with_val(
                func,
                before,
                Opcode::Bitcast,
                InstFlags::NONE,
                TypeId::V128_I32,
                &[shuf.raw()],
                0,
            )
            .1)
        }
        LaneType::I64 => {
            let shuf = emit_vec_shuffle_before(
                func,
                before,
                TypeId::V128_I16,
                w16,
                w16,
                &[3, 2, 1, 0, 7, 6, 5, 4],
            )?;
            Ok(insert_inst_with_val(
                func,
                before,
                Opcode::Bitcast,
                InstFlags::NONE,
                TypeId::V128_I64,
                &[shuf.raw()],
                0,
            )
            .1)
        }
        _ => unreachable!(),
    }
}

fn lower_vec_bitrev(
    func: &mut Function,
    before: InstId,
    x: ValueId,
    ir_w: IrVecWidth,
    lane: LaneType,
    features: X86_64Features,
) -> Result<ValueId, CodegenError> {
    if !lane.is_int() {
        return Err(CodegenError::unsupported("vector bitrev on non-integer lane"));
    }
    let ty = TypeId::vec(ir_w, lane);
    let i8_ty = TypeId::vec(ir_w, LaneType::I8);
    let i32_ty = TypeId::vec(ir_w, LaneType::I32);
    let use_nibble_lut =
        (ir_w == IrVecWidth::V512 && features.avx512bw) || (ir_w != IrVecWidth::V512 && features.ssse3);

    let rev_bytes = if use_nibble_lut {
        const REV_LO: [u8; 16] = [
            0x0, 0x8, 0x4, 0xC, 0x2, 0xA, 0x6, 0xE, 0x1, 0x9, 0x5, 0xD, 0x3, 0xB, 0x7, 0xF,
        ];
        let total = ir_w.bytes() as usize;
        let mut lo_buf = [0u8; 64];
        let mut hi_buf = [0u8; 64];
        for i in 0..total {
            lo_buf[i] = REV_LO[i & 15];
            hi_buf[i] = REV_LO[i & 15] << 4;
        }
        let lut_lo = emit_const_vec_before(func, before, i8_ty, lo_buf, total as u8);
        let lut_hi = emit_const_vec_before(func, before, i8_ty, hi_buf, total as u8);
        let m0f = emit_splat_const_vec(func, before, i8_ty, LaneType::I8, 0x0F);
        let xb = if lane == LaneType::I8 {
            x
        } else {
            insert_inst_with_val(func, before, Opcode::Bitcast, InstFlags::NONE, i8_ty, &[x.raw()], 0)
                .1
        };
        let x32 = if lane == LaneType::I32 {
            x
        } else {
            insert_inst_with_val(
                func,
                before,
                Opcode::Bitcast,
                InstFlags::NONE,
                i32_ty,
                &[x.raw()],
                0,
            )
            .1
        };
        let c4 = emit_splat_const_vec(func, before, i32_ty, LaneType::I32, 4);
        let shr4_32 = insert_inst_with_val(
            func,
            before,
            Opcode::LShr,
            InstFlags::NONE,
            i32_ty,
            &[x32.raw(), c4.raw()],
            0,
        )
        .1;
        let shr4_b = insert_inst_with_val(
            func,
            before,
            Opcode::Bitcast,
            InstFlags::NONE,
            i8_ty,
            &[shr4_32.raw()],
            0,
        )
        .1;
        let lo_nib = insert_inst_with_val(
            func,
            before,
            Opcode::And,
            InstFlags::NONE,
            i8_ty,
            &[xb.raw(), m0f.raw()],
            0,
        )
        .1;
        let hi_nib = insert_inst_with_val(
            func,
            before,
            Opcode::And,
            InstFlags::NONE,
            i8_ty,
            &[shr4_b.raw(), m0f.raw()],
            0,
        )
        .1;
        // Both `VecSwizzle` calls have 16B-repeated LUTs and `And(_, 0x0F)` indices -> 1-inst `SwizzleInLane16`!
        let r_hi = insert_inst_with_val(
            func,
            before,
            Opcode::VecSwizzle,
            InstFlags::NONE,
            i8_ty,
            &[lut_hi.raw(), lo_nib.raw()],
            0,
        )
        .1;
        let r_lo = insert_inst_with_val(
            func,
            before,
            Opcode::VecSwizzle,
            InstFlags::NONE,
            i8_ty,
            &[lut_lo.raw(), hi_nib.raw()],
            0,
        )
        .1;
        insert_inst_with_val(
            func,
            before,
            Opcode::Or,
            InstFlags::NONE,
            i8_ty,
            &[r_hi.raw(), r_lo.raw()],
            0,
        )
        .1
    } else {
        // Pure baseline SSE2 (or non-BW V512) SWAR per-byte bit reversal using 32-bit shifts/masks.
        let mut cur = if lane == LaneType::I32 {
            x
        } else {
            insert_inst_with_val(
                func,
                before,
                Opcode::Bitcast,
                InstFlags::NONE,
                i32_ty,
                &[x.raw()],
                0,
            )
            .1
        };
        for (sh, mask_v) in [(1u64, 0x5555_5555u64), (2, 0x3333_3333), (4, 0x0F0F_0F0F)] {
            let c_sh = emit_splat_const_vec(func, before, i32_ty, LaneType::I32, sh);
            let c_m = emit_splat_const_vec(func, before, i32_ty, LaneType::I32, mask_v);
            let r1 = insert_inst_with_val(
                func,
                before,
                Opcode::LShr,
                InstFlags::NONE,
                i32_ty,
                &[cur.raw(), c_sh.raw()],
                0,
            )
            .1;
            let r_part = insert_inst_with_val(
                func,
                before,
                Opcode::And,
                InstFlags::NONE,
                i32_ty,
                &[r1.raw(), c_m.raw()],
                0,
            )
            .1;
            let l1 = insert_inst_with_val(
                func,
                before,
                Opcode::And,
                InstFlags::NONE,
                i32_ty,
                &[cur.raw(), c_m.raw()],
                0,
            )
            .1;
            let l_part = insert_inst_with_val(
                func,
                before,
                Opcode::Shl,
                InstFlags::NONE,
                i32_ty,
                &[l1.raw(), c_sh.raw()],
                0,
            )
            .1;
            cur = insert_inst_with_val(
                func,
                before,
                Opcode::Or,
                InstFlags::NONE,
                i32_ty,
                &[r_part.raw(), l_part.raw()],
                0,
            )
            .1;
        }
        insert_inst_with_val(
            func,
            before,
            Opcode::Bitcast,
            InstFlags::NONE,
            i8_ty,
            &[cur.raw()],
            0,
        )
        .1
    };

    if lane == LaneType::I8 {
        return Ok(rev_bytes);
    }
    let as_lane = insert_inst_with_val(
        func,
        before,
        Opcode::Bitcast,
        InstFlags::NONE,
        ty,
        &[rev_bytes.raw()],
        0,
    )
    .1;
    lower_vec_bswap(func, before, as_lane, ir_w, lane, features)
}

fn lower_vec_rotate(
    func: &mut Function,
    before: InstId,
    is_left: bool,
    a: ValueId,
    b: ValueId,
    ty: TypeId,
    lane: LaneType,
) -> ValueId {
    let mask_val = u64::from(lane.bits()) - 1;
    let c_mask = emit_splat_const_vec(func, before, ty, lane, mask_val);
    let zero = insert_inst_with_val(func, before, Opcode::ConstZero, InstFlags::NONE, ty, &[], 0).1;
    let amt = insert_inst_with_val(
        func,
        before,
        Opcode::And,
        InstFlags::NONE,
        ty,
        &[b.raw(), c_mask.raw()],
        0,
    )
    .1;
    let neg_b = insert_inst_with_val(
        func,
        before,
        Opcode::Sub,
        InstFlags::NONE,
        ty,
        &[zero.raw(), b.raw()],
        0,
    )
    .1;
    let inv = insert_inst_with_val(
        func,
        before,
        Opcode::And,
        InstFlags::NONE,
        ty,
        &[neg_b.raw(), c_mask.raw()],
        0,
    )
    .1;
    let (op1, op2) = if is_left {
        (Opcode::Shl, Opcode::LShr)
    } else {
        (Opcode::LShr, Opcode::Shl)
    };
    let p1 = insert_inst_with_val(func, before, op1, InstFlags::NONE, ty, &[a.raw(), amt.raw()], 0).1;
    let p2 = insert_inst_with_val(func, before, op2, InstFlags::NONE, ty, &[a.raw(), inv.raw()], 0).1;
    insert_inst_with_val(
        func,
        before,
        Opcode::Or,
        InstFlags::NONE,
        ty,
        &[p1.raw(), p2.raw()],
        0,
    )
    .1
}

// =============================================================================
// Floating-Point Vector Parity Lowerings (FCopySign, FFloor/FCeil/FTrunc/FRound)
// =============================================================================

fn lower_vec_fcopysign(
    func: &mut Function,
    before: InstId,
    a: ValueId,
    b: ValueId,
    ir_w: IrVecWidth,
    lane: LaneType,
) -> ValueId {
    let ty = TypeId::vec(ir_w, lane);
    let int_lane = lane.mask_lane();
    let int_ty = TypeId::vec(ir_w, int_lane);
    let (abs_bits, sign_bits) = if lane == LaneType::F64 {
        (0x7FFF_FFFF_FFFF_FFFFu64, 0x8000_0000_0000_0000u64)
    } else {
        (0x7FFF_FFFFu64, 0x8000_0000u64)
    };
    let c_abs = emit_splat_const_vec(func, before, int_ty, int_lane, abs_bits);
    let c_sign = emit_splat_const_vec(func, before, int_ty, int_lane, sign_bits);
    let ai = insert_inst_with_val(func, before, Opcode::Bitcast, InstFlags::NONE, int_ty, &[a.raw()], 0).1;
    let bi = insert_inst_with_val(func, before, Opcode::Bitcast, InstFlags::NONE, int_ty, &[b.raw()], 0).1;
    let mag = insert_inst_with_val(func, before, Opcode::And, InstFlags::NONE, int_ty, &[ai.raw(), c_abs.raw()], 0).1;
    let sgn = insert_inst_with_val(func, before, Opcode::And, InstFlags::NONE, int_ty, &[bi.raw(), c_sign.raw()], 0).1;
    let comb = insert_inst_with_val(func, before, Opcode::Or, InstFlags::NONE, int_ty, &[mag.raw(), sgn.raw()], 0).1;
    insert_inst_with_val(func, before, Opcode::Bitcast, InstFlags::NONE, ty, &[comb.raw()], 0).1
}

/// Lowers vector `FFloor`, `FCeil`, `FTrunc`, and `FRound` (ties away from zero) into exact
/// branchless IEEE-754 vector IR.
///
/// On baseline SSE2, this executes directly with zero libcalls and exact IEEE-754 parity
/// (including `-0.0`, `±Inf`, `NaN`, subnormals, and `|x| >= 2^23`/`2^52`).
/// On SSE4.1 / AVX / AVX2 / AVX-512, `isel/simd.rs::match_vec_round` pattern-matches this
/// exact IR tree and emits hardware `roundps`/`roundpd`, `vroundps`/`vroundpd`, or
/// `vrndscaleps`/`vrndscalepd`, and `VCode::eliminate_dead_insts` deletes all dead nodes.
fn lower_vec_round_ieee754(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    x: ValueId,
    ir_w: IrVecWidth,
    lane: LaneType,
) -> Result<ValueId, CodegenError> {
    if !matches!(lane, LaneType::F32 | LaneType::F64) {
        return Err(CodegenError::unsupported("vector rounding lane"));
    }
    let ty = TypeId::vec(ir_w, lane);
    let int_lane = lane.mask_lane();
    let int_ty = TypeId::vec(ir_w, int_lane);
    let (abs_bits, sign_bits, magic_bits, one_bits, half_m1_bits) = if lane == LaneType::F64 {
        (
            0x7FFF_FFFF_FFFF_FFFFu64,
            0x8000_0000_0000_0000u64,
            0x4330_0000_0000_0000u64,
            0x3FF0_0000_0000_0000u64,
            0x3FDF_FFFF_FFFF_FFFFu64,
        )
    } else {
        (
            0x7FFF_FFFFu64,
            0x8000_0000u64,
            0x4B00_0000u64,
            0x3F80_0000u64,
            0x3EFF_FFFFu64,
        )
    };

    let xb = insert_inst_with_val(func, before, Opcode::Bitcast, InstFlags::NONE, int_ty, &[x.raw()], 0).1;
    let abs_c = emit_splat_const_vec(func, before, int_ty, int_lane, abs_bits);
    let sign_c = emit_splat_const_vec(func, before, int_ty, int_lane, sign_bits);
    let magic_i = emit_splat_const_vec(func, before, int_ty, int_lane, magic_bits);
    let magic_f = emit_splat_const_vec(func, before, ty, lane, magic_bits);
    let one_i = emit_splat_const_vec(func, before, int_ty, int_lane, one_bits);

    let ax_i = insert_inst_with_val(func, before, Opcode::And, InstFlags::NONE, int_ty, &[xb.raw(), abs_c.raw()], 0).1;
    let sign = insert_inst_with_val(func, before, Opcode::And, InstFlags::NONE, int_ty, &[xb.raw(), sign_c.raw()], 0).1;
    let ax = insert_inst_with_val(func, before, Opcode::Bitcast, InstFlags::NONE, ty, &[ax_i.raw()], 0).1;
    let is_small = insert_inst_with_val(
        func,
        before,
        Opcode::ICmp,
        InstFlags::NONE,
        int_ty,
        &[ax_i.raw(), magic_i.raw()],
        ICmpPred::Ult as u16,
    )
    .1;

    let emit_ne = |func: &mut Function, base: ValueId| -> ValueId {
        let m = insert_inst_with_val(func, before, Opcode::FAdd, InstFlags::NONE, ty, &[base.raw(), magic_f.raw()], 0).1;
        insert_inst_with_val(func, before, Opcode::FSub, InstFlags::NONE, ty, &[m.raw(), magic_f.raw()], 0).1
    };
    let emit_or_sign = |func: &mut Function, v: ValueId| -> ValueId {
        let vi = insert_inst_with_val(func, before, Opcode::Bitcast, InstFlags::NONE, int_ty, &[v.raw()], 0).1;
        let s = insert_inst_with_val(func, before, Opcode::Or, InstFlags::NONE, int_ty, &[vi.raw(), sign.raw()], 0).1;
        insert_inst_with_val(func, before, Opcode::Bitcast, InstFlags::NONE, ty, &[s.raw()], 0).1
    };
    let emit_one_adj = |func: &mut Function, pred: FCmpPred, lhs: ValueId, rhs: ValueId| -> ValueId {
        let cmp = insert_inst_with_val(
            func,
            before,
            Opcode::FCmp,
            InstFlags::NONE,
            int_ty,
            &[lhs.raw(), rhs.raw()],
            pred as u16,
        )
        .1;
        let adj_i = insert_inst_with_val(func, before, Opcode::And, InstFlags::NONE, int_ty, &[cmp.raw(), one_i.raw()], 0).1;
        insert_inst_with_val(func, before, Opcode::Bitcast, InstFlags::NONE, ty, &[adj_i.raw()], 0).1
    };

    let res_small = match op {
        Opcode::FFloor => {
            let ne = emit_ne(func, ax);
            let sne = emit_or_sign(func, ne);
            let adj = emit_one_adj(func, FCmpPred::Ogt, sne, x);
            insert_inst_with_val(func, before, Opcode::FSub, InstFlags::NONE, ty, &[sne.raw(), adj.raw()], 0).1
        }
        Opcode::FCeil => {
            let ne = emit_ne(func, ax);
            let sne = emit_or_sign(func, ne);
            let adj = emit_one_adj(func, FCmpPred::Olt, sne, x);
            let raw = insert_inst_with_val(func, before, Opcode::FAdd, InstFlags::NONE, ty, &[sne.raw(), adj.raw()], 0).1;
            emit_or_sign(func, raw)
        }
        Opcode::FTrunc => {
            let ne = emit_ne(func, ax);
            let adj = emit_one_adj(func, FCmpPred::Ogt, ne, ax);
            let mag = insert_inst_with_val(func, before, Opcode::FSub, InstFlags::NONE, ty, &[ne.raw(), adj.raw()], 0).1;
            emit_or_sign(func, mag)
        }
        Opcode::FRound => {
            let half_f = emit_splat_const_vec(func, before, ty, lane, half_m1_bits);
            let ax_bias = insert_inst_with_val(func, before, Opcode::FAdd, InstFlags::NONE, ty, &[ax.raw(), half_f.raw()], 0).1;
            let ne = emit_ne(func, ax_bias);
            let adj = emit_one_adj(func, FCmpPred::Ogt, ne, ax_bias);
            let mag = insert_inst_with_val(func, before, Opcode::FSub, InstFlags::NONE, ty, &[ne.raw(), adj.raw()], 0).1;
            emit_or_sign(func, mag)
        }
        _ => unreachable!(),
    };

    Ok(insert_inst_with_val(
        func,
        before,
        Opcode::VecSelect,
        InstFlags::NONE,
        ty,
        &[is_small.raw(), res_small.raw(), x.raw()],
        0,
    )
    .1)
}

// =============================================================================
// Packed ZExt / SExt Vector Widening (punpck + I64 ConcatHalves)
// =============================================================================

/// Widens `src` of type `V<w, src_lane>` 2x into two vectors `(lo, hi)` of type `V<w, dst_lane>`
/// using packed interleave shuffles (`punpcklbw`/`punpckhbw`, `punpcklwd`/`punpckhwd`,
/// `punpckldq`/`punpckhdq`).
fn emit_punpck_widen_2x(
    func: &mut Function,
    before: InstId,
    src: ValueId,
    src_w: IrVecWidth,
    src_lane: LaneType,
    dst_lane: LaneType,
    signed: bool,
) -> Result<(ValueId, ValueId), CodegenError> {
    let src_ty = TypeId::vec(src_w, src_lane);
    let dst_half_ty = TypeId::vec(src_w, dst_lane);
    let lanes = (src_w.bytes() / src_lane.bytes()) as usize;
    let half_lanes = lanes / 2;

    let zero =
        insert_inst_with_val(func, before, Opcode::ConstZero, InstFlags::NONE, src_ty, &[], 0).1;
    let ext = if signed {
        insert_inst_with_val(
            func,
            before,
            Opcode::ICmp,
            InstFlags::NONE,
            src_ty,
            &[src.raw(), zero.raw()],
            ICmpPred::Slt as u16,
        )
        .1
    } else {
        zero
    };

    let mut lo_mask = Vec::with_capacity(lanes);
    let mut hi_mask = Vec::with_capacity(lanes);
    for i in 0..half_lanes {
        lo_mask.push(i as u8);
        lo_mask.push((lanes + i) as u8);
        hi_mask.push((half_lanes + i) as u8);
        hi_mask.push((lanes + half_lanes + i) as u8);
    }
    let raw_lo = emit_vec_shuffle_before(func, before, src_ty, src, ext, &lo_mask)?;
    let raw_hi = emit_vec_shuffle_before(func, before, src_ty, src, ext, &hi_mask)?;
    let lo = insert_inst_with_val(
        func,
        before,
        Opcode::Bitcast,
        InstFlags::NONE,
        dst_half_ty,
        &[raw_lo.raw()],
        0,
    )
    .1;
    let hi = insert_inst_with_val(
        func,
        before,
        Opcode::Bitcast,
        InstFlags::NONE,
        dst_half_ty,
        &[raw_hi.raw()],
        0,
    )
    .1;
    Ok((lo, hi))
}

/// Concatenates `(lo, hi)` of width `half_w` into one vector of width `dst_w` via an `I64`
/// extract/insert chain that `isel/simd.rs::match_vec_concat_halves` fuses into a single
/// `vinserti128` (`V256`) or `vinserti64x4` (`V512`).
fn emit_concat_halves_ir(
    func: &mut Function,
    before: InstId,
    lo: ValueId,
    hi: ValueId,
    half_w: IrVecWidth,
    dst_w: IrVecWidth,
    dst_lane: LaneType,
) -> ValueId {
    let half_i64_ty = TypeId::vec(half_w, LaneType::I64);
    let dst_i64_ty = TypeId::vec(dst_w, LaneType::I64);
    let dst_ty = TypeId::vec(dst_w, dst_lane);
    let half_q = (half_w.bytes() / 8) as u8;

    let lo_q = if dst_lane == LaneType::I64 {
        lo
    } else {
        insert_inst_with_val(
            func,
            before,
            Opcode::Bitcast,
            InstFlags::NONE,
            half_i64_ty,
            &[lo.raw()],
            0,
        )
        .1
    };
    let hi_q = if dst_lane == LaneType::I64 {
        hi
    } else {
        insert_inst_with_val(
            func,
            before,
            Opcode::Bitcast,
            InstFlags::NONE,
            half_i64_ty,
            &[hi.raw()],
            0,
        )
        .1
    };

    let mut acc = insert_inst_with_val(
        func,
        before,
        Opcode::ConstZero,
        InstFlags::NONE,
        dst_i64_ty,
        &[],
        0,
    )
    .1;
    for i in 0..half_q {
        let q = insert_inst_with_val(
            func,
            before,
            Opcode::VecExtractLane,
            InstFlags::NONE,
            TypeId::I64,
            &[lo_q.raw()],
            u16::from(i),
        )
        .1;
        acc = insert_inst_with_val(
            func,
            before,
            Opcode::VecInsertLane,
            InstFlags::NONE,
            dst_i64_ty,
            &[acc.raw(), q.raw()],
            u16::from(i),
        )
        .1;
    }
    for i in 0..half_q {
        let q = insert_inst_with_val(
            func,
            before,
            Opcode::VecExtractLane,
            InstFlags::NONE,
            TypeId::I64,
            &[hi_q.raw()],
            u16::from(i),
        )
        .1;
        acc = insert_inst_with_val(
            func,
            before,
            Opcode::VecInsertLane,
            InstFlags::NONE,
            dst_i64_ty,
            &[acc.raw(), q.raw()],
            u16::from(half_q + i),
        )
        .1;
    }

    if dst_lane == LaneType::I64 {
        acc
    } else {
        insert_inst_with_val(
            func,
            before,
            Opcode::Bitcast,
            InstFlags::NONE,
            dst_ty,
            &[acc.raw()],
            0,
        )
        .1
    }
}

fn lower_vec_widen_legal(
    func: &mut Function,
    before: InstId,
    src: ValueId,
    dst_w: IrVecWidth,
    dst_lane: LaneType,
    signed: bool,
) -> Result<ValueId, CodegenError> {
    let src_ty = func.value_type(src).unwrap_or(TypeId::VOID);
    let (src_w, src_lane, _) = src_ty.vec_info().ok_or_else(|| {
        CodegenError::new("wz-x86_64 vec_legalize_ext: ZExt/SExt non-vector source".to_owned())
    })?;
    if dst_lane.bits() == src_lane.bits() * 2 {
        let (lo, hi) = emit_punpck_widen_2x(func, before, src, src_w, src_lane, dst_lane, signed)?;
        return Ok(emit_concat_halves_ir(
            func, before, lo, hi, src_w, dst_w, dst_lane,
        ));
    }
    if src_w == IrVecWidth::V128
        && dst_w == IrVecWidth::V512
        && dst_lane.bits() == src_lane.bits() * 4
    {
        let mid_lane = double_int_lane(src_lane)?;
        let (m0, m1) =
            emit_punpck_widen_2x(func, before, src, IrVecWidth::V128, src_lane, mid_lane, signed)?;
        let (q0, q1) =
            emit_punpck_widen_2x(func, before, m0, IrVecWidth::V128, mid_lane, dst_lane, signed)?;
        let (q2, q3) =
            emit_punpck_widen_2x(func, before, m1, IrVecWidth::V128, mid_lane, dst_lane, signed)?;
        let lo256 = emit_concat_halves_ir(
            func,
            before,
            q0,
            q1,
            IrVecWidth::V128,
            IrVecWidth::V256,
            dst_lane,
        );
        let hi256 = emit_concat_halves_ir(
            func,
            before,
            q2,
            q3,
            IrVecWidth::V128,
            IrVecWidth::V256,
            dst_lane,
        );
        return Ok(emit_concat_halves_ir(
            func,
            before,
            lo256,
            hi256,
            IrVecWidth::V256,
            IrVecWidth::V512,
            dst_lane,
        ));
    }
    Err(CodegenError::unsupported(
        "vector ZExt/SExt width/lane combination",
    ))
}
