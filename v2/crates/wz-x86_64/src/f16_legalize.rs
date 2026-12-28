//! IEEE-754 binary16 (`f16`) IR legalization pass for `wz-x86_64`.
//!
//! Extracted from `vec_legalize.rs` and extended to support full scalar `f16`
//! function signatures, calls, returns, arithmetic, comparisons, FMA, and
//! integer conversions (using hardware F16C when `f16c && avx`, or exact
//! single-rounded software IEEE-754 conversions otherwise).

use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, InstFlags, InstId, LaneType, Opcode, TypeId, ValueId,
};
use wz_target::X86_64Features;

use crate::CodegenError;

use super::{
    compute_reachable_rpo, emit_const_int_before, insert_inst_with_val, iter_value_uses,
};

pub(super) fn is_f16_ty(ty: TypeId) -> bool {
    ty == TypeId::F16
        || ty
            .vec_info()
            .is_some_and(|(_, lane, _)| lane == LaneType::F16)
}

pub(super) fn f16_storage_ty(ty: TypeId) -> TypeId {
    if ty == TypeId::F16 {
        TypeId::I16
    } else if let Some((w, LaneType::F16, _)) = ty.vec_info() {
        TypeId::vec(w, LaneType::I16)
    } else {
        ty
    }
}

pub(super) fn needs_f16_legalization(func: &Function) -> bool {
    if func.sig.params.iter().any(|&t| is_f16_ty(t))
        || func.sig.returns.iter().any(|&t| is_f16_ty(t))
        || func
            .params
            .iter()
            .any(|&p| func.value_type(p).is_some_and(is_f16_ty))
    {
        return true;
    }
    let (rpo, _) = compute_reachable_rpo(func);
    for bb in rpo {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.result.is_valid() && func.value_type(inst.result).is_some_and(is_f16_ty) {
                return true;
            }
            if iter_value_uses(func, &inst)
                .into_iter()
                .any(|(_, v)| func.value_type(v).is_some_and(is_f16_ty))
            {
                return true;
            }
        }
    }
    false
}

fn ir_bin_ty(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    ty: TypeId,
    a: ValueId,
    b: ValueId,
) -> ValueId {
    insert_inst_with_val(func, before, op, InstFlags::NONE, ty, &[a.raw(), b.raw()], 0).1
}

fn ir_icmp_before(
    func: &mut Function,
    before: InstId,
    pred: ICmpPred,
    a: ValueId,
    b: ValueId,
) -> ValueId {
    insert_inst_with_val(
        func,
        before,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[a.raw(), b.raw()],
        pred as u16,
    )
    .1
}

fn ir_sel_ty(
    func: &mut Function,
    before: InstId,
    ty: TypeId,
    cond: ValueId,
    t_val: ValueId,
    f_val: ValueId,
) -> ValueId {
    insert_inst_with_val(
        func,
        before,
        Opcode::Select,
        InstFlags::NONE,
        ty,
        &[cond.raw(), t_val.raw(), f_val.raw()],
        0,
    )
    .1
}

fn emit_rne_inc(
    func: &mut Function,
    before: InstId,
    ty: TypeId,
    rem: ValueId,
    half: ValueId,
    lsb_base: ValueId,
    (c0, c1): (ValueId, ValueId),
) -> ValueId {
    let gt = ir_icmp_before(func, before, ICmpPred::Ugt, rem, half);
    let eq = ir_icmp_before(func, before, ICmpPred::Eq, rem, half);
    let lsb = ir_bin_ty(func, before, Opcode::And, ty, lsb_base, c1);
    let odd = ir_icmp_before(func, before, ICmpPred::Ne, lsb, c0);
    let tie = ir_bin_ty(func, before, Opcode::And, TypeId::I1, eq, odd);
    let inc = ir_bin_ty(func, before, Opcode::Or, TypeId::I1, gt, tie);
    insert_inst_with_val(func, before, Opcode::ZExt, InstFlags::NONE, ty, &[inc.raw()], 0).1
}

fn emit_f16_bits_to_f32_before(func: &mut Function, before: InstId, bits16: ValueId) -> ValueId {
    let h = insert_inst_with_val(
        func,
        before,
        Opcode::ZExt,
        InstFlags::NONE,
        TypeId::I32,
        &[bits16.raw()],
        0,
    )
    .1;
    let [c0, c10, c13, c16, c23, c31, c112, c_sign_m, c_exp_m, c_mant_m, c_inf, c_qbit, c_scale] =
        [
            0u128,
            10,
            13,
            16,
            23,
            31,
            112,
            0x8000,
            0x1F,
            0x03FF,
            0x7F80_0000,
            0x0040_0000,
            0x3380_0000,
        ]
        .map(|v| emit_const_int_before(func, before, TypeId::I32, v));

    let s_raw = ir_bin_ty(func, before, Opcode::And, TypeId::I32, h, c_sign_m);
    let sign = ir_bin_ty(func, before, Opcode::Shl, TypeId::I32, s_raw, c16);
    let e_sh = ir_bin_ty(func, before, Opcode::LShr, TypeId::I32, h, c10);
    let exp = ir_bin_ty(func, before, Opcode::And, TypeId::I32, e_sh, c_exp_m);
    let mant = ir_bin_ty(func, before, Opcode::And, TypeId::I32, h, c_mant_m);

    let e_bias = ir_bin_ty(func, before, Opcode::Add, TypeId::I32, exp, c112);
    let e_pos = ir_bin_ty(func, before, Opcode::Shl, TypeId::I32, e_bias, c23);
    let m_pos = ir_bin_ty(func, before, Opcode::Shl, TypeId::I32, mant, c13);
    let se_norm = ir_bin_ty(func, before, Opcode::Or, TypeId::I32, sign, e_pos);
    let norm_bits = ir_bin_ty(func, before, Opcode::Or, TypeId::I32, se_norm, m_pos);

    let mant_nz = ir_icmp_before(func, before, ICmpPred::Ne, mant, c0);
    let nan_pay = ir_bin_ty(func, before, Opcode::Or, TypeId::I32, m_pos, c_qbit);
    let pay = ir_sel_ty(func, before, TypeId::I32, mant_nz, nan_pay, c0);
    let s_inf = ir_bin_ty(func, before, Opcode::Or, TypeId::I32, sign, c_inf);
    let spec_bits = ir_bin_ty(func, before, Opcode::Or, TypeId::I32, s_inf, pay);

    let mant_f = insert_inst_with_val(
        func,
        before,
        Opcode::UIToFP,
        InstFlags::NONE,
        TypeId::F32,
        &[mant.raw()],
        0,
    )
    .1;
    let scale_f = insert_inst_with_val(
        func,
        before,
        Opcode::Bitcast,
        InstFlags::NONE,
        TypeId::F32,
        &[c_scale.raw()],
        0,
    )
    .1;
    let sub_f = ir_bin_ty(func, before, Opcode::FMul, TypeId::F32, mant_f, scale_f);
    let sub_mag = insert_inst_with_val(
        func,
        before,
        Opcode::Bitcast,
        InstFlags::NONE,
        TypeId::I32,
        &[sub_f.raw()],
        0,
    )
    .1;
    let sub_bits = ir_bin_ty(func, before, Opcode::Or, TypeId::I32, sign, sub_mag);

    let is_e0 = ir_icmp_before(func, before, ICmpPred::Eq, exp, c0);
    let is_emax = ir_icmp_before(func, before, ICmpPred::Eq, exp, c31);
    let nz_e = ir_sel_ty(func, before, TypeId::I32, is_emax, spec_bits, norm_bits);
    ir_sel_ty(func, before, TypeId::I32, is_e0, sub_bits, nz_e)
}

#[allow(clippy::too_many_arguments)]
fn emit_float_to_f16_bits_before(
    func: &mut Function,
    before: InstId,
    val: ValueId,
    ty: TypeId,
    consts: &[u128; 21],
) -> ValueId {
    let bits = insert_inst_with_val(
        func,
        before,
        Opcode::Bitcast,
        InstFlags::NONE,
        ty,
        &[val.raw()],
        0,
    )
    .1;
    let [
        c0, c1, c10, c_rsh, c_sbase, c_s_sh, c_ebits, c_lo_e, c_bias_d, c_sub_top, c_ovf_e,
        c_abs_m, c_sign_m, c_mant_m, c_inf, c_frac, c_imp, c_f16_inf, c_f16_qnan, c_rem_m, c_half,
    ] = consts.map(|v| emit_const_int_before(func, before, ty, v));

    let s_sh = ir_bin_ty(func, before, Opcode::LShr, ty, bits, c_s_sh);
    let sign = ir_bin_ty(func, before, Opcode::And, ty, s_sh, c_sign_m);
    let abs = ir_bin_ty(func, before, Opcode::And, ty, bits, c_abs_m);
    let exp = ir_bin_ty(func, before, Opcode::LShr, ty, abs, c_ebits);

    let is_nan = ir_icmp_before(func, before, ICmpPred::Ugt, abs, c_inf);
    let m_sh = ir_bin_ty(func, before, Opcode::LShr, ty, abs, c_rsh);
    let nan_m = ir_bin_ty(func, before, Opcode::And, ty, m_sh, c_mant_m);
    let nan_mag = ir_bin_ty(func, before, Opcode::Or, ty, c_f16_qnan, nan_m);
    let spec_mag = ir_sel_ty(func, before, ty, is_nan, nan_mag, c_f16_inf);
    let spec_res = ir_bin_ty(func, before, Opcode::Or, ty, sign, spec_mag);
    let ovf_res = ir_bin_ty(func, before, Opcode::Or, ty, sign, c_f16_inf);

    let h_exp = ir_bin_ty(func, before, Opcode::Sub, ty, exp, c_bias_d);
    let h_exp_pos = ir_bin_ty(func, before, Opcode::Shl, ty, h_exp, c10);
    let h_mant = ir_bin_ty(func, before, Opcode::And, ty, m_sh, c_mant_m);
    let rem_n = ir_bin_ty(func, before, Opcode::And, ty, abs, c_rem_m);
    let inc_n = emit_rne_inc(func, before, ty, rem_n, c_half, h_mant, (c0, c1));
    let base_n = ir_bin_ty(func, before, Opcode::Or, ty, h_exp_pos, h_mant);
    let mag_n = ir_bin_ty(func, before, Opcode::Add, ty, base_n, inc_n);
    let norm_res = ir_bin_ty(func, before, Opcode::Or, ty, sign, mag_n);

    let frac = ir_bin_ty(func, before, Opcode::And, ty, abs, c_frac);
    let full_m = ir_bin_ty(func, before, Opcode::Or, ty, frac, c_imp);
    let shift_raw = ir_bin_ty(func, before, Opcode::Sub, ty, c_sub_top, exp);
    let is_ge_lo = ir_icmp_before(func, before, ICmpPred::Uge, exp, c_lo_e);
    let is_le_bd = ir_icmp_before(func, before, ICmpPred::Ule, exp, c_bias_d);
    let in_sub = ir_bin_ty(func, before, Opcode::And, TypeId::I1, is_ge_lo, is_le_bd);
    let shift = ir_sel_ty(func, before, ty, in_sub, shift_raw, c_sbase);
    let sub_m = ir_bin_ty(func, before, Opcode::LShr, ty, full_m, shift);
    let one_sh = ir_bin_ty(func, before, Opcode::Shl, ty, c1, shift);
    let rem_mask = ir_bin_ty(func, before, Opcode::Sub, ty, one_sh, c1);
    let rem_s = ir_bin_ty(func, before, Opcode::And, ty, full_m, rem_mask);
    let sh_m1 = ir_bin_ty(func, before, Opcode::Sub, ty, shift, c1);
    let half_s = ir_bin_ty(func, before, Opcode::Shl, ty, c1, sh_m1);
    let inc_s = emit_rne_inc(func, before, ty, rem_s, half_s, sub_m, (c0, c1));
    let sub_mag = ir_bin_ty(func, before, Opcode::Add, ty, sub_m, inc_s);
    let sub_res = ir_bin_ty(func, before, Opcode::Or, ty, sign, sub_mag);
    let le_bd_res = ir_sel_ty(func, before, ty, in_sub, sub_res, sign);

    let is_spec = ir_icmp_before(func, before, ICmpPred::Uge, abs, c_inf);
    let is_ovf = ir_icmp_before(func, before, ICmpPred::Ugt, exp, c_ovf_e);
    let fin = ir_sel_ty(func, before, ty, is_le_bd, le_bd_res, norm_res);
    let fin_ovf = ir_sel_ty(func, before, ty, is_ovf, ovf_res, fin);
    ir_sel_ty(func, before, ty, is_spec, spec_res, fin_ovf)
}

const F32_TO_F16_CONSTS: [u128; 21] = [
    0, 1, 10, 13, 14, 16, 23, 102, 112, 126, 142,
    0x7FFF_FFFF, 0x8000, 0x03FF, 0x7F80_0000, 0x007F_FFFF, 0x0080_0000,
    0x7C00, 0x7E00, 0x1FFF, 0x1000,
];

const F64_TO_F16_CONSTS: [u128; 21] = [
    0, 1, 10, 42, 43, 48, 52, 998, 1008, 1051, 1038,
    0x7FFF_FFFF_FFFF_FFFF, 0x8000, 0x03FF, 0x7FF0_0000_0000_0000,
    0x000F_FFFF_FFFF_FFFF, 0x0010_0000_0000_0000,
    0x7C00, 0x7E00, 0x03FF_FFFF_FFFF, 0x0200_0000_0000,
];

fn overwrite_inst(
    func: &mut Function,
    iid: InstId,
    op: Opcode,
    flags: InstFlags,
    ops: &[u32],
    aux: u16,
) {
    let (ops_start, ops_len) = func.push_operands(ops);
    let inst = &mut func.insts[iid.index()];
    inst.op = op;
    inst.flags = flags;
    inst.ops_start = ops_start;
    inst.ops_len = ops_len;
    inst.aux = aux;
}

/// Promotes an `I16` (f16 bit pattern) value to `F32` before `iid`.
fn promote_i16_to_f32(func: &mut Function, before: InstId, bits16: ValueId, hw_f16c: bool) -> ValueId {
    if hw_f16c {
        insert_inst_with_val(func, before, Opcode::FPExt, InstFlags::NONE, TypeId::F32, &[bits16.raw()], 0).1
    } else {
        let bits32 = emit_f16_bits_to_f32_before(func, before, bits16);
        insert_inst_with_val(func, before, Opcode::Bitcast, InstFlags::NONE, TypeId::F32, &[bits32.raw()], 0).1
    }
}

/// Promotes an `I16` (f16 bit pattern) value to `F64` before `iid` (exact via `F32`).
fn promote_i16_to_f64(func: &mut Function, before: InstId, bits16: ValueId, hw_f16c: bool) -> ValueId {
    let f32_v = promote_i16_to_f32(func, before, bits16, hw_f16c);
    insert_inst_with_val(func, before, Opcode::FPExt, InstFlags::NONE, TypeId::F64, &[f32_v.raw()], 0).1
}

/// Converts an `F32` value into an `I16` (f16 bit pattern) by overwriting `iid`.
fn overwrite_f32_to_i16(func: &mut Function, iid: InstId, val_f32: ValueId, hw_f16c: bool) {
    if hw_f16c {
        overwrite_inst(func, iid, Opcode::FPTrunc, InstFlags::NONE, &[val_f32.raw()], 0);
    } else {
        let out_wide = emit_float_to_f16_bits_before(func, iid, val_f32, TypeId::I32, &F32_TO_F16_CONSTS);
        overwrite_inst(func, iid, Opcode::Trunc, InstFlags::NONE, &[out_wide.raw()], 0);
    }
}

/// Converts an `F64` value into an `I16` (f16 bit pattern, single-rounded) by overwriting `iid`.
fn overwrite_f64_to_i16(func: &mut Function, iid: InstId, val_f64: ValueId) {
    let out_wide = emit_float_to_f16_bits_before(func, iid, val_f64, TypeId::I64, &F64_TO_F16_CONSTS);
    overwrite_inst(func, iid, Opcode::Trunc, InstFlags::NONE, &[out_wide.raw()], 0);
}

/// Inserts a `Bitcast(I16 -> F16)` right after `after_iid` (or at the start of `block` after Phis).
fn insert_inst_after(
    func: &mut Function,
    after: InstId,
    op: Opcode,
    flags: InstFlags,
    ty: TypeId,
    ops: &[u32],
    aux: u16,
) -> (InstId, ValueId) {
    let next = func.inst_links[after.index()].next;
    if next.is_valid() {
        return insert_inst_with_val(func, next, op, flags, ty, ops, aux);
    }
    let bb = func.inst_links[after.index()].block;
    let (ops_start, ops_len) = func.push_operands(ops);
    let iid = InstId::from_usize(func.insts.len());
    let vid = ValueId::from_usize(func.values.len());
    func.values.push(wz_ir::ValueMeta {
        ty,
        flags: wz_ir::ValueFlags::NONE,
        def: iid.raw(),
    });
    func.insts.push(wz_ir::Inst {
        op,
        flags,
        result: vid,
        ops_start,
        ops_len,
        aux,
    });
    func.inst_links.push(wz_ir::InstLink {
        prev: after,
        next: InstId::INVALID,
        block: bb,
    });
    func.inst_links[after.index()].next = iid;
    func.blocks[bb.index()].last_inst = iid;
    (iid, vid)
}

fn first_non_phi_inst(func: &Function, bb: BlockId) -> Option<InstId> {
    func.block_insts(bb)
        .find(|&iid| func.insts[iid.index()].op != Opcode::Phi)
}

fn rewrite_uses_in_inst(func: &mut Function, iid: InstId, remap: &FxHashMap<ValueId, ValueId>) {
    let inst = func.insts[iid.index()];
    let ops = func.inst_raw_operands(&inst).to_vec();
    let mut changed = false;
    let mut new_ops = ops.clone();
    match inst.op {
        Opcode::Phi => {
            let mut k = 1;
            while k < new_ops.len() {
                if let Some(&nv) = remap.get(&ValueId::new(new_ops[k])) {
                    new_ops[k] = nv.raw();
                    changed = true;
                }
                k += 2;
            }
        }
        Opcode::InlineAsm | Opcode::InlineAsmBr => {
            if let Some(asm) = func.aux_asm.get_mut(inst.aux as usize) {
                for op in &mut asm.operands {
                    match op {
                        wz_ir::AsmOperandKind::In { value, .. } => {
                            if let Some(&nv) = remap.get(value) {
                                *value = nv;
                            }
                        }
                        wz_ir::AsmOperandKind::InOut { in_value, .. }
                        | wz_ir::AsmOperandKind::InLateOut { in_value, .. } => {
                            if let Some(&nv) = remap.get(in_value) {
                                *in_value = nv;
                            }
                        }
                        _ => {}
                    }
                }
            }
            return;
        }
        _ => {
            for (site, v) in iter_value_uses(func, &inst) {
                if let super::UseSite::RawOp(idx) = site
                    && let Some(&nv) = remap.get(&v)
                {
                    new_ops[idx] = nv.raw();
                    changed = true;
                }
            }
        }
    }
    if changed {
        let (ops_start, ops_len) = func.push_operands(&new_ops);
        let slot = &mut func.insts[iid.index()];
        slot.ops_start = ops_start;
        slot.ops_len = ops_len;
    }
}

pub(super) fn legalize_f16(func: &mut Function, features: X86_64Features) -> Result<(), CodegenError> {
    let hw_f16c = features.f16c && features.supports_avx();
    // Rewrite vector `V*_F16` in signatures to `V*_I16`, keeping scalar `TypeId::F16` intact
    // so x86-64 ABI passes/returns scalar `f16` in `xmm0..7`/`xmm0..3` -> `xmm0`.
    for t in &mut func.sig.params {
        if *t != TypeId::F16 && is_f16_ty(*t) {
            *t = f16_storage_ty(*t);
        }
    }
    for t in &mut func.sig.returns {
        if *t != TypeId::F16 && is_f16_ty(*t) {
            *t = f16_storage_ty(*t);
        }
    }

    let (rpo, _) = compute_reachable_rpo(func);
    let inst_ids: Vec<InstId> = rpo
        .iter()
        .flat_map(|&bb| func.block_insts(bb).collect::<Vec<_>>())
        .collect();

    // Identify scalar `F16` ABI boundary values (params and call/invoke results) that MUST
    // keep `TypeId::F16` in `func.values` for ABI lowering, while internal body ops use `I16`.
    let mut keep_f16_val: FxHashMap<ValueId, bool> = FxHashMap::default();
    for &p in &func.params {
        if func.value_type(p) == Some(TypeId::F16) {
            keep_f16_val.insert(p, true);
        }
    }
    for &iid in &inst_ids {
        let inst = func.insts[iid.index()];
        if matches!(
            inst.op,
            Opcode::Call | Opcode::IndirectCall | Opcode::Invoke
        ) && inst.result.is_valid()
            && func.value_type(inst.result) == Some(TypeId::F16)
        {
            keep_f16_val.insert(inst.result, true);
        }
    }

    let mut orig_tys: FxHashMap<ValueId, TypeId> = FxHashMap::default();
    for (idx, meta) in func.values.iter_mut().enumerate() {
        let vid = ValueId::from_usize(idx);
        if is_f16_ty(meta.ty) {
            orig_tys.insert(vid, meta.ty);
            if !keep_f16_val.contains_key(&vid) {
                meta.ty = f16_storage_ty(meta.ty);
            }
        }
    }

    // Bridge scalar `F16` params (`xmm`) -> `I16` at entry block start.
    let mut boundary_to_i16: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    if let Some(entry_bb) = rpo.first().copied()
        && let Some(first_iid) = first_non_phi_inst(func, entry_bb)
    {
        let params = func.params.clone();
        for p in params {
            if keep_f16_val.contains_key(&p) {
                let (_, i16_v) = insert_inst_with_val(
                    func,
                    first_iid,
                    Opcode::Bitcast,
                    InstFlags::NONE,
                    TypeId::I16,
                    &[p.raw()],
                    0,
                );
                orig_tys.insert(i16_v, TypeId::F16);
                boundary_to_i16.insert(p, i16_v);
            }
        }
    }
    // Bridge scalar `F16` call/invoke results -> `I16`.
    for &iid in &inst_ids {
        let inst = func.insts[iid.index()];
        if !inst.result.is_valid() || !keep_f16_val.contains_key(&inst.result) {
            continue;
        }
        let (_, i16_v) = if inst.op == Opcode::Invoke {
            let normal_bb = BlockId::new(func.inst_raw_operands(&inst)[0]);
            let insert_at = first_non_phi_inst(func, normal_bb).ok_or_else(|| {
                CodegenError::new("wz-x86_64: empty Invoke normal block for f16 result".to_owned())
            })?;
            insert_inst_with_val(
                func,
                insert_at,
                Opcode::Bitcast,
                InstFlags::NONE,
                TypeId::I16,
                &[inst.result.raw()],
                0,
            )
        } else {
            insert_inst_after(
                func,
                iid,
                Opcode::Bitcast,
                InstFlags::NONE,
                TypeId::I16,
                &[inst.result.raw()],
                0,
            )
        };
        orig_tys.insert(i16_v, TypeId::F16);
        boundary_to_i16.insert(inst.result, i16_v);
    }

    if !boundary_to_i16.is_empty() {
        for &iid in &inst_ids {
            rewrite_uses_in_inst(func, iid, &boundary_to_i16);
        }
    }

    // Rewrite every instruction touching scalar `F16` (now `I16`) values.
    for iid in inst_ids {
        let inst = func.insts[iid.index()];
        let res_orig = if inst.result.is_valid() {
            orig_tys.get(&inst.result).copied()
        } else {
            None
        };
        let uses = iter_value_uses(func, &inst);
        let any_use_scalar_f16 = uses
            .iter()
            .any(|(_, v)| orig_tys.get(v).copied() == Some(TypeId::F16));
        let any_use_f16 = uses.iter().any(|(_, v)| orig_tys.contains_key(v));
        if res_orig.is_none() && !any_use_f16 {
            continue;
        }
        let res_is_scalar = res_orig == Some(TypeId::F16);

        // ABI boundary calls & returns: bitcast scalar `I16` arguments back to `F16` (`xmm`).
        if matches!(
            inst.op,
            Opcode::Call | Opcode::IndirectCall | Opcode::TailCall | Opcode::Invoke | Opcode::Return
        ) {
            if any_use_scalar_f16 {
                let mut ops = func.inst_raw_operands(&inst).to_vec();
                let mut changed = false;
                for (site, v) in uses {
                    if let super::UseSite::RawOp(idx) = site
                        && orig_tys.get(&v).copied() == Some(TypeId::F16)
                        && func.value_type(v) == Some(TypeId::I16)
                    {
                        let (_, f16_v) = insert_inst_with_val(
                            func,
                            iid,
                            Opcode::Bitcast,
                            InstFlags::NONE,
                            TypeId::F16,
                            &[v.raw()],
                            0,
                        );
                        ops[idx] = f16_v.raw();
                        changed = true;
                    }
                }
                if changed {
                    let (ops_start, ops_len) = func.push_operands(&ops);
                    let slot = &mut func.insts[iid.index()];
                    slot.ops_start = ops_start;
                    slot.ops_len = ops_len;
                }
            }
            continue;
        }

        match inst.op {
            Opcode::ConstFloat if res_is_scalar => {
                let ConstData::Float(bits) = func
                    .aux_consts
                    .get(inst.ops_start as usize)
                    .copied()
                    .ok_or_else(|| {
                        CodegenError::new("wz-x86_64: invalid f16 ConstFloat index".to_owned())
                    })?
                else {
                    return Err(CodegenError::new(
                        "wz-x86_64: f16 ConstFloat aux mismatch".to_owned(),
                    ));
                };
                let cidx = func.aux_consts.len() as u32;
                func.aux_consts.push(ConstData::Int(bits & 0xFFFF));
                let slot = &mut func.insts[iid.index()];
                slot.op = Opcode::ConstInt;
                slot.flags = InstFlags::NONE;
                slot.ops_start = cidx;
                slot.ops_len = 0;
                slot.aux = 0;
            }
            Opcode::FNeg if res_is_scalar => {
                let a = ValueId::new(func.inst_raw_operands(&inst)[0]);
                let c_sign = emit_const_int_before(func, iid, TypeId::I16, 0x8000);
                overwrite_inst(func, iid, Opcode::Xor, InstFlags::NONE, &[a.raw(), c_sign.raw()], 0);
            }
            Opcode::FAbs if res_is_scalar => {
                let a = ValueId::new(func.inst_raw_operands(&inst)[0]);
                let c_mag = emit_const_int_before(func, iid, TypeId::I16, 0x7FFF);
                overwrite_inst(func, iid, Opcode::And, InstFlags::NONE, &[a.raw(), c_mag.raw()], 0);
            }
            Opcode::FCopySign if res_is_scalar => {
                let ops = func.inst_raw_operands(&inst).to_vec();
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let c_mag = emit_const_int_before(func, iid, TypeId::I16, 0x7FFF);
                let c_sign = emit_const_int_before(func, iid, TypeId::I16, 0x8000);
                let mag = ir_bin_ty(func, iid, Opcode::And, TypeId::I16, a, c_mag);
                let sgn = ir_bin_ty(func, iid, Opcode::And, TypeId::I16, b, c_sign);
                overwrite_inst(func, iid, Opcode::Or, InstFlags::NONE, &[mag.raw(), sgn.raw()], 0);
            }
            Opcode::FAdd
            | Opcode::FSub
            | Opcode::FMul
            | Opcode::FDiv
            | Opcode::FRem
            | Opcode::FMin
            | Opcode::FMax
                if res_is_scalar =>
            {
                let ops = func.inst_raw_operands(&inst).to_vec();
                let a32 = promote_i16_to_f32(func, iid, ValueId::new(ops[0]), hw_f16c);
                let b32 = promote_i16_to_f32(func, iid, ValueId::new(ops[1]), hw_f16c);
                let r32 = insert_inst_with_val(
                    func,
                    iid,
                    inst.op,
                    inst.flags,
                    TypeId::F32,
                    &[a32.raw(), b32.raw()],
                    inst.aux,
                )
                .1;
                overwrite_f32_to_i16(func, iid, r32, hw_f16c);
            }
            Opcode::FSqrt
            | Opcode::FCeil
            | Opcode::FFloor
            | Opcode::FTrunc
            | Opcode::FRound
                if res_is_scalar =>
            {
                let a = ValueId::new(func.inst_raw_operands(&inst)[0]);
                let a32 = promote_i16_to_f32(func, iid, a, hw_f16c);
                let r32 = insert_inst_with_val(
                    func,
                    iid,
                    inst.op,
                    inst.flags,
                    TypeId::F32,
                    &[a32.raw()],
                    inst.aux,
                )
                .1;
                overwrite_f32_to_i16(func, iid, r32, hw_f16c);
            }
            Opcode::Fma if res_is_scalar => {
                // Promote through `F64` and single-round `F64 -> F16` to avoid double rounding.
                let ops = func.inst_raw_operands(&inst).to_vec();
                let a64 = promote_i16_to_f64(func, iid, ValueId::new(ops[0]), hw_f16c);
                let b64 = promote_i16_to_f64(func, iid, ValueId::new(ops[1]), hw_f16c);
                let c64 = promote_i16_to_f64(func, iid, ValueId::new(ops[2]), hw_f16c);
                let r64 = insert_inst_with_val(
                    func,
                    iid,
                    Opcode::Fma,
                    inst.flags,
                    TypeId::F64,
                    &[a64.raw(), b64.raw(), c64.raw()],
                    0,
                )
                .1;
                overwrite_f64_to_i16(func, iid, r64);
            }
            Opcode::FCmp if any_use_scalar_f16 => {
                let ops = func.inst_raw_operands(&inst).to_vec();
                let a32 = promote_i16_to_f32(func, iid, ValueId::new(ops[0]), hw_f16c);
                let b32 = promote_i16_to_f32(func, iid, ValueId::new(ops[1]), hw_f16c);
                overwrite_inst(
                    func,
                    iid,
                    Opcode::FCmp,
                    inst.flags,
                    &[a32.raw(), b32.raw()],
                    inst.aux,
                );
            }
            Opcode::SIToFP | Opcode::UIToFP if res_is_scalar => {
                let src = ValueId::new(func.inst_raw_operands(&inst)[0]);
                let f64_v = insert_inst_with_val(
                    func,
                    iid,
                    inst.op,
                    InstFlags::NONE,
                    TypeId::F64,
                    &[src.raw()],
                    0,
                )
                .1;
                overwrite_f64_to_i16(func, iid, f64_v);
            }
            Opcode::FPToSI | Opcode::FPToUI | Opcode::FPToSISat | Opcode::FPToUISat
                if any_use_scalar_f16 =>
            {
                let src = ValueId::new(func.inst_raw_operands(&inst)[0]);
                let f32_v = promote_i16_to_f32(func, iid, src, hw_f16c);
                overwrite_inst(func, iid, inst.op, inst.flags, &[f32_v.raw()], inst.aux);
            }
            Opcode::FPExt if any_use_scalar_f16 && res_orig.is_none() => {
                let src_v = ValueId::new(func.inst_raw_operands(&inst)[0]);
                let dst_ty = func.value_type(inst.result).unwrap_or(TypeId::VOID);
                if hw_f16c && matches!(dst_ty, TypeId::F32 | TypeId::F64) {
                    continue;
                }
                if dst_ty == TypeId::F32 {
                    let out_bits = emit_f16_bits_to_f32_before(func, iid, src_v);
                    overwrite_inst(func, iid, Opcode::Bitcast, InstFlags::NONE, &[out_bits.raw()], 0);
                } else if matches!(dst_ty, TypeId::F64 | TypeId::F128) {
                    let f32_v = promote_i16_to_f32(func, iid, src_v, hw_f16c);
                    overwrite_inst(func, iid, Opcode::FPExt, InstFlags::NONE, &[f32_v.raw()], 0);
                } else {
                    return Err(CodegenError::unsupported(&format!(
                        "f16 FPExt target {dst_ty}"
                    )));
                }
            }
            Opcode::FPTrunc if res_is_scalar && !any_use_f16 => {
                let src_v = ValueId::new(func.inst_raw_operands(&inst)[0]);
                let src_ty = func.value_type(src_v).unwrap_or(TypeId::VOID);
                if hw_f16c && src_ty == TypeId::F32 {
                    continue;
                }
                if src_ty == TypeId::F32 {
                    overwrite_f32_to_i16(func, iid, src_v, false);
                } else if src_ty == TypeId::F64 {
                    overwrite_f64_to_i16(func, iid, src_v);
                } else if src_ty == TypeId::F128 {
                    // Single-rounded `f128 -> f16` via `__trunctfhf2` in `isel/f128.rs`.
                    let f16_v = insert_inst_with_val(
                        func,
                        iid,
                        Opcode::FPTrunc,
                        InstFlags::NONE,
                        TypeId::F16,
                        &[src_v.raw()],
                        0,
                    )
                    .1;
                    overwrite_inst(func, iid, Opcode::Bitcast, InstFlags::NONE, &[f16_v.raw()], 0);
                } else {
                    return Err(CodegenError::unsupported(&format!(
                        "f16 FPTrunc source {src_ty}"
                    )));
                }
            }
            Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::ConstVec
            | Opcode::Load
            | Opcode::Store
            | Opcode::Bitcast
            | Opcode::Phi
            | Opcode::Select
            | Opcode::VecExtractLane
            | Opcode::VecInsertLane
            | Opcode::VecShuffle
            | Opcode::VecSplat
            | Opcode::VecSelect
            | Opcode::VecMaskedLoad
            | Opcode::VecMaskedStore
            | Opcode::InlineAsm
            | Opcode::InlineAsmBr => {}
            other => {
                return Err(CodegenError::unsupported(&format!(
                    "f16 {}",
                    other.as_str()
                )));
            }
        }
    }
    Ok(())
}
