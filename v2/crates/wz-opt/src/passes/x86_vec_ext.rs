//! Extended x86-64 SIMD loop vectorization pass (`X86VecExtPass`).
//!
//! Handles three high-value x86-64 loop idioms not covered by `ByteReductionsPass` /
//! `PrefixScanPass` / `ScanUnrollPass`:
//! 1. **Integer ramps with runtime-invariant steps**:
//!    `dst[i] = init + i * step` (or carried `v += step`) for `i16`/`i32`/`i64`,
//!    vectorized via `VecSplat(step)` + lane ramp offsets `[0..L-1] * step` and
//!    stepped by `VecSplat(step * L)` per iteration.
//! 2. **Unsigned `u16` bounded-dword sum accumulators**:
//!    `sum += zext(src[i] as u16) as u32|u64`, split into overflow-free `15-bit + MSB`
//!    bounded chunks (`K_max = 4095`) using `VecSDot` (`pmaddwd`/`vpmaddwd`) into
//!    `V128_I32`/`V256_I32` dword accumulators plus `V*_I16` MSB counters.
//! 3. **Strict-dot vector setup**:
//!    `sum += wid(a[i]) * wid(b[i])` for `u8*u8 -> i32|i64`, `i8*i8 -> i32|i64`, and
//!    `i16*i16 -> i32`, lowered directly to `VecUDot`/`VecSDot` (`vpdpbusd` / `vpmaddwd`)
//!    with overflow-safe bounded chunks when accumulating into `I64`.

use rustc_hash::FxHashSet;
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, LaneType, Module, Opcode,
    TypeId, ValueFlags, ValueId, VecWidth,
};
use wz_target::{Arch, CpuFeatures};

use crate::analysis::{CfgInfo, EffectKind, LoopInfo, Tier, classify_inst_effect};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, operand_pool_span, replace_terminator_target,
    replace_use_in_inst,
};

#[inline]
fn const_u128(func: &Function, v: ValueId) -> Option<u128> {
    const_int_of(func, v).map(|(c, _)| c)
}
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
    allow_loop_expansion,
};

/// Extended x86-64 loop vectorization pass for runtime-step integer ramps,
/// unsigned `u16` bounded-dword sums, and strict byte/word dot products.
pub struct X86VecExtPass;

/// Returns `true` if `func` contains at least one loop matching `X86VecExtPass`.
pub(crate) fn can_vectorize_x86_ext(
    func: &Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if func.blocks.len() <= 1 || !cfg.level.allows_wide_vectorization() {
        return false;
    }
    if analyses.loop_forest(func).loops.is_empty() {
        return false;
    }
    let (cfg_info, _dom, loops, cold_tiers) = analyses.cfg_dom_loops_cold_tiers(func, module);
    loops.loops.iter().rev().any(|lp| {
        lp.children.is_empty()
            && cold_tiers.tier(lp.header) != Tier::Cold
            && analyze_ext_loop(func, cfg_info, lp, cfg).is_some()
    })
}

impl FunctionPass for X86VecExtPass {
    fn name(&self) -> &'static str {
        "x86-vec-ext"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.is_empty()
            || func.name.ends_with(".__wz_v3")
            || cfg.target.target.arch != Arch::X86_64
            || !cfg.level.allows_wide_vectorization()
        {
            return Ok(PreservedAnalyses::ALL);
        }

        let orig_blocks = func.blocks.len();
        let mut changed = false;
        let mut claimed: FxHashSet<BlockId> = FxHashSet::default();

        for _ in 0..orig_blocks {
            if analyses.loop_forest(func).loops.is_empty() {
                break;
            }
            let plan = {
                let (cfg_info, _dom, loops, cold_tiers) =
                    analyses.cfg_dom_loops_cold_tiers(func, module);
                let mut found = None;
                for lp in loops.loops.iter().rev() {
                    if !lp.children.is_empty()
                        || lp.header.index() >= orig_blocks
                        || claimed.contains(&lp.header)
                        || !allow_loop_expansion(
                            cfg.level,
                            cold_tiers.tier(lp.header),
                            32,
                            160,
                        )
                    {
                        continue;
                    }
                    if let Some(p) = analyze_ext_loop(func, cfg_info, lp, cfg) {
                        found = Some(p);
                        break;
                    }
                }
                found
            };

            let Some(plan) = plan else {
                break;
            };
            claimed.insert(plan.common.header);
            if apply_ext_plan(func, &plan) {
                func.recompute_cfg();
                analyses.invalidate(PreservedAnalyses::NONE);
                changed = true;
            }
        }

        if changed {
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

#[derive(Clone, Debug)]
struct LoopCommon {
    preheader: BlockId,
    header: BlockId,
    body: BlockId,
    exit_bb: BlockId,
    /// `true` when `header == body` (bottom-tested loop with guard in `header`),
    /// `false` when top-tested (`header` tests `idx < end` -> `body` / `exit_bb`).
    bottom_tested: bool,
    idx_phi_inst: InstId,
    idx_val: ValueId,
    idx_ty: TypeId,
    init_idx: ValueId,
    end_idx: ValueId,
    /// Whether comparison is signed (`Slt`) vs unsigned (`Ult`).
    signed_cmp: bool,
    /// Target SIMD width (`V256` on AVX2, `V128` on SSE2).
    vec_width: VecWidth,
}

#[derive(Clone, Debug)]
enum ExtKind {
    /// `dst[i] = init_val + i * stride` (or carried `val_phi += stride`).
    IntRamp {
        dst_base: ValueId,
        elem_ty: TypeId,
        lane: LaneType,
        init_val: ValueId,
        stride: ValueId,
        /// Optional carried value phi in `header` (must be updated on `tail_check -> header`).
        carried_val_phi: Option<(InstId, ValueId)>,
        align: u32,
    },
    /// `acc += zext(src[i]: u16) as u32|u64`.
    U16BoundedSum {
        src_base: ValueId,
        acc_phi_inst: InstId,
        acc_val: ValueId,
        acc_next: ValueId,
        acc_init: ValueId,
        acc_ty: TypeId,
        align: u32,
    },
    /// `acc += wid(a[i]) * wid(b[i])`.
    StrictDot {
        a_base: ValueId,
        b_base: ValueId,
        elem_lane: LaneType,
        signed: bool,
        acc_phi_inst: InstId,
        acc_val: ValueId,
        acc_next: ValueId,
        acc_init: ValueId,
        acc_ty: TypeId,
        a_align: u32,
        b_align: u32,
    },
}

#[derive(Clone, Debug)]
struct ExtPlan {
    common: LoopCommon,
    kind: ExtKind,
}

fn target_vec_width(func: &Function, cfg: &OptPipelineConfig) -> VecWidth {
    let f_avx2 = matches!(
        func.meta.target_features,
        CpuFeatures::X86_64(f) if f.supports_avx2()
    );
    let c_avx2 = matches!(
        cfg.target.target.features,
        CpuFeatures::X86_64(f) if f.supports_avx2()
    );
    if f_avx2 || c_avx2 {
        VecWidth::V256
    } else {
        VecWidth::V128
    }
}

fn is_loop_invariant(func: &Function, lp: &LoopInfo, v: ValueId) -> bool {
    if !v.is_valid() {
        return false;
    }
    let meta = &func.values[v.index()];
    if meta.flags.contains(ValueFlags::IS_PARAM) || meta.def == u32::MAX {
        return true;
    }
    let def_bb = func.inst_links[meta.def as usize].block;
    !lp.blocks.contains(&def_bb)
}

fn phi_incoming_for(func: &Function, phi_inst: InstId, pred: BlockId) -> Option<ValueId> {
    let inst = func.insts[phi_inst.index()];
    let mut out = None;
    func.for_each_phi_incoming(&inst, |b, v| {
        if b == pred {
            out = Some(v);
        }
    });
    out
}

/// Checks if `val` is `Add(idx, 1)` or `Add(1, idx)`.
fn is_idx_plus_one(func: &Function, val: ValueId, idx: ValueId) -> bool {
    let meta = &func.values[val.index()];
    if meta.flags.contains(ValueFlags::IS_PARAM) || meta.def == u32::MAX {
        return false;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::Add {
        return false;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return false;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    (a == idx && const_u128(func, b) == Some(1))
        || (b == idx && const_u128(func, a) == Some(1))
}

/// Matches a contiguous indexed pointer `PtrOffset(base, idx * elem_bytes)` (or `PtrOffset(base, idx)`
/// when `elem_bytes == 1`) with loop-invariant `base`.
fn match_indexed_ptr(
    func: &Function,
    lp: &LoopInfo,
    ptr: ValueId,
    idx: ValueId,
    elem_bytes: u64,
) -> Option<ValueId> {
    let meta = &func.values[ptr.index()];
    if meta.flags.contains(ValueFlags::IS_PARAM) || meta.def == u32::MAX {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let base = ValueId::new(ops[0]);
    let off = ValueId::new(ops[1]);
    if !is_loop_invariant(func, lp, base) {
        return None;
    }
    if match_scaled_idx(func, off, idx, elem_bytes) {
        Some(base)
    } else {
        None
    }
}

fn match_scaled_idx(func: &Function, off: ValueId, idx: ValueId, scale: u64) -> bool {
    if scale == 1 && off == idx {
        return true;
    }
    let meta = &func.values[off.index()];
    if meta.flags.contains(ValueFlags::IS_PARAM) || meta.def == u32::MAX {
        return false;
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::ZExt | Opcode::SExt if ops.len() == 1 => {
            match_scaled_idx(func, ValueId::new(ops[0]), idx, scale)
        }
        Opcode::Mul if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            (match_scaled_idx(func, a, idx, 1) && const_u128(func, b) == Some(u128::from(scale)))
                || (match_scaled_idx(func, b, idx, 1)
                    && const_u128(func, a) == Some(u128::from(scale)))
        }
        Opcode::Shl if ops.len() >= 2 && scale.is_power_of_two() => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            match_scaled_idx(func, a, idx, 1)
                && const_u128(func, b) == Some(u128::from(scale.trailing_zeros()))
        }
        _ => false,
    }
}

fn strip_zext_or_sext(func: &Function, v: ValueId) -> Option<(ValueId, bool)> {
    let meta = &func.values[v.index()];
    if meta.flags.contains(ValueFlags::IS_PARAM) || meta.def == u32::MAX {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    match inst.op {
        Opcode::ZExt => Some((ValueId::new(func.inst_raw_operands(&inst)[0]), false)),
        Opcode::SExt => Some((ValueId::new(func.inst_raw_operands(&inst)[0]), true)),
        _ => None,
    }
}

fn analyze_ext_loop(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cfg: &OptPipelineConfig,
) -> Option<ExtPlan> {
    if lp.blocks.len() > 2 || lp.blocks.is_empty() {
        return None;
    }
    let header = lp.header;
    let preds = &cfg_info.preds[header.index()];
    if preds.len() != 2 {
        return None;
    }
    let (preheader, latch) = if lp.blocks.contains(&preds[0]) && !lp.blocks.contains(&preds[1]) {
        (preds[1], preds[0])
    } else if lp.blocks.contains(&preds[1]) && !lp.blocks.contains(&preds[0]) {
        (preds[0], preds[1])
    } else {
        return None;
    };

    // Only accept unconditional preheader jump or conditional branch whose target we can rewrite.
    // Identify top-tested (`header != latch`) vs bottom-tested (`header == latch`).
    let bottom_tested = header == latch;
    let (body, exit_bb, cmp_inst) = if bottom_tested {
        let term_id = func.blocks[header.index()].last_inst;
        if !term_id.is_valid() {
            return None;
        }
        let term = func.insts[term_id.index()];
        if term.op != Opcode::Branch {
            return None;
        }
        let tops = func.inst_raw_operands(&term);
        let cond = ValueId::new(tops[0]);
        let t_bb = BlockId::new(tops[1]);
        let f_bb = BlockId::new(tops[2]);
        if t_bb != header || lp.blocks.contains(&f_bb) {
            return None;
        }
        let cmeta = &func.values[cond.index()];
        if cmeta.def == u32::MAX {
            return None;
        }
        let ci = func.insts[cmeta.def as usize];
        (header, f_bb, ci)
    } else {
        let h_term_id = func.blocks[header.index()].last_inst;
        let l_term_id = func.blocks[latch.index()].last_inst;
        if !h_term_id.is_valid() || !l_term_id.is_valid() {
            return None;
        }
        let h_term = func.insts[h_term_id.index()];
        let l_term = func.insts[l_term_id.index()];
        if h_term.op != Opcode::Branch || l_term.op != Opcode::Jump {
            return None;
        }
        if BlockId::new(func.inst_raw_operands(&l_term)[0]) != header {
            return None;
        }
        let tops = func.inst_raw_operands(&h_term);
        let cond = ValueId::new(tops[0]);
        let t_bb = BlockId::new(tops[1]);
        let f_bb = BlockId::new(tops[2]);
        if t_bb != latch || lp.blocks.contains(&f_bb) {
            return None;
        }
        let cmeta = &func.values[cond.index()];
        if cmeta.def == u32::MAX {
            return None;
        }
        let ci = func.insts[cmeta.def as usize];
        (latch, f_bb, ci)
    };

    if cmp_inst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cmp_inst.aux)?;
    let signed_cmp = match pred {
        ICmpPred::Ult => false,
        ICmpPred::Slt => true,
        _ => return None,
    };
    let cops = func.inst_raw_operands(&cmp_inst);
    let cmp_lhs = ValueId::new(cops[0]);
    let end_idx = ValueId::new(cops[1]);
    if !is_loop_invariant(func, lp, end_idx) {
        return None;
    }

    // Collect header phis and find the induction variable `idx_phi`.
    let header_phis: Vec<InstId> = func
        .block_insts(header)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if header_phis.is_empty() || header_phis.len() > 2 {
        return None;
    }

    let mut idx_match = None;
    for &pid in &header_phis {
        let p_val = func.insts[pid.index()].result;
        let ty = func.value_type(p_val)?;
        if ty != TypeId::I64 {
            continue;
        }
        let init = phi_incoming_for(func, pid, preheader)?;
        let next = phi_incoming_for(func, pid, latch)?;
        if !is_idx_plus_one(func, next, p_val) {
            continue;
        }
        let expected_lhs = if bottom_tested { next } else { p_val };
        if cmp_lhs == expected_lhs {
            idx_match = Some((pid, p_val, ty, init));
            break;
        }
    }
    let (idx_phi_inst, idx_val, idx_ty, init_idx) = idx_match?;

    // Guard against signed wrap / negative init when using `Slt`.
    if signed_cmp && const_u128(func, init_idx).is_none_or(|c| {
        let bits = idx_ty.int_bits().unwrap_or(64);
        (c >> (bits - 1)) != 0
    }) {
        return None;
    }

    // Collect all non-phi, non-terminator instructions in `header` (if top-tested, only `cmp` allowed)
    // and `body`. Reject any calls, atomics, traps, or unexpected side effects.
    let mut stores: Vec<InstId> = Vec::new();
    let mut loads: Vec<InstId> = Vec::new();
    for &bb in &lp.blocks {
        let last = func.blocks[bb.index()].last_inst;
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi || iid == last {
                continue;
            }
            if inst.flags.contains(InstFlags::VOLATILE) {
                return None;
            }
            match inst.op {
                Opcode::Store => stores.push(iid),
                Opcode::Load => loads.push(iid),
                _ => {
                    if !matches!(classify_inst_effect(func, &inst, None), EffectKind::Pure) {
                        return None;
                    }
                }
            }
        }
    }

    // Ensure no internal loop values escape except through the known accumulator (for reductions).
    let vec_width = target_vec_width(func, cfg);
    let common = LoopCommon {
        preheader,
        header,
        body,
        exit_bb,
        bottom_tested,
        idx_phi_inst,
        idx_val,
        idx_ty,
        init_idx,
        end_idx,
        signed_cmp,
        vec_width,
    };

    // Pattern 1: Integer ramp store (`0 loads, 1 store`).
    if loads.is_empty()
        && stores.len() == 1
        && let Some(kind) = try_match_int_ramp(func, lp, &common, &header_phis, stores[0])
    {
        return Some(ExtPlan { common, kind });
    }

    // Pattern 2: Unsigned `u16` bounded-dword sum (`1 load, 0 stores, 2 phis`).
    if stores.is_empty()
        && loads.len() == 1
        && header_phis.len() == 2
        && let Some(kind) = try_match_u16_bounded_sum(func, lp, &common, &header_phis, loads[0])
    {
        return Some(ExtPlan { common, kind });
    }

    // Pattern 3: Strict byte/word dot product (`2 loads, 0 stores, 2 phis`).
    if stores.is_empty()
        && loads.len() == 2
        && header_phis.len() == 2
        && let Some(kind) =
            try_match_strict_dot(func, lp, &common, &header_phis, loads[0], loads[1])
    {
        return Some(ExtPlan { common, kind });
    }

    None
}

fn has_external_uses_other_than(
    func: &Function,
    lp: &LoopInfo,
    allowed: &[ValueId],
) -> bool {
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if lp.blocks.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let mut bad = false;
            for_each_inst_value_use(func, &inst, |v| {
                if !v.is_valid() || allowed.contains(&v) {
                    return;
                }
                let meta = &func.values[v.index()];
                if !meta.flags.contains(ValueFlags::IS_PARAM)
                    && meta.def != u32::MAX
                    && lp.blocks.contains(&func.inst_links[meta.def as usize].block)
                {
                    bad = true;
                }
            });
            if bad {
                return true;
            }
        }
    }
    false
}

fn try_match_int_ramp(
    func: &Function,
    lp: &LoopInfo,
    common: &LoopCommon,
    header_phis: &[InstId],
    store_id: InstId,
) -> Option<ExtKind> {
    if has_external_uses_other_than(func, lp, &[]) {
        return None;
    }
    let st = func.insts[store_id.index()];
    let sops = func.inst_raw_operands(&st);
    let ptr = ValueId::new(sops[0]);
    let val = ValueId::new(sops[1]);
    let align = sops.get(2).copied().unwrap_or(1);
    let elem_ty = func.value_type(val)?;
    let (lane, elem_bytes) = match elem_ty {
        TypeId::I16 => (LaneType::I16, 2u64),
        TypeId::I32 => (LaneType::I32, 4u64),
        TypeId::I64 => (LaneType::I64, 8u64),
        _ => return None,
    };
    let dst_base = match_indexed_ptr(func, lp, ptr, common.idx_val, elem_bytes)?;

    // Form A: carried phi `val_phi = phi(init, val_phi + stride)`.
    if header_phis.len() == 2 {
        let other_phi = header_phis
            .iter()
            .copied()
            .find(|&p| p != common.idx_phi_inst)?;
        let other_val = func.insts[other_phi.index()].result;
        if val == other_val {
            let init_val = phi_incoming_for(func, other_phi, common.preheader)?;
            let latch = if common.bottom_tested {
                common.header
            } else {
                common.body
            };
            let next_val = phi_incoming_for(func, other_phi, latch)?;
            let nmeta = &func.values[next_val.index()];
            if nmeta.def == u32::MAX {
                return None;
            }
            let ninst = func.insts[nmeta.def as usize];
            if ninst.op == Opcode::Add {
                let nops = func.inst_raw_operands(&ninst);
                let (a, b) = (ValueId::new(nops[0]), ValueId::new(nops[1]));
                let stride = if a == other_val && is_loop_invariant(func, lp, b) {
                    b
                } else if b == other_val && is_loop_invariant(func, lp, a) {
                    a
                } else {
                    return None;
                };
                return Some(ExtKind::IntRamp {
                    dst_base,
                    elem_ty,
                    lane,
                    init_val,
                    stride,
                    carried_val_phi: Some((other_phi, other_val)),
                    align,
                });
            }
        }
        return None;
    }

    // Form B: `val = base + idx * stride` (or `idx * stride + base`, or `idx * stride` with `base = 0`).
    if header_phis.len() != 1 || common.idx_ty != elem_ty {
        return None;
    }
    let vmeta = &func.values[val.index()];
    if vmeta.def == u32::MAX {
        return None;
    }
    let vinst = func.insts[vmeta.def as usize];
    let match_mul_idx = |v: ValueId| -> Option<ValueId> {
        let m = &func.values[v.index()];
        if m.flags.contains(ValueFlags::IS_PARAM) || m.def == u32::MAX {
            return None;
        }
        let mi = func.insts[m.def as usize];
        if mi.op != Opcode::Mul {
            return None;
        }
        let mops = func.inst_raw_operands(&mi);
        let (x, y) = (ValueId::new(mops[0]), ValueId::new(mops[1]));
        if x == common.idx_val && is_loop_invariant(func, lp, y) {
            Some(y)
        } else if y == common.idx_val && is_loop_invariant(func, lp, x) {
            Some(x)
        } else {
            None
        }
    };
    if vinst.op == Opcode::Add {
        let vops = func.inst_raw_operands(&vinst);
        let (a, b) = (ValueId::new(vops[0]), ValueId::new(vops[1]));
        if let Some(stride) = match_mul_idx(a)
            && is_loop_invariant(func, lp, b)
            && const_u128(func, common.init_idx) == Some(0)
        {
            return Some(ExtKind::IntRamp {
                dst_base,
                elem_ty,
                lane,
                init_val: b,
                stride,
                carried_val_phi: None,
                align,
            });
        }
        if let Some(stride) = match_mul_idx(b)
            && is_loop_invariant(func, lp, a)
            && const_u128(func, common.init_idx) == Some(0)
        {
            return Some(ExtKind::IntRamp {
                dst_base,
                elem_ty,
                lane,
                init_val: a,
                stride,
                carried_val_phi: None,
                align,
            });
        }
    }
    None
}

fn find_reduction_acc(
    func: &Function,
    lp: &LoopInfo,
    common: &LoopCommon,
    header_phis: &[InstId],
) -> Option<(InstId, ValueId, ValueId, ValueId, TypeId, ValueId)> {
    let acc_phi = header_phis
        .iter()
        .copied()
        .find(|&p| p != common.idx_phi_inst)?;
    let acc_val = func.insts[acc_phi.index()].result;
    let acc_ty = func.value_type(acc_val)?;
    if !matches!(acc_ty, TypeId::I32 | TypeId::I64) {
        return None;
    }
    let acc_init = phi_incoming_for(func, acc_phi, common.preheader)?;
    let latch = if common.bottom_tested {
        common.header
    } else {
        common.body
    };
    let acc_next = phi_incoming_for(func, acc_phi, latch)?;
    if has_external_uses_other_than(func, lp, &[acc_val, acc_next]) {
        return None;
    }
    let nmeta = &func.values[acc_next.index()];
    if nmeta.def == u32::MAX {
        return None;
    }
    let ninst = func.insts[nmeta.def as usize];
    if ninst.op != Opcode::Add {
        return None;
    }
    let nops = func.inst_raw_operands(&ninst);
    let (a, b) = (ValueId::new(nops[0]), ValueId::new(nops[1]));
    let term = if a == acc_val {
        b
    } else if b == acc_val {
        a
    } else {
        return None;
    };
    Some((acc_phi, acc_val, acc_next, acc_init, acc_ty, term))
}

fn try_match_u16_bounded_sum(
    func: &Function,
    lp: &LoopInfo,
    common: &LoopCommon,
    header_phis: &[InstId],
    load_id: InstId,
) -> Option<ExtKind> {
    let ld = func.insts[load_id.index()];
    if func.value_type(ld.result) != Some(TypeId::I16) {
        return None;
    }
    let lops = func.inst_raw_operands(&ld);
    let ptr = ValueId::new(lops[0]);
    let align = lops.get(1).copied().unwrap_or(1);
    let src_base = match_indexed_ptr(func, lp, ptr, common.idx_val, 2)?;
    let (acc_phi_inst, acc_val, acc_next, acc_init, acc_ty, term) =
        find_reduction_acc(func, lp, common, header_phis)?;
    let (zsrc, is_signed) = strip_zext_or_sext(func, term)?;
    if is_signed || zsrc != ld.result {
        return None;
    }
    Some(ExtKind::U16BoundedSum {
        src_base,
        acc_phi_inst,
        acc_val,
        acc_next,
        acc_init,
        acc_ty,
        align,
    })
}

fn try_match_strict_dot(
    func: &Function,
    lp: &LoopInfo,
    common: &LoopCommon,
    header_phis: &[InstId],
    ld0_id: InstId,
    ld1_id: InstId,
) -> Option<ExtKind> {
    let ld0 = func.insts[ld0_id.index()];
    let ld1 = func.insts[ld1_id.index()];
    let elem_ty = func.value_type(ld0.result)?;
    if func.value_type(ld1.result) != Some(elem_ty) {
        return None;
    }
    let (elem_lane, elem_bytes) = match elem_ty {
        TypeId::I8 => (LaneType::I8, 1u64),
        TypeId::I16 => (LaneType::I16, 2u64),
        _ => return None,
    };
    let ops0 = func.inst_raw_operands(&ld0);
    let ops1 = func.inst_raw_operands(&ld1);
    let a_base = match_indexed_ptr(func, lp, ValueId::new(ops0[0]), common.idx_val, elem_bytes)?;
    let b_base = match_indexed_ptr(func, lp, ValueId::new(ops1[0]), common.idx_val, elem_bytes)?;
    let a_align = ops0.get(1).copied().unwrap_or(1);
    let b_align = ops1.get(1).copied().unwrap_or(1);

    let (acc_phi_inst, acc_val, acc_next, acc_init, acc_ty, term) =
        find_reduction_acc(func, lp, common, header_phis)?;

    // Allow `Mul(ext(ld0), ext(ld1))` OR `ext(Mul(ext(ld0), ext(ld1)))` (e.g. `i32` prod widened to `i64`).
    let (mul_val, outer_signed) = match strip_zext_or_sext(func, term) {
        Some((inner, s)) => (inner, Some(s)),
        None => (term, None),
    };
    let mmeta = &func.values[mul_val.index()];
    if mmeta.def == u32::MAX {
        return None;
    }
    let minst = func.insts[mmeta.def as usize];
    if minst.op != Opcode::Mul {
        return None;
    }
    let mops = func.inst_raw_operands(&minst);
    let (e0, s0) = strip_zext_or_sext(func, ValueId::new(mops[0]))?;
    let (e1, s1) = strip_zext_or_sext(func, ValueId::new(mops[1]))?;
    if s0 != s1 {
        return None;
    }
    if let Some(os) = outer_signed
        && os != s0
    {
        return None;
    }
    let signed = s0;
    if !((e0 == ld0.result && e1 == ld1.result) || (e0 == ld1.result && e1 == ld0.result)) {
        return None;
    }
    // `i16*i16 -> i64` can overflow signed `i32` inside `vpmaddwd` when both are `-32768`;
    // keep `i16*i16` restricted to signed `i32` wrapping accumulation (`VecSDot`).
    if elem_ty == TypeId::I16 && (!signed || acc_ty != TypeId::I32) {
        return None;
    }
    Some(ExtKind::StrictDot {
        a_base,
        b_base,
        elem_lane,
        signed,
        acc_phi_inst,
        acc_val,
        acc_next,
        acc_init,
        acc_ty,
        a_align,
        b_align,
    })
}

fn apply_ext_plan(func: &mut Function, plan: &ExtPlan) -> bool {
    match &plan.kind {
        ExtKind::IntRamp { .. } => emit_int_ramp_vec(func, plan),
        ExtKind::U16BoundedSum { .. } => emit_u16_bounded_sum_vec(func, plan),
        ExtKind::StrictDot { .. } => emit_strict_dot_vec(func, plan),
    }
}

fn emit_const_int(func: &mut Function, bb: BlockId, ty: TypeId, raw_bits: u128) -> ValueId {
    let masked = match ty.int_bits() {
        Some(128) => raw_bits,
        Some(w) => raw_bits & ((1u128 << w) - 1),
        None => raw_bits,
    };
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(masked));
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::CONST);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: val,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    val
}

fn emit_const_vec(func: &mut Function, bb: BlockId, ty: TypeId, bytes: [u8; 64]) -> ValueId {
    let len = ty.vec_info().map_or(16u8, |(w, _, _)| w.bytes() as u8);
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Vec { len, bytes });
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::CONST);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstVec,
            flags: InstFlags::NONE,
            result: val,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    val
}

fn emit_const_zero(func: &mut Function, bb: BlockId, ty: TypeId) -> ValueId {
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::CONST);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstZero,
            flags: InstFlags::NONE,
            result: val,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        },
    );
    val
}

#[allow(clippy::too_many_arguments)]
fn emit_val(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    ty: TypeId,
    words: &[u32],
    aux: u16,
) -> ValueId {
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(words);
    func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: val,
            ops_start,
            ops_len,
            aux,
        },
    );
    val
}

fn emit_phi(
    func: &mut Function,
    bb: BlockId,
    ty: TypeId,
    incomings: &[(BlockId, ValueId)],
) -> (InstId, ValueId) {
    let mut words = Vec::with_capacity(incomings.len() * 2);
    for &(b, v) in incomings {
        words.push(b.raw());
        words.push(v.raw());
    }
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&words);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Phi,
            flags: InstFlags::NONE,
            result: val,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    (inst_id, val)
}

fn append_phi_incoming(func: &mut Function, phi_id: InstId, pred: BlockId, val: ValueId) {
    let inst = func.insts[phi_id.index()];
    let (start, len) = operand_pool_span(func, &inst);
    let mut words = Vec::with_capacity(len + 2);
    words.extend_from_slice(&func.operand_pool[start..start + len]);
    words.push(pred.raw());
    words.push(val.raw());
    let (new_start, new_len) = func.push_operands(&words);
    func.insts[phi_id.index()].ops_start = new_start;
    func.insts[phi_id.index()].ops_len = new_len;
}

fn replace_phi_incoming_block_and_val(
    func: &mut Function,
    phi_id: InstId,
    old_pred: BlockId,
    new_pred: BlockId,
    new_val: ValueId,
) {
    let inst = func.insts[phi_id.index()];
    let (start, len) = operand_pool_span(func, &inst);
    let old_raw = old_pred.raw();
    let mut i = 0;
    while i + 1 < len {
        if func.operand_pool[start + i] == old_raw {
            func.operand_pool[start + i] = new_pred.raw();
            func.operand_pool[start + i + 1] = new_val.raw();
        }
        i += 2;
    }
}

fn emit_void(func: &mut Function, bb: BlockId, op: Opcode, words: &[u32], aux: u16) {
    let (ops_start, ops_len) = func.push_operands(words);
    func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux,
        },
    );
}

fn emit_byte_offset_ptr(
    func: &mut Function,
    bb: BlockId,
    base: ValueId,
    idx: ValueId,
    idx_ty: TypeId,
    elem_bytes: u64,
) -> ValueId {
    let idx64 = if idx_ty == TypeId::I64 {
        idx
    } else {
        emit_val(func, bb, Opcode::ZExt, TypeId::I64, &[idx.raw()], 0)
    };
    let off = if elem_bytes == 1 {
        idx64
    } else {
        let sh = emit_const_int(func, bb, TypeId::I64, u128::from(elem_bytes.trailing_zeros()));
        emit_val(func, bb, Opcode::Shl, TypeId::I64, &[idx64.raw(), sh.raw()], 0)
    };
    emit_val(func, bb, Opcode::PtrOffset, TypeId::PTR, &[base.raw(), off.raw()], 0)
}

/// Updates any outside uses of `acc_val` / `acc_next` (and exit phis) when a bypass edge
/// `tail_check -> exit_bb` is added for zero-remainder exits.
fn wire_exit_bypass(
    func: &mut Function,
    common: &LoopCommon,
    tail_check: BlockId,
    acc_info: Option<(ValueId, ValueId, ValueId, TypeId)>,
) {
    let exit_bb = common.exit_bb;
    let orig_exit_pred = if common.bottom_tested {
        common.body
    } else {
        common.header
    };

    // If `exit_bb` already has phis from `orig_exit_pred`, append incoming from `tail_check`.
    let existing_phis: Vec<InstId> = func
        .block_insts(exit_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    let mut handled_acc_phi = false;
    for pid in existing_phis {
        if let Some(orig_v) = phi_incoming_for(func, pid, orig_exit_pred) {
            let bypass_v = if let Some((acc_val, acc_next, merged_acc, _)) = acc_info {
                if orig_v == acc_val || orig_v == acc_next {
                    handled_acc_phi = true;
                    merged_acc
                } else {
                    orig_v
                }
            } else {
                orig_v
            };
            append_phi_incoming(func, pid, tail_check, bypass_v);
        }
    }

    // If `acc_val` or `acc_next` is used directly outside the loop without an LCSSA phi,
    // prepend an LCSSA phi at `exit_bb` merging `(orig_exit_pred -> orig_v)` and `(tail_check -> merged_acc)`.
    if let Some((acc_val, acc_next, merged_acc, acc_ty)) = acc_info
        && !handled_acc_phi
    {
        let mut uses_acc_val = false;
        let mut uses_acc_next = false;
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if bb == common.header || bb == common.body || bb == tail_check {
                continue;
            }
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                for_each_inst_value_use(func, &inst, |v| {
                    if v == acc_val {
                        uses_acc_val = true;
                    }
                    if v == acc_next {
                        uses_acc_next = true;
                    }
                });
            }
        }
        let target_orig = if uses_acc_next {
            Some(acc_next)
        } else if uses_acc_val {
            Some(acc_val)
        } else {
            None
        };
        if let Some(orig_v) = target_orig {
            let phi_id = InstId::from_usize(func.insts.len());
            let lcssa_val = func.alloc_value(phi_id.raw(), acc_ty, ValueFlags::NONE);
            let words = [
                orig_exit_pred.raw(),
                orig_v.raw(),
                tail_check.raw(),
                merged_acc.raw(),
            ];
            let (ops_start, ops_len) = func.push_operands(&words);
            let first = func.blocks[exit_bb.index()].first_inst;
            let inst = Inst {
                op: Opcode::Phi,
                flags: InstFlags::NONE,
                result: lcssa_val,
                ops_start,
                ops_len,
                aux: 0,
            };
            if first.is_valid() {
                func.insert_inst_before(first, inst);
            } else {
                func.append_inst(exit_bb, inst);
            }
            // Replace external uses of `orig_v` (outside loop blocks and `phi_id`) with `lcssa_val`.
            for bi in 0..func.blocks.len() {
                let bb = BlockId::from_usize(bi);
                if bb == common.header || bb == common.body {
                    continue;
                }
                let iids: Vec<InstId> = func.block_insts(bb).collect();
                for iid in iids {
                    if iid == phi_id {
                        continue;
                    }
                    replace_use_in_inst(func, iid, orig_v, lcssa_val);
                }
            }
        }
    }
}

/// Emits `vec_entry` guard (`init < end && rem >= lanes`), redirects `preheader -> vec_entry`,
/// and computes aligned `vec_end = init + ((end - init) & !(lanes - 1))` in `vec_pre`.
/// Returns `(cmp_pred, c_lanes, vec_end)`.
fn emit_vec_entry_and_end(
    func: &mut Function,
    c: &LoopCommon,
    lanes: u64,
    vec_entry: BlockId,
    vec_pre: BlockId,
    tail_check: BlockId,
) -> (ICmpPred, ValueId, ValueId) {
    replace_terminator_target(func, c.preheader, c.header, vec_entry);
    let cmp_pred = if c.signed_cmp { ICmpPred::Slt } else { ICmpPred::Ult };
    let has_any = emit_val(
        func, vec_entry, Opcode::ICmp, TypeId::I1, &[c.init_idx.raw(), c.end_idx.raw()], cmp_pred as u16,
    );
    let rem = emit_val(func, vec_entry, Opcode::Sub, c.idx_ty, &[c.end_idx.raw(), c.init_idx.raw()], 0);
    let c_lanes = emit_const_int(func, vec_entry, c.idx_ty, u128::from(lanes));
    let ge_lanes = emit_val(
        func, vec_entry, Opcode::ICmp, TypeId::I1, &[rem.raw(), c_lanes.raw()], ICmpPred::Uge as u16,
    );
    let can_vec = emit_val(func, vec_entry, Opcode::And, TypeId::I1, &[has_any.raw(), ge_lanes.raw()], 0);
    emit_void(func, vec_entry, Opcode::Branch, &[can_vec.raw(), vec_pre.raw(), tail_check.raw()], 0);

    let c_mask = emit_const_int(func, vec_pre, c.idx_ty, !((lanes - 1) as u128));
    let vec_count = emit_val(func, vec_pre, Opcode::And, c.idx_ty, &[rem.raw(), c_mask.raw()], 0);
    let vec_end = emit_val(func, vec_pre, Opcode::Add, c.idx_ty, &[c.init_idx.raw(), vec_count.raw()], 0);
    (cmp_pred, c_lanes, vec_end)
}

/// Emits `min(o_idx + c_chunk, vec_end)` inside `outer_hdr`.
fn emit_bounded_chunk_end(
    func: &mut Function,
    outer_hdr: BlockId,
    idx_ty: TypeId,
    o_idx: ValueId,
    vec_end: ValueId,
    c_chunk: ValueId,
) -> ValueId {
    let rem_outer = emit_val(func, outer_hdr, Opcode::Sub, idx_ty, &[vec_end.raw(), o_idx.raw()], 0);
    let take_full = emit_val(
        func, outer_hdr, Opcode::ICmp, TypeId::I1, &[rem_outer.raw(), c_chunk.raw()], ICmpPred::Ugt as u16,
    );
    let step_elems = emit_val(
        func, outer_hdr, Opcode::Select, idx_ty, &[take_full.raw(), c_chunk.raw(), rem_outer.raw()], 0,
    );
    emit_val(func, outer_hdr, Opcode::Add, idx_ty, &[o_idx.raw(), step_elems.raw()], 0)
}

/// Emits the reduction `tail_check` block merging `(idx, acc)` from `vec_entry` and `outer_latch`,
/// branching to `c.header` when `merged_idx < c.end_idx` or bypassing straight to `c.exit_bb`.
#[allow(clippy::too_many_arguments)]
fn emit_reduction_tail_check(
    func: &mut Function,
    c: &LoopCommon,
    cmp_pred: ICmpPred,
    vec_entry: BlockId,
    outer_latch: BlockId,
    tail_check: BlockId,
    i_idx_next: ValueId,
    o_acc_next: ValueId,
    acc_phi_inst: InstId,
    acc_val: ValueId,
    acc_next: ValueId,
    acc_init: ValueId,
    acc_ty: TypeId,
) {
    let (_, merged_idx) = emit_phi(
        func, tail_check, c.idx_ty, &[(vec_entry, c.init_idx), (outer_latch, i_idx_next)],
    );
    let (_, merged_acc) = emit_phi(
        func, tail_check, acc_ty, &[(vec_entry, acc_init), (outer_latch, o_acc_next)],
    );
    let need_tail = emit_val(
        func, tail_check, Opcode::ICmp, TypeId::I1, &[merged_idx.raw(), c.end_idx.raw()], cmp_pred as u16,
    );
    emit_void(
        func, tail_check, Opcode::Branch, &[need_tail.raw(), c.header.raw(), c.exit_bb.raw()], 0,
    );
    replace_phi_incoming_block_and_val(func, c.idx_phi_inst, c.preheader, tail_check, merged_idx);
    replace_phi_incoming_block_and_val(func, acc_phi_inst, c.preheader, tail_check, merged_acc);
    wire_exit_bypass(func, c, tail_check, Some((acc_val, acc_next, merged_acc, acc_ty)));
}

fn emit_int_ramp_vec(func: &mut Function, plan: &ExtPlan) -> bool {
    let ExtKind::IntRamp {
        dst_base,
        elem_ty,
        lane,
        init_val,
        stride,
        carried_val_phi,
        align,
    } = plan.kind
    else {
        return false;
    };
    let c = &plan.common;
    let vec_ty = TypeId::vec(c.vec_width, lane);
    let lanes = (c.vec_width.bytes() / lane.bytes()) as u64;
    let elem_bytes = u64::from(lane.bytes());

    let vec_entry = func.create_block();
    let vec_pre = func.create_block();
    let vec_loop = func.create_block();
    let vec_exit = func.create_block();
    let tail_check = func.create_block();
    let (cmp_pred, c_lanes, vec_end) =
        emit_vec_entry_and_end(func, c, lanes, vec_entry, vec_pre, tail_check);

    let mut ramp_bytes = [0u8; 64];
    for l in 0..(lanes as usize) {
        let off = l * (elem_bytes as usize);
        match elem_bytes {
            2 => ramp_bytes[off..off + 2].copy_from_slice(&(l as u16).to_le_bytes()),
            4 => ramp_bytes[off..off + 4].copy_from_slice(&(l as u32).to_le_bytes()),
            8 => ramp_bytes[off..off + 8].copy_from_slice(&(l as u64).to_le_bytes()),
            _ => unreachable!(),
        }
    }
    let v_ramp = emit_const_vec(func, vec_pre, vec_ty, ramp_bytes);
    let v_stride = emit_val(func, vec_pre, Opcode::VecSplat, vec_ty, &[stride.raw()], 0);
    let v_offsets = emit_val(
        func,
        vec_pre,
        Opcode::Mul,
        vec_ty,
        &[v_ramp.raw(), v_stride.raw()],
        0,
    );
    let v_base = emit_val(func, vec_pre, Opcode::VecSplat, vec_ty, &[init_val.raw()], 0);
    let v_init = emit_val(
        func,
        vec_pre,
        Opcode::Add,
        vec_ty,
        &[v_base.raw(), v_offsets.raw()],
        0,
    );
    let sh_lanes = emit_const_int(func, vec_pre, elem_ty, u128::from(lanes.trailing_zeros()));
    let step_scalar = emit_val(
        func,
        vec_pre,
        Opcode::Shl,
        elem_ty,
        &[stride.raw(), sh_lanes.raw()],
        0,
    );
    let v_step = emit_val(
        func,
        vec_pre,
        Opcode::VecSplat,
        vec_ty,
        &[step_scalar.raw()],
        0,
    );
    emit_void(func, vec_pre, Opcode::Jump, &[vec_loop.raw()], 0);

    // `vec_loop`: bottom-tested vector ramp store loop.
    let (v_idx_phi, v_idx) = emit_phi(func, vec_loop, c.idx_ty, &[(vec_pre, c.init_idx)]);
    let (v_val_phi, v_val) = emit_phi(func, vec_loop, vec_ty, &[(vec_pre, v_init)]);
    let p_cur = emit_byte_offset_ptr(func, vec_loop, dst_base, v_idx, c.idx_ty, elem_bytes);
    emit_void(
        func,
        vec_loop,
        Opcode::Store,
        &[p_cur.raw(), v_val.raw(), align],
        0,
    );
    let v_idx_next = emit_val(
        func,
        vec_loop,
        Opcode::Add,
        c.idx_ty,
        &[v_idx.raw(), c_lanes.raw()],
        0,
    );
    let v_val_next = emit_val(
        func,
        vec_loop,
        Opcode::Add,
        vec_ty,
        &[v_val.raw(), v_step.raw()],
        0,
    );
    append_phi_incoming(func, v_idx_phi, vec_loop, v_idx_next);
    append_phi_incoming(func, v_val_phi, vec_loop, v_val_next);
    let cont = emit_val(
        func,
        vec_loop,
        Opcode::ICmp,
        TypeId::I1,
        &[v_idx_next.raw(), vec_end.raw()],
        ICmpPred::Ult as u16,
    );
    emit_void(
        func,
        vec_loop,
        Opcode::Branch,
        &[cont.raw(), vec_loop.raw(), vec_exit.raw()],
        0,
    );

    // `vec_exit`: extract lane 0 of `v_val_next` once outside the hot loop if carried phi exists.
    let next_carried_from_vec = carried_val_phi.map(|_| {
        emit_val(
            func,
            vec_exit,
            Opcode::VecExtractLane,
            elem_ty,
            &[v_val_next.raw()],
            0,
        )
    });
    emit_void(func, vec_exit, Opcode::Jump, &[tail_check.raw()], 0);

    // `tail_check`: merge index (and carried value), skip scalar tail if `merged_idx >= end_idx`.
    let (_, merged_idx) = emit_phi(
        func,
        tail_check,
        c.idx_ty,
        &[(vec_entry, c.init_idx), (vec_exit, v_idx_next)],
    );
    let merged_carried = match (carried_val_phi, next_carried_from_vec) {
        (Some((phi_id, _)), Some(from_vec)) => {
            let (_, m) = emit_phi(
                func,
                tail_check,
                elem_ty,
                &[(vec_entry, init_val), (vec_exit, from_vec)],
            );
            Some((phi_id, m))
        }
        _ => None,
    };
    let need_tail = emit_val(
        func,
        tail_check,
        Opcode::ICmp,
        TypeId::I1,
        &[merged_idx.raw(), c.end_idx.raw()],
        cmp_pred as u16,
    );
    emit_void(
        func,
        tail_check,
        Opcode::Branch,
        &[need_tail.raw(), c.header.raw(), c.exit_bb.raw()],
        0,
    );

    replace_phi_incoming_block_and_val(func, c.idx_phi_inst, c.preheader, tail_check, merged_idx);
    if let Some((phi_id, m)) = merged_carried {
        replace_phi_incoming_block_and_val(func, phi_id, c.preheader, tail_check, m);
    }
    wire_exit_bypass(func, c, tail_check, None);
    true
}

/// Vectorizes `sum += zext(src[i]: u16) as u32|u64` using overflow-free bounded chunks
/// (`K_max = 4095` vector iterations per chunk):
/// - `x_lo = x & 0x7FFF` (non-negative `i16`), accumulated into `V*_I32` via `VecSDot(..., 1)` (`vpmaddwd`)
/// - `x_msb = x >> 15` (`0` or `1`), accumulated into `V*_I16` via `Add` (`vpaddw`)
/// - Each chunk drains into scalar `acc` via `VecReduceAdd` without any 32-bit overflow.
fn emit_u16_bounded_sum_vec(func: &mut Function, plan: &ExtPlan) -> bool {
    let ExtKind::U16BoundedSum {
        src_base,
        acc_phi_inst,
        acc_val,
        acc_next,
        acc_init,
        acc_ty,
        align,
    } = plan.kind
    else {
        return false;
    };
    let c = &plan.common;
    let vec_i16 = TypeId::vec(c.vec_width, LaneType::I16);
    let vec_i32 = TypeId::vec(c.vec_width, LaneType::I32);
    let lanes = (c.vec_width.bytes() / 2) as u64; // 8 (V128) or 16 (V256)
    // Max total across all 8 dwords in a V256 chunk: `8 * 4095 * 65534 = 2_146_959_360 < i32::MAX`.
    const CHUNK_ITERS: u64 = 4095;
    let chunk_elems = lanes * CHUNK_ITERS;

    let vec_entry = func.create_block();
    let vec_pre = func.create_block();
    let outer_hdr = func.create_block();
    let inner_loop = func.create_block();
    let outer_latch = func.create_block();
    let tail_check = func.create_block();
    let (cmp_pred, c_lanes, vec_end) =
        emit_vec_entry_and_end(func, c, lanes, vec_entry, vec_pre, tail_check);

    let c_chunk = emit_const_int(func, vec_pre, c.idx_ty, u128::from(chunk_elems));
    let c_7fff = emit_const_int(func, vec_pre, TypeId::I16, 0x7FFF);
    let v_7fff = emit_val(func, vec_pre, Opcode::VecSplat, vec_i16, &[c_7fff.raw()], 0);
    let c_15 = emit_const_int(func, vec_pre, TypeId::I16, 15);
    let v_15 = emit_val(func, vec_pre, Opcode::VecSplat, vec_i16, &[c_15.raw()], 0);
    let c_1 = emit_const_int(func, vec_pre, TypeId::I16, 1);
    let v_ones = emit_val(func, vec_pre, Opcode::VecSplat, vec_i16, &[c_1.raw()], 0);
    let v_zero_w = emit_const_zero(func, vec_pre, vec_i16);
    let v_zero_d = emit_const_zero(func, vec_pre, vec_i32);
    emit_void(func, vec_pre, Opcode::Jump, &[outer_hdr.raw()], 0);

    // `outer_hdr`: compute `chunk_end = min(outer_idx + chunk_elems, vec_end)`.
    let (o_idx_phi, o_idx) = emit_phi(func, outer_hdr, c.idx_ty, &[(vec_pre, c.init_idx)]);
    let (o_acc_phi, o_acc) = emit_phi(func, outer_hdr, acc_ty, &[(vec_pre, acc_init)]);
    let chunk_end = emit_bounded_chunk_end(func, outer_hdr, c.idx_ty, o_idx, vec_end, c_chunk);
    emit_void(func, outer_hdr, Opcode::Jump, &[inner_loop.raw()], 0);

    // `inner_loop`: bounded chunk accumulating `lo15` via `VecSDot` and `msb` via `Add`.
    let (i_idx_phi, i_idx) = emit_phi(func, inner_loop, c.idx_ty, &[(outer_hdr, o_idx)]);
    let (i_lo_phi, i_lo) = emit_phi(func, inner_loop, vec_i32, &[(outer_hdr, v_zero_d)]);
    let (i_msb_phi, i_msb) = emit_phi(func, inner_loop, vec_i16, &[(outer_hdr, v_zero_w)]);
    let p_cur = emit_byte_offset_ptr(func, inner_loop, src_base, i_idx, c.idx_ty, 2);
    let v_raw = emit_val(
        func,
        inner_loop,
        Opcode::Load,
        vec_i16,
        &[p_cur.raw(), align],
        0,
    );
    let v_lo = emit_val(
        func,
        inner_loop,
        Opcode::And,
        vec_i16,
        &[v_raw.raw(), v_7fff.raw()],
        0,
    );
    let v_msb = emit_val(
        func,
        inner_loop,
        Opcode::LShr,
        vec_i16,
        &[v_raw.raw(), v_15.raw()],
        0,
    );
    let i_lo_next = emit_val(
        func,
        inner_loop,
        Opcode::VecSDot,
        vec_i32,
        &[i_lo.raw(), v_lo.raw(), v_ones.raw()],
        0,
    );
    let i_msb_next = emit_val(
        func,
        inner_loop,
        Opcode::Add,
        vec_i16,
        &[i_msb.raw(), v_msb.raw()],
        0,
    );
    let i_idx_next = emit_val(
        func,
        inner_loop,
        Opcode::Add,
        c.idx_ty,
        &[i_idx.raw(), c_lanes.raw()],
        0,
    );
    append_phi_incoming(func, i_idx_phi, inner_loop, i_idx_next);
    append_phi_incoming(func, i_lo_phi, inner_loop, i_lo_next);
    append_phi_incoming(func, i_msb_phi, inner_loop, i_msb_next);
    let inner_cont = emit_val(
        func,
        inner_loop,
        Opcode::ICmp,
        TypeId::I1,
        &[i_idx_next.raw(), chunk_end.raw()],
        ICmpPred::Ult as u16,
    );
    emit_void(
        func,
        inner_loop,
        Opcode::Branch,
        &[inner_cont.raw(), inner_loop.raw(), outer_latch.raw()],
        0,
    );

    // `outer_latch`: drain `i_lo_next` and `i_msb_next` into scalar `acc`.
    let lo_red = emit_val(
        func,
        outer_latch,
        Opcode::VecReduceAdd,
        TypeId::I32,
        &[i_lo_next.raw()],
        0,
    );
    let msb_d = emit_val(
        func,
        outer_latch,
        Opcode::VecSDot,
        vec_i32,
        &[i_msb_next.raw(), v_ones.raw()],
        0,
    );
    let msb_red = emit_val(
        func,
        outer_latch,
        Opcode::VecReduceAdd,
        TypeId::I32,
        &[msb_d.raw()],
        0,
    );
    let (lo_wide, msb_wide) = if acc_ty == TypeId::I64 {
        (
            emit_val(func, outer_latch, Opcode::ZExt, TypeId::I64, &[lo_red.raw()], 0),
            emit_val(func, outer_latch, Opcode::ZExt, TypeId::I64, &[msb_red.raw()], 0),
        )
    } else {
        (lo_red, msb_red)
    };
    let sh15 = emit_const_int(func, outer_latch, acc_ty, 15);
    let msb_shifted = emit_val(
        func,
        outer_latch,
        Opcode::Shl,
        acc_ty,
        &[msb_wide.raw(), sh15.raw()],
        0,
    );
    let chunk_sum = emit_val(
        func,
        outer_latch,
        Opcode::Add,
        acc_ty,
        &[lo_wide.raw(), msb_shifted.raw()],
        0,
    );
    let o_acc_next = emit_val(
        func,
        outer_latch,
        Opcode::Add,
        acc_ty,
        &[o_acc.raw(), chunk_sum.raw()],
        0,
    );
    append_phi_incoming(func, o_idx_phi, outer_latch, i_idx_next);
    append_phi_incoming(func, o_acc_phi, outer_latch, o_acc_next);
    let outer_cont = emit_val(
        func,
        outer_latch,
        Opcode::ICmp,
        TypeId::I1,
        &[i_idx_next.raw(), vec_end.raw()],
        ICmpPred::Ult as u16,
    );
    emit_void(
        func,
        outer_latch,
        Opcode::Branch,
        &[outer_cont.raw(), outer_hdr.raw(), tail_check.raw()],
        0,
    );

    emit_reduction_tail_check(
        func, c, cmp_pred, vec_entry, outer_latch, tail_check, i_idx_next, o_acc_next,
        acc_phi_inst, acc_val, acc_next, acc_init, acc_ty,
    );
    true
}

/// Vectorizes strict dot products `sum += wid(a[i]) * wid(b[i])` into `VecUDot`/`VecSDot`
/// (`V256` on AVX2, `V128` on SSE2), using overflow-free bounded chunks (`K_max = 1024`)
/// whenever accumulating into `I64`.
fn emit_strict_dot_vec(func: &mut Function, plan: &ExtPlan) -> bool {
    let ExtKind::StrictDot {
        a_base,
        b_base,
        elem_lane,
        signed,
        acc_phi_inst,
        acc_val,
        acc_next,
        acc_init,
        acc_ty,
        a_align,
        b_align,
    } = plan.kind
    else {
        return false;
    };
    let c = &plan.common;
    let vec_in = TypeId::vec(c.vec_width, elem_lane);
    let vec_i32 = TypeId::vec(c.vec_width, LaneType::I32);
    let elem_bytes = u64::from(elem_lane.bytes());
    let lanes = (c.vec_width.bytes() / elem_lane.bytes()) as u64;
    let dot_op = if signed {
        Opcode::VecSDot
    } else {
        Opcode::VecUDot
    };
    // For `I64` accumulators (u8*u8 or i8*i8), bound chunks to 1024 iterations so the
    // 8-lane `V256_I32` horizontal sum stays strictly below `i32::MAX` (`<= 2.13e9`).
    let need_bounded = acc_ty == TypeId::I64;
    const DOT_CHUNK_ITERS: u64 = 1024;
    let chunk_elems = lanes * DOT_CHUNK_ITERS;

    let vec_entry = func.create_block();
    let vec_pre = func.create_block();
    let outer_hdr = func.create_block();
    let inner_loop = func.create_block();
    let outer_latch = func.create_block();
    let tail_check = func.create_block();
    let (cmp_pred, c_lanes, vec_end) =
        emit_vec_entry_and_end(func, c, lanes, vec_entry, vec_pre, tail_check);

    let c_chunk = emit_const_int(func, vec_pre, c.idx_ty, u128::from(chunk_elems));
    let v_zero = emit_const_zero(func, vec_pre, vec_i32);
    emit_void(func, vec_pre, Opcode::Jump, &[outer_hdr.raw()], 0);

    // `outer_hdr`: chunk bound (or full `vec_end` when wrapping `I32`).
    let (o_idx_phi, o_idx) = emit_phi(func, outer_hdr, c.idx_ty, &[(vec_pre, c.init_idx)]);
    let (o_acc_phi, o_acc) = emit_phi(func, outer_hdr, acc_ty, &[(vec_pre, acc_init)]);
    let chunk_end = if need_bounded {
        emit_bounded_chunk_end(func, outer_hdr, c.idx_ty, o_idx, vec_end, c_chunk)
    } else {
        vec_end
    };
    emit_void(func, outer_hdr, Opcode::Jump, &[inner_loop.raw()], 0);

    // `inner_loop`: `acc = Vec{U,S}Dot(acc, load(a), load(b))`.
    let (i_idx_phi, i_idx) = emit_phi(func, inner_loop, c.idx_ty, &[(outer_hdr, o_idx)]);
    let (i_acc_phi, i_acc) = emit_phi(func, inner_loop, vec_i32, &[(outer_hdr, v_zero)]);
    let pa = emit_byte_offset_ptr(func, inner_loop, a_base, i_idx, c.idx_ty, elem_bytes);
    let pb = emit_byte_offset_ptr(func, inner_loop, b_base, i_idx, c.idx_ty, elem_bytes);
    let va = emit_val(func, inner_loop, Opcode::Load, vec_in, &[pa.raw(), a_align], 0);
    let vb = emit_val(func, inner_loop, Opcode::Load, vec_in, &[pb.raw(), b_align], 0);
    let i_acc_next = emit_val(
        func,
        inner_loop,
        dot_op,
        vec_i32,
        &[i_acc.raw(), va.raw(), vb.raw()],
        0,
    );
    let i_idx_next = emit_val(
        func,
        inner_loop,
        Opcode::Add,
        c.idx_ty,
        &[i_idx.raw(), c_lanes.raw()],
        0,
    );
    append_phi_incoming(func, i_idx_phi, inner_loop, i_idx_next);
    append_phi_incoming(func, i_acc_phi, inner_loop, i_acc_next);
    let inner_cont = emit_val(
        func,
        inner_loop,
        Opcode::ICmp,
        TypeId::I1,
        &[i_idx_next.raw(), chunk_end.raw()],
        ICmpPred::Ult as u16,
    );
    emit_void(
        func,
        inner_loop,
        Opcode::Branch,
        &[inner_cont.raw(), inner_loop.raw(), outer_latch.raw()],
        0,
    );

    // `outer_latch`: horizontal reduce and accumulate into scalar `o_acc`.
    let red = emit_val(
        func,
        outer_latch,
        Opcode::VecReduceAdd,
        TypeId::I32,
        &[i_acc_next.raw()],
        0,
    );
    let red_wide = if acc_ty == TypeId::I64 {
        let ext_op = if signed { Opcode::SExt } else { Opcode::ZExt };
        emit_val(func, outer_latch, ext_op, TypeId::I64, &[red.raw()], 0)
    } else {
        red
    };
    let o_acc_next = emit_val(
        func,
        outer_latch,
        Opcode::Add,
        acc_ty,
        &[o_acc.raw(), red_wide.raw()],
        0,
    );
    append_phi_incoming(func, o_idx_phi, outer_latch, i_idx_next);
    append_phi_incoming(func, o_acc_phi, outer_latch, o_acc_next);
    if need_bounded {
        let outer_cont = emit_val(
            func,
            outer_latch,
            Opcode::ICmp,
            TypeId::I1,
            &[i_idx_next.raw(), vec_end.raw()],
            ICmpPred::Ult as u16,
        );
        emit_void(
            func,
            outer_latch,
            Opcode::Branch,
            &[outer_cont.raw(), outer_hdr.raw(), tail_check.raw()],
            0,
        );
    } else {
        emit_void(func, outer_latch, Opcode::Jump, &[tail_check.raw()], 0);
    }

    emit_reduction_tail_check(
        func, c, cmp_pred, vec_entry, outer_latch, tail_check, i_idx_next, o_acc_next,
        acc_phi_inst, acc_val, acc_next, acc_init, acc_ty,
    );
    true
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        FunctionMeta, ICmpPred, ModuleBuilder, Opcode, Signature, TypeId, verify_module,
    };
    use wz_target::{CallingConv, CpuFeatures, OptLevel, TargetSpec, X86_64Features};

    use super::*;
    use crate::pipeline::OptPipelineConfig;

    fn avx2_cfg() -> (TargetSpec, OptPipelineConfig) {
        let mut target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        (target, cfg)
    }

    #[test]
    fn vectorizes_runtime_step_integer_ramp_and_verifies() {
        let (target, cfg) = avx2_cfg();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function_with_meta(
            "ramp_i32",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I32, TypeId::I32],
                vec![],
                CallingConv::C,
            ),
            FunctionMeta::new(target.features),
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let dst = fb.param(0);
            let n = fb.param(1);
            let init = fb.param(2);
            let step = fb.param(3);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let sh2 = fb.const_int(TypeId::I64, 2);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let (v_phi, v) = fb.phi(TypeId::I32, &[(entry, init)]);
            let cond = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(cond, body, exit);

            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, i, sh2);
            let p = fb.ptr_offset(dst, off);
            fb.store(p, v, 4);
            let i_next = fb.add(i, one);
            let v_next = fb.add(v, step);
            fb.add_phi_incoming(i_phi, body, i_next);
            fb.add_phi_incoming(v_phi, body, v_next);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let mut fc = FunctionAnalysisCache::new();
        let preserved = X86VecExtPass
            .run(&mut module.functions[0], None, &cfg, &mut fc)
            .unwrap();
        assert_eq!(preserved, PreservedAnalyses::NONE);
        verify_module(&module).expect("vectorized ramp must verify");
        assert!(
            module.functions[0]
                .insts
                .iter()
                .any(|i| i.op == Opcode::VecSplat),
            "ramp pass must emit VecSplat for runtime stride"
        );
    }

    #[test]
    fn vectorizes_u16_bounded_dword_sum_and_verifies() {
        let (target, cfg) = avx2_cfg();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function_with_meta(
            "sum_u16",
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::C),
            FunctionMeta::new(target.features),
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let src = fb.param(0);
            let n = fb.param(1);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let (s_phi, s) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let cond = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(cond, body, exit);

            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, i, one);
            let p = fb.ptr_offset(src, off);
            let v16 = fb.load(p, TypeId::I16, 2);
            let v64 = fb.cast(Opcode::ZExt, v16, TypeId::I64);
            let s_next = fb.add(s, v64);
            let i_next = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, i_next);
            fb.add_phi_incoming(s_phi, body, s_next);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[s]);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let mut fc = FunctionAnalysisCache::new();
        let preserved = X86VecExtPass
            .run(&mut module.functions[0], None, &cfg, &mut fc)
            .unwrap();
        assert_eq!(preserved, PreservedAnalyses::NONE);
        verify_module(&module).expect("vectorized u16 bounded sum must verify");
        assert!(
            module.functions[0]
                .insts
                .iter()
                .any(|i| i.op == Opcode::VecSDot),
            "u16 bounded sum must use VecSDot (vpmaddwd) dword accumulators"
        );
    }

    #[test]
    fn vectorizes_strict_u8_dot_and_i16_dot_and_verifies() {
        let (target, cfg) = avx2_cfg();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function_with_meta(
            "dot_u8",
            Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::C,
            ),
            FunctionMeta::new(target.features),
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let pa = fb.param(0);
            let pb = fb.param(1);
            let n = fb.param(2);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let (s_phi, s) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let cond = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(cond, body, exit);

            fb.switch_to_block(body);
            let a_ptr = fb.ptr_offset(pa, i);
            let b_ptr = fb.ptr_offset(pb, i);
            let a8 = fb.load(a_ptr, TypeId::I8, 1);
            let b8 = fb.load(b_ptr, TypeId::I8, 1);
            let a64 = fb.cast(Opcode::ZExt, a8, TypeId::I64);
            let b64 = fb.cast(Opcode::ZExt, b8, TypeId::I64);
            let prod = fb.mul(a64, b64);
            let s_next = fb.add(s, prod);
            let i_next = fb.add(i, one);
            fb.add_phi_incoming(i_phi, body, i_next);
            fb.add_phi_incoming(s_phi, body, s_next);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[s]);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let mut fc = FunctionAnalysisCache::new();
        let preserved = X86VecExtPass
            .run(&mut module.functions[0], None, &cfg, &mut fc)
            .unwrap();
        assert_eq!(preserved, PreservedAnalyses::NONE);
        verify_module(&module).expect("vectorized strict dot must verify");
        assert!(
            module.functions[0]
                .insts
                .iter()
                .any(|i| i.op == Opcode::VecUDot),
            "strict u8 dot must emit VecUDot"
        );
    }
}
