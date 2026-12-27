//! Loop-invariant scalar FP (`f32`/`f64`) and 128-bit vector constant hoisting,
//! plus per-block FP constant CSE.
//!
//! Hoisted FP/vector constants are emitted in the dominating clobber-free loop preheader
//! with `remat = None`, keeping `wz-regalloc` from rematerializing `fmov`/`ldr [pc]`/`movi`
//! inside hot inner loops. Supports nested loops cleanly by falling back to an inner loop's
//! own clobber-free preheader when an outer loop contains a call or vector clobber.

use wz_ir::{BlockId, Inst, Opcode, ValueId};
use wz_regalloc::{RematKind, VReg};

use super::float::{is_fp_two, is_fp_zero};
use super::{Lower, for_each_value_operand, is_pure, simd};
use crate::FxHashMap;
use crate::enc::FpSize;
use crate::vcode::{MBlock, MKind, OpList};

type HoistedFConstsPlan = FxHashMap<MBlock, Vec<(FpSize, u64, Vec<MBlock>)>>;
type HoistedFConsts = FxHashMap<(FpSize, u64), Vec<(MBlock, VReg, Vec<MBlock>)>>;

/// Per-function / reusable scratch state for scalar FP constant CSE and loop hoisting.
#[derive(Default)]
pub(super) struct FConstHoistState {
    pub(super) block_fconst_cache: Vec<(FpSize, u64, VReg)>,
    pub(super) plan: HoistedFConstsPlan,
    pub(super) hoisted: HoistedFConsts,
}

impl FConstHoistState {
    pub(super) fn clear(&mut self) {
        self.block_fconst_cache.clear();
        self.plan.clear();
        self.hoisted.clear();
    }
}

impl Lower<'_> {
    /// Materializes any planned loop-invariant scalar FP constants for `mb`.
    pub(super) fn materialize_hoisted_fconsts_for_block(&mut self, mb: MBlock) {
        if self.is_o0 {
            return;
        }
        if let Some(fplan) = self.fconst_hoist.plan.remove(&mb) {
            for (size, bits, target_blocks) in fplan {
                let d = self.new_f();
                // Leave `remat = None` so `wz-regalloc` keeps loop-invariant FP constants
                // pinned across the loop instead of emitting `fmov`/`ldr [pc]` per iteration.
                let mut o = OpList::default();
                o.dv(d);
                self.emit(MKind::FConst { size, bits }, o);
                self.fconst_hoist
                    .hoisted
                    .entry((size, bits))
                    .or_default()
                    .push((mb, d, target_blocks));
            }
        }
    }

    /// Looks up or emits a scalar FP constant (`f32`/`f64`), reusing loop-hoisted VRegs
    /// and per-block CSE before emitting a fresh `MKind::FConst`.
    pub(crate) fn fconst(&mut self, size: FpSize, bits: u64) -> VReg {
        if !self.is_o0
            && !self.cfg.blocks[self.cur as usize].cold
            && let Some(entries) = self.fconst_hoist.hoisted.get(&(size, bits))
            && let Some(&(_, r, _)) = entries.iter().find(|(def_mb, _, allowed)| {
                (self.cur == *def_mb || allowed.contains(&self.cur))
                    && self.cfg.dominates(*def_mb, self.cur)
            })
        {
            return r;
        }
        if !self.is_o0
            && let Some(&(_, _, r)) = self
                .fconst_hoist
                .block_fconst_cache
                .iter()
                .find(|&&(s, b, _)| s == size && b == bits)
        {
            return r;
        }
        let d = self.new_f();
        self.vc.remat[d.index()] = Some(if size == FpSize::S {
            RematKind::ConstF32(bits as u32)
        } else {
            RematKind::ConstF64(bits)
        });
        let mut o = OpList::default();
        o.dv(d);
        self.emit(MKind::FConst { size, bits }, o);
        if !self.is_o0 {
            self.fconst_hoist.block_fconst_cache.push((size, bits, d));
        }
        d
    }

    /// If `v` is a 16-byte constant vector (`ConstVec` or `VecSplat(const)`) defined in an
    /// outer block (e.g. `bb0` before a heap allocation) and we are currently inside a loop
    /// block that has a dominating hoisted `VReg` for those exact bytes, return it so
    /// regalloc doesn't rematerialize `movi` inside the hot loop.
    pub(super) fn lookup_hoisted_vconst_for_val(&self, v: ValueId) -> Option<VReg> {
        if self.is_o0
            || self.cfg.blocks[self.cur as usize].loop_depth == 0
            || self.cfg.blocks[self.cur as usize].cold
            || self.hoisted_vconsts.is_empty()
        {
            return None;
        }
        let ty = self.ty(v);
        if !ty.is_vec() {
            return None;
        }
        let def = self.def_inst(v)?;
        let bytes = self.extract_single_chunk_vconst_bytes(def)?;
        let entries = self.hoisted_vconsts.get(&bytes)?;
        entries
            .iter()
            .find(|(def_mb, _, allowed)| {
                (self.cur == *def_mb || allowed.contains(&self.cur))
                    && self.cfg.dominates(*def_mb, self.cur)
            })
            .map(|&(_, r, _)| r)
    }

    fn extract_single_chunk_vconst_bytes(&self, def: &Inst) -> Option<[u8; 16]> {
        match def.op {
            Opcode::ConstVec => {
                let wz_ir::ConstData::Vec { bytes, len } =
                    self.f.aux_consts.get(def.ops_start as usize)?
                else {
                    return None;
                };
                if *len == 16 {
                    let mut arr = [0u8; 16];
                    arr.copy_from_slice(&bytes[..16]);
                    Some(arr)
                } else {
                    None
                }
            }
            Opcode::VecSplat => {
                let &s_raw = self.f.inst_raw_operands(def).first()?;
                let c = self.ir_const_int(ValueId::new(s_raw))?;
                let (_, lane, _, _, chunks) = simd::vec_neon_info(self.ty(def.result)).ok()?;
                if chunks != 1 {
                    return None;
                }
                simd::vec_splat_const_bytes(lane, c as u64)
            }
            _ => None,
        }
    }

    /// Plans loop-invariant vector (`ConstVec` / `VecSplat(const)`) and scalar FP
    /// (`ConstFloat` / `ConstZero`) constant hoisting out of clobber-free hot loops.
    pub(super) fn plan_hoisted_vconsts_and_fconsts(&mut self, block_has_vec_clobber: &[bool]) {
        let f = self.f;
        let mut vconst_stats: FxHashMap<[u8; 16], Vec<MBlock>> = FxHashMap::default();
        let mut fconst_stats: FxHashMap<(FpSize, u64), (u32, Vec<MBlock>)> = FxHashMap::default();

        let record_vdef =
            |def: &Inst, mb: MBlock, stats: &mut FxHashMap<[u8; 16], Vec<MBlock>>| {
                let mut push = |bytes: [u8; 16]| {
                    if bytes == [0u8; 16] {
                        return;
                    }
                    let entry = stats.entry(bytes).or_default();
                    if !entry.contains(&mb) {
                        entry.push(mb);
                    }
                };
                match def.op {
                    Opcode::ConstVec => {
                        if let Some(wz_ir::ConstData::Vec { bytes, len }) =
                            f.aux_consts.get(def.ops_start as usize)
                        {
                            let nbytes = usize::from(*len);
                            if matches!(nbytes, 16 | 32 | 64) {
                                for &chunk in bytes[..nbytes].as_chunks::<16>().0 {
                                    push(chunk);
                                }
                            }
                        }
                    }
                    Opcode::VecSplat => {
                        let sops = f.inst_raw_operands(def);
                        if let Some(&s_raw) = sops.first()
                            && let Some(c) = self.ir_const_int(ValueId::new(s_raw))
                            && let Ok((_, lane, _, _, _)) =
                                simd::vec_neon_info(self.ty(def.result))
                            && let Some(bytes) = simd::vec_splat_const_bytes(lane, c as u64)
                        {
                            push(bytes);
                        }
                    }
                    _ => {}
                }
            };

        let mut record_fval = |v: ValueId, mb: MBlock| {
            let Some((sz, bits)) = self.ir_const_float_bits(v) else {
                return;
            };
            if !matches!(sz, FpSize::S | FpSize::D) {
                return;
            }
            let entry = fconst_stats.entry((sz, bits)).or_insert_with(|| (0, Vec::new()));
            entry.0 += 1;
            if !entry.1.contains(&mb) {
                entry.1.push(mb);
            }
        };

        for (b, _) in f.blocks.iter().enumerate() {
            let Some(mb) = self.cfg.ir_to_m[b] else {
                continue;
            };
            let is_hot_loop = !self.cfg.blocks[mb as usize].cold
                && self.cfg.blocks[mb as usize].loop_depth > 0;
            if !is_hot_loop {
                continue;
            }
            for iid in f.block_insts(BlockId::from_usize(b)) {
                let inst = &f.insts[iid.index()];
                let ops = f.inst_raw_operands(inst);
                if !matches!(inst.op, Opcode::ICmp | Opcode::FCmp)
                    && inst.result.is_valid()
                    && (self.fused[inst.result.index()]
                        || (is_pure(inst.op) && self.uses[inst.result.index()] == 0))
                {
                    continue;
                }
                if matches!(inst.op, Opcode::ConstVec | Opcode::VecSplat) {
                    record_vdef(inst, mb, &mut vconst_stats);
                    continue;
                }
                if matches!(inst.op, Opcode::Shl | Opcode::LShr | Opcode::AShr) && ops.len() >= 2 {
                    let lhs = ValueId::new(ops[0]);
                    if self.ty(lhs).is_vec()
                        && let Some(def) = self.def_inst(lhs)
                    {
                        record_vdef(def, mb, &mut vconst_stats);
                    }
                    continue;
                }
                // Skip scalar FP constants that `float.rs` folds away into `fcmp #0.0` or `fadd x, x`.
                if inst.op == Opcode::FCmp && ops.len() >= 2 && !self.ty(ValueId::new(ops[0])).is_vec()
                {
                    let a = ValueId::new(ops[0]);
                    let b_v = ValueId::new(ops[1]);
                    let a_zero = self
                        .ir_const_float_bits(a)
                        .is_some_and(|(s, bits)| is_fp_zero(s, bits));
                    let b_zero = self
                        .ir_const_float_bits(b_v)
                        .is_some_and(|(s, bits)| is_fp_zero(s, bits));
                    if !(a_zero || b_zero) {
                        record_fval(a, mb);
                        record_fval(b_v, mb);
                    }
                    continue;
                }
                if inst.op == Opcode::FMul && ops.len() >= 2 && !self.ty(ValueId::new(ops[0])).is_vec()
                {
                    let a = ValueId::new(ops[0]);
                    let b_v = ValueId::new(ops[1]);
                    let a_two = self
                        .ir_const_float_bits(a)
                        .is_some_and(|(s, bits)| is_fp_two(s, bits));
                    let b_two = self
                        .ir_const_float_bits(b_v)
                        .is_some_and(|(s, bits)| is_fp_two(s, bits));
                    if !(a_two || b_two) {
                        record_fval(a, mb);
                        record_fval(b_v, mb);
                    }
                    continue;
                }
                for_each_value_operand(f, inst, |v| {
                    if self.ty(v).is_vec() {
                        if let Some(def) = self.def_inst(v) {
                            record_vdef(def, mb, &mut vconst_stats);
                        }
                    } else if matches!(self.ty(v), wz_ir::TypeId::F32 | wz_ir::TypeId::F64) {
                        record_fval(v, mb);
                    }
                });
            }
        }

        let cfg = &self.cfg;
        let mut seen_stamp = vec![0u32; cfg.blocks.len()];
        let mut cur_stamp = 0u32;
        let mut stack: Vec<MBlock> = Vec::new();
        let mut path_has_flag = |flags: &[bool], dom: MBlock, ubs: &[MBlock]| -> bool {
            cur_stamp = cur_stamp.wrapping_add(1);
            if cur_stamp == 0 {
                seen_stamp.fill(0);
                cur_stamp = 1;
            }
            stack.clear();
            for &ub in ubs {
                if flags[ub as usize] {
                    return true;
                }
                if ub != dom && seen_stamp[ub as usize] != cur_stamp {
                    seen_stamp[ub as usize] = cur_stamp;
                    stack.push(ub);
                }
            }
            while let Some(cur) = stack.pop() {
                for &pred in &cfg.blocks[cur as usize].preds {
                    if pred == dom {
                        continue;
                    }
                    if flags[pred as usize] {
                        return true;
                    }
                    if seen_stamp[pred as usize] != cur_stamp {
                        seen_stamp[pred as usize] = cur_stamp;
                        stack.push(pred);
                    }
                }
            }
            false
        };
        let mut find_clobber_free_loop_dom = |ubs: &[MBlock]| -> Option<MBlock> {
            let target_depth = ubs
                .iter()
                .map(|&ub| cfg.blocks[ub as usize].loop_depth)
                .min()?;
            if target_depth == 0 {
                return None;
            }
            let mut dom = ubs[0];
            for &ub in &ubs[1..] {
                dom = cfg.common_dominator(dom, ub);
            }
            while dom != 0 && cfg.blocks[dom as usize].loop_depth >= target_depth {
                dom = cfg.idom[dom as usize];
            }
            if cfg.blocks[dom as usize].loop_depth >= target_depth {
                return None;
            }
            if cfg.blocks[dom as usize].cold
                || block_has_vec_clobber[dom as usize]
                || path_has_flag(block_has_vec_clobber, dom, ubs)
            {
                return None;
            }
            let mut best = dom;
            let mut cur = dom;
            while cur != 0 && cfg.blocks[cur as usize].loop_depth > 0 {
                let parent = cfg.idom[cur as usize];
                if parent == cur {
                    break;
                }
                cur = parent;
                if cfg.blocks[cur as usize].loop_depth < cfg.blocks[best as usize].loop_depth
                    && !cfg.blocks[cur as usize].cold
                    && !block_has_vec_clobber[cur as usize]
                    && !path_has_flag(block_has_vec_clobber, cur, ubs)
                {
                    best = cur;
                }
            }
            Some(best)
        };

        // 1. Plan hoisted 128-bit vector constants.
        if !vconst_stats.is_empty() {
            let mut vcands: Vec<(usize, [u8; 16], Vec<MBlock>)> = vconst_stats
                .into_iter()
                .map(|(bytes, ubs)| (ubs.len(), bytes, ubs))
                .collect();
            vcands.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            let v_cap_per_dom = 4usize;
            let v_total_cap = 12usize;
            let mut v_placed_per_dom: FxHashMap<MBlock, usize> = FxHashMap::default();
            let mut v_total_placed = 0usize;
            for (_nblocks, bytes, use_blocks) in vcands {
                if v_total_placed >= v_total_cap || use_blocks.is_empty() {
                    continue;
                }
                let mut direct_opt =
                    find_clobber_free_loop_dom(&use_blocks).map(|dom| (dom, use_blocks.clone()));
                if direct_opt.is_none() {
                    let max_depth = use_blocks
                        .iter()
                        .map(|&ub| cfg.blocks[ub as usize].loop_depth)
                        .max()
                        .unwrap_or(0);
                    let min_depth = use_blocks
                        .iter()
                        .map(|&ub| cfg.blocks[ub as usize].loop_depth)
                        .min()
                        .unwrap_or(0);
                    if max_depth > min_depth {
                        let deepest: Vec<MBlock> = use_blocks
                            .iter()
                            .copied()
                            .filter(|&ub| cfg.blocks[ub as usize].loop_depth == max_depth)
                            .collect();
                        direct_opt =
                            find_clobber_free_loop_dom(&deepest).map(|dom| (dom, deepest));
                    }
                }
                if let Some((dom, target_blocks)) = direct_opt {
                    let dom_used = v_placed_per_dom.get(&dom).copied().unwrap_or(0);
                    if dom_used < v_cap_per_dom {
                        self.hoisted_vconsts_plan
                            .entry(dom)
                            .or_default()
                            .push((bytes, target_blocks));
                        *v_placed_per_dom.entry(dom).or_insert(0) += 1;
                        v_total_placed += 1;
                    }
                    continue;
                }
                // Fallback for sibling or disjoint loops where one path clobbers vector regs.
                let mut by_dom: Vec<(MBlock, Vec<MBlock>)> = Vec::new();
                for &ub in &use_blocks {
                    let Some(ldom) = find_clobber_free_loop_dom(&[ub]) else {
                        continue;
                    };
                    if let Some((_, group)) = by_dom.iter_mut().find(|(d, _)| *d == ldom) {
                        group.push(ub);
                    } else {
                        by_dom.push((ldom, vec![ub]));
                    }
                }
                by_dom.sort_by_key(|(d, _)| *d);
                for (ldom, group) in by_dom {
                    if v_total_placed >= v_total_cap {
                        break;
                    }
                    let dom_used = v_placed_per_dom.get(&ldom).copied().unwrap_or(0);
                    if dom_used >= v_cap_per_dom {
                        continue;
                    }
                    self.hoisted_vconsts_plan
                        .entry(ldom)
                        .or_default()
                        .push((bytes, group));
                    *v_placed_per_dom.entry(ldom).or_insert(0) += 1;
                    v_total_placed += 1;
                }
            }
        }

        // 2. Plan hoisted scalar FP constants (`f32`/`f64`).
        // Prioritize deeper inner loops first, then pool-loaded FP constants, then multi-use ones.
        if !fconst_stats.is_empty() {
            // Only throttle `depth == 1` trivial `fmov #imm8` hoisting when the function has
            // heavy FP constant pressure (`> 12` distinct hot FP constants, e.g. large inlined
            // simulation ticks like `crows::tick`), leaving tight loops like `nbody` unthrottled.
            let high_fp_pressure = fconst_stats.len() > 12;

            let mut fcands: Vec<(u32, u32, u32, FpSize, u64, Vec<MBlock>)> = fconst_stats
                .into_iter()
                .map(|((sz, bits), (uses, ubs))| {
                    let is_pool = match sz {
                        FpSize::S => {
                            bits != 0
                                && crate::enc::fp_imm8_from_f32(f32::from_bits(bits as u32))
                                    .is_none()
                        }
                        FpSize::D => {
                            bits != 0
                                && crate::enc::fp_imm8_from_f64(f64::from_bits(bits)).is_none()
                        }
                        FpSize::H => true,
                    };
                    let max_depth = ubs
                        .iter()
                        .map(|&ub| cfg.blocks[ub as usize].loop_depth)
                        .max()
                        .unwrap_or(0);
                    let prio = if is_pool { 2 } else { 1 };
                    (max_depth, prio, uses, sz, bits, ubs)
                })
                .collect();
            fcands.sort_by(|a, b| {
                b.0.cmp(&a.0)
                    .then(b.1.cmp(&a.1))
                    .then(b.2.cmp(&a.2))
                    .then(a.4.cmp(&b.4))
            });
            let f_total_cap = if high_fp_pressure { 16usize } else { 32usize };
            let cap_for_depth = |depth: u32| -> usize {
                if high_fp_pressure && depth <= 1 {
                    2
                } else {
                    8
                }
            };
            let mut f_placed_per_dom: FxHashMap<MBlock, usize> = FxHashMap::default();
            let mut f_total_placed = 0usize;
            for (depth, prio, _uses, sz, bits, use_blocks) in fcands {
                if f_total_placed >= f_total_cap || use_blocks.is_empty() {
                    continue;
                }
                // Under high FP register pressure in a large outer `depth == 1` loop body,
                // leave cheap `fmov #imm8` / `#0.0` constants unhoisted to avoid spilling live FP regs.
                if high_fp_pressure && depth <= 1 && prio < 2 {
                    continue;
                }
                let f_cap_per_dom = cap_for_depth(depth);
                let mut direct_opt =
                    find_clobber_free_loop_dom(&use_blocks).map(|dom| (dom, use_blocks.clone()));
                if direct_opt.is_none() {
                    let max_depth = use_blocks
                        .iter()
                        .map(|&ub| cfg.blocks[ub as usize].loop_depth)
                        .max()
                        .unwrap_or(0);
                    let min_depth = use_blocks
                        .iter()
                        .map(|&ub| cfg.blocks[ub as usize].loop_depth)
                        .min()
                        .unwrap_or(0);
                    if max_depth > min_depth {
                        let deepest: Vec<MBlock> = use_blocks
                            .iter()
                            .copied()
                            .filter(|&ub| cfg.blocks[ub as usize].loop_depth == max_depth)
                            .collect();
                        direct_opt =
                            find_clobber_free_loop_dom(&deepest).map(|dom| (dom, deepest));
                    }
                }
                if let Some((dom, target_blocks)) = direct_opt {
                    let dom_used = f_placed_per_dom.get(&dom).copied().unwrap_or(0);
                    if dom_used < f_cap_per_dom {
                        self.fconst_hoist
                            .plan
                            .entry(dom)
                            .or_default()
                            .push((sz, bits, target_blocks));
                        *f_placed_per_dom.entry(dom).or_insert(0) += 1;
                        f_total_placed += 1;
                    }
                    continue;
                }
                // Per-loop fallback when disjoint loops have intervening calls.
                let mut by_dom: Vec<(MBlock, Vec<MBlock>)> = Vec::new();
                for &ub in &use_blocks {
                    let Some(ldom) = find_clobber_free_loop_dom(&[ub]) else {
                        continue;
                    };
                    if let Some((_, group)) = by_dom.iter_mut().find(|(d, _)| *d == ldom) {
                        group.push(ub);
                    } else {
                        by_dom.push((ldom, vec![ub]));
                    }
                }
                by_dom.sort_by_key(|(d, _)| *d);
                for (ldom, group) in by_dom {
                    if f_total_placed >= f_total_cap {
                        break;
                    }
                    let g_depth = group
                        .iter()
                        .map(|&ub| cfg.blocks[ub as usize].loop_depth)
                        .max()
                        .unwrap_or(0);
                    if high_fp_pressure && g_depth <= 1 && prio < 2 {
                        continue;
                    }
                    let dom_used = f_placed_per_dom.get(&ldom).copied().unwrap_or(0);
                    if dom_used >= cap_for_depth(g_depth) {
                        continue;
                    }
                    self.fconst_hoist
                        .plan
                        .entry(ldom)
                        .or_default()
                        .push((sz, bits, group));
                    *f_placed_per_dom.entry(ldom).or_insert(0) += 1;
                    f_total_placed += 1;
                }
            }
        }
    }
}
