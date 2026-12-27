//! Wave 3B widening map, 3-byte struct deinterleave/interleave, and 32-bit record loop helpers for `SimdLoopVecPass`.

use super::*;

// =========================================================================
// Family C: Widening `i16 -> i32` Multiply Maps (`smull`/`umull`) &
// Pairwise Signed 16-bit Squares (`a[2*i]^2 + a[2*i+1]^2`)
// =========================================================================

enum WideMapKind {
    /// `dst[i] = ext(a[i]) * ext(b[i])` (with optional `± ext(c[i]) * ext(d[i])` or `dst[i] ± ...`).
    Direct {
        bases: Vec<ValueId>,
        nodes: Vec<LaneNode>,
        /// Optional in-place `dst[i]` base accumulation (`Add` or `Sub` with `terms[0]`).
        in_place_dst: bool,
        terms: Vec<WideAccTerm>,
    },
    /// Pairwise signed 16-bit squares: `dst[i] = (src[2*i] as i32)^2 + (src[2*i+1] as i32)^2`
    /// (lowered via two `V128_I16` loads + `uzp1.8h`/`uzp2.8h` + `smull`/`smlal` -> `V256_I32`).
    PairwiseSq { src_base: ValueId },
}

pub(super) struct WideMapPlan {
    pub(super) base: CountedLoopBase,
    dst_base: ValueId,
    store_align: u32,
    kind: WideMapKind,
}

pub(super) fn analyze_wide_map(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<WideMapPlan> {
    if func.aux_shuffles.len() + 32 >= u16::MAX as usize {
        return None;
    }
    let base = match_counted_i64_loop(func, cfg_info, lp, cold_tiers, cfg)?;
    if !base.reloaded_invariants.is_empty() {
        return None;
    }
    let loop_set: FxHashSet<BlockId> = base.chain.iter().copied().collect();
    let loop_defs = block_def_map(func, &base.chain);

    // Header must have ONLY `iv_phi`.
    let hdr_phis: Vec<InstId> = func
        .block_insts(base.hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if hdr_phis.len() != 1 {
        return None;
    }

    // Must have exactly 1 non-volatile `i32` store and no other write/call side-effects.
    let mut store_info = None;
    for &bb in &base.chain {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Phi | Opcode::Jump | Opcode::Branch | Opcode::LifetimeStart | Opcode::LifetimeEnd
            ) {
                continue;
            }
            if inst.op == Opcode::Store {
                if store_info.is_some() || inst.flags.contains(InstFlags::VOLATILE) {
                    return None;
                }
                let sops = func.inst_raw_operands(&inst);
                if sops.len() < 3 {
                    return None;
                }
                store_info = Some((ValueId::new(sops[0]), ValueId::new(sops[1]), sops[2]));
                continue;
            }
            match classify_inst_effect(func, &inst, None) {
                EffectKind::Pure | EffectKind::ReadOnly => {}
                _ => return None,
            }
        }
    }
    let (store_ptr, store_val, store_align) = store_info?;
    if func.value_type(store_val) != Some(TypeId::I32) {
        return None;
    }
    let dst_base = match_indexed_ptr(func, store_ptr, base.iv_phi, 4, &loop_defs)?;

    // No loop-defined value may escape outside the loop.
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) || is_cold_terminal_block(func, bb, &loop_set) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let mut bad = false;
            for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                if loop_defs.contains_key(&u) {
                    bad = true;
                }
            });
            if bad {
                return None;
            }
        }
    }

    // 1. Try Pairwise Signed 16-bit Squares: `Add(sq(src[2*iv]), sq(src[2*iv+1]))`.
    if let Some(src_base) = match_pairwise_sq_i16(func, store_val, base.iv_phi, &base.chain, &loop_defs) {
        return Some(WideMapPlan {
            base,
            dst_base,
            store_align: store_align.min(4),
            kind: WideMapKind::PairwiseSq { src_base },
        });
    }

    // 2. Try Direct widening `i16 -> i32` multiply/fma map (`smull`/`umull`/`smlal`/`umlsl`).
    let mut dag = LaneDagBuilder::new_for_arch(TypeId::I16, Arch::AArch64, false, Vec::new());
    let mut in_place_dst = false;
    let mut terms: Vec<WideAccTerm> = Vec::new();
    let is_dst_load = |v: ValueId| -> bool {
        let Some(m) = func.value_meta(v) else { return false };
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let i = func.insts[m.def as usize];
        i.op == Opcode::Load
            && !i.flags.contains(InstFlags::VOLATILE)
            && func.value_type(v) == Some(TypeId::I32)
            && func
                .inst_raw_operands(&i)
                .first()
                .is_some_and(|&p| match_indexed_ptr(func, ValueId::new(p), base.iv_phi, 4, &loop_defs) == Some(dst_base))
    };

    if let Some(t) = match_wide_term(func, store_val, false, base.iv_phi, &loop_defs, &mut dag)
        && matches!(t, WideTerm::MulExt { .. })
    {
        terms.push(WideAccTerm {
            is_sub: false,
            term: t,
        });
    } else if let Some(sm) = func.value_meta(store_val)
        && !sm.flags.contains(ValueFlags::IS_PARAM)
    {
        let si = func.insts[sm.def as usize];
        let sops = func.inst_raw_operands(&si);
        if matches!(si.op, Opcode::Add | Opcode::Sub) && sops.len() >= 2 {
            let (a, b) = (ValueId::new(sops[0]), ValueId::new(sops[1]));
            let is_sub = si.op == Opcode::Sub;
            if is_dst_load(a)
                && let Some(t) = match_wide_term(func, b, is_sub, base.iv_phi, &loop_defs, &mut dag)
                && matches!(t, WideTerm::MulExt { .. })
            {
                in_place_dst = true;
                terms.push(WideAccTerm { is_sub, term: t });
            } else if !is_sub
                && is_dst_load(b)
                && let Some(t) = match_wide_term(func, a, false, base.iv_phi, &loop_defs, &mut dag)
                && matches!(t, WideTerm::MulExt { .. })
            {
                in_place_dst = true;
                terms.push(WideAccTerm {
                    is_sub: false,
                    term: t,
                });
            } else if let (Some(t0), Some(t1)) = (
                match_wide_term(func, a, false, base.iv_phi, &loop_defs, &mut dag),
                match_wide_term(func, b, is_sub, base.iv_phi, &loop_defs, &mut dag),
            ) && (matches!(t0, WideTerm::MulExt { .. }) || matches!(t1, WideTerm::MulExt { .. }))
            {
                terms.push(WideAccTerm {
                    is_sub: false,
                    term: t0,
                });
                terms.push(WideAccTerm { is_sub, term: t1 });
            }
        }
    }

    if terms.is_empty() || dag.bases.is_empty() {
        return None;
    }

    Some(WideMapPlan {
        base,
        dst_base,
        store_align: store_align.min(4),
        kind: WideMapKind::Direct {
            bases: dag.bases,
            nodes: dag.nodes,
            in_place_dst,
            terms,
        },
    })
}

/// Matches `Add(Mul(SExt(load(src, 2*iv+0)), SExt(load(src, 2*iv+0))),
///              Mul(SExt(load(src, 2*iv+1)), SExt(load(src, 2*iv+1))))` (in either order).
fn match_pairwise_sq_i16(
    func: &Function,
    val: ValueId,
    iv_phi: ValueId,
    chain: &[BlockId],
    loop_defs: &FxHashMap<ValueId, BlockId>,
) -> Option<ValueId> {
    let m = func.value_meta(val)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(m.def as usize)?;
    if inst.op != Opcode::Add {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return None;
    }
    let match_sq_field = |sq_v: ValueId| -> Option<(ValueId, usize)> {
        let mm = func.value_meta(sq_v)?;
        if mm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let mi = func.insts.get(mm.def as usize)?;
        if mi.op != Opcode::Mul {
            return None;
        }
        let mops = func.inst_raw_operands(mi);
        if mops.len() < 2 {
            return None;
        }
        let (x, y) = (ValueId::new(mops[0]), ValueId::new(mops[1]));
        let unwrap_sext_load = |ev: ValueId| -> Option<(ValueId, usize)> {
            let em = func.value_meta(ev)?;
            if em.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let ei = func.insts.get(em.def as usize)?;
            if ei.op != Opcode::SExt {
                return None;
            }
            let lv = ValueId::new(*func.inst_raw_operands(ei).first()?);
            if func.value_type(lv) != Some(TypeId::I16) {
                return None;
            }
            let lm = func.value_meta(lv)?;
            if lm.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let li = func.insts.get(lm.def as usize)?;
            if li.op != Opcode::Load || li.flags.contains(InstFlags::VOLATILE) {
                return None;
            }
            let ptr = ValueId::new(*func.inst_raw_operands(li).first()?);
            let mut dummy = Vec::new();
            let res = match_struct_field_ptr(func, ptr, iv_phi, 4, 2, chain, loop_defs, &mut dummy)?;
            if !dummy.is_empty() {
                return None;
            }
            Some(res)
        };
        let (b1, f1) = unwrap_sext_load(x)?;
        let (b2, f2) = unwrap_sext_load(y)?;
        (b1 == b2 && f1 == f2).then_some((b1, f1))
    };
    let (ba, fa) = match_sq_field(ValueId::new(ops[0]))?;
    let (bb, fb) = match_sq_field(ValueId::new(ops[1]))?;
    (ba == bb && ((fa == 0 && fb == 1) || (fa == 1 && fb == 0))).then_some(ba)
}

pub(super) fn emit_wide_map(func: &mut Function, p: &WideMapPlan) {
    let vty_i16 = TypeId::vec(VecWidth::V128, LaneType::I16);
    let vty_i32 = TypeId::vec(VecWidth::V256, LaneType::I32);
    let lanes: u64 = 8; // 8 × i32 outputs per iteration (= 32B store)

    let orig_exit_pred = if p.base.top_tested {
        p.base.hdr
    } else {
        p.base.latch
    };
    let guard_bb = func.create_block();
    let fallback_bb = func.create_block();
    let vec_pre = func.create_block();
    let vec_hdr = func.create_block();
    let vec_done = func.create_block();
    let tail_bridge = func.create_block();

    replace_terminator_target(func, p.base.ph, p.base.hdr, guard_bb);
    rename_phi_pred_in_block(func, p.base.hdr, p.base.ph, fallback_bb);
    append_void_inst(func, fallback_bb, Opcode::Jump, InstFlags::NONE, &[p.base.hdr.raw()], 0);

    // Guard block: `iv_start < iv_end && rem >= 8`, bounds, and disjointness of `src` vs `dst`.
    let c_lanes = append_const_int(func, guard_bb, TypeId::I64, u128::from(lanes));
    let lt_end = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[p.base.iv_start.raw(), p.base.iv_end.raw()],
        ICmpPred::Ult as u16,
    );
    let rem = append_val_inst(
        func,
        guard_bb,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[p.base.iv_end.raw(), p.base.iv_start.raw()],
        0,
    );
    let ge_lanes = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[rem.raw(), c_lanes.raw()],
        ICmpPred::Uge as u16,
    );
    let mut ok = append_val_inst(
        func,
        guard_bb,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[lt_end.raw(), ge_lanes.raw()],
        0,
    );
    for &len_k in &p.base.hoisted_lens {
        let bnd = append_val_inst(
            func,
            guard_bb,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[p.base.iv_end.raw(), len_k.raw()],
            ICmpPred::Ule as u16,
        );
        ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), bnd.raw()], 0);
    }
    for &(stride, off, len_k) in &p.base.hoisted_scaled_bounds {
        let bnd = emit_scaled_bound_check(func, guard_bb, p.base.iv_end, stride, off, len_k);
        ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), bnd.raw()], 0);
    }

    // Disjointness between `dst` (`[iv_start*4, iv_end*4)`) and every read `src_base`.
    let max_rem = append_const_int(func, guard_bb, TypeId::I64, u128::from(u64::MAX >> 2));
    let no_ovf = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[rem.raw(), max_rem.raw()],
        ICmpPred::Ule as u16,
    );
    ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), no_ovf.raw()], 0);
    let c2_g = append_const_int(func, guard_bb, TypeId::I64, 2);
    let c1_g = append_const_int(func, guard_bb, TypeId::I64, 1);
    let dst_start_b = append_val_inst(func, guard_bb, Opcode::Shl, InstFlags::NONE, TypeId::I64, &[p.base.iv_start.raw(), c2_g.raw()], 0);
    let dst_len_b = append_val_inst(func, guard_bb, Opcode::Shl, InstFlags::NONE, TypeId::I64, &[rem.raw(), c2_g.raw()], 0);
    let dst_p0 = append_val_inst(func, guard_bb, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[p.dst_base.raw(), dst_start_b.raw()], 0);
    let dst_lo = append_val_inst(func, guard_bb, Opcode::PtrToInt, InstFlags::NONE, TypeId::I64, &[dst_p0.raw()], 0);
    let dst_hi = append_val_inst(func, guard_bb, Opcode::Add, InstFlags::NONE, TypeId::I64, &[dst_lo.raw(), dst_len_b.raw()], 0);
    let dst_nw = append_val_inst(func, guard_bb, Opcode::ICmp, InstFlags::NONE, TypeId::I1, &[dst_lo.raw(), dst_hi.raw()], ICmpPred::Ule as u16);
    ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), dst_nw.raw()], 0);

    let (src_bases_ref, src_shift_v): (Vec<ValueId>, ValueId) = match &p.kind {
        WideMapKind::Direct { bases, .. } => (bases.clone(), c1_g),
        WideMapKind::PairwiseSq { src_base } => (vec![*src_base], c2_g),
    };
    let src_start_b = append_val_inst(func, guard_bb, Opcode::Shl, InstFlags::NONE, TypeId::I64, &[p.base.iv_start.raw(), src_shift_v.raw()], 0);
    let src_len_b = append_val_inst(func, guard_bb, Opcode::Shl, InstFlags::NONE, TypeId::I64, &[rem.raw(), src_shift_v.raw()], 0);
    for &sb in &src_bases_ref {
        let sp0 = append_val_inst(func, guard_bb, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[sb.raw(), src_start_b.raw()], 0);
        let slo = append_val_inst(func, guard_bb, Opcode::PtrToInt, InstFlags::NONE, TypeId::I64, &[sp0.raw()], 0);
        let shi = append_val_inst(func, guard_bb, Opcode::Add, InstFlags::NONE, TypeId::I64, &[slo.raw(), src_len_b.raw()], 0);
        let snw = append_val_inst(func, guard_bb, Opcode::ICmp, InstFlags::NONE, TypeId::I1, &[slo.raw(), shi.raw()], ICmpPred::Ule as u16);
        let disj = emit_range_disjoint_check(func, guard_bb, dst_lo, dst_hi, slo, shi);
        let pair_ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[snw.raw(), disj.raw()], 0);
        ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), pair_ok.raw()], 0);
    }
    append_void_inst(func, guard_bb, Opcode::Branch, InstFlags::NONE, &[ok.raw(), vec_pre.raw(), fallback_bb.raw()], 0);

    // `vec_pre`: compute `vec_end = iv_end - (rem & 7)` and precompute splats.
    let c_mask = append_const_int(func, vec_pre, TypeId::I64, u128::from(lanes - 1));
    let rem_mod = append_val_inst(func, vec_pre, Opcode::And, InstFlags::NONE, TypeId::I64, &[rem.raw(), c_mask.raw()], 0);
    let vec_end = append_val_inst(func, vec_pre, Opcode::Sub, InstFlags::NONE, TypeId::I64, &[p.base.iv_end.raw(), rem_mod.raw()], 0);
    let c_lanes_pre = append_const_int(func, vec_pre, TypeId::I64, u128::from(lanes));
    let c2_pre = append_const_int(func, vec_pre, TypeId::I64, 2);
    let c1_pre = append_const_int(func, vec_pre, TypeId::I64, 1);
    let c16_pre = append_const_int(func, vec_pre, TypeId::I64, 16);
    let splats = match &p.kind {
        WideMapKind::Direct { nodes, .. } => precompute_splats(func, vec_pre, vty_i16, nodes),
        WideMapKind::PairwiseSq { .. } => Vec::new(),
    };
    append_void_inst(func, vec_pre, Opcode::Jump, InstFlags::NONE, &[vec_hdr.raw()], 0);

    // `vec_hdr`: 8×`i32` output per iteration.
    let (v_iv_pid, v_iv) = append_phi(func, vec_hdr, TypeId::I64, &[(vec_pre, p.base.iv_start)]);
    let dst_off = append_val_inst(func, vec_hdr, Opcode::Shl, InstFlags::NONE, TypeId::I64, &[v_iv.raw(), c2_pre.raw()], 0);
    let dst_p = append_val_inst(func, vec_hdr, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[p.dst_base.raw(), dst_off.raw()], 0);

    let out_v = match &p.kind {
        WideMapKind::Direct {
            bases,
            nodes,
            in_place_dst,
            terms,
        } => {
            let src_off = append_val_inst(func, vec_hdr, Opcode::Shl, InstFlags::NONE, TypeId::I64, &[v_iv.raw(), c1_pre.raw()], 0);
            let sptrs: Vec<ValueId> = bases
                .iter()
                .map(|&b| append_val_inst(func, vec_hdr, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[b.raw(), src_off.raw()], 0))
                .collect();
            let vals = eval_lane_dag_chunk(func, vec_hdr, vty_i16, 2, nodes, &splats, &sptrs, &[], 0);
            let emit_term = |func: &mut Function, term: &WideTerm| -> ValueId {
                match *term {
                    WideTerm::MulExt { signed, lhs, rhs } => {
                        let eop = if signed { Opcode::SExt } else { Opcode::ZExt };
                        let e1 = append_val_inst(func, vec_hdr, eop, InstFlags::NONE, vty_i32, &[vals[lhs].raw()], 0);
                        let e2 = if lhs == rhs {
                            e1
                        } else {
                            append_val_inst(func, vec_hdr, eop, InstFlags::NONE, vty_i32, &[vals[rhs].raw()], 0)
                        };
                        append_val_inst(func, vec_hdr, Opcode::Mul, InstFlags::NONE, vty_i32, &[e1.raw(), e2.raw()], 0)
                    }
                    WideTerm::Ext { signed, src } => {
                        let eop = if signed { Opcode::SExt } else { Opcode::ZExt };
                        append_val_inst(func, vec_hdr, eop, InstFlags::NONE, vty_i32, &[vals[src].raw()], 0)
                    }
                }
            };
            if *in_place_dst {
                let mut acc = append_val_inst(func, vec_hdr, Opcode::Load, InstFlags::NONE, vty_i32, &[dst_p.raw(), p.store_align], 0);
                for t in terms {
                    let tv = emit_term(func, &t.term);
                    let aop = if t.is_sub { Opcode::Sub } else { Opcode::Add };
                    acc = append_val_inst(func, vec_hdr, aop, InstFlags::NONE, vty_i32, &[acc.raw(), tv.raw()], 0);
                }
                acc
            } else {
                let mut acc = emit_term(func, &terms[0].term);
                for t in &terms[1..] {
                    let tv = emit_term(func, &t.term);
                    let aop = if t.is_sub { Opcode::Sub } else { Opcode::Add };
                    acc = append_val_inst(func, vec_hdr, aop, InstFlags::NONE, vty_i32, &[acc.raw(), tv.raw()], 0);
                }
                acc
            }
        }
        WideMapKind::PairwiseSq { src_base } => {
            // Load 16 × i16 = 32B as two `V128_I16`, deinterleave via `uzp1.8h`/`uzp2.8h`,
            // then `smull/smull2` + `smlal/smlal2` -> `V256_I32`!
            let sp0 = append_val_inst(func, vec_hdr, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[src_base.raw(), dst_off.raw()], 0);
            let sp1 = append_val_inst(func, vec_hdr, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[sp0.raw(), c16_pre.raw()], 0);
            let v0 = append_val_inst(func, vec_hdr, Opcode::Load, InstFlags::NONE, vty_i16, &[sp0.raw(), 2], 0);
            let v1 = append_val_inst(func, vec_hdr, Opcode::Load, InstFlags::NONE, vty_i16, &[sp1.raw(), 2], 0);
            let evens = append_vec_shuffle(func, vec_hdr, vty_i16, v0, v1, &[0, 2, 4, 6, 8, 10, 12, 14]);
            let odds = append_vec_shuffle(func, vec_hdr, vty_i16, v0, v1, &[1, 3, 5, 7, 9, 11, 13, 15]);
            let ee = append_val_inst(func, vec_hdr, Opcode::SExt, InstFlags::NONE, vty_i32, &[evens.raw()], 0);
            let sq_e = append_val_inst(func, vec_hdr, Opcode::Mul, InstFlags::NONE, vty_i32, &[ee.raw(), ee.raw()], 0);
            let oo = append_val_inst(func, vec_hdr, Opcode::SExt, InstFlags::NONE, vty_i32, &[odds.raw()], 0);
            let sq_o = append_val_inst(func, vec_hdr, Opcode::Mul, InstFlags::NONE, vty_i32, &[oo.raw(), oo.raw()], 0);
            append_val_inst(func, vec_hdr, Opcode::Add, InstFlags::NONE, vty_i32, &[sq_e.raw(), sq_o.raw()], 0)
        }
    };
    append_void_inst(func, vec_hdr, Opcode::Store, InstFlags::NONE, &[dst_p.raw(), out_v.raw(), p.store_align], 0);

    let v_iv_next = append_val_inst(func, vec_hdr, Opcode::Add, InstFlags::NONE, TypeId::I64, &[v_iv.raw(), c_lanes_pre.raw()], 0);
    add_phi_incoming(func, v_iv_pid, vec_hdr, v_iv_next);
    let v_cont = append_val_inst(func, vec_hdr, Opcode::ICmp, InstFlags::NONE, TypeId::I1, &[v_iv_next.raw(), vec_end.raw()], ICmpPred::Ult as u16);
    append_void_inst(func, vec_hdr, Opcode::Branch, InstFlags::NONE, &[v_cont.raw(), vec_hdr.raw(), vec_done.raw()], 0);

    let has_tail = append_val_inst(func, vec_done, Opcode::ICmp, InstFlags::NONE, TypeId::I1, &[v_iv_next.raw(), p.base.iv_end.raw()], ICmpPred::Ult as u16);
    append_void_inst(func, vec_done, Opcode::Branch, InstFlags::NONE, &[has_tail.raw(), tail_bridge.raw(), p.base.exit_bb.raw()], 0);
    append_void_inst(func, tail_bridge, Opcode::Jump, InstFlags::NONE, &[p.base.hdr.raw()], 0);
    add_phi_incoming(func, p.base.iv_phi_id, tail_bridge, v_iv_next);

    let exit_phis: Vec<InstId> = func
        .block_insts(p.base.exit_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_id in exit_phis {
        let incs = func.phi_incomings(&func.insts[phi_id.index()]);
        if let Some(&(_, orig_v)) = incs.iter().find(|&&(pred, _)| pred == orig_exit_pred) {
            add_phi_incoming(func, phi_id, vec_done, orig_v);
        }
    }
}

// =========================================================================
// Family D: Disjoint 3-Stream Byte Split (`ld3.16b`) & Merge (`st3.16b`)
// =========================================================================

enum ByteStruct3Dir {
    /// `dst[k][i] = src[3*i + k]` (`k in 0..3`) -> `ld3.16b`.
    Split {
        src_base: ValueId,
        dst_bases: [ValueId; 3],
    },
    /// `dst[3*i + k] = src[k][i]` (`k in 0..3`) -> `st3.16b`.
    Merge {
        src_bases: [ValueId; 3],
        dst_base: ValueId,
    },
}

pub(super) struct ByteStruct3Plan {
    pub(super) base: CountedLoopBase,
    dir: ByteStruct3Dir,
}

pub(super) fn analyze_byte_struct3(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<ByteStruct3Plan> {
    if func.aux_shuffles.len() + 32 >= u16::MAX as usize {
        return None;
    }
    let base = match_counted_i64_loop(func, cfg_info, lp, cold_tiers, cfg)?;
    if !base.reloaded_invariants.is_empty() {
        return None;
    }
    let loop_set: FxHashSet<BlockId> = base.chain.iter().copied().collect();
    let loop_defs = block_def_map(func, &base.chain);

    let hdr_phis: Vec<InstId> = func
        .block_insts(base.hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if hdr_phis.len() != 1 {
        return None;
    }

    // Must have exactly 3 non-volatile `i8` stores and no other side effects.
    let mut stores: Vec<(ValueId, ValueId)> = Vec::new();
    for &bb in &base.chain {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Phi | Opcode::Jump | Opcode::Branch | Opcode::LifetimeStart | Opcode::LifetimeEnd
            ) {
                continue;
            }
            if inst.op == Opcode::Store {
                if stores.len() >= 3 || inst.flags.contains(InstFlags::VOLATILE) {
                    return None;
                }
                let sops = func.inst_raw_operands(&inst);
                if sops.len() < 3 {
                    return None;
                }
                let sp = ValueId::new(sops[0]);
                let sv = ValueId::new(sops[1]);
                if func.value_type(sv) != Some(TypeId::I8) {
                    return None;
                }
                stores.push((sp, sv));
                continue;
            }
            match classify_inst_effect(func, &inst, None) {
                EffectKind::Pure | EffectKind::ReadOnly => {}
                _ => return None,
            }
        }
    }
    if stores.len() != 3 {
        return None;
    }

    // No loop-defined value may escape.
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) || is_cold_terminal_block(func, bb, &loop_set) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let mut bad = false;
            for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                if loop_defs.contains_key(&u) {
                    bad = true;
                }
            });
            if bad {
                return None;
            }
        }
    }

    let unwrap_byte_load_ptr = |v: ValueId| -> Option<ValueId> {
        let m = func.value_meta(v)?;
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let i = func.insts.get(m.def as usize)?;
        if i.op != Opcode::Load || i.flags.contains(InstFlags::VOLATILE) {
            return None;
        }
        func.inst_raw_operands(i).first().map(|&r| ValueId::new(r))
    };

    // Case 1: Split (`dst_k[i] = src[3*i + k]`).
    {
        let mut src_base_opt: Option<ValueId> = None;
        let mut dst_by_field: [Option<ValueId>; 3] = [None; 3];
        let mut ok = true;
        for &(sp, sv) in &stores {
            let Some(db) = match_indexed_ptr(func, sp, base.iv_phi, 1, &loop_defs) else {
                ok = false;
                break;
            };
            let Some(lp_ptr) = unwrap_byte_load_ptr(sv) else {
                ok = false;
                break;
            };
            let mut dummy = Vec::new();
            let Some((sb, fld)) =
                match_struct_field_ptr(func, lp_ptr, base.iv_phi, 3, 1, &base.chain, &loop_defs, &mut dummy)
            else {
                ok = false;
                break;
            };
            if !dummy.is_empty() || fld >= 3 || dst_by_field[fld].is_some() {
                ok = false;
                break;
            }
            if let Some(prev_sb) = src_base_opt
                && prev_sb != sb
            {
                ok = false;
                break;
            }
            src_base_opt = Some(sb);
            dst_by_field[fld] = Some(db);
        }
        if ok
            && let (Some(src_base), Some(d0), Some(d1), Some(d2)) =
                (src_base_opt, dst_by_field[0], dst_by_field[1], dst_by_field[2])
            && d0 != d1
            && d0 != d2
            && d1 != d2
        {
            return Some(ByteStruct3Plan {
                base,
                dir: ByteStruct3Dir::Split {
                    src_base,
                    dst_bases: [d0, d1, d2],
                },
            });
        }
    }

    // Case 2: Merge (`dst[3*i + k] = src_k[i]`).
    {
        let mut dst_base_opt: Option<ValueId> = None;
        let mut src_by_field: [Option<ValueId>; 3] = [None; 3];
        let mut ok = true;
        for &(sp, sv) in &stores {
            let mut dummy = Vec::new();
            let Some((db, fld)) =
                match_struct_field_ptr(func, sp, base.iv_phi, 3, 1, &base.chain, &loop_defs, &mut dummy)
            else {
                ok = false;
                break;
            };
            let Some(lp_ptr) = unwrap_byte_load_ptr(sv) else {
                ok = false;
                break;
            };
            let Some(sb) = match_indexed_ptr(func, lp_ptr, base.iv_phi, 1, &loop_defs) else {
                ok = false;
                break;
            };
            if !dummy.is_empty() || fld >= 3 || src_by_field[fld].is_some() {
                ok = false;
                break;
            }
            if let Some(prev_db) = dst_base_opt
                && prev_db != db
            {
                ok = false;
                break;
            }
            dst_base_opt = Some(db);
            src_by_field[fld] = Some(sb);
        }
        if ok
            && let (Some(dst_base), Some(s0), Some(s1), Some(s2)) =
                (dst_base_opt, src_by_field[0], src_by_field[1], src_by_field[2])
        {
            return Some(ByteStruct3Plan {
                base,
                dir: ByteStruct3Dir::Merge {
                    src_bases: [s0, s1, s2],
                    dst_base,
                },
            });
        }
    }

    None
}

/// Emits the exact 2-level `VecShuffle` tree deinterleaving 3 contiguous `V128_I8` loads
/// `(v0, v1, v2)` into 3 field vectors `[f0, f1, f2]`, matching `wz-arm64`'s `ld3.16b` planner!
fn emit_deinterleave3_i8(
    func: &mut Function,
    bb: BlockId,
    v0: ValueId,
    v1: ValueId,
    v2: ValueId,
) -> [ValueId; 3] {
    let vty = TypeId::vec(VecWidth::V128, LaneType::I8);
    std::array::from_fn(|c| {
        let mut m01 = [0u8; 16];
        let mut m2 = [0u8; 16];
        for k in 0..16usize {
            let src_idx = 3 * k + c;
            if src_idx < 32 {
                m01[k] = src_idx as u8;
                m2[k] = k as u8;
            } else {
                m01[k] = 0;
                m2[k] = (16 + (src_idx - 32)) as u8;
            }
        }
        let t = append_vec_shuffle(func, bb, vty, v0, v1, &m01);
        append_vec_shuffle(func, bb, vty, t, v2, &m2)
    })
}

/// Emits the exact 2-level `VecShuffle` tree interleaving 3 `V128_I8` field vectors `[f0, f1, f2]`
/// into 3 contiguous `V128_I8` chunks `[o0, o1, o2]`, matching `wz-arm64`'s `st3.16b` planner!
fn emit_interleave3_i8(
    func: &mut Function,
    bb: BlockId,
    f0: ValueId,
    f1: ValueId,
    f2: ValueId,
) -> [ValueId; 3] {
    let vty = TypeId::vec(VecWidth::V128, LaneType::I8);
    std::array::from_fn(|chunk| {
        let mut m01 = [0u8; 16];
        let mut m2 = [0u8; 16];
        for j in 0..16usize {
            let b = chunk * 16 + j;
            let fld = b % 3;
            let elem = b / 3;
            match fld {
                0 => {
                    m01[j] = elem as u8;
                    m2[j] = j as u8;
                }
                1 => {
                    m01[j] = (16 + elem) as u8;
                    m2[j] = j as u8;
                }
                _ => {
                    m01[j] = 0;
                    m2[j] = (16 + elem) as u8;
                }
            }
        }
        let u = append_vec_shuffle(func, bb, vty, f0, f1, &m01);
        append_vec_shuffle(func, bb, vty, u, f2, &m2)
    })
}

pub(super) fn emit_byte_struct3(func: &mut Function, p: &ByteStruct3Plan) {
    let vty = TypeId::vec(VecWidth::V128, LaneType::I8);
    let lanes: u64 = 16;
    let orig_exit_pred = if p.base.top_tested {
        p.base.hdr
    } else {
        p.base.latch
    };
    let guard_bb = func.create_block();
    let fallback_bb = func.create_block();
    let vec_pre = func.create_block();
    let vec_hdr = func.create_block();
    let vec_done = func.create_block();
    let tail_bridge = func.create_block();

    replace_terminator_target(func, p.base.ph, p.base.hdr, guard_bb);
    rename_phi_pred_in_block(func, p.base.hdr, p.base.ph, fallback_bb);
    append_void_inst(func, fallback_bb, Opcode::Jump, InstFlags::NONE, &[p.base.hdr.raw()], 0);

    // Guards: `iv_start < iv_end && rem >= 16`, bounds, non-overflow `rem * 3`, and disjoint ranges.
    let c_lanes = append_const_int(func, guard_bb, TypeId::I64, u128::from(lanes));
    let lt_end = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[p.base.iv_start.raw(), p.base.iv_end.raw()],
        ICmpPred::Ult as u16,
    );
    let rem = append_val_inst(
        func,
        guard_bb,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[p.base.iv_end.raw(), p.base.iv_start.raw()],
        0,
    );
    let ge_lanes = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[rem.raw(), c_lanes.raw()],
        ICmpPred::Uge as u16,
    );
    let mut ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[lt_end.raw(), ge_lanes.raw()], 0);
    for &len_k in &p.base.hoisted_lens {
        let bnd = append_val_inst(
            func,
            guard_bb,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[p.base.iv_end.raw(), len_k.raw()],
            ICmpPred::Ule as u16,
        );
        ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), bnd.raw()], 0);
    }
    for &(stride, off, len_k) in &p.base.hoisted_scaled_bounds {
        let bnd = emit_scaled_bound_check(func, guard_bb, p.base.iv_end, stride, off, len_k);
        ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), bnd.raw()], 0);
    }

    let max_rem3 = append_const_int(func, guard_bb, TypeId::I64, u128::from(u64::MAX / 3));
    let no_ovf = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[rem.raw(), max_rem3.raw()],
        ICmpPred::Ule as u16,
    );
    ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), no_ovf.raw()], 0);
    let c3_g = append_const_int(func, guard_bb, TypeId::I64, 3);
    let start3 = append_val_inst(func, guard_bb, Opcode::Mul, InstFlags::NONE, TypeId::I64, &[p.base.iv_start.raw(), c3_g.raw()], 0);
    let len3 = append_val_inst(func, guard_bb, Opcode::Mul, InstFlags::NONE, TypeId::I64, &[rem.raw(), c3_g.raw()], 0);

    let make_range = |func: &mut Function, base_p: ValueId, st: ValueId, len: ValueId, ok: &mut ValueId| -> (ValueId, ValueId) {
        let p0 = append_val_inst(func, guard_bb, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[base_p.raw(), st.raw()], 0);
        let lo = append_val_inst(func, guard_bb, Opcode::PtrToInt, InstFlags::NONE, TypeId::I64, &[p0.raw()], 0);
        let hi = append_val_inst(func, guard_bb, Opcode::Add, InstFlags::NONE, TypeId::I64, &[lo.raw(), len.raw()], 0);
        let nw = append_val_inst(func, guard_bb, Opcode::ICmp, InstFlags::NONE, TypeId::I1, &[lo.raw(), hi.raw()], ICmpPred::Ule as u16);
        *ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), nw.raw()], 0);
        (lo, hi)
    };
    match p.dir {
        ByteStruct3Dir::Split { src_base, dst_bases } => {
            let (s_lo, s_hi) = make_range(func, src_base, start3, len3, &mut ok);
            let mut d_ranges = Vec::with_capacity(3);
            for db in dst_bases {
                let (d_lo, d_hi) = make_range(func, db, p.base.iv_start, rem, &mut ok);
                let disj = emit_range_disjoint_check(func, guard_bb, d_lo, d_hi, s_lo, s_hi);
                ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), disj.raw()], 0);
                d_ranges.push((d_lo, d_hi));
            }
            for i in 0..3 {
                for j in (i + 1)..3 {
                    let disj = emit_range_disjoint_check(func, guard_bb, d_ranges[i].0, d_ranges[i].1, d_ranges[j].0, d_ranges[j].1);
                    ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), disj.raw()], 0);
                }
            }
        }
        ByteStruct3Dir::Merge { src_bases, dst_base } => {
            let (d_lo, d_hi) = make_range(func, dst_base, start3, len3, &mut ok);
            for sb in src_bases {
                let (s_lo, s_hi) = make_range(func, sb, p.base.iv_start, rem, &mut ok);
                let disj = emit_range_disjoint_check(func, guard_bb, d_lo, d_hi, s_lo, s_hi);
                ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), disj.raw()], 0);
            }
        }
    }
    append_void_inst(func, guard_bb, Opcode::Branch, InstFlags::NONE, &[ok.raw(), vec_pre.raw(), fallback_bb.raw()], 0);

    // `vec_pre`: pointer-promoted initial stream cursors + `vec_end`.
    let c_mask = append_const_int(func, vec_pre, TypeId::I64, u128::from(lanes - 1));
    let rem_mod = append_val_inst(func, vec_pre, Opcode::And, InstFlags::NONE, TypeId::I64, &[rem.raw(), c_mask.raw()], 0);
    let vec_end = append_val_inst(func, vec_pre, Opcode::Sub, InstFlags::NONE, TypeId::I64, &[p.base.iv_end.raw(), rem_mod.raw()], 0);
    let c16 = append_const_int(func, vec_pre, TypeId::I64, 16);
    let c32 = append_const_int(func, vec_pre, TypeId::I64, 32);
    let c48 = append_const_int(func, vec_pre, TypeId::I64, 48);

    let (init_packed, init_planar): (ValueId, [ValueId; 3]) = match p.dir {
        ByteStruct3Dir::Split { src_base, dst_bases } => {
            let p_init = append_val_inst(func, vec_pre, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[src_base.raw(), start3.raw()], 0);
            let pl = dst_bases.map(|db| {
                append_val_inst(func, vec_pre, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[db.raw(), p.base.iv_start.raw()], 0)
            });
            (p_init, pl)
        }
        ByteStruct3Dir::Merge { src_bases, dst_base } => {
            let p_init = append_val_inst(func, vec_pre, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[dst_base.raw(), start3.raw()], 0);
            let pl = src_bases.map(|sb| {
                append_val_inst(func, vec_pre, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[sb.raw(), p.base.iv_start.raw()], 0)
            });
            (p_init, pl)
        }
    };
    append_void_inst(func, vec_pre, Opcode::Jump, InstFlags::NONE, &[vec_hdr.raw()], 0);

    // `vec_hdr`: 16 records (48 packed bytes <-> 3 × 16 planar bytes) per iter.
    let (iv_pid, v_iv) = append_phi(func, vec_hdr, TypeId::I64, &[(vec_pre, p.base.iv_start)]);
    let (pk_pid, pk_p) = append_phi(func, vec_hdr, TypeId::PTR, &[(vec_pre, init_packed)]);
    let mut pl_pids = [InstId::INVALID; 3];
    let mut pl_ps = [ValueId::INVALID; 3];
    for k in 0..3 {
        let (pid, pv) = append_phi(func, vec_hdr, TypeId::PTR, &[(vec_pre, init_planar[k])]);
        pl_pids[k] = pid;
        pl_ps[k] = pv;
    }
    let pk_p1 = append_val_inst(func, vec_hdr, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[pk_p.raw(), c16.raw()], 0);
    let pk_p2 = append_val_inst(func, vec_hdr, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[pk_p.raw(), c32.raw()], 0);
    match p.dir {
        ByteStruct3Dir::Split { .. } => {
            let v0 = append_val_inst(func, vec_hdr, Opcode::Load, InstFlags::NONE, vty, &[pk_p.raw(), 1], 0);
            let v1 = append_val_inst(func, vec_hdr, Opcode::Load, InstFlags::NONE, vty, &[pk_p1.raw(), 1], 0);
            let v2 = append_val_inst(func, vec_hdr, Opcode::Load, InstFlags::NONE, vty, &[pk_p2.raw(), 1], 0);
            let fields = emit_deinterleave3_i8(func, vec_hdr, v0, v1, v2);
            for k in 0..3 {
                append_void_inst(func, vec_hdr, Opcode::Store, InstFlags::NONE, &[pl_ps[k].raw(), fields[k].raw(), 1], 0);
            }
        }
        ByteStruct3Dir::Merge { .. } => {
            let f0 = append_val_inst(func, vec_hdr, Opcode::Load, InstFlags::NONE, vty, &[pl_ps[0].raw(), 1], 0);
            let f1 = append_val_inst(func, vec_hdr, Opcode::Load, InstFlags::NONE, vty, &[pl_ps[1].raw(), 1], 0);
            let f2 = append_val_inst(func, vec_hdr, Opcode::Load, InstFlags::NONE, vty, &[pl_ps[2].raw(), 1], 0);
            let chunks = emit_interleave3_i8(func, vec_hdr, f0, f1, f2);
            append_void_inst(func, vec_hdr, Opcode::Store, InstFlags::NONE, &[pk_p.raw(), chunks[0].raw(), 1], 0);
            append_void_inst(func, vec_hdr, Opcode::Store, InstFlags::NONE, &[pk_p1.raw(), chunks[1].raw(), 1], 0);
            append_void_inst(func, vec_hdr, Opcode::Store, InstFlags::NONE, &[pk_p2.raw(), chunks[2].raw(), 1], 0);
        }
    }
    let pk_next = append_val_inst(func, vec_hdr, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[pk_p.raw(), c48.raw()], 0);
    add_phi_incoming(func, pk_pid, vec_hdr, pk_next);
    for k in 0..3 {
        let pl_next = append_val_inst(func, vec_hdr, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[pl_ps[k].raw(), c16.raw()], 0);
        add_phi_incoming(func, pl_pids[k], vec_hdr, pl_next);
    }
    let iv_next = append_val_inst(func, vec_hdr, Opcode::Add, InstFlags::NONE, TypeId::I64, &[v_iv.raw(), c16.raw()], 0);
    add_phi_incoming(func, iv_pid, vec_hdr, iv_next);
    let cont = append_val_inst(func, vec_hdr, Opcode::ICmp, InstFlags::NONE, TypeId::I1, &[iv_next.raw(), vec_end.raw()], ICmpPred::Ult as u16);
    append_void_inst(func, vec_hdr, Opcode::Branch, InstFlags::NONE, &[cont.raw(), vec_hdr.raw(), vec_done.raw()], 0);

    let has_tail = append_val_inst(func, vec_done, Opcode::ICmp, InstFlags::NONE, TypeId::I1, &[iv_next.raw(), p.base.iv_end.raw()], ICmpPred::Ult as u16);
    append_void_inst(func, vec_done, Opcode::Branch, InstFlags::NONE, &[has_tail.raw(), tail_bridge.raw(), p.base.exit_bb.raw()], 0);
    append_void_inst(func, tail_bridge, Opcode::Jump, InstFlags::NONE, &[p.base.hdr.raw()], 0);
    add_phi_incoming(func, p.base.iv_phi_id, tail_bridge, iv_next);

    let exit_phis: Vec<InstId> = func
        .block_insts(p.base.exit_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_id in exit_phis {
        let incs = func.phi_incomings(&func.insts[phi_id.index()]);
        if let Some(&(_, orig_v)) = incs.iter().find(|&&(pred, _)| pred == orig_exit_pred) {
            add_phi_incoming(func, phi_id, vec_done, orig_v);
        }
    }
}

// =========================================================================
// Family E: 3-Field (`ld3.4s`) & Consumer-Driven 4-Field (`ld4.4s`) 32-Bit Record Loops
// =========================================================================

#[derive(Clone, Debug)]
enum Rec32Node {
    Field(usize),
    Const(u64),
    Invariant(ValueId),
    UnOp { op: Opcode, src: usize },
    BinOp { op: Opcode, lhs: usize, rhs: usize },
    ConstShift { op: Opcode, src: usize, amt: u32 },
    CmpSelect {
        pred: ICmpPred,
        ca: usize,
        cb: usize,
        tv: usize,
        fv: usize,
    },
}

enum Record32Output {
    /// `1..=4` contiguous `i32` slice stores `(dst_base, align, root_node)`.
    Stores(Vec<(ValueId, u32, usize)>),
    /// `1..=2` `i32` additive/subtractive reductions.
    Reduces(Vec<(InstId, ValueId, ValueId, ValueId, bool, usize)>),
}

pub(super) struct Record32LoopPlan {
    pub(super) base: CountedLoopBase,
    src_base: ValueId,
    /// `3` (`ld3.4s`, 12B stride) or `4` (`ld4.4s`, 16B stride).
    n_fields: usize,
    /// Which fields `0..n_fields` are actually consumed (at least 2 — supports consumer-driven partial `ld4`!).
    used_fields: [bool; 4],
    nodes: Vec<Rec32Node>,
    output: Record32Output,
}

struct Rec32DagBuilder {
    src_base: Option<ValueId>,
    n_fields: usize,
    used_fields: [bool; 4],
    nodes: Vec<Rec32Node>,
    cache: FxHashMap<ValueId, usize>,
}

impl Rec32DagBuilder {
    fn new(n_fields: usize) -> Self {
        Self {
            src_base: None,
            n_fields,
            used_fields: [false; 4],
            nodes: Vec::new(),
            cache: FxHashMap::default(),
        }
    }

    fn build(
        &mut self,
        func: &Function,
        val: ValueId,
        iv_phi: ValueId,
        chain: &[BlockId],
        loop_defs: &FxHashMap<ValueId, BlockId>,
        depth: usize,
    ) -> Option<usize> {
        if depth > 24 {
            return None;
        }
        if let Some(&idx) = self.cache.get(&val) {
            return Some(idx);
        }
        if func.value_type(val) != Some(TypeId::I32) {
            return None;
        }
        if let Some((c, _)) = const_int_of(func, val) {
            let idx = self.nodes.len();
            self.nodes.push(Rec32Node::Const(c as u64));
            self.cache.insert(val, idx);
            return Some(idx);
        }
        if is_loop_invariant(val, loop_defs) {
            let idx = self.nodes.len();
            self.nodes.push(Rec32Node::Invariant(val));
            self.cache.insert(val, idx);
            return Some(idx);
        }
        let meta = func.value_meta(val)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts[meta.def as usize];
        let ops = func.inst_raw_operands(&inst);
        let node = match inst.op {
            Opcode::Load => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return None;
                }
                let ptr = ValueId::new(*ops.first()?);
                let stride_bytes = (self.n_fields as u64) * 4;
                let mut dummy = Vec::new();
                let (sb, fld) = match_struct_field_ptr(
                    func,
                    ptr,
                    iv_phi,
                    stride_bytes,
                    4,
                    chain,
                    loop_defs,
                    &mut dummy,
                )?;
                if !dummy.is_empty() || fld >= self.n_fields {
                    return None;
                }
                if let Some(prev) = self.src_base
                    && prev != sb
                {
                    return None;
                }
                self.src_base = Some(sb);
                self.used_fields[fld] = true;
                Rec32Node::Field(fld)
            }
            Opcode::Neg | Opcode::Not | Opcode::Bswap | Opcode::BitRev | Opcode::Clz
                if !ops.is_empty() =>
            {
                let src = self.build(func, ValueId::new(ops[0]), iv_phi, chain, loop_defs, depth + 1)?;
                Rec32Node::UnOp { op: inst.op, src }
            }
            Opcode::Shl | Opcode::LShr | Opcode::AShr | Opcode::Rotl | Opcode::Rotr
                if ops.len() >= 2 =>
            {
                let (amt, _) = const_int_of(func, ValueId::new(ops[1]))?;
                if amt >= 32 {
                    return None;
                }
                let src = self.build(func, ValueId::new(ops[0]), iv_phi, chain, loop_defs, depth + 1)?;
                Rec32Node::ConstShift {
                    op: inst.op,
                    src,
                    amt: amt as u32,
                }
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::And | Opcode::Or | Opcode::Xor
                if ops.len() >= 2 =>
            {
                let lhs = self.build(func, ValueId::new(ops[0]), iv_phi, chain, loop_defs, depth + 1)?;
                let rhs = self.build(func, ValueId::new(ops[1]), iv_phi, chain, loop_defs, depth + 1)?;
                Rec32Node::BinOp {
                    op: inst.op,
                    lhs,
                    rhs,
                }
            }
            Opcode::Select if ops.len() >= 3 => {
                let cond = ValueId::new(ops[0]);
                let cm = func.value_meta(cond)?;
                if cm.flags.contains(ValueFlags::IS_PARAM) {
                    return None;
                }
                let ci = func.insts[cm.def as usize];
                if ci.op != Opcode::ICmp {
                    return None;
                }
                let pred = ICmpPred::from_u16(ci.aux)?;
                let cops = func.inst_raw_operands(&ci);
                let ca = self.build(func, ValueId::new(cops[0]), iv_phi, chain, loop_defs, depth + 1)?;
                let cb = self.build(func, ValueId::new(cops[1]), iv_phi, chain, loop_defs, depth + 1)?;
                let tv = self.build(func, ValueId::new(ops[1]), iv_phi, chain, loop_defs, depth + 1)?;
                let fv = self.build(func, ValueId::new(ops[2]), iv_phi, chain, loop_defs, depth + 1)?;
                Rec32Node::CmpSelect {
                    pred,
                    ca,
                    cb,
                    tv,
                    fv,
                }
            }
            _ => return None,
        };
        let idx = self.nodes.len();
        self.nodes.push(node);
        self.cache.insert(val, idx);
        Some(idx)
    }
}

pub(super) fn analyze_record32_loop(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<Record32LoopPlan> {
    if func.aux_shuffles.len() + 32 >= u16::MAX as usize {
        return None;
    }
    let base = match_counted_i64_loop(func, cfg_info, lp, cold_tiers, cfg)?;
    if !base.reloaded_invariants.is_empty() {
        return None;
    }
    let loop_set: FxHashSet<BlockId> = base.chain.iter().copied().collect();
    let loop_defs = block_def_map(func, &base.chain);

    let hdr_phis: Vec<InstId> = func
        .block_insts(base.hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if hdr_phis.is_empty() || hdr_phis.len() > 3 {
        return None;
    }

    let mut stores: Vec<(ValueId, ValueId, u32)> = Vec::new();
    for &bb in &base.chain {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Phi | Opcode::Jump | Opcode::Branch | Opcode::LifetimeStart | Opcode::LifetimeEnd
            ) {
                continue;
            }
            if inst.op == Opcode::Store {
                if stores.len() >= 4 || inst.flags.contains(InstFlags::VOLATILE) {
                    return None;
                }
                let sops = func.inst_raw_operands(&inst);
                if sops.len() < 3 {
                    return None;
                }
                stores.push((ValueId::new(sops[0]), ValueId::new(sops[1]), sops[2]));
                continue;
            }
            match classify_inst_effect(func, &inst, None) {
                EffectKind::Pure | EffectKind::ReadOnly => {}
                _ => return None,
            }
        }
    }

    // Try `n_fields = 3` (`ld3.4s`) then `n_fields = 4` (`ld4.4s`).
    for n_fields in [3usize, 4usize] {
        let mut dag = Rec32DagBuilder::new(n_fields);
        if !stores.is_empty() && hdr_phis.len() == 1 {
            // Map form: `1..=4` contiguous `i32` stores.
            let mut dst_entries = Vec::with_capacity(stores.len());
            let mut ok = true;
            for &(sp, sv, align) in &stores {
                if func.value_type(sv) != Some(TypeId::I32) {
                    ok = false;
                    break;
                }
                let Some(db) = match_indexed_ptr(func, sp, base.iv_phi, 4, &loop_defs) else {
                    ok = false;
                    break;
                };
                if dst_entries.iter().any(|&(d, _, _)| d == db) {
                    ok = false;
                    break;
                }
                let Some(rn) = dag.build(func, sv, base.iv_phi, &base.chain, &loop_defs, 0) else {
                    ok = false;
                    break;
                };
                dst_entries.push((db, align.min(4), rn));
            }
            let used_cnt = dag.used_fields.iter().filter(|&&b| b).count();
            if ok && used_cnt >= 2 && let Some(src_base) = dag.src_base {
                // Verify no loop-defined value escapes.
                let mut escapes_bad = false;
                for bi in 0..func.blocks.len() {
                    let bb = BlockId::from_usize(bi);
                    if loop_set.contains(&bb) || is_cold_terminal_block(func, bb, &loop_set) {
                        continue;
                    }
                    for iid in func.block_insts(bb) {
                        for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                            if loop_defs.contains_key(&u) {
                                escapes_bad = true;
                            }
                        });
                    }
                }
                if !escapes_bad {
                    return Some(Record32LoopPlan {
                        base,
                        src_base,
                        n_fields,
                        used_fields: dag.used_fields,
                        nodes: dag.nodes,
                        output: Record32Output::Stores(dst_entries),
                    });
                }
            }
        } else if stores.is_empty() && hdr_phis.len() >= 2 {
            // Reduction form: `1..=2` `i32` additive/subtractive accumulators.
            let mut reds = Vec::new();
            let mut exit_vals = FxHashSet::default();
            let mut ok = true;
            for &phi_id in &hdr_phis {
                if phi_id == base.iv_phi_id {
                    continue;
                }
                let phi = func.insts[phi_id.index()];
                if func.value_type(phi.result) != Some(TypeId::I32) {
                    ok = false;
                    break;
                }
                let incs = func.phi_incomings(&phi);
                if incs.len() != 2 {
                    ok = false;
                    break;
                }
                let (mut init_v, mut next_v) = (None, None);
                for (p, v) in incs {
                    if p == base.ph {
                        init_v = Some(v);
                    } else if p == base.latch {
                        next_v = Some(v);
                    }
                }
                let (Some(init_v), Some(next_v)) = (init_v, next_v) else {
                    ok = false;
                    break;
                };
                if !is_loop_invariant(init_v, &loop_defs) {
                    ok = false;
                    break;
                }
                let Some(nm) = func.value_meta(next_v) else {
                    ok = false;
                    break;
                };
                if nm.flags.contains(ValueFlags::IS_PARAM) {
                    ok = false;
                    break;
                }
                let ni = func.insts[nm.def as usize];
                let nops = func.inst_raw_operands(&ni);
                if nops.len() < 2 {
                    ok = false;
                    break;
                }
                let (a, b) = (ValueId::new(nops[0]), ValueId::new(nops[1]));
                let (is_sub, term_v) = match ni.op {
                    Opcode::Add if a == phi.result => (false, b),
                    Opcode::Add if b == phi.result => (false, a),
                    Opcode::Sub if a == phi.result => (true, b),
                    _ => {
                        ok = false;
                        break;
                    }
                };
                let mut in_loop_uses = 0usize;
                for &bb in &base.chain {
                    for iid in func.block_insts(bb) {
                        for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                            if u == phi.result {
                                in_loop_uses += 1;
                            }
                        });
                    }
                }
                if in_loop_uses != 1 {
                    ok = false;
                    break;
                }
                let Some(rn) = dag.build(func, term_v, base.iv_phi, &base.chain, &loop_defs, 0) else {
                    ok = false;
                    break;
                };
                exit_vals.insert(if base.top_tested { phi.result } else { next_v });
                reds.push((phi_id, phi.result, init_v, next_v, is_sub, rn));
            }
            let used_cnt = dag.used_fields.iter().filter(|&&b| b).count();
            if ok && !reds.is_empty() && used_cnt >= 2 && let Some(src_base) = dag.src_base {
                let mut escapes_bad = false;
                for bi in 0..func.blocks.len() {
                    let bb = BlockId::from_usize(bi);
                    if loop_set.contains(&bb) || is_cold_terminal_block(func, bb, &loop_set) {
                        continue;
                    }
                    for iid in func.block_insts(bb) {
                        for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                            if loop_defs.contains_key(&u) && !exit_vals.contains(&u) {
                                escapes_bad = true;
                            }
                        });
                    }
                }
                if !escapes_bad {
                    return Some(Record32LoopPlan {
                        base,
                        src_base,
                        n_fields,
                        used_fields: dag.used_fields,
                        nodes: dag.nodes,
                        output: Record32Output::Reduces(reds),
                    });
                }
            }
        }
    }
    None
}

pub(super) fn emit_record32_loop(func: &mut Function, p: &Record32LoopPlan) {
    let vty = TypeId::vec(VecWidth::V128, LaneType::I32);
    let lanes: u64 = 4;
    let stride_bytes = (p.n_fields as u64) * 4;
    let chunk_bytes = lanes * stride_bytes; // 48B (`ld3.4s`) or 64B (`ld4.4s`)

    let orig_exit_pred = if p.base.top_tested {
        p.base.hdr
    } else {
        p.base.latch
    };
    let loop_set: FxHashSet<BlockId> = p.base.chain.iter().copied().collect();

    let guard_bb = func.create_block();
    let fallback_bb = func.create_block();
    let vec_pre = func.create_block();
    let vec_hdr = func.create_block();
    let vec_done = func.create_block();
    let tail_bridge = func.create_block();

    replace_terminator_target(func, p.base.ph, p.base.hdr, guard_bb);
    rename_phi_pred_in_block(func, p.base.hdr, p.base.ph, fallback_bb);
    append_void_inst(func, fallback_bb, Opcode::Jump, InstFlags::NONE, &[p.base.hdr.raw()], 0);

    // Guard block.
    let c_lanes = append_const_int(func, guard_bb, TypeId::I64, u128::from(lanes));
    let lt_end = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[p.base.iv_start.raw(), p.base.iv_end.raw()],
        ICmpPred::Ult as u16,
    );
    let rem = append_val_inst(
        func,
        guard_bb,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[p.base.iv_end.raw(), p.base.iv_start.raw()],
        0,
    );
    let ge_lanes = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[rem.raw(), c_lanes.raw()],
        ICmpPred::Uge as u16,
    );
    let mut ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[lt_end.raw(), ge_lanes.raw()], 0);
    for &len_k in &p.base.hoisted_lens {
        let bnd = append_val_inst(
            func,
            guard_bb,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[p.base.iv_end.raw(), len_k.raw()],
            ICmpPred::Ule as u16,
        );
        ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), bnd.raw()], 0);
    }
    for &(stride, off, len_k) in &p.base.hoisted_scaled_bounds {
        let bnd = emit_scaled_bound_check(func, guard_bb, p.base.iv_end, stride, off, len_k);
        ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), bnd.raw()], 0);
    }

    let c_stride = append_const_int(func, guard_bb, TypeId::I64, u128::from(stride_bytes));
    let src_start_b = append_val_inst(func, guard_bb, Opcode::Mul, InstFlags::NONE, TypeId::I64, &[p.base.iv_start.raw(), c_stride.raw()], 0);
    if let Record32Output::Stores(ref dsts) = p.output {
        let max_rem = append_const_int(func, guard_bb, TypeId::I64, u128::from(u64::MAX / stride_bytes));
        let no_ovf = append_val_inst(func, guard_bb, Opcode::ICmp, InstFlags::NONE, TypeId::I1, &[rem.raw(), max_rem.raw()], ICmpPred::Ule as u16);
        ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), no_ovf.raw()], 0);
        let src_len_b = append_val_inst(func, guard_bb, Opcode::Mul, InstFlags::NONE, TypeId::I64, &[rem.raw(), c_stride.raw()], 0);
        let sp0 = append_val_inst(func, guard_bb, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[p.src_base.raw(), src_start_b.raw()], 0);
        let s_lo = append_val_inst(func, guard_bb, Opcode::PtrToInt, InstFlags::NONE, TypeId::I64, &[sp0.raw()], 0);
        let s_hi = append_val_inst(func, guard_bb, Opcode::Add, InstFlags::NONE, TypeId::I64, &[s_lo.raw(), src_len_b.raw()], 0);
        let s_nw = append_val_inst(func, guard_bb, Opcode::ICmp, InstFlags::NONE, TypeId::I1, &[s_lo.raw(), s_hi.raw()], ICmpPred::Ule as u16);
        ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), s_nw.raw()], 0);

        let c2 = append_const_int(func, guard_bb, TypeId::I64, 2);
        let d_start = append_val_inst(func, guard_bb, Opcode::Shl, InstFlags::NONE, TypeId::I64, &[p.base.iv_start.raw(), c2.raw()], 0);
        let d_len = append_val_inst(func, guard_bb, Opcode::Shl, InstFlags::NONE, TypeId::I64, &[rem.raw(), c2.raw()], 0);
        let mut d_ranges = Vec::with_capacity(dsts.len());
        for &(db, _, _) in dsts {
            let dp0 = append_val_inst(func, guard_bb, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[db.raw(), d_start.raw()], 0);
            let d_lo = append_val_inst(func, guard_bb, Opcode::PtrToInt, InstFlags::NONE, TypeId::I64, &[dp0.raw()], 0);
            let d_hi = append_val_inst(func, guard_bb, Opcode::Add, InstFlags::NONE, TypeId::I64, &[d_lo.raw(), d_len.raw()], 0);
            let d_nw = append_val_inst(func, guard_bb, Opcode::ICmp, InstFlags::NONE, TypeId::I1, &[d_lo.raw(), d_hi.raw()], ICmpPred::Ule as u16);
            let disj = emit_range_disjoint_check(func, guard_bb, d_lo, d_hi, s_lo, s_hi);
            let both = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[d_nw.raw(), disj.raw()], 0);
            ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), both.raw()], 0);
            d_ranges.push((d_lo, d_hi));
        }
        for i in 0..d_ranges.len() {
            for j in (i + 1)..d_ranges.len() {
                let disj = emit_range_disjoint_check(func, guard_bb, d_ranges[i].0, d_ranges[i].1, d_ranges[j].0, d_ranges[j].1);
                ok = append_val_inst(func, guard_bb, Opcode::And, InstFlags::NONE, TypeId::I1, &[ok.raw(), disj.raw()], 0);
            }
        }
    }
    append_void_inst(func, guard_bb, Opcode::Branch, InstFlags::NONE, &[ok.raw(), vec_pre.raw(), fallback_bb.raw()], 0);

    // `vec_pre`: splats + initial cursors.
    let mut splats: Vec<Option<ValueId>> = vec![None; p.nodes.len()];
    for (idx, n) in p.nodes.iter().enumerate() {
        match *n {
            Rec32Node::Const(c) => splats[idx] = Some(append_const_vec_splat(func, vec_pre, vty, c)),
            Rec32Node::Invariant(v) => {
                splats[idx] = Some(append_val_inst(func, vec_pre, Opcode::VecSplat, InstFlags::NONE, vty, &[v.raw()], 0));
            }
            Rec32Node::UnOp { op: Opcode::Not, .. } => {
                splats[idx] = Some(append_const_vec_splat(func, vec_pre, vty, !0u64));
            }
            Rec32Node::ConstShift { amt, .. } => {
                splats[idx] = Some(append_const_vec_splat(func, vec_pre, vty, u64::from(amt)));
            }
            _ => {}
        }
    }
    let c_mask = append_const_int(func, vec_pre, TypeId::I64, u128::from(lanes - 1));
    let rem_mod = append_val_inst(func, vec_pre, Opcode::And, InstFlags::NONE, TypeId::I64, &[rem.raw(), c_mask.raw()], 0);
    let vec_end = append_val_inst(func, vec_pre, Opcode::Sub, InstFlags::NONE, TypeId::I64, &[p.base.iv_end.raw(), rem_mod.raw()], 0);
    let c4 = append_const_int(func, vec_pre, TypeId::I64, 4);
    let c16 = append_const_int(func, vec_pre, TypeId::I64, 16);
    let c32 = append_const_int(func, vec_pre, TypeId::I64, 32);
    let c48 = append_const_int(func, vec_pre, TypeId::I64, 48);
    let c_chunk = append_const_int(func, vec_pre, TypeId::I64, u128::from(chunk_bytes));
    let init_src = append_val_inst(func, vec_pre, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[p.src_base.raw(), src_start_b.raw()], 0);
    let init_dsts: Vec<ValueId> = if let Record32Output::Stores(ref dsts) = p.output {
        let c2 = append_const_int(func, vec_pre, TypeId::I64, 2);
        let d_start = append_val_inst(func, vec_pre, Opcode::Shl, InstFlags::NONE, TypeId::I64, &[p.base.iv_start.raw(), c2.raw()], 0);
        dsts.iter()
            .map(|&(db, _, _)| append_val_inst(func, vec_pre, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[db.raw(), d_start.raw()], 0))
            .collect()
    } else {
        Vec::new()
    };
    let zero_v = if matches!(p.output, Record32Output::Reduces(_)) {
        Some(append_const_zero(func, vec_pre, vty))
    } else {
        None
    };
    append_void_inst(func, vec_pre, Opcode::Jump, InstFlags::NONE, &[vec_hdr.raw()], 0);

    // `vec_hdr`: emit contiguous `n_fields` V128_I32 loads + consumer-driven deinterleave shuffles
    // (`wz-arm64` folds them directly into a single `ld3.4s` or `ld4.4s`!).
    let (iv_pid, v_iv) = append_phi(func, vec_hdr, TypeId::I64, &[(vec_pre, p.base.iv_start)]);
    let (src_pid, src_p) = append_phi(func, vec_hdr, TypeId::PTR, &[(vec_pre, init_src)]);
    let mut dst_pids = Vec::new();
    let mut dst_ps = Vec::new();
    for &id in &init_dsts {
        let (pid, pv) = append_phi(func, vec_hdr, TypeId::PTR, &[(vec_pre, id)]);
        dst_pids.push(pid);
        dst_ps.push(pv);
    }
    let mut acc_pids = Vec::new();
    let mut acc_cur = Vec::new();
    if let Record32Output::Reduces(ref reds) = p.output {
        let zv = zero_v.unwrap();
        for _ in reds {
            let (pid, pv) = append_phi(func, vec_hdr, vty, &[(vec_pre, zv)]);
            acc_pids.push(pid);
            acc_cur.push(pv);
        }
    }

    let p1 = append_val_inst(func, vec_hdr, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[src_p.raw(), c16.raw()], 0);
    let p2 = append_val_inst(func, vec_hdr, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[src_p.raw(), c32.raw()], 0);
    let v0 = append_val_inst(func, vec_hdr, Opcode::Load, InstFlags::NONE, vty, &[src_p.raw(), 4], 0);
    let v1 = append_val_inst(func, vec_hdr, Opcode::Load, InstFlags::NONE, vty, &[p1.raw(), 4], 0);
    let v2 = append_val_inst(func, vec_hdr, Opcode::Load, InstFlags::NONE, vty, &[p2.raw(), 4], 0);
    let mut field_vecs: [ValueId; 4] = [ValueId::INVALID; 4];
    if p.n_fields == 3 {
        for (c, fslot) in field_vecs.iter_mut().enumerate().take(3) {
            if !p.used_fields[c] {
                continue;
            }
            let mut m01 = [0u8; 4];
            let mut m2 = [0u8; 4];
            for k in 0..4usize {
                let s = 3 * k + c;
                if s < 8 {
                    m01[k] = s as u8;
                    m2[k] = k as u8;
                } else {
                    m01[k] = 0;
                    m2[k] = (4 + (s - 8)) as u8;
                }
            }
            let t = append_vec_shuffle(func, vec_hdr, vty, v0, v1, &m01);
            *fslot = append_vec_shuffle(func, vec_hdr, vty, t, v2, &m2);
        }
    } else {
        let p3 = append_val_inst(func, vec_hdr, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[src_p.raw(), c48.raw()], 0);
        let v3 = append_val_inst(func, vec_hdr, Opcode::Load, InstFlags::NONE, vty, &[p3.raw(), 4], 0);
        for (c, fslot) in field_vecs.iter_mut().enumerate() {
            if !p.used_fields[c] {
                continue;
            }
            let c8 = c as u8;
            let a = append_vec_shuffle(func, vec_hdr, vty, v0, v1, &[c8, 4 + c8, 0, 0]);
            let b = append_vec_shuffle(func, vec_hdr, vty, v2, v3, &[c8, 4 + c8, 0, 0]);
            *fslot = append_vec_shuffle(func, vec_hdr, vty, a, b, &[0, 1, 4, 5]);
        }
    }

    // Evaluate `Rec32Node` DAG in `V128_I32`.
    let mut vals = vec![ValueId::INVALID; p.nodes.len()];
    for (idx, n) in p.nodes.iter().enumerate() {
        vals[idx] = match *n {
            Rec32Node::Field(c) => field_vecs[c],
            Rec32Node::Const(_) | Rec32Node::Invariant(_) => splats[idx].unwrap(),
            Rec32Node::UnOp { op: Opcode::Not, src } => {
                let ones = splats[idx].unwrap();
                append_val_inst(func, vec_hdr, Opcode::Xor, InstFlags::NONE, vty, &[vals[src].raw(), ones.raw()], 0)
            }
            Rec32Node::UnOp { op, src } => {
                append_val_inst(func, vec_hdr, op, InstFlags::NONE, vty, &[vals[src].raw()], 0)
            }
            Rec32Node::BinOp { op, lhs, rhs } => {
                append_val_inst(func, vec_hdr, op, InstFlags::NONE, vty, &[vals[lhs].raw(), vals[rhs].raw()], 0)
            }
            Rec32Node::ConstShift { op, src, .. } => {
                let amt_v = splats[idx].unwrap();
                append_val_inst(func, vec_hdr, op, InstFlags::NONE, vty, &[vals[src].raw(), amt_v.raw()], 0)
            }
            Rec32Node::CmpSelect { pred, ca, cb, tv, fv } => {
                let cmp = append_val_inst(func, vec_hdr, Opcode::ICmp, InstFlags::NONE, vty, &[vals[ca].raw(), vals[cb].raw()], pred as u16);
                append_val_inst(func, vec_hdr, Opcode::VecSelect, InstFlags::NONE, vty, &[cmp.raw(), vals[tv].raw(), vals[fv].raw()], 0)
            }
        };
    }

    match p.output {
        Record32Output::Stores(ref dsts) => {
            for (di, &(_, align, rn)) in dsts.iter().enumerate() {
                append_void_inst(func, vec_hdr, Opcode::Store, InstFlags::NONE, &[dst_ps[di].raw(), vals[rn].raw(), align], 0);
                let next_d = append_val_inst(func, vec_hdr, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[dst_ps[di].raw(), c16.raw()], 0);
                add_phi_incoming(func, dst_pids[di], vec_hdr, next_d);
            }
        }
        Record32Output::Reduces(ref reds) => {
            for (ri, &(_, _, _, _, is_sub, rn)) in reds.iter().enumerate() {
                let aop = if is_sub { Opcode::Sub } else { Opcode::Add };
                let nxt = append_val_inst(func, vec_hdr, aop, InstFlags::NONE, vty, &[acc_cur[ri].raw(), vals[rn].raw()], 0);
                add_phi_incoming(func, acc_pids[ri], vec_hdr, nxt);
                acc_cur[ri] = nxt;
            }
        }
    }

    let src_next = append_val_inst(func, vec_hdr, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, &[src_p.raw(), c_chunk.raw()], 0);
    add_phi_incoming(func, src_pid, vec_hdr, src_next);
    let iv_next = append_val_inst(func, vec_hdr, Opcode::Add, InstFlags::NONE, TypeId::I64, &[v_iv.raw(), c4.raw()], 0);
    add_phi_incoming(func, iv_pid, vec_hdr, iv_next);
    let cont = append_val_inst(func, vec_hdr, Opcode::ICmp, InstFlags::NONE, TypeId::I1, &[iv_next.raw(), vec_end.raw()], ICmpPred::Ult as u16);
    append_void_inst(func, vec_hdr, Opcode::Branch, InstFlags::NONE, &[cont.raw(), vec_hdr.raw(), vec_done.raw()], 0);

    // `vec_done`: horizontally reduce accumulators (if any) and branch to scalar tail or exit.
    let mut tail_incomings: Vec<(InstId, ValueId)> = Vec::new();
    let mut exit_remaps: Vec<(ValueId, TypeId, ValueId)> = Vec::new();
    if let Record32Output::Reduces(ref reds) = p.output {
        for (ri, &(phi_id, phi_val, init_val, next_val, _, _)) in reds.iter().enumerate() {
            let red = append_val_inst(func, vec_done, Opcode::VecReduceAdd, InstFlags::NONE, TypeId::I32, &[acc_cur[ri].raw()], 0);
            let final_v = append_val_inst(func, vec_done, Opcode::Add, InstFlags::NONE, TypeId::I32, &[init_val.raw(), red.raw()], 0);
            tail_incomings.push((phi_id, final_v));
            let orig_ev = if p.base.top_tested { phi_val } else { next_val };
            exit_remaps.push((orig_ev, TypeId::I32, final_v));
        }
    }

    let has_tail = append_val_inst(func, vec_done, Opcode::ICmp, InstFlags::NONE, TypeId::I1, &[iv_next.raw(), p.base.iv_end.raw()], ICmpPred::Ult as u16);
    append_void_inst(func, vec_done, Opcode::Branch, InstFlags::NONE, &[has_tail.raw(), tail_bridge.raw(), p.base.exit_bb.raw()], 0);
    append_void_inst(func, tail_bridge, Opcode::Jump, InstFlags::NONE, &[p.base.hdr.raw()], 0);
    add_phi_incoming(func, p.base.iv_phi_id, tail_bridge, iv_next);
    for &(phi_id, fv) in &tail_incomings {
        add_phi_incoming(func, phi_id, tail_bridge, fv);
    }

    // Update exit PHIs and rewrite direct uses of reduction exit values outside the loop.
    let exit_phis: Vec<InstId> = func
        .block_insts(p.base.exit_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    let mut handled_exit_vals: FxHashSet<ValueId> = FxHashSet::default();
    for phi_id in exit_phis {
        let incs = func.phi_incomings(&func.insts[phi_id.index()]);
        if let Some(&(_, orig_v)) = incs.iter().find(|&&(pred, _)| pred == orig_exit_pred) {
            if let Some(&(_, _, fv)) = exit_remaps.iter().find(|&&(ev, _, _)| ev == orig_v) {
                add_phi_incoming(func, phi_id, vec_done, fv);
                handled_exit_vals.insert(orig_v);
            } else {
                add_phi_incoming(func, phi_id, vec_done, orig_v);
            }
        }
    }
    for (orig_ev, ty, fv) in exit_remaps {
        if handled_exit_vals.contains(&orig_ev) {
            continue;
        }
        let mut users = Vec::new();
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if loop_set.contains(&bb) || bb == vec_done || bb == tail_bridge {
                continue;
            }
            for iid in func.block_insts(bb) {
                if bb == p.base.exit_bb && func.insts[iid.index()].op == Opcode::Phi {
                    continue;
                }
                let mut uses_it = false;
                for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                    if u == orig_ev {
                        uses_it = true;
                    }
                });
                if uses_it {
                    users.push(iid);
                }
            }
        }
        if !users.is_empty() {
            let (_, lcssa_v) = insert_phi_at_top(
                func,
                p.base.exit_bb,
                ty,
                &[(orig_exit_pred, orig_ev), (vec_done, fv)],
            );
            for iid in users {
                replace_use_in_inst(func, iid, orig_ev, lcssa_v);
            }
        }
    }
}

