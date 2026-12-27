//! Short (`4..15`-byte) overlapping `V16I8` SIMD fast-skip tail for
//! [`ScanUnrollPass`](super::scan_unroll::ScanUnrollPass).
//!
//! Real-world byte-scan workloads such as `serde_json::ser::format_escaped_str_contents`
//! scan mostly short strings (`4..15` bytes, e.g. JSON object keys) that miss the 16-byte
//! main SIMD loop and otherwise fall through to a byte-at-a-time scalar loop.
//!
//! For `4 <= rem < 16` on `V16I8` plans, this helper emits two strictly in-bounds
//! overlapping loads packed into a single `V16I8` vector:
//! - `8 <= rem < 16`: `[0..8)` and `[rem-8..rem)` via two `I64` loads + `VecSplat`/`VecInsertLane`
//! - `4 <= rem < 8`:  `[0..4)` and `[rem-4..rem)` via two `I32` loads + `Or`/`Shl`/`VecSplat`
//!
//! Every lane of the resulting `V16I8` holds an actual byte from `[cur, cur + rem)`, and
//! every byte in `[cur, cur + rem)` appears in at least one lane. Because `BytePred` is
//! purely lane-independent, a zero `VecMovemask` proves the entire `4..15`-byte slice is
//! match-free (advancing directly to `cur + rem`), while any non-zero mask falls back to
//! `scalar_hdr` at `cur` to locate the exact first matching byte.

use rustc_hash::FxHashSet;
use wz_ir::{
    BlockId, ConstData, DataId, DataSection, Function, ICmpPred, Inst, InstFlags, InstId, Linkage,
    Module, Opcode, TypeId, ValueFlags, ValueId,
};

use crate::analysis::LoopInfo;
use crate::passes::util::{const_int_of, for_each_inst_value_use};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};

/// Lightweight pass run immediately after `ConstSpecializePass` to collapse proven
/// match-free fast-skip byte-scan loops over immutable `.rodata` slices before `InlinePass`
/// without emitting SIMD/SWAR subloops on non-constant scans.
pub struct ConstRodataScanFoldPass;

impl FunctionPass for ConstRodataScanFoldPass {
    fn name(&self) -> &'static str {
        "const-rodata-scan-fold"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if module.is_none()
            || func.name.ends_with(".__wz_v3")
            || !super::scan_unroll::has_scan_unroll_candidate(func)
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
            let next_plan = {
                let (cfg_info, dom, loops, cold_tiers) =
                    analyses.cfg_dom_loops_cold_tiers(func, module);
                let mut found = None;
                for lp in loops.loops.iter().rev() {
                    if lp.header.index() >= orig_blocks || claimed.contains(&lp.header) {
                        continue;
                    }
                    if let Some(plan) = super::scan_unroll::analyze_fast_skip_subloop(
                        func, module, cfg_info, dom, lp, cold_tiers, cfg,
                    ) {
                        found = Some(plan);
                        break;
                    }
                }
                found
            };
            let Some(plan) = next_plan else {
                break;
            };
            claimed.insert(plan.hdr);
            let loops = analyses.loop_forest(func).loops.clone();
            if try_fold_const_rodata_fast_skip(func, module, &plan, &loops) == Some(true) {
                func.recompute_cfg();
                analyses.invalidate(PreservedAnalyses::NONE);
                changed = true;
            }
        }
        Ok(if changed {
            PreservedAnalyses::NONE
        } else {
            PreservedAnalyses::ALL
        })
    }
}

use super::scan_unroll::{
    AddrIndexExt, BlockEmitter, ByteExpr, BytePred, FastSkipIvKind, FastSkipPlan, PredSplatEnv,
    add_phi_incoming, emit_pred_vec, extend_idx, reconstruct_fast_skip_iv,
};

/// Extracts an ASCII disjunction predicate (`b < lt_lo` with `1 <= lt_lo <= 0x80` and/or
/// up to 3 `b == c` leaves with `c < 0x80`) eligible for pure-GPR 64-bit SWAR evaluation.
fn extract_ascii_swar_pred(pred: &BytePred) -> Option<(Option<u8>, Vec<u8>)> {
    fn collect(p: &BytePred, lt_lo: &mut Option<u8>, eqs: &mut Vec<u8>) -> bool {
        match p {
            BytePred::BinOp {
                op: Opcode::Or,
                lhs,
                rhs,
            } => collect(lhs, lt_lo, eqs) && collect(rhs, lt_lo, eqs),
            BytePred::Cmp { pred, lhs, rhs } => {
                let (c_pred, c_val) = match (lhs, rhs) {
                    (ByteExpr::LoadedByte, ByteExpr::ConstByte(c)) => (*pred, *c),
                    (ByteExpr::ConstByte(c), ByteExpr::LoadedByte) => (
                        match *pred {
                            ICmpPred::Eq => ICmpPred::Eq,
                            ICmpPred::Ugt => ICmpPred::Ult,
                            ICmpPred::Uge => ICmpPred::Ule,
                            _ => return false,
                        },
                        *c,
                    ),
                    _ => return false,
                };
                match c_pred {
                    ICmpPred::Eq if c_val < 0x80 => {
                        if !eqs.contains(&c_val) {
                            eqs.push(c_val);
                        }
                        true
                    }
                    ICmpPred::Ult if (1..=0x80).contains(&c_val) => {
                        *lt_lo = Some(lt_lo.map_or(c_val, |prev| prev.max(c_val)));
                        true
                    }
                    ICmpPred::Ule if c_val < 0x80 => {
                        let lo = c_val + 1;
                        *lt_lo = Some(lt_lo.map_or(lo, |prev| prev.max(lo)));
                        true
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }
    let mut lt_lo = None;
    let mut eqs = Vec::new();
    if !collect(pred, &mut lt_lo, &mut eqs) {
        return None;
    }
    if lt_lo.is_none() && eqs.is_empty() || eqs.len() > 3 {
        return None;
    }
    Some((lt_lo, eqs))
}

#[inline]
fn splat_u64(b: u8) -> u64 {
    u64::from(b) * 0x0101_0101_0101_0101
}

/// Emits pure-GPR 64-bit SWAR `(terms & !u)` for `u` where bit 7 of any byte is set iff
/// at least one byte satisfies `b < lt_lo || b in eqs` (bit-exact across all 256 byte values
/// when `lt_lo <= 0x80` and every `c in eqs` satisfies `c < 0x80`).
fn emit_swar_raw_u64(
    em: &mut BlockEmitter<'_>,
    u: ValueId,
    c01: ValueId,
    c_lo: Option<ValueId>,
    c_eqs: &[ValueId],
) -> ValueId {
    let mut acc: Option<ValueId> = None;
    if let Some(clo) = c_lo {
        acc = Some(em.binop(Opcode::Sub, InstFlags::NONE, u, clo));
    }
    for &ceq in c_eqs {
        let x = em.binop(Opcode::Xor, InstFlags::NONE, u, ceq);
        let t = em.binop(Opcode::Sub, InstFlags::NONE, x, c01);
        acc = Some(match acc {
            Some(prev) => em.binop(Opcode::Or, InstFlags::NONE, prev, t),
            None => t,
        });
    }
    let terms = acc.expect("non-empty ASCII SWAR predicate");
    let (_, not_u) = em.emit_val(
        Opcode::Not,
        InstFlags::NONE,
        TypeId::I64,
        ValueFlags::NONE,
        &[u.raw()],
        0,
    );
    em.binop(Opcode::And, InstFlags::NONE, terms, not_u)
}

/// Returns `true` iff `short_clear` can jump directly to `loop_exit` (bypassing `neon_done`
/// and `scalar_hdr`) without breaking SSA dominance of any instruction defined in `scalar_hdr`.
fn can_bypass_scalar_hdr_to_exit(
    func: &Function,
    outer_hdr: BlockId,
    scalar_hdr: BlockId,
    loop_exit: BlockId,
    iv_phi: ValueId,
    idx_phi: Option<ValueId>,
    hcmp_val: ValueId,
) -> bool {
    let is_scalar_hdr_def =
        |v: ValueId| v.is_valid() && (v == iv_phi || idx_phi == Some(v) || v == hcmp_val);

    // Every existing Phi in `loop_exit` must have an incoming from `scalar_hdr` that is not `hcmp`.
    for iid in func.block_insts(loop_exit) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let Some((_, inc)) = func
            .phi_incomings(&inst)
            .into_iter()
            .find(|&(p, _)| p == scalar_hdr)
        else {
            return false;
        };
        if inc.is_valid() && inc == hcmp_val {
            return false;
        }
    }

    // BFS all blocks reachable from `loop_exit` without re-entering `outer_hdr` / `scalar_hdr`.
    let mut visited = FxHashSet::default();
    let mut work = vec![loop_exit];
    visited.insert(loop_exit);
    while let Some(bb) = work.pop() {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if bb == loop_exit && inst.op == Opcode::Phi {
                continue;
            }
            let mut uses_scalar_def = false;
            for_each_inst_value_use(func, &inst, |v| {
                if is_scalar_hdr_def(v) {
                    uses_scalar_def = true;
                }
            });
            if uses_scalar_def {
                return false;
            }
        }
        let last = func.blocks[bb.index()].last_inst;
        if last.is_invalid() {
            continue;
        }
        let term = func.insts[last.index()];
        let ops = func.inst_raw_operands(&term);
        let mut push_succ = |raw: u32| {
            let s = BlockId::new(raw);
            if s.is_valid()
                && s.index() < func.blocks.len()
                && s != outer_hdr
                && s != scalar_hdr
                && visited.insert(s)
            {
                work.push(s);
            }
        };
        match term.op {
            Opcode::Jump if !ops.is_empty() => push_succ(ops[0]),
            Opcode::Branch if ops.len() >= 3 => {
                push_succ(ops[1]);
                push_succ(ops[2]);
            }
            Opcode::Switch => {
                if let Some(&def_bb) = ops.get(1) {
                    push_succ(def_bb);
                }
                if let Some(sw) = func.aux_switches.get(term.aux as usize) {
                    for &(_, tgt) in &sw.cases {
                        push_succ(tgt.raw());
                    }
                }
            }
            Opcode::Invoke if ops.len() >= 2 => {
                push_succ(ops[0]);
                push_succ(ops[1]);
            }
            _ => {}
        }
    }
    true
}

/// Emits `neon_tail_check`, `short_check`, `short_8`, `short_4`, `short_eval`,
/// `short_hit`, `short_clear`, and populates `neon_done`'s `done_off` Phi for `V16I8`
/// fast-skip subloops, returning `done_off`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_short_v16_tail_and_done(
    em: &mut BlockEmitter<'_>,
    iv_ty: TypeId,
    addr_ext: AddrIndexExt,
    pred: &BytePred,
    env: &PredSplatEnv,
    movemask_ty: TypeId,
    neon_wide: BlockId,
    post_vec4_check: BlockId,
    cleanup1w_latch: BlockId,
    neon_tail_check: BlockId,
    short_check: BlockId,
    neon_done: BlockId,
    vec_iv_start: ValueId,
    rem: ValueId,
    base_ptr: ValueId,
    zero_mask: ValueId,
    v4_idx_next: ValueId,
    v4_rem_next: ValueId,
    v1_idx_next: ValueId,
    v1_rem_next: ValueId,
    outer_hdr: BlockId,
    loop_exit: BlockId,
    scalar_hdr: BlockId,
    iv_kind: &FastSkipIvKind,
    hcmp_id: InstId,
    iv_outer: ValueId,
    idx_outer: Option<ValueId>,
) -> ValueId {
    let short_8 = em.func.create_block();
    let short_4 = em.func.create_block();
    let short_eval = em.func.create_block();
    let short_hit = em.func.create_block();
    em.func.blocks[short_hit.index()].cold = true;
    let short_clear = em.func.create_block();

    // `neon_tail_check`: merges `< 16`-byte remainders from `post_vec4_check` and
    // `cleanup1w_latch`; routes `4..15` bytes to `short_check` and `0..3` to `neon_done`.
    em.bb = neon_tail_check;
    let (_, tail_idx) = em.phi(
        iv_ty,
        &[(post_vec4_check, v4_idx_next), (cleanup1w_latch, v1_idx_next)],
    );
    let (_, tail_rem) = em.phi(
        iv_ty,
        &[(post_vec4_check, v4_rem_next), (cleanup1w_latch, v1_rem_next)],
    );
    let c4_iv = em.const_int(iv_ty, 4);
    let tail_ge_4 = em.icmp(ICmpPred::Uge, tail_rem, c4_iv, TypeId::I1);
    em.branch(tail_ge_4, short_check, neon_done);

    // `short_check`: entered with `4 <= s_rem < 16` from `neon_wide` or `neon_tail_check`.
    em.bb = short_check;
    let (_, s_idx) = em.phi(
        iv_ty,
        &[(neon_wide, vec_iv_start), (neon_tail_check, tail_idx)],
    );
    let (_, s_rem) = em.phi(iv_ty, &[(neon_wide, rem), (neon_tail_check, tail_rem)]);
    let s_idx_ptr = extend_idx(em, s_idx, addr_ext);
    let p_cur = em.ptr_offset(base_ptr, s_idx_ptr);
    let s_rem_64 = if iv_ty == TypeId::I64 {
        s_rem
    } else {
        em.cast(Opcode::ZExt, s_rem, TypeId::I64)
    };
    // `short_8` / `short_4` / `short_eval`: prefer pure-GPR 64-bit SWAR for ASCII predicates
    // (`b < lo <= 0x80` and/or `b == c < 0x80`, e.g. JSON `< 0x20 || == '"' || == '\\'`),
    // avoiding ~14 cycles of GPR->NEON->GPR cross-bank latency (`dup.2d`/`mov.d`/`shrn`/`fmov`)
    // on short 4..15-byte keys/strings while keeping the 16B/64B NEON loops untouched.
    if let Some((swar_lo, swar_eqs)) = extract_ascii_swar_pred(pred) {
        let c01 = em.const_int(TypeId::I64, 0x0101_0101_0101_0101);
        let c80 = em.const_int(TypeId::I64, 0x8080_8080_8080_8080);
        let c_lo = swar_lo.map(|lo| em.const_int(TypeId::I64, splat_u64(lo) as u128));
        let c_eqs: Vec<ValueId> = swar_eqs
            .iter()
            .map(|&c| em.const_int(TypeId::I64, splat_u64(c) as u128))
            .collect();
        let c8_iv = em.const_int(iv_ty, 8);
        let ge_8 = em.icmp(ICmpPred::Uge, s_rem, c8_iv, TypeId::I1);
        em.branch(ge_8, short_8, short_4);

        // `short_8`: `8 <= s_rem < 16` -> two overlapping 64-bit SWAR checks in parallel.
        em.bb = short_8;
        let lo8 = em.load(p_cur, TypeId::I64, 1);
        let c8_64 = em.const_int(TypeId::I64, 8);
        let off8 = em.binop(Opcode::Sub, InstFlags::NONE, s_rem_64, c8_64);
        let p_hi8 = em.ptr_offset(p_cur, off8);
        let hi8 = em.load(p_hi8, TypeId::I64, 1);
        let raw_lo = emit_swar_raw_u64(em, lo8, c01, c_lo, &c_eqs);
        let raw_hi = emit_swar_raw_u64(em, hi8, c01, c_lo, &c_eqs);
        let raw8 = em.binop(Opcode::Or, InstFlags::NONE, raw_lo, raw_hi);
        em.jump(short_eval);

        // `short_4`: `4 <= s_rem < 8` -> two overlapping `u32` loads packed into one `u64` SWAR word.
        em.bb = short_4;
        let w0 = em.load(p_cur, TypeId::I32, 1);
        let c4_64 = em.const_int(TypeId::I64, 4);
        let off4 = em.binop(Opcode::Sub, InstFlags::NONE, s_rem_64, c4_64);
        let p_hi4 = em.ptr_offset(p_cur, off4);
        let w1 = em.load(p_hi4, TypeId::I32, 1);
        let z0 = em.cast(Opcode::ZExt, w0, TypeId::I64);
        let z1 = em.cast(Opcode::ZExt, w1, TypeId::I64);
        let c32_64 = em.const_int(TypeId::I64, 32);
        let hi32 = em.binop(Opcode::Shl, InstFlags::NONE, z1, c32_64);
        let packed4 = em.binop(Opcode::Or, InstFlags::NONE, z0, hi32);
        let raw4 = emit_swar_raw_u64(em, packed4, c01, c_lo, &c_eqs);
        em.jump(short_eval);

        // `short_eval`: single `tst raw, #0x8080_8080_8080_8080; b.ne short_hit`.
        em.bb = short_eval;
        let (_, raw_short) = em.phi(TypeId::I64, &[(short_8, raw8), (short_4, raw4)]);
        let masked = em.binop(Opcode::And, InstFlags::NONE, raw_short, c80);
        let z64 = em.const_int(TypeId::I64, 0);
        let hit = em.icmp(ICmpPred::Ne, masked, z64, TypeId::I1);
        em.branch(hit, short_hit, short_clear);
        em.func.set_branch_weight(short_eval, 1, 1000);
    } else {
        let c8_iv = em.const_int(iv_ty, 8);
        let ge_8 = em.icmp(ICmpPred::Uge, s_rem, c8_iv, TypeId::I1);
        em.branch(ge_8, short_8, short_4);

        // `short_8`: `8 <= s_rem < 16` -> pack `[0..8)` and `[s_rem-8..s_rem)` into `V16I8`.
        em.bb = short_8;
        let lo8 = em.load(p_cur, TypeId::I64, 1);
        let c8_64 = em.const_int(TypeId::I64, 8);
        let off8 = em.binop(Opcode::Sub, InstFlags::NONE, s_rem_64, c8_64);
        let p_hi8 = em.ptr_offset(p_cur, off8);
        let hi8 = em.load(p_hi8, TypeId::I64, 1);
        let v_lo8 = em.vec_splat(lo8, TypeId::V128_I64);
        let v_pair8 = em
            .emit_val(
                Opcode::VecInsertLane,
                InstFlags::NONE,
                TypeId::V128_I64,
                ValueFlags::NONE,
                &[v_lo8.raw(), hi8.raw()],
                1,
            )
            .1;
        let v16_8 = em.cast(Opcode::Bitcast, v_pair8, TypeId::V128_I8);
        em.jump(short_eval);

        // `short_4`: `4 <= s_rem < 8` -> pack `[0..4)` and `[s_rem-4..s_rem)` into `V128_I8`.
        em.bb = short_4;
        let w0 = em.load(p_cur, TypeId::I32, 1);
        let c4_64 = em.const_int(TypeId::I64, 4);
        let off4 = em.binop(Opcode::Sub, InstFlags::NONE, s_rem_64, c4_64);
        let p_hi4 = em.ptr_offset(p_cur, off4);
        let w1 = em.load(p_hi4, TypeId::I32, 1);
        let z0 = em.cast(Opcode::ZExt, w0, TypeId::I64);
        let z1 = em.cast(Opcode::ZExt, w1, TypeId::I64);
        let c32_64 = em.const_int(TypeId::I64, 32);
        let hi32 = em.binop(Opcode::Shl, InstFlags::NONE, z1, c32_64);
        let packed4 = em.binop(Opcode::Or, InstFlags::NONE, z0, hi32);
        let v_pair4 = em.vec_splat(packed4, TypeId::V128_I64);
        let v16_4 = em.cast(Opcode::Bitcast, v_pair4, TypeId::V128_I8);
        em.jump(short_eval);

        // `short_eval`: evaluate elementwise predicate across all 16 lanes.
        em.bb = short_eval;
        let (_, v_short) = em.phi(TypeId::V128_I8, &[(short_8, v16_8), (short_4, v16_4)]);
        let m_short = emit_pred_vec(em, pred, v_short, env);
        let k_short = em.vec_movemask(m_short, movemask_ty);
        let hit = em.icmp(ICmpPred::Ne, k_short, zero_mask, TypeId::I1);
        em.branch(hit, short_hit, short_clear);
        em.func.set_branch_weight(short_eval, 1, 1000);
    }

    // `short_hit`: fall back to `scalar_hdr` at `s_idx` for exact first-match index.
    em.bb = short_hit;
    em.jump(neon_done);

    // `short_clear`: entire `4..15`-byte slice is match-free (`s_idx + s_rem == end`).
    // When SSA-safe, bypass `neon_done` + `scalar_hdr` and jump straight to `loop_exit`
    // so clean short strings avoid `csel + add + cmp + b.hs` on every key/string.
    let (iv_phi, idx_phi) = match iv_kind {
        FastSkipIvKind::IntIndex { iv_phi, .. } => (*iv_phi, None),
        FastSkipIvKind::PtrStep { ptr_phi, idx, .. } => {
            (*ptr_phi, idx.as_ref().map(|ic| ic.idx_phi))
        }
    };
    let hcmp_val = em.func.insts[hcmp_id.index()].result;
    let direct_exit = can_bypass_scalar_hdr_to_exit(
        em.func, outer_hdr, scalar_hdr, loop_exit, iv_phi, idx_phi, hcmp_val,
    );

    em.bb = short_clear;
    let done_off = if direct_exit {
        let exit_phis: Vec<(InstId, ValueId)> = em
            .func
            .block_insts(loop_exit)
            .take_while(|&iid| em.func.insts[iid.index()].op == Opcode::Phi)
            .filter_map(|iid| {
                let inst = em.func.insts[iid.index()];
                em.func
                    .phi_incomings(&inst)
                    .into_iter()
                    .find(|&(p, _)| p == scalar_hdr)
                    .map(|(_, v)| (iid, v))
            })
            .collect();
        let needs_iv = exit_phis
            .iter()
            .any(|&(_, v)| v == iv_phi || idx_phi == Some(v));
        let (clear_iv, clear_idx) = if needs_iv {
            let end_off = em.binop(Opcode::Add, InstFlags::NONE, s_idx, s_rem);
            let (civ, cidx) = reconstruct_fast_skip_iv(em, iv_kind, iv_outer, idx_outer, end_off);
            (Some(civ), cidx)
        } else {
            (None, None)
        };
        em.jump(loop_exit);
        for (pid, inc) in exit_phis {
            let val = if inc == iv_phi {
                clear_iv.unwrap()
            } else if idx_phi == Some(inc) {
                clear_idx.unwrap()
            } else {
                inc
            };
            add_phi_incoming(em.func, pid, short_clear, val);
        }
        em.bb = neon_done;
        let (_, done_off) = em.phi(iv_ty, &[(neon_tail_check, tail_idx), (short_hit, s_idx)]);
        done_off
    } else {
        let end_off = em.binop(Opcode::Add, InstFlags::NONE, s_idx, s_rem);
        em.jump(neon_done);

        // `neon_done`: merge final offset before reconstructing `scalar_hdr` IV.
        em.bb = neon_done;
        let (_, done_off) = em.phi(
            iv_ty,
            &[
                (neon_tail_check, tail_idx),
                (short_hit, s_idx),
                (short_clear, end_off),
            ],
        );
        done_off
    };
    mark_fast_skip_slow_region_cold(em.func, outer_hdr, scalar_hdr, loop_exit);
    done_off
}

/// Marks the exclusive call-containing slow match/escape handler of a fast-skip scan loop
/// (e.g. `serde_json::ser::format_escaped_str_contents` rare escape flush) as `cold = true`
/// with `1:1000` branch weights so regalloc does not let rare inner-loop escape calls steal
/// callee-saved registers from enclosing hot loops.
fn mark_fast_skip_slow_region_cold(
    func: &mut Function,
    outer_hdr: BlockId,
    scalar_hdr: BlockId,
    loop_exit: BlockId,
) {
    let hdr_last = func.blocks[scalar_hdr.index()].last_inst;
    if hdr_last.is_invalid() || func.insts[hdr_last.index()].op != Opcode::Branch {
        return;
    }
    let hops = func.inst_raw_operands(&func.insts[hdr_last.index()]);
    if hops.len() < 3 {
        return;
    }
    let (ht, hf) = (BlockId::new(hops[1]), BlockId::new(hops[2]));
    let body = if ht == loop_exit {
        hf
    } else if hf == loop_exit {
        ht
    } else {
        return;
    };
    let body_last = func.blocks[body.index()].last_inst;
    if body_last.is_invalid() || func.insts[body_last.index()].op != Opcode::Branch {
        return;
    }
    let bops = func.inst_raw_operands(&func.insts[body_last.index()]);
    if bops.len() < 3 {
        return;
    }
    let (bt, bf) = (BlockId::new(bops[1]), BlockId::new(bops[2]));
    if bt == bf {
        return;
    }
    let is_fast_skip_arm = |bb: BlockId| -> bool {
        if bb == scalar_hdr {
            return true;
        }
        let last = func.blocks[bb.index()].last_inst;
        if last.is_invalid() || func.insts[last.index()].op != Opcode::Jump {
            return false;
        }
        let jops = func.inst_raw_operands(&func.insts[last.index()]);
        if jops.first() != Some(&scalar_hdr.raw()) {
            return false;
        }
        !func
            .block_insts(bb)
            .any(|iid| matches!(func.insts[iid.index()].op, Opcode::Call | Opcode::Invoke | Opcode::IndirectCall))
    };
    let (slow_entry, fast_arm, slow_is_true) = if is_fast_skip_arm(bf) && !is_fast_skip_arm(bt) {
        (bt, bf, true)
    } else if is_fast_skip_arm(bt) && !is_fast_skip_arm(bf) {
        (bf, bt, false)
    } else {
        return;
    };
    if slow_entry == outer_hdr || slow_entry == scalar_hdr || slow_entry == loop_exit || slow_entry == body {
        return;
    }

    // Compute CFG predecessors/successors to isolate blocks exclusively entered via `body -> slow_entry`.
    let cfg = crate::analysis::CfgInfo::compute(func);
    let mut slow_set: FxHashSet<BlockId> = FxHashSet::default();
    let mut work = vec![slow_entry];
    slow_set.insert(slow_entry);
    while let Some(bb) = work.pop() {
        for &succ in cfg.succs(bb) {
            if succ != outer_hdr
                && succ != scalar_hdr
                && succ != loop_exit
                && succ != body
                && succ != fast_arm
                && slow_set.insert(succ)
            {
                work.push(succ);
            }
        }
    }

    // Prune to blocks exclusively entered via `body -> slow_entry`.
    loop {
        let before = slow_set.len();
        let drop_list: Vec<BlockId> = slow_set
            .iter()
            .copied()
            .filter(|&bb| {
                cfg.preds(bb)
                    .iter()
                    .any(|&p| p != body && !slow_set.contains(&p))
            })
            .collect();
        for bb in drop_list {
            slow_set.remove(&bb);
        }
        if slow_set.len() == before {
            break;
        }
    }
    if slow_set.is_empty() {
        return;
    }
    let has_call = slow_set.iter().any(|&bb| {
        func.block_insts(bb).any(|iid| {
            matches!(
                func.insts[iid.index()].op,
                Opcode::Call | Opcode::Invoke | Opcode::IndirectCall
            )
        })
    });
    if !has_call {
        return;
    }
    for bb in slow_set {
        func.blocks[bb.index()].cold = true;
    }
    if slow_is_true {
        func.set_branch_weight(body, 1, 1000);
    } else {
        func.set_branch_weight(body, 1000, 1);
    }
}

/// Evaluates a pure byte expression on concrete byte `b`; returns `None` if the expression
/// depends on a loop-invariant runtime value.
fn eval_byte_expr(expr: &ByteExpr, b: u8) -> Option<u8> {
    match expr {
        ByteExpr::LoadedByte => Some(b),
        ByteExpr::ConstByte(c) => Some(*c),
        ByteExpr::InvariantByte(_) => None,
        ByteExpr::Not(inner) => Some(!eval_byte_expr(inner, b)?),
        ByteExpr::BinOp { op, lhs, rhs } => {
            let l = eval_byte_expr(lhs, b)?;
            let r = eval_byte_expr(rhs, b)?;
            match *op {
                Opcode::Add => Some(l.wrapping_add(r)),
                Opcode::Sub => Some(l.wrapping_sub(r)),
                Opcode::And => Some(l & r),
                Opcode::Or => Some(l | r),
                Opcode::Xor => Some(l ^ r),
                Opcode::Shl if r < 8 => Some(l.wrapping_shl(u32::from(r))),
                Opcode::LShr if r < 8 => Some(l.wrapping_shr(u32::from(r))),
                Opcode::AShr if r < 8 => Some(((l as i8).wrapping_shr(u32::from(r))) as u8),
                _ => None,
            }
        }
    }
}

/// Evaluates a pure byte predicate on concrete byte `b`.
fn eval_byte_pred(pred: &BytePred, b: u8) -> Option<bool> {
    match pred {
        BytePred::Not(inner) => Some(!eval_byte_pred(inner, b)?),
        BytePred::BinOp { op, lhs, rhs } => {
            let l = eval_byte_pred(lhs, b)?;
            let r = eval_byte_pred(rhs, b)?;
            match *op {
                Opcode::And => Some(l && r),
                Opcode::Or => Some(l || r),
                Opcode::Xor => Some(l ^ r),
                _ => None,
            }
        }
        BytePred::Cmp { pred, lhs, rhs } => {
            let l = eval_byte_expr(lhs, b)?;
            let r = eval_byte_expr(rhs, b)?;
            Some(match *pred {
                ICmpPred::Eq => l == r,
                ICmpPred::Ne => l != r,
                ICmpPred::Ult => l < r,
                ICmpPred::Ule => l <= r,
                ICmpPred::Ugt => l > r,
                ICmpPred::Uge => l >= r,
                ICmpPred::Slt => (l as i8) < (r as i8),
                ICmpPred::Sle => (l as i8) <= (r as i8),
                ICmpPred::Sgt => (l as i8) > (r as i8),
                ICmpPred::Sge => (l as i8) >= (r as i8),
            })
        }
    }
}

#[inline]
fn sign_extend_u128(bits: u128, width: u8) -> i128 {
    if width == 0 || width >= 128 {
        return bits as i128;
    }
    let shift = 128 - u32::from(width);
    ((bits << shift) as i128) >> shift
}

/// Resolves `ptr` through up to 5 hops of `Bitcast` / constant-offset `PtrOffset` to an
/// immutable, relocation-free, non-interposable `.rodata` global `(DataId, byte_offset)`.
fn resolve_immutable_rodata_ptr(
    func: &Function,
    module: &Module,
    mut cur: ValueId,
) -> Option<(DataId, i128)> {
    let mut total_off = 0i128;
    let mut found = None;
    for _ in 0..5 {
        let meta = func.value_meta(cur)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let iid = InstId::new(meta.def);
        if iid.index() >= func.insts.len() || !func.inst_links[iid.index()].block.is_valid() {
            return None;
        }
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfGlobal if !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) => {
                found = Some(DataId::new(*ops.first()?));
                break;
            }
            Opcode::Bitcast if !ops.is_empty() => cur = ValueId::new(ops[0]),
            Opcode::PtrOffset if ops.len() >= 2 => {
                let (c, w) = const_int_of(func, ValueId::new(ops[1]))?;
                total_off = total_off.checked_add(sign_extend_u128(c, w))?;
                cur = ValueId::new(ops[0]);
            }
            _ => return None,
        }
    }
    let did = found?;
    let obj = module.data_objects.get(did.index())?;
    if obj.section != DataSection::Rodata
        || obj.writable
        || !obj.relocs.is_empty()
        || !matches!(
            obj.linkage,
            Linkage::Internal
                | Linkage::Private
                | Linkage::External
                | Linkage::LinkOnceOdr
                | Linkage::WeakOdr
                | Linkage::AvailableExternally
        )
    {
        return None;
    }
    Some((did, total_off))
}

fn rewrite_phi_incomings(func: &mut Function, phi_id: InstId, incs: &[(BlockId, ValueId)]) {
    let start = func.operand_pool.len() as u32;
    for &(pred, val) in incs {
        func.operand_pool.push(pred.raw());
        func.operand_pool.push(val.raw());
    }
    func.insts[phi_id.index()].ops_start = start;
    func.insts[phi_id.index()].ops_len = (incs.len() * 2) as u16;
}

fn strip_phi_pred_in_block(func: &mut Function, bb: BlockId, drop_pred: BlockId) {
    let phis: Vec<InstId> = func
        .block_insts(bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for pid in phis {
        let kept: Vec<(BlockId, ValueId)> = func
            .phi_incomings(&func.insts[pid.index()])
            .into_iter()
            .filter(|&(p, _)| p != drop_pred)
            .collect();
        rewrite_phi_incomings(func, pid, &kept);
    }
}

fn emit_entry_const_int(func: &mut Function, ty: TypeId, bits: u128) -> ValueId {
    let entry = BlockId::new(0);
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(bits));
    let next_iid = func.insts.len() as u32;
    let vid = func.alloc_value(next_iid, ty, ValueFlags::CONST);
    let inst = Inst {
        op: Opcode::ConstInt,
        flags: InstFlags::NONE,
        aux: 0,
        ops_start: cidx,
        ops_len: 0,
        result: vid,
    };
    let first = func.blocks[entry.index()].first_inst;
    let inserted = if first.is_valid() {
        func.insert_inst_before(first, inst)
    } else {
        func.append_inst(entry, inst)
    };
    func.values[vid.index()].def = inserted.raw();
    vid
}

/// Resolves `v` to its value arriving at `hdr` along loop-entry edge `pred`:
/// if `v` is defined by a `Phi` in `hdr`, returns that `Phi`'s incoming value from `pred`;
/// otherwise returns `v` unchanged (defined outside the loop).
fn resolve_hdr_entry_val(
    func: &Function,
    v: ValueId,
    hdr: BlockId,
    pred: BlockId,
) -> Option<ValueId> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return Some(v);
    }
    let iid = InstId::new(meta.def);
    if iid.index() < func.insts.len()
        && func.inst_links[iid.index()].block == hdr
        && func.insts[iid.index()].op == Opcode::Phi
    {
        return func
            .phi_incomings(&func.insts[iid.index()])
            .into_iter()
            .find(|&(p, _)| p == pred)
            .map(|(_, val)| val);
    }
    Some(v)
}

/// Compile-time `.rodata` evaluation and tiny-constant guard for [`FastSkipPlan`]:
/// - Returns `Some(true)` when the entire fast-skip scan loop is proven match-free over an
///   immutable `.rodata` slice (e.g. constant JSON field keys like `"areaId"`, `"blockIds"`)
///   and folded directly into `Jump(loop_exit)` with `iv = end_val`.
/// - Returns `Some(false)` when all entry bounds have a compile-time constant length `< 4`
///   (skipping dead 64B/16B/8B/4B NEON & SWAR subloop emission).
/// - Returns `None` to proceed with normal SIMD fast-skip subloop emission.
pub(super) fn try_fold_const_rodata_fast_skip(
    func: &mut Function,
    module: Option<&Module>,
    plan: &FastSkipPlan,
    loops: &[LoopInfo],
) -> Option<bool> {
    let lp = loops.iter().find(|l| l.header == plan.hdr)?;
    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let hdr_phis: Vec<InstId> = func
        .block_insts(plan.hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();

    let finish_fold = |func: &mut Function,
                       hdr_phis: &[InstId],
                       rewrites: &[(InstId, Vec<(BlockId, ValueId)>)]| {
        for &pid in hdr_phis {
            if let Some((_, custom)) = rewrites.iter().find(|&&(id, _)| id == pid) {
                rewrite_phi_incomings(func, pid, custom);
            } else {
                let entry_only: Vec<(BlockId, ValueId)> = func
                    .phi_incomings(&func.insts[pid.index()])
                    .into_iter()
                    .filter(|&(p, _)| !loop_blocks.contains(&p))
                    .collect();
                rewrite_phi_incomings(func, pid, &entry_only);
            }
        }
        let op_start = func.operand_pool.len() as u32;
        func.operand_pool.push(plan.loop_exit.raw());
        let term = &mut func.insts[plan.hdr_term_id.index()];
        term.op = Opcode::Jump;
        term.ops_start = op_start;
        term.ops_len = 1;
        // Sever dead backedges from unreachable loop blocks into `plan.hdr` so
        // `recompute_cfg()` + `verify_function()` see only entry preds on `hdr` Phis.
        let mut dead_sink: Option<BlockId> = None;
        for &bb in &lp.blocks {
            if bb == plan.hdr {
                continue;
            }
            let last = func.blocks[bb.index()].last_inst;
            if last.is_invalid() {
                continue;
            }
            let t = func.insts[last.index()];
            let ops = func.inst_raw_operands(&t).to_vec();
            match t.op {
                Opcode::Jump if ops.first().copied() == Some(plan.hdr.raw()) => {
                    let ti = &mut func.insts[last.index()];
                    ti.op = Opcode::Unreachable;
                    ti.ops_len = 0;
                }
                Opcode::Branch if ops.len() >= 3 && (ops[1] == plan.hdr.raw() || ops[2] == plan.hdr.raw()) => {
                    let other = if ops[1] == plan.hdr.raw() { ops[2] } else { ops[1] };
                    if other == plan.hdr.raw() {
                        let ti = &mut func.insts[last.index()];
                        ti.op = Opcode::Unreachable;
                        ti.ops_len = 0;
                    } else {
                        let os = func.operand_pool.len() as u32;
                        func.operand_pool.push(other);
                        let ti = &mut func.insts[last.index()];
                        ti.op = Opcode::Jump;
                        ti.ops_start = os;
                        ti.ops_len = 1;
                    }
                }
                Opcode::Invoke if ops.len() >= 2 && (ops[0] == plan.hdr.raw() || ops[1] == plan.hdr.raw()) => {
                    let sink = *dead_sink.get_or_insert_with(|| {
                        let b = func.create_block();
                        func.append_inst(b, Inst { op: Opcode::Unreachable, flags: InstFlags::NONE, aux: 0, ops_start: 0, ops_len: 0, result: ValueId::INVALID });
                        b
                    });
                    let base = t.ops_start as usize;
                    if func.operand_pool[base] == plan.hdr.raw() { func.operand_pool[base] = sink.raw(); }
                    if func.operand_pool[base + 1] == plan.hdr.raw() { func.operand_pool[base + 1] = sink.raw(); }
                }
                _ => {}
            }
        }
        strip_phi_pred_in_block(func, plan.body, plan.hdr);
        func.branch_weights.retain(|&(b, _, _)| b != plan.hdr);
    };

    match &plan.iv_kind {
        FastSkipIvKind::IntIndex {
            iv_phi_id,
            end_val,
            iv_signed,
            ..
        } => {
            let iv_entries: Vec<(BlockId, ValueId)> = func
                .phi_incomings(&func.insts[iv_phi_id.index()])
                .into_iter()
                .filter(|&(p, _)| !loop_blocks.contains(&p))
                .collect();
            if iv_entries.is_empty() {
                return None;
            }
            // Resolve `(init_i, end_i, end_entry_v)` per loop-entry predecessor so loops
            // whose `end_val` or `ptr_base` are `hdr` Phis (updated only on the slow escape
            // backedge, e.g. `serde_json::ser::format_escaped_str_contents`) fold cleanly.
            let mut per_entry: Vec<(BlockId, i128, i128, ValueId)> =
                Vec::with_capacity(iv_entries.len());
            let mut max_len = 0u128;
            for &(pred, init_v) in &iv_entries {
                let end_entry_v = resolve_hdr_entry_val(func, *end_val, plan.hdr, pred)?;
                let (init_bits, init_w) = const_int_of(func, init_v)?;
                let (end_bits, end_w) = const_int_of(func, end_entry_v)?;
                let (init_i, end_i) = if *iv_signed {
                    (
                        sign_extend_u128(init_bits, init_w),
                        sign_extend_u128(end_bits, end_w),
                    )
                } else {
                    (
                        i128::try_from(init_bits).ok()?,
                        i128::try_from(end_bits).ok()?,
                    )
                };
                if init_i > end_i {
                    return None;
                }
                let len = (end_i - init_i) as u128;
                max_len = max_len.max(len);
                per_entry.push((pred, init_i, end_i, end_entry_v));
            }
            if let Some(m) = module
                && let Some(raw_ptr_base) = plan.ptr_base
                && max_len <= 128
            {
                let mut all_clear = true;
                for &(pred, init_i, end_i, _) in &per_entry {
                    let Some(ptr_entry_v) =
                        resolve_hdr_entry_val(func, raw_ptr_base, plan.hdr, pred)
                    else {
                        all_clear = false;
                        break;
                    };
                    let Some((did, base_off)) = resolve_immutable_rodata_ptr(func, m, ptr_entry_v)
                    else {
                        all_clear = false;
                        break;
                    };
                    let bytes = &m.data_objects[did.index()].bytes;
                    let Some(s) = base_off
                        .checked_add(i128::from(plan.const_byte_off))
                        .and_then(|v| v.checked_add(init_i))
                        .and_then(|v| usize::try_from(v).ok())
                    else {
                        all_clear = false;
                        break;
                    };
                    let Some(e) = base_off
                        .checked_add(i128::from(plan.const_byte_off))
                        .and_then(|v| v.checked_add(end_i))
                        .and_then(|v| usize::try_from(v).ok())
                    else {
                        all_clear = false;
                        break;
                    };
                    if e > bytes.len()
                        || bytes[s..e]
                            .iter()
                            .any(|&b| eval_byte_pred(&plan.pred, b) != Some(false))
                    {
                        all_clear = false;
                        break;
                    }
                }
                if all_clear {
                    let new_iv_incs: Vec<(BlockId, ValueId)> = per_entry
                        .into_iter()
                        .map(|(p, _, _, end_entry_v)| (p, end_entry_v))
                        .collect();
                    finish_fold(func, &hdr_phis, &[(*iv_phi_id, new_iv_incs)]);
                    return Some(true);
                }
            }
            if max_len < 4 {
                return Some(false);
            }
            None
        }
        FastSkipIvKind::PtrStep {
            ptr_phi_id,
            ptr_end,
            idx,
            ..
        } => {
            let m = module?;
            let ptr_entries: Vec<(BlockId, ValueId)> = func
                .phi_incomings(&func.insts[ptr_phi_id.index()])
                .into_iter()
                .filter(|&(p, _)| !loop_blocks.contains(&p))
                .collect();
            if ptr_entries.is_empty() {
                return None;
            }
            let mut pred_ends: Vec<(BlockId, ValueId, u128)> =
                Vec::with_capacity(ptr_entries.len());
            for &(pred, init_ptr) in &ptr_entries {
                let end_entry_ptr = resolve_hdr_entry_val(func, *ptr_end, plan.hdr, pred)?;
                let (end_did, end_off) = resolve_immutable_rodata_ptr(func, m, end_entry_ptr)?;
                let (init_did, init_off) = resolve_immutable_rodata_ptr(func, m, init_ptr)?;
                if init_did != end_did || init_off > end_off {
                    return None;
                }
                let len = (end_off - init_off) as u128;
                if len > 128 {
                    return None;
                }
                let bytes = &m.data_objects[end_did.index()].bytes;
                let s = init_off
                    .checked_add(i128::from(plan.const_byte_off))
                    .and_then(|v| usize::try_from(v).ok())?;
                let e = end_off
                    .checked_add(i128::from(plan.const_byte_off))
                    .and_then(|v| usize::try_from(v).ok())?;
                if e > bytes.len()
                    || bytes[s..e]
                        .iter()
                        .any(|&b| eval_byte_pred(&plan.pred, b) != Some(false))
                {
                    return None;
                }
                pred_ends.push((pred, end_entry_ptr, len));
            }
            let mut rewrites: Vec<(InstId, Vec<(BlockId, ValueId)>)> = Vec::with_capacity(2);
            rewrites.push((
                *ptr_phi_id,
                pred_ends.iter().map(|&(p, end_p, _)| (p, end_p)).collect(),
            ));
            if let Some(ic) = idx {
                let idx_entries: Vec<(BlockId, ValueId)> = func
                    .phi_incomings(&func.insts[ic.idx_phi_id.index()])
                    .into_iter()
                    .filter(|&(p, _)| !loop_blocks.contains(&p))
                    .collect();
                let mut new_idx_incs = Vec::with_capacity(idx_entries.len());
                for (p, init_idx_v) in idx_entries {
                    let &(_, _, len) = pred_ends.iter().find(|&&(pp, _, _)| pp == p)?;
                    let (init_bits, width) = const_int_of(func, init_idx_v)?;
                    let mask = if width >= 128 {
                        u128::MAX
                    } else {
                        (1u128 << width) - 1
                    };
                    let final_bits = init_bits.wrapping_add(len) & mask;
                    let c_vid = emit_entry_const_int(func, ic.idx_ty, final_bits);
                    new_idx_incs.push((p, c_vid));
                }
                rewrites.push((ic.idx_phi_id, new_idx_incs));
            }
            finish_fold(func, &hdr_phis, &rewrites);
            Some(true)
        }
    }
}

/// Marks the rare call-containing escape/handler branch reached from a SWAR/SIMD
/// scan loop's `found_bb` (e.g. `b != '"'` -> `parse_escape` looping back to the
/// outer string scan loop) cold with `1:1000` branch weights so regalloc and code
/// layout keep the common closing-delimiter exit path compact and spill-free.
pub(super) fn mark_swar_found_escape_cold(func: &mut Function, found_bb: BlockId) {
    let is_ascii_eq_ne_branch = |bb: BlockId| -> Option<(BlockId, BlockId)> {
        let last = func.blocks[bb.index()].last_inst;
        if last.is_invalid() {
            return None;
        }
        let term = func.insts[last.index()];
        if term.op != Opcode::Branch {
            return None;
        }
        let ops = func.inst_raw_operands(&term);
        if ops.len() < 3 {
            return None;
        }
        let (cond_v, bt, bf) = (ValueId::new(ops[0]), BlockId::new(ops[1]), BlockId::new(ops[2]));
        if bt == bf || bt == bb || bf == bb {
            return None;
        }
        let cmeta = func.value_meta(cond_v)?;
        if cmeta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let cinst = func.insts[cmeta.def as usize];
        if cinst.op != Opcode::ICmp {
            return None;
        }
        let pred = ICmpPred::from_u16(cinst.aux)?;
        if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
            return None;
        }
        let cops = func.inst_raw_operands(&cinst);
        if cops.len() < 2 {
            return None;
        }
        let is_ascii_const = |v: ValueId| {
            crate::passes::util::const_int_of(func, v).is_some_and(|(c, _)| c <= 0x7f)
        };
        (is_ascii_const(ValueId::new(cops[0])) || is_ascii_const(ValueId::new(cops[1])))
            .then_some((bt, bf))
    };
    enum DispKind {
        Branch(BlockId, BlockId),
        Switch { default_bb: BlockId, case_tgts: Vec<BlockId> },
    }
    let is_ascii_switch = |bb: BlockId| -> Option<DispKind> {
        let last = func.blocks[bb.index()].last_inst;
        if last.is_invalid() {
            return None;
        }
        let term = func.insts[last.index()];
        if term.op != Opcode::Switch {
            return None;
        }
        let ops = func.inst_raw_operands(&term);
        if ops.len() < 2 {
            return None;
        }
        let default_bb = BlockId::new(ops[1]);
        let sw = func.aux_switches.get(term.aux as usize)?;
        if !(2..=4).contains(&sw.cases.len()) || !sw.cases.iter().all(|&(k, _)| k <= 0x7f) {
            return None;
        }
        let case_tgts: Vec<BlockId> = sw.cases.iter().map(|&(_, tb)| tb).collect();
        if case_tgts.contains(&bb) {
            return None;
        }
        Some(DispKind::Switch {
            default_bb,
            case_tgts,
        })
    };
    let has_direct_call = |bb: BlockId| {
        func.block_insts(bb).any(|iid| {
            matches!(
                func.insts[iid.index()].op,
                Opcode::Call | Opcode::Invoke | Opcode::IndirectCall | Opcode::TailCall | Opcode::Trap | Opcode::Unreachable
            )
        })
    };
    let cfg = crate::analysis::CfgInfo::compute(func);
    let dom = crate::analysis::DomTree::compute(func, &cfg);

    // Bounded forward BFS (up to 6 non-cold blocks reachable from `found_bb` without
    // crossing back-edges) to locate the post-SWAR delimiter check (`b == '"'` or
    // `Switch(ch, err, [(b'"', quote), (b'\\', esc)])`), stepping past EOF/OOB guards
    // even when a scalar fallback merges into `eof_chk` (so `found_bb` does not dominate
    // `eof_chk`) or error arms jump through a trampoline to shared error-cleanup blocks.
    let mut bfs_seen: FxHashSet<BlockId> = FxHashSet::default();
    let mut bfs_queue = std::collections::VecDeque::new();
    bfs_seen.insert(found_bb);
    bfs_queue.push_back((found_bb, 0u8));
    let mut candidates: Vec<(BlockId, DispKind)> = Vec::new();
    while let Some((bb, depth)) = bfs_queue.pop_front() {
        if let Some((bt, bf)) = is_ascii_eq_ne_branch(bb) {
            candidates.push((bb, DispKind::Branch(bt, bf)));
            continue;
        }
        if let Some(swk) = is_ascii_switch(bb) {
            candidates.push((bb, swk));
            continue;
        }
        if depth >= 7 || bfs_seen.len() >= 48 || has_direct_call(bb) {
            continue;
        }
        for &succ in cfg.succs(bb) {
            if !func.blocks[succ.index()].cold && !dom.dominates(succ, bb) && bfs_seen.insert(succ) {
                bfs_queue.push_back((succ, depth + 1));
            }
        }
    }
    if candidates.is_empty() { return; }

    let has_memcpy = |bb: BlockId| func.block_insts(bb).any(|iid| func.insts[iid.index()].op == Opcode::Memcpy);
    let collect_excl_slow = |disp_bb: BlockId, entry: BlockId, excluded: &[BlockId], require_loop_back: bool, need_memcpy: bool| -> Option<FxHashSet<BlockId>> {
        if entry == disp_bb || excluded.contains(&entry) { return None; }
        let mut set: FxHashSet<BlockId> = FxHashSet::default();
        let mut work = vec![entry];
        set.insert(entry);
        while let Some(bb) = work.pop() {
            for &succ in cfg.succs(bb) {
                if succ != disp_bb && !excluded.contains(&succ) && !dom.dominates(succ, disp_bb) && set.insert(succ) {
                    work.push(succ);
                }
            }
        }
        loop {
            let before = set.len();
            let drop_list: Vec<BlockId> = set.iter().copied().filter(|&bb| cfg.preds(bb).iter().any(|&p| p != disp_bb && !set.contains(&p))).collect();
            for bb in drop_list { set.remove(&bb); }
            if set.len() == before { break; }
        }
        if set.is_empty() || !(if need_memcpy { set.iter().any(|&bb| has_memcpy(bb)) } else { set.iter().any(|&bb| has_direct_call(bb)) }) {
            return None;
        }
        if require_loop_back && !set.iter().any(|&bb| cfg.succs(bb).iter().any(|&s| dom.dominates(s, disp_bb))) {
            return None;
        }
        Some(set)
    };
    let find_hot_scratch_cold = |hot_bb: BlockId| -> Option<(FxHashSet<BlockId>, bool)> {
        let (st, sf) = is_ascii_eq_ne_branch(hot_bb)?;
        let t_sc = collect_excl_slow(hot_bb, st, &[sf], false, true);
        let f_sc = collect_excl_slow(hot_bb, sf, &[st], false, true);
        match (t_sc, f_sc) {
            (Some(s), None) => Some((s, true)),
            (None, Some(s)) => Some((s, false)),
            _ => None,
        }
    };

    for (disp_bb, disp_kind) in candidates {
        match disp_kind {
            DispKind::Branch(bt, bf) => {
                let t_slow = if !has_direct_call(bf) { collect_excl_slow(disp_bb, bt, &[bf], true, false) } else { None };
                let f_slow = if !has_direct_call(bt) { collect_excl_slow(disp_bb, bf, &[bt], true, false) } else { None };
                let (slow_set, slow_is_true) = match (t_slow, f_slow) {
                    (Some(s), None) => (s, true),
                    (None, Some(s)) => (s, false),
                    _ => continue,
                };
                let hot_bb = if slow_is_true { bf } else { bt };
                let scratch_cold = find_hot_scratch_cold(hot_bb);
                for bb in slow_set { func.blocks[bb.index()].cold = true; }
                func.set_branch_weight(disp_bb, if slow_is_true { 1 } else { 1000 }, if slow_is_true { 1000 } else { 1 });
                if let Some((s, is_t)) = scratch_cold {
                    for bb in s { func.blocks[bb.index()].cold = true; }
                    func.set_branch_weight(hot_bb, if is_t { 1 } else { 1000 }, if is_t { 1000 } else { 1 });
                }
                return;
            }
            DispKind::Switch { default_bb, case_tgts } => {
                let hot_arms: Vec<BlockId> = case_tgts.iter().copied().filter(|&tb| !has_direct_call(tb)).collect();
                if hot_arms.is_empty() { continue; }
                let mut slow_sets: Vec<FxHashSet<BlockId>> = Vec::new();
                for &tb in &case_tgts {
                    let mut excl = Vec::with_capacity(case_tgts.len() + 1);
                    excl.push(default_bb);
                    for &o in &case_tgts { if o != tb { excl.push(o); } }
                    if let Some(s) = collect_excl_slow(disp_bb, tb, &excl, true, false) { slow_sets.push(s); }
                }
                if slow_sets.is_empty() { continue; }
                let surviving_hot: Vec<BlockId> = hot_arms.iter().copied().filter(|ha| !slow_sets.iter().any(|s| s.contains(ha))).collect();
                if surviving_hot.is_empty() { continue; }
                let def_err = collect_excl_slow(disp_bb, default_bb, &case_tgts, false, false);
                let scratch_colds: Vec<(BlockId, FxHashSet<BlockId>, bool)> = surviving_hot
                    .into_iter()
                    .filter_map(|ha| find_hot_scratch_cold(ha).map(|(s, is_t)| (ha, s, is_t)))
                    .collect();
                for s in slow_sets { for bb in s { func.blocks[bb.index()].cold = true; } }
                if let Some(def_err) = def_err { for bb in def_err { func.blocks[bb.index()].cold = true; } }
                for (ha, s, is_t) in scratch_colds {
                    for bb in s { func.blocks[bb.index()].cold = true; }
                    func.set_branch_weight(ha, if is_t { 1 } else { 1000 }, if is_t { 1000 } else { 1 });
                }
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, DataSection, FunctionMeta, ICmpPred, InstFlags, InterpConfig, InterpValue,
        Linkage, ModuleBuilder, Opcode, TypeId, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::ScanUnrollPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    fn json_escape_lut() -> Vec<u8> {
        let mut lut = vec![0u8; 256];
        for b in 0..32u8 {
            lut[b as usize] = b'u';
        }
        lut[b'"' as usize] = b'"';
        lut[b'\\' as usize] = b'\\';
        lut
    }

    #[test]
    fn short_v16_fast_skip_is_bit_exact_across_lengths_0_to_36_and_escape_positions() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cases: Vec<Vec<u8>> = Vec::new();
        for len in 0..=36usize {
            cases.push(vec![b'a'; len]);
            for pos in [0usize, len / 2, len.saturating_sub(1)] {
                if pos < len {
                    let mut buf = vec![b'x'; len];
                    buf[pos] = if pos % 3 == 0 { b'"' } else if pos % 3 == 1 { b'\\' } else { 0x0a };
                    cases.push(buf);
                }
            }
            if len >= 2 {
                let mut buf = vec![b'z'; len];
                buf[0] = b'"';
                buf[len - 1] = b'\\';
                cases.push(buf);
            }
        }
        // High-bit UTF-8 & boundary bytes across 4..=15 lengths for pure-GPR SWAR soundness.
        for len in [4usize, 7, 8, 12, 15] {
            let mut hi = vec![0x80u8; len];
            for (i, b) in hi.iter_mut().enumerate() {
                *b = [0x80, 0xa2, 0xdc, 0xff, 0x20, 0x21, 0x23, 0x5b, 0x5d, 0x7f][i % 10];
            }
            cases.push(hi.clone());
            hi[len - 1] = 0x1f;
            cases.push(hi);
        }

        let mut checked_insert = false;
        for (ci, buf) in cases.iter().enumerate() {
            let len = buf.len();
            let mut mb = ModuleBuilder::new(target);
            let lut_id = mb.add_data("SHORT_ESCAPE_LUT", 1, DataSection::Rodata, json_escape_lut());
            let data_id = mb.add_data(format!("CASE_{ci}"), 1, DataSection::Rodata, buf.clone());
            let mut meta = FunctionMeta::new(target.features);
            meta.linkage = Linkage::Internal;
            let fid = mb.declare_function_with_meta(
                "escape_hash",
                wz_ir::Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
                meta,
            );
            {
                let mut fb = mb.build_function(fid);
                let entry = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let slow = fb.create_block();
                let common_latch = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(entry);
                let p = fb.param(0);
                let l = fb.param(1);
                let lut = fb.addr_of_data(lut_id);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c31 = fb.const_int(TypeId::I64, 31);
                let c0_8 = fb.const_int(TypeId::I8, 0);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
                let (acc_phi, acc) = fb.phi(TypeId::I64, &[(entry, c0)]);
                let in_bounds = fb.icmp(ICmpPred::Ult, i, l);
                fb.branch(in_bounds, body, exit);

                fb.switch_to_block(body);
                let bp = fb.ptr_offset(p, i);
                let b = fb.load(bp, TypeId::I8, 1);
                let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
                let ep = fb.ptr_offset(lut, b64);
                let esc = fb.load(ep, TypeId::I8, 1);
                let is_esc = fb.icmp(ICmpPred::Ne, esc, c0_8);
                fb.branch(is_esc, slow, common_latch);

                fb.switch_to_block(slow);
                let esc64 = fb.cast(Opcode::ZExt, esc, TypeId::I64);
                let acc_mul = fb.binop(Opcode::Mul, InstFlags::NONE, acc, c31);
                let acc_i = fb.binop(Opcode::Add, InstFlags::NONE, acc_mul, i);
                let acc_slow = fb.binop(Opcode::Xor, InstFlags::NONE, acc_i, esc64);
                fb.jump(common_latch);

                fb.switch_to_block(common_latch);
                let (_, acc_next) = fb.phi(TypeId::I64, &[(body, acc), (slow, acc_slow)]);
                let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i, c1);
                fb.jump(hdr);
                fb.add_phi_incoming(i_phi, common_latch, i_next);
                fb.add_phi_incoming(acc_phi, common_latch, acc_next);

                fb.switch_to_block(exit);
                let final_acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, i);
                fb.ret(&[final_acc]);
                fb.finish();
            }
            let drv = mb.declare_function("drv", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
            {
                let mut fb = mb.build_function(drv);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let l = fb.param(0);
                let base = fb.addr_of_data(data_id);
                let r = fb.call(fid, &[base, l], TypeId::I64, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            let module = mb.finish();
            verify_module(&module).unwrap();
            let mut pipe = OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(ScanUnrollPass);
            let after = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                drv,
                &[InterpValue::i64(len as i64)],
                InterpConfig::default(),
            )
            .unwrap_or_else(|e| panic!("mismatch at len={len}, buf={buf:?}: {e}"));
            if !checked_insert {
                let f = after.defined_func(fid).unwrap();
                // ASCII JSON predicate takes the pure-GPR 64-bit SWAR fast path (no VecInsertLane)
                // while retaining the V16I8 main loop (`VecSplat`).
                assert!(f.insts.iter().all(|i| i.op != Opcode::VecInsertLane));
                assert!(f.insts.iter().any(|i| {
                    i.op == Opcode::ConstInt
                        && matches!(
                            f.aux_consts.get(i.ops_start as usize),
                            Some(&wz_ir::ConstData::Int(0x8080_8080_8080_8080))
                        )
                }));
                assert!(f.insts.iter().any(|i| i.op == Opcode::VecMovemask));
                checked_insert = true;
            }
        }
    }

    #[test]
    fn short_clear_bypasses_scalar_hdr_directly_to_exit_when_iv_unused_at_exit() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        for len in [0usize, 3, 4, 7, 8, 12, 15, 16, 20, 24] {
            for esc_pos in [None, Some(0), Some(len.saturating_sub(1))] {
                let mut buf = vec![b'k'; len];
                if let Some(p) = esc_pos
                    && p < len
                {
                    buf[p] = b'"';
                }
                let mut mb = ModuleBuilder::new(target);
                let lut_id = mb.add_data("LUT2", 1, DataSection::Rodata, json_escape_lut());
                let data_id = mb.add_data(format!("D_{len}_{esc_pos:?}"), 1, DataSection::Rodata, buf);
                let mut meta = FunctionMeta::new(target.features);
                meta.linkage = Linkage::Internal;
                let fid = mb.declare_function_with_meta(
                    "escape_acc_only",
                    wz_ir::Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
                    meta,
                );
                let exit_bb;
                {
                    let mut fb = mb.build_function(fid);
                    let entry = fb.create_block();
                    let hdr = fb.create_block();
                    let body = fb.create_block();
                    let slow = fb.create_block();
                    let latch = fb.create_block();
                    let exit = fb.create_block();
                    exit_bb = exit;

                    fb.switch_to_block(entry);
                    let (p, l) = (fb.param(0), fb.param(1));
                    let lut = fb.addr_of_data(lut_id);
                    let (c0, c1, c0_8) = (fb.const_int(TypeId::I64, 0), fb.const_int(TypeId::I64, 1), fb.const_int(TypeId::I8, 0));
                    fb.jump(hdr);

                    fb.switch_to_block(hdr);
                    let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
                    let (acc_phi, acc) = fb.phi(TypeId::I64, &[(entry, c0)]);
                    let cond = fb.icmp(ICmpPred::Ult, i, l);
                    fb.branch(cond, body, exit);

                    fb.switch_to_block(body);
                    let bp = fb.ptr_offset(p, i);
                    let b = fb.load(bp, TypeId::I8, 1);
                    let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
                    let ep = fb.ptr_offset(lut, b64);
                    let esc = fb.load(ep, TypeId::I8, 1);
                    let is_esc = fb.icmp(ICmpPred::Ne, esc, c0_8);
                    fb.branch(is_esc, slow, latch);

                    fb.switch_to_block(slow);
                    let acc_slow = fb.binop(Opcode::Add, InstFlags::NONE, acc, c1);
                    fb.jump(latch);

                    fb.switch_to_block(latch);
                    let (_, acc_next) = fb.phi(TypeId::I64, &[(body, acc), (slow, acc_slow)]);
                    let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i, c1);
                    fb.jump(hdr);
                    fb.add_phi_incoming(i_phi, latch, i_next);
                    fb.add_phi_incoming(acc_phi, latch, acc_next);

                    // `exit` returns `acc + l` without using `i` directly (like serde_json).
                    fb.switch_to_block(exit);
                    let out = fb.binop(Opcode::Add, InstFlags::NONE, acc, l);
                    fb.ret(&[out]);
                    fb.finish();
                }
                let drv = mb.declare_function("drv", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
                {
                    let mut fb = mb.build_function(drv);
                    let bb0 = fb.create_block();
                    fb.switch_to_block(bb0);
                    let l = fb.param(0);
                    let base = fb.addr_of_data(data_id);
                    let r = fb.call(fid, &[base, l], TypeId::I64, None, None).unwrap();
                    fb.ret(&[r]);
                    fb.finish();
                }
                let module = mb.finish();
                verify_module(&module).unwrap();
                let mut pipe = OptPipeline::empty(cfg.clone());
                pipe.add_function_pass(ScanUnrollPass);
                let after = crate::fuzz::diff_check_pipeline(
                    &module,
                    &pipe,
                    drv,
                    &[InterpValue::i64(len as i64)],
                    InterpConfig::default(),
                )
                .unwrap();
                let f = after.defined_func(fid).unwrap();
                let preds_of_exit = f.blocks[exit_bb.index()].pred_len as usize;
                assert!(
                    preds_of_exit >= 2,
                    "short_clear must bypass scalar_hdr directly into loop_exit (preds={preds_of_exit})"
                );
            }
        }
    }

    #[test]
    fn marks_swar_escape_handler_cold_past_eof_and_oob_guards() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let err_sig = wz_ir::Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust);
        let eof_err = mb.declare_extern("eof_err", err_sig.clone());
        let oob_panic = mb.declare_extern("oob_panic", err_sig.clone());
        let parse_esc = mb.declare_extern("parse_escape", err_sig);
        let fid = mb.declare_function(
            "parse_str_like",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (found_bb, esc_bb, quote_bb, disp_bb);
        {
            let mut fb = mb.build_function(fid);
            let (ptr, len) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let outer_hdr = fb.create_block();
            found_bb = fb.create_block();
            let eof_chk = fb.create_block();
            let eof_bb = fb.create_block();
            let oob_chk = fb.create_block();
            let oob_bb = fb.create_block();
            disp_bb = fb.create_block();
            quote_bb = fb.create_block();
            esc_bb = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c_quote = fb.const_int(TypeId::I8, u128::from(b'"'));
            fb.jump(outer_hdr);

            fb.switch_to_block(outer_hdr);
            let (idx_phi, idx) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let scalar_tail = fb.create_block();
            let take_swar = fb.icmp(ICmpPred::Ult, idx, len);
            fb.branch(take_swar, found_bb, scalar_tail);

            fb.switch_to_block(found_bb);
            fb.jump(eof_chk);

            // Second predecessor (scalar fallback) merges into `eof_chk` so `found_bb`
            // does NOT dominate `eof_chk` (matches `SwarToSimdPass`).
            fb.switch_to_block(scalar_tail);
            fb.jump(eof_chk);

            fb.switch_to_block(eof_chk);
            let at_eof = fb.icmp(ICmpPred::Eq, idx, len);
            fb.branch(at_eof, eof_bb, oob_chk);

            fb.switch_to_block(eof_bb);
            let er = fb.call(eof_err, &[ptr], TypeId::I64, None, None).unwrap();
            fb.ret(&[er]);

            fb.switch_to_block(oob_chk);
            let is_oob = fb.icmp(ICmpPred::Uge, idx, len);
            fb.branch(is_oob, oob_bb, disp_bb);

            fb.switch_to_block(oob_bb);
            let pr = fb.call(oob_panic, &[ptr], TypeId::I64, None, None).unwrap();
            fb.ret(&[pr]);

            fb.switch_to_block(disp_bb);
            let bp = fb.ptr_offset(ptr, idx);
            let ch = fb.load(bp, TypeId::I8, 1);
            let is_q = fb.icmp(ICmpPred::Eq, ch, c_quote);
            fb.branch(is_q, quote_bb, esc_bb);

            fb.switch_to_block(quote_bb);
            fb.ret(&[idx]);

            fb.switch_to_block(esc_bb);
            let next_i = fb.call(parse_esc, &[ptr], TypeId::I64, None, None).unwrap();
            fb.jump(outer_hdr);
            fb.add_phi_incoming(idx_phi, esc_bb, next_i);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let f = m.defined_func_mut(fid).unwrap();
        super::mark_swar_found_escape_cold(f, found_bb);
        assert!(f.blocks[esc_bb.index()].cold, "escape handler block must be marked cold");
        assert!(!f.blocks[quote_bb.index()].cold, "closing-quote hot arm must remain non-cold");
        assert_eq!(f.branch_weight(disp_bb), Some((1000, 1)));
    }

    #[test]
    fn marks_swar_switch_escape_and_ctrl_err_cold_keeping_quote_hot() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let err_sig = wz_ir::Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust);
        let eof_err = mb.declare_extern("eof_err", err_sig.clone());
        let ctrl_err = mb.declare_extern("ctrl_err", err_sig.clone());
        let parse_esc = mb.declare_extern("parse_escape", err_sig);
        let fid = mb.declare_function(
            "parse_str_switch",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (found_bb, esc_bb, quote_bb, err_bb);
        {
            let mut fb = mb.build_function(fid);
            let (ptr, len) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let outer_hdr = fb.create_block();
            found_bb = fb.create_block();
            let eof_chk = fb.create_block();
            let eof_bb = fb.create_block();
            let disp_bb = fb.create_block();
            quote_bb = fb.create_block();
            esc_bb = fb.create_block();
            err_bb = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            fb.jump(outer_hdr);

            fb.switch_to_block(outer_hdr);
            let (idx_phi, idx) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let scalar_tail = fb.create_block();
            let take_swar = fb.icmp(ICmpPred::Ult, idx, len);
            fb.branch(take_swar, found_bb, scalar_tail);

            fb.switch_to_block(found_bb);
            fb.jump(eof_chk);

            // Second predecessor (scalar fallback) merges into `eof_chk` so `found_bb`
            // does NOT dominate `eof_chk` (matches `SwarToSimdPass`).
            fb.switch_to_block(scalar_tail);
            fb.jump(eof_chk);

            fb.switch_to_block(eof_chk);
            let at_eof = fb.icmp(ICmpPred::Eq, idx, len);
            fb.branch(at_eof, eof_bb, disp_bb);

            fb.switch_to_block(eof_bb);
            fb.tail_call(eof_err, &[ptr], None);

            fb.switch_to_block(disp_bb);
            let bp = fb.ptr_offset(ptr, idx);
            let ch = fb.load(bp, TypeId::I8, 1);
            fb.switch(ch, err_bb, vec![(u128::from(b'"'), quote_bb), (u128::from(b'\\'), esc_bb)]);

            fb.switch_to_block(quote_bb);
            fb.ret(&[idx]);

            fb.switch_to_block(esc_bb);
            let next_i = fb.call(parse_esc, &[ptr], TypeId::I64, None, None).unwrap();
            fb.jump(outer_hdr);
            fb.add_phi_incoming(idx_phi, esc_bb, next_i);

            fb.switch_to_block(err_bb);
            let cr = fb.call(ctrl_err, &[ptr], TypeId::I64, None, None).unwrap();
            fb.ret(&[cr]);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let f = m.defined_func_mut(fid).unwrap();
        super::mark_swar_found_escape_cold(f, found_bb);
        assert!(f.blocks[esc_bb.index()].cold, "Switch escape arm must be marked cold");
        assert!(f.blocks[err_bb.index()].cold, "Switch control-char error default must be marked cold");
        assert!(!f.blocks[quote_bb.index()].cold, "Switch closing-quote arm must stay hot");
    }

    #[test]
    fn marks_swar_switch_escape_cold_past_trampoline_eof_guard() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let err_sig = wz_ir::Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust);
        let shared_err = mb.declare_extern("shared_err", err_sig.clone());
        let parse_esc = mb.declare_extern("parse_escape", err_sig);
        let fid = mb.declare_function(
            "parse_str_trampoline_guard",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (found_bb, esc_bb, quote_bb);
        {
            let mut fb = mb.build_function(fid);
            let (ptr, len) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let outer_hdr = fb.create_block();
            found_bb = fb.create_block();
            let eof_chk = fb.create_block();
            let eof_tramp = fb.create_block();
            let err_join = fb.create_block();
            let disp_bb = fb.create_block();
            quote_bb = fb.create_block();
            esc_bb = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            fb.jump(outer_hdr);

            fb.switch_to_block(outer_hdr);
            let (idx_phi, idx) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let scalar_tail = fb.create_block();
            let take_swar = fb.icmp(ICmpPred::Ult, idx, len);
            fb.branch(take_swar, found_bb, scalar_tail);

            fb.switch_to_block(found_bb);
            fb.jump(eof_chk);

            // Second predecessor (scalar fallback) merges into `eof_chk` so `found_bb`
            // does NOT dominate `eof_chk` (matches `SwarToSimdPass`).
            fb.switch_to_block(scalar_tail);
            fb.jump(eof_chk);

            fb.switch_to_block(eof_chk);
            let at_eof = fb.icmp(ICmpPred::Eq, idx, len);
            fb.branch(at_eof, eof_tramp, disp_bb);

            // Call-free non-cold trampoline jumping to shared error cleanup.
            fb.switch_to_block(eof_tramp);
            fb.jump(err_join);

            fb.switch_to_block(err_join);
            let er = fb.call(shared_err, &[ptr], TypeId::I64, None, None).unwrap();
            fb.ret(&[er]);

            fb.switch_to_block(disp_bb);
            let bp = fb.ptr_offset(ptr, idx);
            let ch = fb.load(bp, TypeId::I8, 1);
            fb.switch(ch, err_join, vec![(u128::from(b'"'), quote_bb), (u128::from(b'\\'), esc_bb)]);

            fb.switch_to_block(quote_bb);
            fb.ret(&[idx]);

            fb.switch_to_block(esc_bb);
            let next_i = fb.call(parse_esc, &[ptr], TypeId::I64, None, None).unwrap();
            fb.jump(outer_hdr);
            fb.add_phi_incoming(idx_phi, esc_bb, next_i);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let f = m.defined_func_mut(fid).unwrap();
        super::mark_swar_found_escape_cold(f, found_bb);
        assert!(f.blocks[esc_bb.index()].cold, "escape arm must be marked cold past trampoline guard");
        assert!(!f.blocks[quote_bb.index()].cold, "closing-quote arm must stay hot");
    }

    #[test]
    fn const_rodata_scan_fold_folds_match_free_and_preserves_matching_slices() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        for (bytes, expect_folded) in [
            (b"seatCategoryId".as_slice(), true),
            (b"bad\"quote".as_slice(), false),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let lut_id = mb.add_data("RODATA_LUT", 1, DataSection::Rodata, json_escape_lut());
            let key_id = mb.add_data("RODATA_KEY", 1, DataSection::Rodata, bytes.to_vec());
            let fid = mb.declare_function("fold_key", vec![], vec![TypeId::I64], CallingConv::Rust);
            {
                let mut fb = mb.build_function(fid);
                let (entry, hdr, body, slow, latch, exit) = (
                    fb.create_block(), fb.create_block(), fb.create_block(),
                    fb.create_block(), fb.create_block(), fb.create_block(),
                );
                fb.switch_to_block(entry);
                let base = fb.addr_of_data(key_id);
                let len = fb.const_int(TypeId::I64, bytes.len() as u128);
                let lut = fb.addr_of_data(lut_id);
                let (c0, c1, c0_8) = (
                    fb.const_int(TypeId::I64, 0),
                    fb.const_int(TypeId::I64, 1),
                    fb.const_int(TypeId::I8, 0),
                );
                fb.jump(hdr);
                fb.switch_to_block(hdr);
                let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
                let (acc_phi, acc) = fb.phi(TypeId::I64, &[(entry, c0)]);
                let (p_phi, p_cur) = fb.phi(TypeId::PTR, &[(entry, base)]);
                let (l_phi, l_cur) = fb.phi(TypeId::I64, &[(entry, len)]);
                let cond = fb.icmp(ICmpPred::Ult, i, l_cur);
                fb.branch(cond, body, exit);
                fb.switch_to_block(body);
                let bp = fb.ptr_offset(p_cur, i);
                let b = fb.load(bp, TypeId::I8, 1);
                let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
                let ep = fb.ptr_offset(lut, b64);
                let esc = fb.load(ep, TypeId::I8, 1);
                let is_esc = fb.icmp(ICmpPred::Ne, esc, c0_8);
                fb.branch(is_esc, slow, latch);
                fb.switch_to_block(slow);
                let acc_slow = fb.binop(Opcode::Add, InstFlags::NONE, acc, c1);
                fb.jump(latch);
                fb.switch_to_block(latch);
                let (_, acc_next) = fb.phi(TypeId::I64, &[(body, acc), (slow, acc_slow)]);
                let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i, c1);
                fb.jump(hdr);
                fb.add_phi_incoming(i_phi, latch, i_next);
                fb.add_phi_incoming(acc_phi, latch, acc_next);
                fb.add_phi_incoming(p_phi, latch, p_cur);
                fb.add_phi_incoming(l_phi, latch, l_cur);
                fb.switch_to_block(exit);
                let res = fb.binop(Opcode::Add, InstFlags::NONE, i, acc);
                fb.ret(&[res]);
                fb.finish();
            }
            let module = mb.finish();
            verify_module(&module).unwrap();
            let mut pipe = OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(super::ConstRodataScanFoldPass);
            pipe.add_function_pass(crate::passes::CfgSimplifyPass);
            pipe.add_function_pass(crate::passes::DseAdcePass);
            let after = crate::fuzz::diff_check_pipeline(&module, &pipe, fid, &[], InterpConfig::default()).unwrap();
            let f = after.defined_func(fid).unwrap();
            if expect_folded {
                assert_eq!(f.blocks.len(), 1, "match-free .rodata scan must collapse to 1 block");
            } else {
                assert!(f.blocks.len() > 1, "matching .rodata scan must remain unfolded");
                assert!(f.insts.iter().all(|i| i.op != Opcode::VecMovemask), "must not emit SIMD");
            }
        }
    }
}
