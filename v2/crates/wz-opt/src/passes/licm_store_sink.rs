//! Loop-invariant store sinking for [`LicmPass`](super::licm::LicmPass).
//!
//! Sinks non-volatile loop-invariant stores that are written exclusively in the
//! unique backedge latch (`latch != header`) and never read or aliased anywhere
//! inside an innermost pure/load-only loop (for example `serde_json`'s
//! whitespace-skipping loop, which updates `self.index` at `[de + 0x28]` on
//! every byte without reading it back inside the loop).
//!
//! Soundness:
//! - Only fires on safe `NO_ALIAS` parameters (`param_safe`) or `NoEscape` stack
//!   slots so no aliasing load/store can observe the deferred write inside the loop.
//! - On exits leaving from `latch` (after the store ran), the final value is
//!   written unconditionally once on the split exit edge.
//! - On exits leaving from any other loop block (e.g. `header`, where 0 backedges
//!   may have executed), a loop-carried `dirty: i1` `Phi` guards the exit writeback
//!   so zero-iteration exits perform zero memory writes (never introducing a data
//!   race on read-only paths).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, FuncId, Function, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags, ValueId,
};

use crate::analysis::alias::{
    PtrDecomp, alias_decomposed_with_param_safe, compute_noalias_param_safe_in_blocks,
    decompose_ptr, ptr_base_noescape_slot, ptr_base_param, ptr_base_safe_noalias_param,
};
use crate::analysis::{AliasResult, CfgInfo, DomTree, EscapeKind, FnEffectSummary, LoopInfo};

use super::licm::{is_ptr_loop_invariant, materialize_split_preheader};
use super::util::{
    insert_const_int_before, rename_phi_pred, replace_terminator_target,
    replace_use_in_inst, unlink_inst_clean,
};

const MAX_STORE_SINK_BLOCKS: usize = 16;

/// Attempts to sink a single loop-invariant store out of an innermost single-latch
/// pure/load-only loop to its exit edges.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_sink_loop_invariant_store(
    func: &mut Function,
    module: Option<&Module>,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    orig_ph: Option<(BlockId, InstId)>,
    split_branch: Option<(BlockId, InstId)>,
    loop_blocks: &FxHashSet<BlockId>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    ptr_bytes: u32,
) -> bool {
    if !lp.children.is_empty() || lp.blocks.len() > MAX_STORE_SINK_BLOCKS {
        return false;
    }
    let [latch] = *lp.latches.as_slice() else {
        return false;
    };
    if latch == lp.header {
        return false;
    }
    if orig_ph.is_none() && split_branch.is_none() {
        return false;
    }

    // Require every loop block to contain only pure instructions, non-volatile loads,
    // and non-volatile stores (no calls, invokes, asm, atomics, traps, divs, EH pads).
    let mut stores: Vec<(BlockId, InstId, ValueId, ValueId, TypeId, u64, u32)> = Vec::new();
    let mut loads: Vec<(ValueId, u64)> = Vec::new();
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op.is_eh_pad() {
                return false;
            }
            match inst.op {
                Opcode::Store => {
                    if inst.flags.contains(InstFlags::VOLATILE) || stores.len() >= 4 {
                        return false;
                    }
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() < 3 {
                        return false;
                    }
                    let ptr = ValueId::new(ops[0]);
                    let val = ValueId::new(ops[1]);
                    let align = ops[2].max(1);
                    let Some(ty) = func.value_type(val) else {
                        return false;
                    };
                    if ty.is_token() || ty.is_pair() {
                        return false;
                    }
                    let Some(sz) = ty.byte_size(ptr_bytes) else {
                        return false;
                    };
                    stores.push((bb, iid, ptr, val, ty, u64::from(sz), align));
                }
                Opcode::Load => {
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        return false;
                    }
                    let ops = func.inst_raw_operands(&inst);
                    if ops.is_empty() || !inst.result.is_valid() {
                        return false;
                    }
                    let ptr = ValueId::new(ops[0]);
                    let Some(ty) = func.value_type(inst.result) else {
                        return false;
                    };
                    let Some(sz) = ty.byte_size(ptr_bytes) else {
                        return false;
                    };
                    loads.push((ptr, u64::from(sz)));
                }
                Opcode::Call
                | Opcode::IndirectCall
                | Opcode::TailCall
                | Opcode::Invoke
                | Opcode::InlineAsm
                | Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicLoad
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                | Opcode::Fence
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore
                | Opcode::UDiv
                | Opcode::SDiv
                | Opcode::URem
                | Opcode::SRem
                | Opcode::FPToSI
                | Opcode::FPToUI
                | Opcode::Trap
                | Opcode::Unreachable
                | Opcode::Resume
                | Opcode::CatchSwitch
                | Opcode::CatchRet
                | Opcode::CleanupRet
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd => return false,
                _ => {}
            }
        }
    }
    if stores.is_empty() {
        return false;
    }

    // Collect distinct exit edges `(ex_src, ex_dst)` and reject blocks that target the
    // same `ex_dst` twice (would need multi-arm terminator rewriting) or EH exit targets.
    let mut exit_edges: Vec<(BlockId, BlockId)> = Vec::new();
    for &bb in &lp.blocks {
        let last = func.blocks[bb.index()].last_inst;
        if last.is_invalid() {
            return false;
        }
        let term = func.insts[last.index()];
        if !matches!(term.op, Opcode::Jump | Opcode::Branch | Opcode::Switch) {
            return false;
        }
        let mut seen_out: FxHashSet<BlockId> = FxHashSet::default();
        for succ in func.terminator_succs(&term) {
            if !loop_blocks.contains(&succ) {
                if !seen_out.insert(succ) {
                    return false;
                }
                let first = func.blocks[succ.index()].first_inst;
                if first.is_valid() {
                    let fop = func.insts[first.index()].op;
                    if fop.is_eh_pad() || fop == Opcode::CatchSwitch {
                        return false;
                    }
                }
                exit_edges.push((bb, succ));
            }
        }
    }
    if exit_edges.is_empty() {
        return false;
    }
    // Reject irreducible cycles where `latch` can jump to another in-loop block
    // without going through `lp.header` (every latch successor must be `lp.header` or an exit).
    let latch_term = func.insts[func.blocks[latch.index()].last_inst.index()];
    if func
        .terminator_succs(&latch_term)
        .into_iter()
        .any(|s| s != lp.header && loop_blocks.contains(&s))
    {
        return false;
    }

    let mut decomp_cache: FxHashMap<ValueId, PtrDecomp> = FxHashMap::default();
    let mut loop_param_safe_cache: Option<Vec<bool>> = None;
    let mut chosen: Option<(InstId, ValueId, ValueId, TypeId, u64, u32, PtrDecomp)> = None;
    let mut chosen_param_safe_local = false;
    for (idx, &(sbb, siid, sptr, sval, sty, ssz, salign)) in stores.iter().enumerate() {
        if sbb != latch {
            continue;
        }
        if !is_ptr_loop_invariant(func, sptr, loop_blocks) {
            continue;
        }
        let mut used_local_ps = false;
        let eff_param_safe: &[bool] =
            if ptr_base_safe_noalias_param(func, param_safe, sptr).is_some()
                || ptr_base_noescape_slot(func, escapes, sptr).is_some()
            {
                param_safe
            } else if ptr_base_param(func, sptr).is_some() {
                let lps = loop_param_safe_cache.get_or_insert_with(|| {
                    compute_loop_local_noalias_param_safe(func, cfg_info, lp, effects)
                });
                if ptr_base_safe_noalias_param(func, lps, sptr).is_none() {
                    continue;
                }
                used_local_ps = true;
                lps.as_slice()
            } else {
                continue;
            };
        let d_st = decomp_cache
            .entry(sptr)
            .or_insert_with(|| decompose_ptr(func, module, sptr))
            .clone();

        // Must not alias any other store in the loop.
        let disjoint_stores = stores.iter().enumerate().all(|(j, &(_, _, optr, _, _, osz, _))| {
            if j == idx {
                return true;
            }
            let d_o = decomp_cache
                .entry(optr)
                .or_insert_with(|| decompose_ptr(func, module, optr));
            alias_decomposed_with_param_safe(func, escapes, eff_param_safe, &d_st, ssz, d_o, osz)
                == AliasResult::NoAlias
        });
        if !disjoint_stores {
            continue;
        }

        // Must not alias any load in the loop.
        let disjoint_loads = loads.iter().all(|&(lptr, lsz)| {
            let d_l = decomp_cache
                .entry(lptr)
                .or_insert_with(|| decompose_ptr(func, module, lptr));
            alias_decomposed_with_param_safe(func, escapes, eff_param_safe, &d_st, ssz, d_l, lsz)
                == AliasResult::NoAlias
        });
        if !disjoint_loads {
            continue;
        }

        // Confirm `latch` has only one backedge into `lp.header` (so header Phi has 2 preds).
        let hdr_preds = cfg_info.preds(lp.header);
        if hdr_preds.len() != 2 || !hdr_preds.contains(&latch) {
            continue;
        }

        chosen_param_safe_local = used_local_ps;
        chosen = Some((siid, sptr, sval, sty, ssz, salign, d_st));
        break;
    }

    let Some((store_iid, sptr, sval, sty, ssz, salign, d_st)) = chosen else {
        return false;
    };

    // Check whether a dominating preheader store already wrote `sptr` (e.g. `discard()`
    // storing `self.index + 1` right before a digit/whitespace scan loop). When found,
    // `sptr` is already known-writable with known initial value `init_val`, so we can
    // omit the loop-carried `dirty` flag and write back `val_phi` unconditionally on
    // every exit (letting GVN coalesce `val_phi` with the induction variable).
    let init_scan_bb = orig_ph
        .map(|(b, _)| b)
        .unwrap_or_else(|| split_branch.unwrap().0);
    let eff_ps_for_init: &[bool] = if chosen_param_safe_local {
        loop_param_safe_cache.as_deref().unwrap_or(param_safe)
    } else {
        param_safe
    };
    let preheader_init = find_preheader_init_store(
        func,
        module,
        cfg_info,
        init_scan_bb,
        loop_blocks,
        sptr,
        sty,
        ssz,
        &d_st,
        escapes,
        eff_ps_for_init,
        ptr_bytes,
    );

    // Materialize a dedicated preheader if the loop entered through a `Branch`.
    let (ph, ph_term) = match orig_ph {
        Some(pair) => pair,
        None => {
            let (outside_pred, branch_iid) = split_branch.unwrap();
            let new_ph = materialize_split_preheader(func, outside_pred, branch_iid, lp.header);
            (new_ph, func.blocks[new_ph.index()].last_inst)
        }
    };

    let (dirty_phi, val_phi) = if let Some(init_val) = preheader_init {
        let existing = func
            .block_insts(lp.header)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .find_map(|iid| {
                let inst = &func.insts[iid.index()];
                if func.value_type(inst.result) != Some(sty) {
                    return None;
                }
                let inc = func.phi_incomings(inst);
                (inc.len() == 2
                    && inc.contains(&(ph, init_val))
                    && inc.contains(&(latch, sval)))
                .then_some(inst.result)
            });
        let vp = existing
            .unwrap_or_else(|| emit_phi_at_top(func, lp.header, sty, &[(ph, init_val), (latch, sval)]));
        (None, vp)
    } else {
        let false_c = insert_const_int_before(func, ph_term, TypeId::I1, 0);
        let true_c = insert_const_int_before(func, ph_term, TypeId::I1, 1);
        let zero_val = insert_const_zero_before(func, ph_term, sty);
        let dp = emit_phi_at_top(func, lp.header, TypeId::I1, &[(ph, false_c), (latch, true_c)]);
        let vp = emit_phi_at_top(func, lp.header, sty, &[(ph, zero_val), (latch, sval)]);
        (Some(dp), vp)
    };

    // Remove the in-loop store.
    unlink_inst_clean(func, store_iid);

    // Emit exit writebacks on every exiting edge.
    for (ex_src, ex_dst) in exit_edges {
        let region = func.blocks[ex_dst.index()].region;
        let cold = func.blocks[ex_dst.index()].cold;
        if let Some(dirty_phi) = dirty_phi
            && ex_src != latch
        {
            let chk_bb = func.create_block();
            let wb_bb = func.create_block();
            func.blocks[chk_bb.index()].region = region;
            func.blocks[chk_bb.index()].cold = cold;
            func.blocks[wb_bb.index()].region = region;
            func.blocks[wb_bb.index()].cold = cold;

            let (b_start, b_len) =
                func.push_operands(&[dirty_phi.raw(), wb_bb.raw(), ex_dst.raw()]);
            func.append_inst(
                chk_bb,
                Inst {
                    op: Opcode::Branch,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: b_start,
                    ops_len: b_len,
                    aux: 0,
                },
            );
            append_store_and_jump(func, wb_bb, sptr, val_phi, salign, ex_dst);
            replace_terminator_target(func, ex_src, ex_dst, chk_bb);
            split_phi_pred_into_two(func, ex_dst, ex_src, chk_bb, wb_bb);
        } else {
            let wb_val = if ex_src == latch { sval } else { val_phi };
            let wb_bb = func.create_block();
            func.blocks[wb_bb.index()].region = region;
            func.blocks[wb_bb.index()].cold = cold;
            append_store_and_jump(func, wb_bb, sptr, wb_val, salign, ex_dst);
            replace_terminator_target(func, ex_src, ex_dst, wb_bb);
            rename_phi_pred(func, ex_dst, ex_src, wb_bb);
        }
    }

    true
}

#[allow(clippy::too_many_arguments)]
fn find_preheader_init_store(
    func: &Function,
    module: Option<&Module>,
    cfg_info: &CfgInfo,
    start_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
    sptr: ValueId,
    sty: TypeId,
    ssz: u64,
    d_st: &PtrDecomp,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    ptr_bytes: u32,
) -> Option<ValueId> {
    let mut cur_bb = start_bb;
    for _ in 0..4 {
        if loop_blocks.contains(&cur_bb) {
            return None;
        }
        let mut cur = func.blocks[cur_bb.index()].last_inst;
        while cur.is_valid() {
            let inst = func.insts[cur.index()];
            match inst.op {
                Opcode::Store => {
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        return None;
                    }
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() < 2 {
                        return None;
                    }
                    let ptr = ValueId::new(ops[0]);
                    let val = ValueId::new(ops[1]);
                    let d_cur = decompose_ptr(func, module, ptr);
                    if (ptr == sptr
                        || (d_cur.exact_terms
                            && d_st.exact_terms
                            && d_cur.base == d_st.base
                            && d_cur.const_off == d_st.const_off
                            && d_cur.terms == d_st.terms))
                        && func.value_type(val) == Some(sty)
                    {
                        return Some(val);
                    }
                    let osz = func
                        .value_type(val)
                        .and_then(|t| t.byte_size(ptr_bytes))
                        .map(u64::from)?;
                    if alias_decomposed_with_param_safe(
                        func, escapes, param_safe, d_st, ssz, &d_cur, osz,
                    ) != AliasResult::NoAlias
                    {
                        return None;
                    }
                }
                Opcode::Call
                | Opcode::IndirectCall
                | Opcode::TailCall
                | Opcode::Invoke
                | Opcode::InlineAsm
                | Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                | Opcode::Fence
                | Opcode::VecMaskedStore => return None,
                _ => {}
            }
            cur = func.inst_links[cur.index()].prev;
        }
        let preds = cfg_info.preds(cur_bb);
        if preds.len() != 1 || preds[0] == cur_bb {
            break;
        }
        cur_bb = preds[0];
    }
    None
}

/// Computes `NO_ALIAS` parameter safety scanning only blocks that can reach `lp.header`
/// (plus all blocks of `lp`), so post-loop captures such as trailing `parse_number(self)`
/// or cold `error(self)` calls do not prevent sinking loop-invariant stores.
fn compute_loop_local_noalias_param_safe(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> Vec<bool> {
    let n_blocks = func.blocks.len();
    let mut seen = vec![false; n_blocks];
    let mut work: Vec<BlockId> = Vec::with_capacity(lp.blocks.len() + 8);
    if lp.header.index() < n_blocks {
        seen[lp.header.index()] = true;
        work.push(lp.header);
    }
    for &b in &lp.blocks {
        if b.index() < n_blocks && !seen[b.index()] {
            seen[b.index()] = true;
            work.push(b);
        }
    }
    let mut idx = 0;
    while idx < work.len() {
        let cur = work[idx];
        idx += 1;
        for &p in cfg_info.preds(cur) {
            if p.index() < n_blocks && cfg_info.is_reachable(p) && !seen[p.index()] {
                seen[p.index()] = true;
                work.push(p);
            }
        }
    }
    compute_noalias_param_safe_in_blocks(func, &work, effects)
}

fn insert_const_zero_before(func: &mut Function, before: InstId, ty: TypeId) -> ValueId {
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, ValueFlags::CONST);
    let iid = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ConstZero,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn emit_phi_at_top(
    func: &mut Function,
    bb: BlockId,
    ty: TypeId,
    incomings: &[(BlockId, ValueId)],
) -> ValueId {
    let mut words = Vec::with_capacity(incomings.len() * 2);
    for &(pred, val) in incomings {
        words.push(pred.raw());
        words.push(val.raw());
    }
    let (ops_start, ops_len) = func.push_operands(&words);
    let est_iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(est_iid.raw(), ty, ValueFlags::NONE);
    let phi = Inst {
        op: Opcode::Phi,
        flags: InstFlags::NONE,
        result: vid,
        ops_start,
        ops_len,
        aux: 0,
    };
    let first = func.blocks[bb.index()].first_inst;
    let actual_iid = if first.is_valid() {
        func.insert_inst_before(first, phi)
    } else {
        func.append_inst(bb, phi)
    };
    func.values[vid.index()].def = actual_iid.raw();
    vid
}

fn append_store_and_jump(
    func: &mut Function,
    bb: BlockId,
    ptr: ValueId,
    val: ValueId,
    align: u32,
    dst: BlockId,
) {
    let (s_start, s_len) = func.push_operands(&[ptr.raw(), val.raw(), align]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: s_start,
            ops_len: s_len,
            aux: 0,
        },
    );
    let (j_start, j_len) = func.push_operands(&[dst.raw()]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: j_start,
            ops_len: j_len,
            aux: 0,
        },
    );
}

fn split_phi_pred_into_two(
    func: &mut Function,
    bb: BlockId,
    old_pred: BlockId,
    new_pred_a: BlockId,
    new_pred_b: BlockId,
) {
    let mut cur = func.blocks[bb.index()].first_inst;
    while cur.is_valid() {
        if func.insts[cur.index()].op != Opcode::Phi {
            break;
        }
        let ops = func.inst_raw_operands(&func.insts[cur.index()]).to_vec();
        let mut new_ops = Vec::with_capacity(ops.len() + 2);
        let mut i = 0;
        while i + 1 < ops.len() {
            if BlockId::new(ops[i]) == old_pred {
                new_ops.push(new_pred_a.raw());
                new_ops.push(ops[i + 1]);
                new_ops.push(new_pred_b.raw());
                new_ops.push(ops[i + 1]);
            } else {
                new_ops.push(ops[i]);
                new_ops.push(ops[i + 1]);
            }
            i += 2;
        }
        let (os, ol) = func.push_operands(&new_ops);
        func.insts[cur.index()].ops_start = os;
        func.insts[cur.index()].ops_len = ol;
        cur = func.inst_links[cur.index()].next;
    }
}

/// Zero-allocation check whether `val` is used by any non-`Load` instruction inside `loop_blocks`.
pub(super) fn has_non_load_use_in_loop(
    func: &Function,
    loop_blocks: &[BlockId],
    val: ValueId,
) -> bool {
    for &b in loop_blocks {
        for iid in func.block_insts(b) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Load {
                continue;
            }
            let mut found = false;
            crate::passes::util::for_each_inst_value_use(func, inst, |v| {
                if v == val {
                    found = true;
                }
            });
            if found {
                return true;
            }
        }
    }
    false
}

/// Constantizes outside-loop uses of a loop-header exiting `Branch(cond, t_bb, f_bb)`
/// `i1` condition when every predecessor of the post-exit merge block comes exclusively
/// from loop exit edges along which `cond` is provably `0` or `1` (e.g. `parse_decimal`
/// checking whether the loop exited via EOF vs non-digit, eliminating `cset` inside the loop).
pub(super) fn try_constantize_loop_exit_conds(
    func: &mut Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    loop_blocks: &FxHashSet<BlockId>,
) -> bool {
    let hdr = lp.header;
    let hdr_term = func.blocks[hdr.index()].last_inst;
    if !hdr_term.is_valid() {
        return false;
    }
    let term = func.insts[hdr_term.index()];
    if term.op != Opcode::Branch {
        return false;
    }
    let ops = func.inst_raw_operands(&term);
    if ops.len() < 3 {
        return false;
    }
    let (cond, t_bb, f_bb) = (
        ValueId::new(ops[0]),
        BlockId::new(ops[1]),
        BlockId::new(ops[2]),
    );
    if t_bb == f_bb || func.value_type(cond) != Some(TypeId::I1) {
        return false;
    }
    let Some(cmeta) = func.value_meta(cond) else {
        return false;
    };
    if cmeta.flags.contains(ValueFlags::IS_PARAM)
        || cmeta.flags.contains(ValueFlags::CONST)
    {
        return false;
    }
    let cdef = InstId::new(cmeta.def);
    if !cdef.is_valid() || func.inst_links[cdef.index()].block != hdr {
        return false;
    }

    let (out_bb, out_val, in_val) = match (loop_blocks.contains(&t_bb), loop_blocks.contains(&f_bb))
    {
        (true, false) => (f_bb, false, true),
        (false, true) => (t_bb, true, false),
        _ => return false,
    };

    // Verify `cond` has NO in-loop uses other than `hdr_term`, and collect outside uses.
    let mut outside_uses: Vec<(BlockId, InstId)> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            if iid == hdr_term {
                continue;
            }
            let mut uses_cond = false;
            crate::passes::util::for_each_inst_value_use(func, &func.insts[iid.index()], |v| {
                if v == cond {
                    uses_cond = true;
                }
            });
            if uses_cond {
                if loop_blocks.contains(&bb) {
                    return false;
                }
                outside_uses.push((bb, iid));
            }
        }
    }
    if outside_uses.is_empty() {
        return false;
    }

    // Nearest common dominator of all outside-loop use blocks.
    let mut merge_bb = outside_uses[0].0;
    for &(ub, _) in &outside_uses[1..] {
        while !dom.dominates(merge_bb, ub) {
            let Some(idom) = dom.idom(merge_bb) else {
                return false;
            };
            merge_bb = idom;
        }
    }
    // Walk up single-predecessor non-loop chains (e.g. `bb12` after `cbz count` ->
    // `bb8` post-exit merge) so we place the constant exit Phi at the actual merge block.
    for _ in 0..4 {
        let ps = cfg_info.preds(merge_bb);
        if ps.len() == 1 && !loop_blocks.contains(&ps[0]) {
            let p = ps[0];
            if outside_uses.iter().all(|&(ub, _)| dom.dominates(p, ub)) {
                merge_bb = p;
                continue;
            }
        }
        break;
    }
    if loop_blocks.contains(&merge_bb) {
        return false;
    }
    // Reject if a `Phi` directly inside `merge_bb` consumes `cond` (would evaluate before our Phi).
    if outside_uses
        .iter()
        .any(|&(ub, iid)| ub == merge_bb && func.insts[iid.index()].op == Opcode::Phi)
    {
        return false;
    }

    let preds = cfg_info.preds(merge_bb);
    if preds.is_empty() {
        return false;
    }

    let resolve_pred_val = |start: BlockId| -> Option<bool> {
        if loop_blocks.contains(&start) {
            return if start == hdr {
                (merge_bb == out_bb).then_some(out_val)
            } else {
                Some(in_val)
            };
        }
        // Trace back up to 2 single-predecessor non-loop bridge blocks (e.g. store-sink `wb_bb`).
        let mut cur = start;
        for _ in 0..2 {
            let ps = cfg_info.preds(cur);
            if ps.len() != 1 {
                return None;
            }
            let p = ps[0];
            if loop_blocks.contains(&p) {
                return if p == hdr {
                    (cur == out_bb).then_some(out_val)
                } else {
                    Some(in_val)
                };
            }
            cur = p;
        }
        None
    };

    let mut pred_vals: Vec<(BlockId, bool)> = Vec::with_capacity(preds.len());
    for &p in preds {
        let Some(v) = resolve_pred_val(p) else {
            return false;
        };
        pred_vals.push((p, v));
    }

    // Materialize `i1` constants in `bb0` (which dominates `merge_bb` and all predecessors).
    let entry_term = func.blocks[0].last_inst;
    if !entry_term.is_valid() {
        return false;
    }
    let all_same = pred_vals.iter().all(|&(_, v)| v == pred_vals[0].1);
    let replacement = if all_same {
        insert_const_int_before(func, entry_term, TypeId::I1, u128::from(pred_vals[0].1))
    } else {
        let c_false = insert_const_int_before(func, entry_term, TypeId::I1, 0);
        let c_true = insert_const_int_before(func, entry_term, TypeId::I1, 1);
        let incomings: Vec<(BlockId, ValueId)> = pred_vals
            .into_iter()
            .map(|(p, v)| (p, if v { c_true } else { c_false }))
            .collect();
        emit_phi_at_top(func, merge_bb, TypeId::I1, &incomings)
    };

    for &(_, iid) in &outside_uses {
        replace_use_in_inst(func, iid, cond, replacement);
    }

    true
}

#[cfg(test)]
mod tests {
    use super::super::licm::LicmPass;
    use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};
    use wz_ir::{ICmpPred, ModuleBuilder, Opcode, TypeId, ValueFlags, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn sinks_whitespace_loop_index_store_to_exits_with_dirty_guard() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "ws_store_sink",
            vec![TypeId::PTR],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        let hdr;
        let body;
        {
            let mut fb = mb.build_function(fid);
            let de = fb.param(0);
            fb.add_value_flags(de, ValueFlags::NO_ALIAS);
            let entry = fb.create_block();
            hdr = fb.create_block();
            body = fb.create_block();
            let exit_ws = fb.create_block();
            let exit_eof = fb.create_block();

            fb.switch_to_block(entry);
            let c24 = fb.const_int(TypeId::I64, 24);
            let c32 = fb.const_int(TypeId::I64, 32);
            let c40 = fb.const_int(TypeId::I64, 40);
            let p_ptr = fb.ptr_offset(de, c24);
            let p_len = fb.ptr_offset(de, c32);
            let p_idx = fb.ptr_offset(de, c40);
            let slice_ptr = fb.load(p_ptr, TypeId::PTR, 8);
            let slice_len = fb.load(p_len, TypeId::I64, 8);
            let idx0 = fb.load(p_idx, TypeId::I64, 8);
            let go = fb.icmp(ICmpPred::Ult, idx0, slice_len);
            fb.branch(go, hdr, exit_eof);

            fb.switch_to_block(hdr);
            let (idx_iid, idx_phi) = fb.phi(TypeId::I64, &[(entry, idx0)]);
            let ch_p = fb.ptr_offset(slice_ptr, idx_phi);
            let ch = fb.load(ch_p, TypeId::I8, 1);
            let sp = fb.const_int(TypeId::I8, 32);
            let is_ws = fb.icmp(ICmpPred::Eq, ch, sp);
            fb.branch(is_ws, body, exit_ws);

            fb.switch_to_block(body);
            let c1 = fb.const_int(TypeId::I64, 1);
            let idx1 = fb.add(idx_phi, c1);
            fb.store(p_idx, idx1, 8);
            let cont = fb.icmp(ICmpPred::Ult, idx1, slice_len);
            fb.add_phi_incoming(idx_iid, body, idx1);
            fb.branch(cont, hdr, exit_eof);

            fb.switch_to_block(exit_ws);
            fb.ret(&[ch]);

            fb.switch_to_block(exit_eof);
            let z = fb.const_int(TypeId::I8, 0);
            fb.ret(&[z]);
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        LicmPass.run(&mut func, Some(&m), &cfg, &mut cache).unwrap();
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).expect("IR must verify");

        let f = m.defined_func(fid).unwrap();
        let in_loop_stores = [hdr, body]
            .into_iter()
            .flat_map(|b| f.block_insts(b))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
            .count();
        assert_eq!(in_loop_stores, 0, "index store must be sunk out of the whitespace loop");
    }

    #[test]
    fn sinks_index_store_when_noalias_param_only_captured_after_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let tail_ext = mb.declare_extern(
            "parse_number_ext",
            wz_ir::Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "parse_int_store_sink",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let hdr;
        let body;
        {
            let mut fb = mb.build_function(fid);
            let de = fb.param(0);
            fb.add_value_flags(de, ValueFlags::NO_ALIAS);
            let entry = fb.create_block();
            hdr = fb.create_block();
            body = fb.create_block();
            let exit_done = fb.create_block();

            fb.switch_to_block(entry);
            let c24 = fb.const_int(TypeId::I64, 24);
            let c32 = fb.const_int(TypeId::I64, 32);
            let c40 = fb.const_int(TypeId::I64, 40);
            let p_ptr = fb.ptr_offset(de, c24);
            let p_len = fb.ptr_offset(de, c32);
            let p_idx = fb.ptr_offset(de, c40);
            let slice_ptr = fb.load(p_ptr, TypeId::PTR, 8);
            let slice_len = fb.load(p_len, TypeId::I64, 8);
            let idx0 = fb.load(p_idx, TypeId::I64, 8);
            let acc0 = fb.const_int(TypeId::I64, 0);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (idx_iid, idx_phi) = fb.phi(TypeId::I64, &[(entry, idx0)]);
            let (acc_iid, acc_phi) = fb.phi(TypeId::I64, &[(entry, acc0)]);
            let in_bounds = fb.icmp(ICmpPred::Ult, idx_phi, slice_len);
            fb.branch(in_bounds, body, exit_done);

            fb.switch_to_block(body);
            let ch_p = fb.ptr_offset(slice_ptr, idx_phi);
            let ch = fb.load(ch_p, TypeId::I8, 1);
            let ch64 = fb.cast(Opcode::ZExt, ch, TypeId::I64);
            let acc1 = fb.add(acc_phi, ch64);
            let c1 = fb.const_int(TypeId::I64, 1);
            let idx1 = fb.add(idx_phi, c1);
            fb.store(p_idx, idx1, 8);
            fb.add_phi_incoming(idx_iid, body, idx1);
            fb.add_phi_incoming(acc_iid, body, acc1);
            let c9 = fb.const_int(TypeId::I8, 9);
            let is_dig = fb.icmp(ICmpPred::Ule, ch, c9);
            fb.branch(is_dig, hdr, exit_done);

            fb.switch_to_block(exit_done);
            let (_, final_acc) = fb.phi(TypeId::I64, &[(hdr, acc_phi), (body, acc1)]);
            // Captures `de` ONLY after loop exits — must NOT block sinking the in-loop store!
            let r = fb
                .call(tail_ext, &[de, final_acc], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[r]);
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        LicmPass.run(&mut func, Some(&m), &cfg, &mut cache).unwrap();
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).expect("IR must verify");

        let f = m.defined_func(fid).unwrap();
        let in_loop_stores = [hdr, body]
            .into_iter()
            .flat_map(|b| f.block_insts(b))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
            .count();
        assert_eq!(
            in_loop_stores, 0,
            "post-loop capture of NO_ALIAS param must not block loop-local store sinking"
        );
    }

    #[test]
    fn sinks_store_unconditionally_without_dirty_guard_when_preheader_stores_ptr() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "parse_dec_no_dirty_guard",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let hdr;
        let body;
        {
            let mut fb = mb.build_function(fid);
            let de = fb.param(0);
            fb.add_value_flags(de, ValueFlags::NO_ALIAS);
            let entry = fb.create_block();
            hdr = fb.create_block();
            body = fb.create_block();
            let exit_done = fb.create_block();

            fb.switch_to_block(entry);
            let c24 = fb.const_int(TypeId::I64, 24);
            let c32 = fb.const_int(TypeId::I64, 32);
            let c40 = fb.const_int(TypeId::I64, 40);
            let c1 = fb.const_int(TypeId::I64, 1);
            let p_ptr = fb.ptr_offset(de, c24);
            let p_len = fb.ptr_offset(de, c32);
            let p_idx = fb.ptr_offset(de, c40);
            let slice_ptr = fb.load(p_ptr, TypeId::PTR, 8);
            let slice_len = fb.load(p_len, TypeId::I64, 8);
            let idx0 = fb.load(p_idx, TypeId::I64, 8);
            let idx_start = fb.add(idx0, c1);
            // Preheader store (like `StrRead::discard` before `parse_decimal` loop):
            fb.store(p_idx, idx_start, 8);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (idx_iid, idx_phi) = fb.phi(TypeId::I64, &[(entry, idx_start)]);
            let in_bounds = fb.icmp(ICmpPred::Ult, idx_phi, slice_len);
            fb.branch(in_bounds, body, exit_done);

            fb.switch_to_block(body);
            let ch_p = fb.ptr_offset(slice_ptr, idx_phi);
            let ch = fb.load(ch_p, TypeId::I8, 1);
            let idx1 = fb.add(idx_phi, c1);
            fb.store(p_idx, idx1, 8);
            fb.add_phi_incoming(idx_iid, body, idx1);
            let c9 = fb.const_int(TypeId::I8, 9);
            let is_dig = fb.icmp(ICmpPred::Ule, ch, c9);
            fb.branch(is_dig, hdr, exit_done);

            fb.switch_to_block(exit_done);
            let (_, res) = fb.phi(TypeId::I64, &[(hdr, idx_phi), (body, idx1)]);
            fb.ret(&[res]);
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        LicmPass.run(&mut func, Some(&m), &cfg, &mut cache).unwrap();
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).expect("IR must verify");

        let f = m.defined_func(fid).unwrap();
        let hdr_i1_phis = f
            .block_insts(hdr)
            .filter(|&iid| {
                f.insts[iid.index()].op == Opcode::Phi
                    && f.value_type(f.insts[iid.index()].result) == Some(TypeId::I1)
            })
            .count();
        assert_eq!(hdr_i1_phis, 0, "preheader store eliminates dirty i1 phi");
    }

    #[test]
    fn constantizes_loop_header_exit_cond_used_after_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "parse_dec_exit_cond",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let hdr;
        let merge;
        {
            let mut fb = mb.build_function(fid);
            let buf = fb.param(0);
            let len = fb.param(1);
            let entry = fb.create_block();
            hdr = fb.create_block();
            let body = fb.create_block();
            let step = fb.create_block();
            merge = fb.create_block();
            let ret_non_dig = fb.create_block();
            let ret_eof = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c9 = fb.const_int(TypeId::I8, 9);
            let c100 = fb.const_int(TypeId::I64, 100);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (idx_p, idx) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let in_bounds = fb.icmp(ICmpPred::Ult, idx, len);
            fb.branch(in_bounds, body, merge);

            fb.switch_to_block(body);
            let p = fb.ptr_offset(buf, idx);
            let b = fb.load(p, TypeId::I8, 1);
            let is_dig = fb.icmp(ICmpPred::Ule, b, c9);
            fb.branch(is_dig, step, merge);

            fb.switch_to_block(step);
            let next_idx = fb.add(idx, c1);
            fb.add_phi_incoming(idx_p, step, next_idx);
            fb.jump(hdr);

            fb.switch_to_block(merge);
            // Outside-loop use of header branch condition `in_bounds`!
            fb.branch(in_bounds, ret_non_dig, ret_eof);

            fb.switch_to_block(ret_non_dig);
            let r1 = fb.add(idx, c100);
            fb.ret(&[r1]);

            fb.switch_to_block(ret_eof);
            fb.ret(&[idx]);
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = opt.defined_func(fid).unwrap().clone();
        LicmPass.run(&mut func, Some(&opt), &cfg, &mut cache).unwrap();
        *opt.defined_func_mut(fid).unwrap() = func;
        verify_module(&opt).unwrap();

        // Confirm header `in_bounds` is no longer referenced in `merge`.
        let f = opt.defined_func(fid).unwrap();
        let hdr_term = f.insts[f.blocks[hdr.index()].last_inst.index()];
        let in_bounds = wz_ir::ValueId::new(f.inst_raw_operands(&hdr_term)[0]);
        let merge_term = f.insts[f.blocks[merge.index()].last_inst.index()];
        assert_ne!(
            wz_ir::ValueId::new(f.inst_raw_operands(&merge_term)[0]),
            in_bounds,
            "header exit condition must be replaced by a constant exit Phi in merge block"
        );
    }
}
