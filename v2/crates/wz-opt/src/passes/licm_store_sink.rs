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
use wz_ir::{BlockId, Function, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags, ValueId};

use crate::analysis::alias::{
    PtrDecomp, alias_decomposed_with_param_safe, decompose_ptr, ptr_base_noescape_slot,
    ptr_base_safe_noalias_param,
};
use crate::analysis::{AliasResult, CfgInfo, EscapeKind, LoopInfo};

use super::licm::{is_ptr_loop_invariant, materialize_split_preheader};
use super::util::{
    insert_const_int_before, rename_phi_pred, replace_terminator_target, unlink_inst_clean,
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
    let mut chosen: Option<(InstId, ValueId, ValueId, TypeId, u32)> = None;
    for (idx, &(sbb, siid, sptr, sval, sty, ssz, salign)) in stores.iter().enumerate() {
        if sbb != latch {
            continue;
        }
        if !is_ptr_loop_invariant(func, sptr, loop_blocks) {
            continue;
        }
        let safe_base = ptr_base_safe_noalias_param(func, param_safe, sptr).is_some()
            || ptr_base_noescape_slot(func, escapes, sptr).is_some();
        if !safe_base {
            continue;
        }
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
            alias_decomposed_with_param_safe(func, escapes, param_safe, &d_st, ssz, d_o, osz)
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
            alias_decomposed_with_param_safe(func, escapes, param_safe, &d_st, ssz, d_l, lsz)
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

        chosen = Some((siid, sptr, sval, sty, salign));
        break;
    }

    let Some((store_iid, sptr, sval, sty, salign)) = chosen else {
        return false;
    };

    // Materialize a dedicated preheader if the loop entered through a `Branch`.
    let (ph, ph_term) = match orig_ph {
        Some(pair) => pair,
        None => {
            let (outside_pred, branch_iid) = split_branch.unwrap();
            let new_ph = materialize_split_preheader(func, outside_pred, branch_iid, lp.header);
            (new_ph, func.blocks[new_ph.index()].last_inst)
        }
    };

    let false_c = insert_const_int_before(func, ph_term, TypeId::I1, 0);
    let true_c = insert_const_int_before(func, ph_term, TypeId::I1, 1);
    let zero_val = insert_const_zero_before(func, ph_term, sty);

    // Insert `dirty_phi` and `val_phi` at the top of `lp.header`.
    let dirty_phi = emit_phi_at_top(func, lp.header, TypeId::I1, &[(ph, false_c), (latch, true_c)]);
    let val_phi = emit_phi_at_top(func, lp.header, sty, &[(ph, zero_val), (latch, sval)]);

    // Remove the in-loop store.
    unlink_inst_clean(func, store_iid);

    // Emit exit writebacks on every exiting edge.
    for (ex_src, ex_dst) in exit_edges {
        let region = func.blocks[ex_dst.index()].region;
        let cold = func.blocks[ex_dst.index()].cold;
        if ex_src == latch {
            let wb_bb = func.create_block();
            func.blocks[wb_bb.index()].region = region;
            func.blocks[wb_bb.index()].cold = cold;
            append_store_and_jump(func, wb_bb, sptr, sval, salign, ex_dst);
            replace_terminator_target(func, ex_src, ex_dst, wb_bb);
            rename_phi_pred(func, ex_dst, ex_src, wb_bb);
        } else {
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
        }
    }

    true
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
}
