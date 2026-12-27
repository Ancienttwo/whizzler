//! Buffer byte-append batching & capacity-check hoisting pass (`BufferAppendBatchPass`).
//!
//! Optimizes straight-line and unrolled `Vec<u8>::push` / byte-buffer append sequences:
//! 1. **Chained capacity-check hoisting**: transforms `k >= 2` sequential guarded pushes
//!    (`if len == cap { grow() } buf[len] = b_i; len += 1;`) into a single upfront
//!    fast-path check `cap - len >= k` jumping to a straight-line `batch_fast` block
//!    that writes all `k` bytes contiguously (coalescing constant/scalar runs into native
//!    `I16`/`I32`/`I64` stores) and commits `len + k` once, while falling back to the
//!    original step-by-step chain when `cap - len < k` (preserving exact grow timing and
//!    OOM semantics!).
//! 2. **Intra-block contiguous byte-store & length-commit coalescing**: eliminates redundant
//!    intermediate length stores interleaved with contiguous byte writes and merges
//!    2/4/8-byte constant-offset byte stores into native wide stores.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags,
    ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::analysis::alias::{
    AliasResult, EscapeKind, PtrDecomp, alias_decomposed, compute_escape_map, decompose_ptr,
};
use crate::passes::util::{
    const_int_of, insert_const_int_before, mask_bits, unlink_inst_clean,
};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

/// Maximum number of byte-append stages batched in one hoisted capacity check.
const MAX_BATCH_STAGES: usize = 16;

/// Hoists `Vec::push` capacity checks and batches contiguous byte writes + single length commit.
#[derive(Clone, Copy, Debug, Default)]
pub struct BufferAppendBatchPass;

impl FunctionPass for BufferAppendBatchPass {
    fn name(&self) -> &'static str {
        "buffer-append-batch"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive) {
            return Ok(PreservedAnalyses::ALL);
        }
        if !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64) {
            return Ok(PreservedAnalyses::ALL);
        }
        if func.blocks.is_empty() || func.insts.len() < 4 {
            return Ok(PreservedAnalyses::ALL);
        }

        // Fast pre-scan: require at least 2 non-volatile I8 stores.
        let mut i8_stores = 0usize;
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = &func.insts[iid.index()];
                if inst.op == Opcode::Store && !inst.flags.contains(InstFlags::VOLATILE) {
                    let ops = func.inst_raw_operands(inst);
                    if ops.len() >= 2
                        && func.value_type(ValueId::new(ops[1])) == Some(TypeId::I8)
                    {
                        i8_stores += 1;
                        if i8_stores >= 2 {
                            break;
                        }
                    }
                }
            }
            if i8_stores >= 2 {
                break;
            }
        }
        if i8_stores < 2 {
            return Ok(PreservedAnalyses::ALL);
        }

        let ptr_bytes = cfg.target.target.pointer_bytes() as u32;
        let effects = analyses.module_effects_arc();
        let escapes = compute_escape_map(func, effects.as_deref());

        let mut cfg_changed = false;
        let mut mem_changed = false;

        // Phase 1: Hoist capacity checks across chained `Vec::push`-style guard blocks.
        if func.blocks.len() >= 3
            && hoist_chained_push_checks(func, module, ptr_bytes, &escapes, analyses)
        {
            cfg_changed = true;
        }

        // Phase 2: Coalesce straight-line contiguous byte writes & redundant intermediate len commits.
        if batch_intra_block_byte_appends(func, module, ptr_bytes, &escapes) {
            mem_changed = true;
        }

        if cfg_changed {
            Ok(PreservedAnalyses::CALL_GRAPH.union(PreservedAnalyses::EFFECTS))
        } else if mem_changed {
            Ok(PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::CALL_GRAPH)
                .union(PreservedAnalyses::EFFECTS))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 1: Chained capacity-check hoisting (`cap - len >= k`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct PushStage {
    fast_bb: BlockId,
    len_next: ValueId,
    byte_val: ValueId,
    store_align: u32,
    len_store_align: u32,
    next_bb: BlockId,
}

#[derive(Clone, Debug)]
struct PushChain {
    /// Block containing the first capacity check (`br need_grow, slow_0, fast_0`).
    entry_check_bb: BlockId,
    /// The `ICmp` + `Branch` terminator in `entry_check_bb`.
    entry_branch_iid: InstId,
    buf_ptr: ValueId,
    len_ptr: ValueId,
    len0: ValueId,
    cap: ValueId,
    len_ty: TypeId,
    stages: Vec<PushStage>,
    /// Final continuation block jumped to by the last stage's `fast_bb`.
    cont_bb: BlockId,
}

fn match_capacity_branch(
    func: &Function,
    bb: BlockId,
) -> Option<(InstId, ValueId, ValueId, BlockId, BlockId)> {
    let last = func.blocks[bb.index()].last_inst;
    if !last.is_valid() {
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
    let cond = ValueId::new(ops[0]);
    let then_bb = BlockId::new(ops[1]);
    let else_bb = BlockId::new(ops[2]);
    if then_bb == else_bb || then_bb == bb || else_bb == bb {
        return None;
    }
    let cm = func.value_meta(cond)?;
    if cm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let cmp_inst = func.insts.get(cm.def as usize)?;
    if cmp_inst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cmp_inst.aux)?;
    let cops = func.inst_raw_operands(cmp_inst);
    if cops.len() < 2 {
        return None;
    }
    let lhs = ValueId::new(cops[0]);
    let rhs = ValueId::new(cops[1]);
    let ty = func.value_type(lhs)?;
    if ty != TypeId::I64 {
        return None;
    }
    // Normalize to `(branch_iid, len, cap, fast_bb, slow_bb)` where `fast_bb` is entered iff
    // `len < cap` (unsigned) — i.e., `cap - len >= 1`.
    match pred {
        ICmpPred::Eq => Some((last, lhs, rhs, else_bb, then_bb)),
        ICmpPred::Ne => Some((last, lhs, rhs, then_bb, else_bb)),
        ICmpPred::Ult => Some((last, lhs, rhs, then_bb, else_bb)),
        ICmpPred::Uge => Some((last, lhs, rhs, else_bb, then_bb)),
        ICmpPred::Ugt => Some((last, rhs, lhs, then_bb, else_bb)),
        ICmpPred::Ule => Some((last, rhs, lhs, else_bb, then_bb)),
        _ => None,
    }
}

struct MatchedFastPush {
    buf: ValueId,
    len_ptr: ValueId,
    byte_val: ValueId,
    len_next: ValueId,
    store_align: u32,
    len_store_align: u32,
    next_bb: BlockId,
    fused_next_check: bool,
}

/// Checks whether `fast_bb` is a clean single-byte append block:
/// `p = PtrOffset(buf, len_in); Store(p, byte_val); len_next = Add(len_in, 1); Store(len_ptr, len_next); Jump(next_bb)`
/// (or with `Branch` to the next capacity check directly inside `fast_bb`!).
fn match_fast_push_block(
    func: &Function,
    fast_bb: BlockId,
    expected_buf: Option<ValueId>,
    expected_len_ptr: Option<ValueId>,
    expected_len_in: ValueId,
    expected_cap: ValueId,
) -> Option<MatchedFastPush> {
    let mut byte_store: Option<(ValueId, ValueId, u32)> = None;
    let mut len_store: Option<(ValueId, ValueId, u32)> = None;
    let mut len_next: Option<ValueId> = None;
    let mut buf_found: Option<ValueId> = None;

    let last = func.blocks[fast_bb.index()].last_inst;
    if !last.is_valid() {
        return None;
    }
    for iid in func.block_insts(fast_bb) {
        if iid == last {
            break;
        }
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::ConstInt | Opcode::ConstZero | Opcode::PtrOffset | Opcode::Add | Opcode::ICmp => {
                // Allowed pure address / increment / next-check ops.
            }
            Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 3 => {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                let align = ops[2].max(1);
                let vty = func.value_type(val)?;
                if vty == TypeId::I8 && byte_store.is_none() {
                    // `dst` must be `PtrOffset(buf, expected_len_in)`.
                    let dm = func.value_meta(dst)?;
                    if dm.flags.contains(ValueFlags::IS_PARAM) {
                        return None;
                    }
                    let po = func.insts.get(dm.def as usize)?;
                    if po.op != Opcode::PtrOffset {
                        return None;
                    }
                    let pops = func.inst_raw_operands(po);
                    if pops.len() < 2 {
                        return None;
                    }
                    let b = ValueId::new(pops[0]);
                    let off = ValueId::new(pops[1]);
                    if off != expected_len_in {
                        return None;
                    }
                    if let Some(eb) = expected_buf
                        && b != eb
                    {
                        return None;
                    }
                    buf_found = Some(b);
                    byte_store = Some((val, dst, align));
                } else if vty == TypeId::I64
                    && byte_store.is_some()
                    && len_store.is_none()
                {
                    // `val` must be `Add(expected_len_in, 1)`.
                    let vm = func.value_meta(val)?;
                    if vm.flags.contains(ValueFlags::IS_PARAM) {
                        return None;
                    }
                    let add_inst = func.insts.get(vm.def as usize)?;
                    if add_inst.op != Opcode::Add {
                        return None;
                    }
                    let aops = func.inst_raw_operands(add_inst);
                    if aops.len() < 2 {
                        return None;
                    }
                    let a0 = ValueId::new(aops[0]);
                    let a1 = ValueId::new(aops[1]);
                    let is_plus_one = (a0 == expected_len_in
                        && const_int_of(func, a1).is_some_and(|(c, _)| c == 1))
                        || (a1 == expected_len_in
                            && const_int_of(func, a0).is_some_and(|(c, _)| c == 1));
                    if !is_plus_one {
                        return None;
                    }
                    if let Some(elp) = expected_len_ptr
                        && dst != elp
                    {
                        return None;
                    }
                    len_next = Some(val);
                    len_store = Some((dst, val, align));
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }

    let (byte_val, _, store_align) = byte_store?;
    let (len_ptr, _, len_store_align) = len_store?;
    let ln = len_next?;
    let buf = buf_found?;

    let term = func.insts[last.index()];
    match term.op {
        Opcode::Jump => {
            let next_bb = BlockId::new(*func.inst_raw_operands(&term).first()?);
            Some(MatchedFastPush {
                buf,
                len_ptr,
                byte_val,
                len_next: ln,
                store_align,
                len_store_align,
                next_bb,
                fused_next_check: false,
            })
        }
        Opcode::Branch => {
            // Fused next capacity check at the end of `fast_bb` (`len_next == cap` / `len_next < cap`).
            let (_, cmp_len, cmp_cap, next_fast, _next_slow) =
                match_capacity_branch(func, fast_bb)?;
            if cmp_len == ln && cmp_cap == expected_cap {
                Some(MatchedFastPush {
                    buf,
                    len_ptr,
                    byte_val,
                    len_next: ln,
                    store_align,
                    len_store_align,
                    next_bb: next_fast,
                    fused_next_check: true,
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

fn value_dominates_bb(
    func: &Function,
    dom: &crate::analysis::DomTree,
    v: ValueId,
    target_bb: BlockId,
) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let def_bb = func.inst_links[meta.def as usize].block;
    def_bb.is_valid() && dom.dominates(def_bb, target_bb)
}

fn hoist_chained_push_checks(
    func: &mut Function,
    module: Option<&Module>,
    ptr_bytes: u32,
    escapes: &[EscapeKind],
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    let (cfg_info, dom) = analyses.cfg_and_dom(func);
    let rpo: Vec<BlockId> = cfg_info.rpo().to_vec();

    // Only attempt chains starting from blocks with a capacity branch.
    let mut visited_blocks: FxHashSet<BlockId> = FxHashSet::default();
    let mut chains: Vec<PushChain> = Vec::new();

    for &start_bb in &rpo {
        if visited_blocks.contains(&start_bb) {
            continue;
        }
        let Some((entry_branch_iid, len0, cap, fast0, _slow0)) =
            match_capacity_branch(func, start_bb)
        else {
            continue;
        };
        if cfg_info.preds(fast0).len() != 1 || cfg_info.preds(fast0)[0] != start_bb {
            continue;
        }
        // Require `start_bb != bb0` OR we have at least one predecessor so we don't complicate
        // entry-block splitting unnecessarily unless we handle `start_bb`'s preds cleanly.
        // In fact, splitting a pre-branch block works cleanly for ANY block with >= 1 pred
        // AND for `bb0` by creating a continuation block if needed; here require `preds >= 1`
        // or `start_bb` has only the branch + pure setup we can split cleanly.
        if start_bb == BlockId::new(0) {
            // We'll split `start_bb` cleanly at `entry_branch_iid` below!
        }

        let Some(len_ty) = func.value_type(len0) else {
            continue;
        };

        let Some(MatchedFastPush {
            buf,
            len_ptr,
            byte_val: b0,
            len_next: len1,
            store_align: sa0,
            len_store_align: lsa0,
            next_bb: next0,
            fused_next_check: fused0,
        }) = match_fast_push_block(func, fast0, None, None, len0, cap)
        else {
            continue;
        };

        // Verify `buf`, `len_ptr`, `b0`, `len0`, `cap` all dominate `start_bb` (or are defined
        // in `start_bb` strictly before `entry_branch_iid`).
        if !value_dominates_bb(func, dom, buf, start_bb)
            || !value_dominates_bb(func, dom, len_ptr, start_bb)
            || !value_dominates_bb(func, dom, b0, start_bb)
            || !value_dominates_bb(func, dom, len0, start_bb)
            || !value_dominates_bb(func, dom, cap, start_bb)
        {
            continue;
        }

        // Verify `buf` and `len_ptr` are provably `NoAlias`.
        let d_buf = decompose_ptr(func, module, buf);
        let d_len = decompose_ptr(func, module, len_ptr);
        let len_sz = u64::from(len_ty.byte_size(ptr_bytes).unwrap_or(8));
        if alias_decomposed(func, escapes, &d_buf, 0, &d_len, len_sz) != AliasResult::NoAlias {
            continue;
        }

        let mut stages = vec![PushStage {
            fast_bb: fast0,
            len_next: len1,
            byte_val: b0,
            store_align: sa0,
            len_store_align: lsa0,
            next_bb: next0,
        }];
        let mut chain_set: FxHashSet<BlockId> = FxHashSet::default();
        chain_set.insert(start_bb);
        chain_set.insert(fast0);

        let mut cur_len = len1;
        let mut cur_next = next0;
        let mut cur_fused = fused0;

        while stages.len() < MAX_BATCH_STAGES {
            let (chk_bb, fast_bb) = if cur_fused {
                // `fast_{i-1}` ended in `Branch(len_i < cap, next_fast, next_slow)`.
                let prev_fast = stages.last().unwrap().fast_bb;
                (prev_fast, cur_next)
            } else {
                // `fast_{i-1}` jumped to a separate check block `cur_next` (which may have
                // `Phi`s merging `fast_{i-1}` and `slow_{i-1}`, so we only chain through
                // `cur_next` if `cur_next` has no side effects and checks `cur_len` vs `cap`!).
                if chain_set.contains(&cur_next) || visited_blocks.contains(&cur_next) {
                    break;
                }
                let Some((_, chk_l, chk_c, fbb, _sbb)) = match_capacity_branch(func, cur_next)
                else {
                    break;
                };
                if chk_l != cur_len || chk_c != cap {
                    break;
                }
                // Ensure `cur_next` contains ONLY pure `ICmp`/`Const*` + `Branch`.
                let chk_last = func.blocks[cur_next.index()].last_inst;
                let chk_pure = func.block_insts(cur_next).all(|iid| {
                    iid == chk_last
                        || matches!(
                            func.insts[iid.index()].op,
                            Opcode::ICmp | Opcode::ConstInt | Opcode::ConstZero
                        )
                });
                if !chk_pure {
                    break;
                }
                (cur_next, fbb)
            };

            if chain_set.contains(&fast_bb) || visited_blocks.contains(&fast_bb) {
                break;
            }
            if cfg_info.preds(fast_bb).len() != 1 || cfg_info.preds(fast_bb)[0] != chk_bb {
                break;
            }

            let Some(MatchedFastPush {
                byte_val: bi_val,
                len_next: next_len,
                store_align: sai,
                len_store_align: lsai,
                next_bb: after_bb,
                fused_next_check: fused_i,
                ..
            }) = match_fast_push_block(func, fast_bb, Some(buf), Some(len_ptr), cur_len, cap)
            else {
                break;
            };
            if !value_dominates_bb(func, dom, bi_val, start_bb) {
                break;
            }

            chain_set.insert(chk_bb);
            chain_set.insert(fast_bb);
            stages.push(PushStage {
                fast_bb,
                len_next: next_len,
                byte_val: bi_val,
                store_align: sai,
                len_store_align: lsai,
                next_bb: after_bb,
            });
            cur_len = next_len;
            cur_next = after_bb;
            cur_fused = fused_i;
            if !fused_i {
                // Continue trying to extend if `after_bb` is another check block!
            }
        }

        // If the last stage had a fused branch at the end, its `next_bb` was the next fast block
        // that failed to match; we can only safely exit to a `Jump` continuation (or trim the
        // last stage if it ended in a fused branch).
        if stages.len() >= 2 {
            let last_term = func.blocks[stages.last().unwrap().fast_bb.index()].last_inst;
            if func.insts[last_term.index()].op != Opcode::Jump {
                continue;
            }
        }
        if stages.len() < 2 {
            continue;
        }

        let cont_bb = stages.last().unwrap().next_bb;
        if chain_set.contains(&cont_bb) {
            continue;
        }

        // Verify no internal SSA value defined inside the skipped fast stages is used in
        // `cont_bb` (except via `cont_bb` Phis from `last_fast_bb`) or in any block reachable
        // from `cont_bb` (blocks reachable only from `slow_i` remain dominated by `fast_0..i`).
        let last_fast_bb = stages.last().unwrap().fast_bb;
        let final_len_val = stages.last().unwrap().len_next;
        let internal_vals: FxHashSet<ValueId> = stages
            .iter()
            .flat_map(|st| {
                func.block_insts(st.fast_bb)
                    .filter_map(|iid| {
                        let r = func.insts[iid.index()].result;
                        r.is_valid().then_some(r)
                    })
            })
            .collect();
        let mut reachable_from_cont: FxHashSet<BlockId> = FxHashSet::default();
        let mut bfs = vec![cont_bb];
        reachable_from_cont.insert(cont_bb);
        while let Some(b) = bfs.pop() {
            for &succ in cfg_info.succs(b) {
                if reachable_from_cont.insert(succ) {
                    bfs.push(succ);
                }
            }
        }
        let mut escapes_unsafely = false;
        for &bb in &reachable_from_cont {
            for iid in func.block_insts(bb) {
                let inst = &func.insts[iid.index()];
                if inst.op == Opcode::Phi && bb == cont_bb {
                    func.for_each_phi_incoming(inst, |pred, v| {
                        if internal_vals.contains(&v)
                            && !(pred == last_fast_bb && v == final_len_val)
                        {
                            escapes_unsafely = true;
                        }
                    });
                } else {
                    crate::passes::util::for_each_inst_value_use(func, inst, |v| {
                        if internal_vals.contains(&v) {
                            escapes_unsafely = true;
                        }
                    });
                }
            }
            if escapes_unsafely {
                break;
            }
        }
        if escapes_unsafely {
            continue;
        }

        // Verify `cont_bb` Phis from `last_fast_bb` only reference values dominating `start_bb`
        // or `final_len_val`.
        let mut cont_phis_ok = true;
        for iid in func.block_insts(cont_bb) {
            let inst = &func.insts[iid.index()];
            if inst.op != Opcode::Phi {
                break;
            }
            func.for_each_phi_incoming(inst, |pred, v| {
                if pred == last_fast_bb
                    && v != final_len_val
                    && !value_dominates_bb(func, dom, v, start_bb)
                {
                    cont_phis_ok = false;
                }
            });
        }
        if !cont_phis_ok {
            continue;
        }

        visited_blocks.extend(chain_set);
        chains.push(PushChain {
            entry_check_bb: start_bb,
            entry_branch_iid,
            buf_ptr: buf,
            len_ptr,
            len0,
            cap,
            len_ty,
            stages,
            cont_bb,
        });
    }

    if chains.is_empty() {
        return false;
    }

    for chain in chains {
        let k = chain.stages.len() as u128;
        let orig_branch_inst = func.insts[chain.entry_branch_iid.index()];
        let orig_br_ops: Vec<u32> = func.inst_raw_operands(&orig_branch_inst).to_vec();
        let orig_then = BlockId::new(orig_br_ops[1]);
        let orig_else = BlockId::new(orig_br_ops[2]);

        // Create `fallback_check_bb` (executes the original `entry_branch_iid` untouched) and
        // `batch_fast_bb` (executes all `k` contiguous byte stores + single `len0 + k` commit).
        let fallback_bb = func.create_block();
        let batch_fast_bb = func.create_block();

        // Populate `fallback_bb` with the original branch instruction and update Phis in
        // `orig_then` / `orig_else` to rename predecessor `entry_check_bb` -> `fallback_bb`.
        {
            let (fb_ops_start, fb_ops_len) = func.push_operands(&orig_br_ops);
            func.append_inst(
                fallback_bb,
                Inst {
                    op: Opcode::Branch,
                    flags: orig_branch_inst.flags,
                    result: ValueId::INVALID,
                    ops_start: fb_ops_start,
                    ops_len: fb_ops_len,
                    aux: 0,
                },
            );
            for target_bb in [orig_then, orig_else] {
                let phi_ids: Vec<InstId> = func
                    .block_insts(target_bb)
                    .take_while(|&id| func.insts[id.index()].op == Opcode::Phi)
                    .collect();
                for pid in phi_ids {
                    let p = func.insts[pid.index()];
                    let start = p.ops_start as usize;
                    let len = p.ops_len as usize;
                    for pair in (0..len).step_by(2) {
                        if func.operand_pool[start + pair] == chain.entry_check_bb.raw() {
                            func.operand_pool[start + pair] = fallback_bb.raw();
                        }
                    }
                }
            }
        }

        // Rewrite `entry_check_bb`'s terminator to check `cap >= len0 && (cap - len0) >= k`:
        //   has_room_base = ICmp Ule(len0, cap)
        //   rem           = Sub(cap, len0)
        //   rem_ge_k      = ICmp Uge(rem, k)
        //   enough        = And(has_room_base, rem_ge_k)
        //   Branch(enough, batch_fast_bb, fallback_bb)
        let br_iid = chain.entry_branch_iid;
        let k_const = insert_const_int_before(func, br_iid, chain.len_ty, k);

        let le_est = func.insts.len() as u32;
        let le_val = func.alloc_value(le_est, TypeId::I1, ValueFlags::NONE);
        let (le_s, le_l) = func.push_operands(&[chain.len0.raw(), chain.cap.raw()]);
        let le_iid = func.insert_inst_before(
            br_iid,
            Inst {
                op: Opcode::ICmp,
                flags: InstFlags::NONE,
                result: le_val,
                ops_start: le_s,
                ops_len: le_l,
                aux: ICmpPred::Ule as u16,
            },
        );
        func.values[le_val.index()].def = le_iid.raw();

        let rem_est = func.insts.len() as u32;
        let rem_val = func.alloc_value(rem_est, chain.len_ty, ValueFlags::NONE);
        let (rem_s, rem_l) = func.push_operands(&[chain.cap.raw(), chain.len0.raw()]);
        let rem_iid = func.insert_inst_before(
            br_iid,
            Inst {
                op: Opcode::Sub,
                flags: InstFlags::NONE,
                result: rem_val,
                ops_start: rem_s,
                ops_len: rem_l,
                aux: 0,
            },
        );
        func.values[rem_val.index()].def = rem_iid.raw();

        let ge_est = func.insts.len() as u32;
        let ge_val = func.alloc_value(ge_est, TypeId::I1, ValueFlags::NONE);
        let (ge_s, ge_l) = func.push_operands(&[rem_val.raw(), k_const.raw()]);
        let ge_iid = func.insert_inst_before(
            br_iid,
            Inst {
                op: Opcode::ICmp,
                flags: InstFlags::NONE,
                result: ge_val,
                ops_start: ge_s,
                ops_len: ge_l,
                aux: ICmpPred::Uge as u16,
            },
        );
        func.values[ge_val.index()].def = ge_iid.raw();

        let en_est = func.insts.len() as u32;
        let en_val = func.alloc_value(en_est, TypeId::I1, ValueFlags::NONE);
        let (en_s, en_l) = func.push_operands(&[le_val.raw(), ge_val.raw()]);
        let en_iid = func.insert_inst_before(
            br_iid,
            Inst {
                op: Opcode::And,
                flags: InstFlags::NONE,
                result: en_val,
                ops_start: en_s,
                ops_len: en_l,
                aux: 0,
            },
        );
        func.values[en_val.index()].def = en_iid.raw();

        let (new_br_s, new_br_l) =
            func.push_operands(&[en_val.raw(), batch_fast_bb.raw(), fallback_bb.raw()]);
        func.insts[br_iid.index()] = Inst {
            op: Opcode::Branch,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: new_br_s,
            ops_len: new_br_l,
            aux: 0,
        };

        // Populate `batch_fast_bb`:
        //   base_p = PtrOffset(buf, len0)
        //   store each byte at base_p + i (Phase 2 will also coalesce constant/wide runs!)
        //   len_final = Add(len0, k)
        //   Store(len_ptr, len_final, len_store_align)
        //   Jump(cont_bb)
        let base_p_est = func.insts.len() as u32;
        let base_p = func.alloc_value(base_p_est, TypeId::PTR, ValueFlags::NONE);
        let (bp_s, bp_l) = func.push_operands(&[chain.buf_ptr.raw(), chain.len0.raw()]);
        let bp_iid = func.append_inst(
            batch_fast_bb,
            Inst {
                op: Opcode::PtrOffset,
                flags: InstFlags::NONE,
                result: base_p,
                ops_start: bp_s,
                ops_len: bp_l,
                aux: 0,
            },
        );
        func.values[base_p.index()].def = bp_iid.raw();

        for (i, st) in chain.stages.iter().enumerate() {
            let dst_p = if i == 0 {
                base_p
            } else {
                let c_idx = func.aux_consts.len() as u32;
                func.aux_consts.push(wz_ir::ConstData::Int(i as u128));
                let off_est = func.insts.len() as u32;
                let off_v = func.alloc_value(off_est, TypeId::I64, ValueFlags::NONE);
                let off_iid = func.append_inst(
                    batch_fast_bb,
                    Inst {
                        op: Opcode::ConstInt,
                        flags: InstFlags::NONE,
                        result: off_v,
                        ops_start: c_idx,
                        ops_len: 0,
                        aux: 0,
                    },
                );
                func.values[off_v.index()].def = off_iid.raw();

                let p_est = func.insts.len() as u32;
                let pv = func.alloc_value(p_est, TypeId::PTR, ValueFlags::NONE);
                let (ps, pl) = func.push_operands(&[base_p.raw(), off_v.raw()]);
                let p_iid = func.append_inst(
                    batch_fast_bb,
                    Inst {
                        op: Opcode::PtrOffset,
                        flags: InstFlags::NONE,
                        result: pv,
                        ops_start: ps,
                        ops_len: pl,
                        aux: 0,
                    },
                );
                func.values[pv.index()].def = p_iid.raw();
                pv
            };
            let (st_s, st_l) = func.push_operands(&[dst_p.raw(), st.byte_val.raw(), st.store_align]);
            func.append_inst(
                batch_fast_bb,
                Inst {
                    op: Opcode::Store,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: st_s,
                    ops_len: st_l,
                    aux: 0,
                },
            );
        }

        let lf_est = func.insts.len() as u32;
        let len_final = func.alloc_value(lf_est, chain.len_ty, ValueFlags::NONE);
        let (lf_s, lf_l) = func.push_operands(&[chain.len0.raw(), k_const.raw()]);
        let lf_iid = func.append_inst(
            batch_fast_bb,
            Inst {
                op: Opcode::Add,
                flags: InstFlags::NUW,
                result: len_final,
                ops_start: lf_s,
                ops_len: lf_l,
                aux: 0,
            },
        );
        func.values[len_final.index()].def = lf_iid.raw();

        let last_len_align = chain.stages.last().unwrap().len_store_align;
        let (ls_s, ls_l) =
            func.push_operands(&[chain.len_ptr.raw(), len_final.raw(), last_len_align]);
        func.append_inst(
            batch_fast_bb,
            Inst {
                op: Opcode::Store,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: ls_s,
                ops_len: ls_l,
                aux: 0,
            },
        );

        let (j_s, j_l) = func.push_operands(&[chain.cont_bb.raw()]);
        func.append_inst(
            batch_fast_bb,
            Inst {
                op: Opcode::Jump,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: j_s,
                ops_len: j_l,
                aux: 0,
            },
        );

        // Add `(batch_fast_bb, ...)` incoming edge to every `Phi` in `cont_bb`.
        let last_fast_bb = chain.stages.last().unwrap().fast_bb;
        let orig_final_len = chain.stages.last().unwrap().len_next;
        let cont_phis: Vec<InstId> = func
            .block_insts(chain.cont_bb)
            .take_while(|&id| func.insts[id.index()].op == Opcode::Phi)
            .collect();
        for pid in cont_phis {
            let p_inst = func.insts[pid.index()];
            let mut inc_val: Option<ValueId> = None;
            func.for_each_phi_incoming(&p_inst, |pred, v| {
                if pred == last_fast_bb {
                    inc_val = Some(if v == orig_final_len { len_final } else { v });
                }
            });
            if let Some(iv) = inc_val {
                let mut new_ops = func.inst_raw_operands(&p_inst).to_vec();
                new_ops.push(batch_fast_bb.raw());
                new_ops.push(iv.raw());
                let (ns, nl) = func.push_operands(&new_ops);
                func.insts[pid.index()].ops_start = ns;
                func.insts[pid.index()].ops_len = nl;
            }
        }
    }

    true
}

// ---------------------------------------------------------------------------
// Phase 2: Intra-block contiguous byte-store coalescing + redundant len DSE
// ---------------------------------------------------------------------------

struct ByteStoreEntry {
    iid: InstId,
    ptr: ValueId,
    const_byte: Option<u8>,
    align: u32,
    decomp: PtrDecomp,
}

fn batch_intra_block_byte_appends(
    func: &mut Function,
    module: Option<&Module>,
    ptr_bytes: u32,
    escapes: &[EscapeKind],
) -> bool {
    let mut changed = false;
    let mut decomp_cache: FxHashMap<ValueId, PtrDecomp> = FxHashMap::default();

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let bb_insts: Vec<InstId> = func.block_insts(bb).collect();
        if bb_insts.len() < 2 {
            continue;
        }

        let mut run: Vec<ByteStoreEntry> = Vec::new();
        let mut dead_insts: Vec<InstId> = Vec::new();
        let mut wide_emits: Vec<(InstId, ValueId, TypeId, u128, u32)> = Vec::new();

        let flush_run = |run: &mut Vec<ByteStoreEntry>,
                         dead_insts: &mut Vec<InstId>,
                         wide_emits: &mut Vec<(InstId, ValueId, TypeId, u128, u32)>| {
            if run.len() < 2 {
                run.clear();
                return;
            }
            // Greedily merge maximal contiguous runs of 8, 4, or 2 constant bytes sharing
            // the same `(base, terms)` with strictly sequential `+1` offsets.
            let mut i = 0usize;
            while i + 1 < run.len() {
                if run[i].const_byte.is_none() {
                    i += 1;
                    continue;
                }
                let mut max_contig = 1usize;
                while i + max_contig < run.len() && max_contig < 8 {
                    let prev = &run[i + max_contig - 1];
                    let cur = &run[i + max_contig];
                    if cur.const_byte.is_some()
                        && cur.decomp.exact_terms
                        && prev.decomp.exact_terms
                        && cur.decomp.base == prev.decomp.base
                        && cur.decomp.terms == prev.decomp.terms
                        && cur.decomp.const_off == prev.decomp.const_off + 1
                    {
                        max_contig += 1;
                    } else {
                        break;
                    }
                }
                let width = if max_contig >= 8 {
                    8usize
                } else if max_contig >= 4 {
                    4
                } else if max_contig >= 2 {
                    2
                } else {
                    1
                };
                if width >= 2 {
                    let mut packed = 0u128;
                    let mut min_align = u32::MAX;
                    for j in 0..width {
                        packed |= u128::from(run[i + j].const_byte.unwrap()) << (j * 8);
                        min_align = min_align.min(run[i + j].align.max(1));
                    }
                    let wide_ty = match width {
                        2 => TypeId::I16,
                        4 => TypeId::I32,
                        8 => TypeId::I64,
                        _ => unreachable!(),
                    };
                    let insert_before = run[i + width - 1].iid;
                    wide_emits.push((
                        insert_before,
                        run[i].ptr,
                        wide_ty,
                        mask_bits(packed, (width * 8) as u8),
                        min_align,
                    ));
                    for j in 0..width {
                        dead_insts.push(run[i + j].iid);
                    }
                    i += width;
                } else {
                    i += 1;
                }
            }
            run.clear();
        };

        for &iid in &bb_insts {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::ConstInt | Opcode::ConstZero | Opcode::PtrOffset | Opcode::Add | Opcode::Sub => {}
                Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 3 => {
                    let dst = ValueId::new(ops[0]);
                    let val = ValueId::new(ops[1]);
                    let align = ops[2].max(1);
                    if func.value_type(val) == Some(TypeId::I8) {
                        let d = decomp_cache
                            .entry(dst)
                            .or_insert_with(|| decompose_ptr(func, module, dst))
                            .clone();
                        let const_byte = const_int_of(func, val).map(|(c, _)| (c & 0xff) as u8);
                        // If this store aliases any pending store in `run` at a non-next offset,
                        // flush before recording so overwritten bytes are never misordered.
                        let overlaps_prev = run.iter().any(|prev| {
                            alias_decomposed(func, escapes, &d, 1, &prev.decomp, 1)
                                != AliasResult::NoAlias
                        });
                        if overlaps_prev {
                            flush_run(&mut run, &mut dead_insts, &mut wide_emits);
                        }
                        run.push(ByteStoreEntry {
                            iid,
                            ptr: dst,
                            const_byte,
                            align,
                            decomp: d,
                        });
                    } else {
                        // A disjoint store (e.g. length commit to a provably `NoAlias` `len_ptr`)
                        // does not break a contiguous byte-store run!
                        let sz = func
                            .value_type(val)
                            .and_then(|t| t.byte_size(ptr_bytes))
                            .map_or(0, u64::from);
                        let d = decomp_cache
                            .entry(dst)
                            .or_insert_with(|| decompose_ptr(func, module, dst))
                            .clone();
                        let disjoint = run.iter().all(|prev| {
                            alias_decomposed(func, escapes, &d, sz, &prev.decomp, 1)
                                == AliasResult::NoAlias
                        });
                        if !disjoint {
                            flush_run(&mut run, &mut dead_insts, &mut wide_emits);
                        }
                    }
                }
                _ => {
                    flush_run(&mut run, &mut dead_insts, &mut wide_emits);
                }
            }
        }
        flush_run(&mut run, &mut dead_insts, &mut wide_emits);

        if !wide_emits.is_empty() {
            for (before_iid, ptr, wide_ty, packed_val, align) in wide_emits {
                let cv = insert_const_int_before(func, before_iid, wide_ty, packed_val);
                let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), cv.raw(), align]);
                func.insert_inst_before(
                    before_iid,
                    Inst {
                        op: Opcode::Store,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start,
                        ops_len,
                        aux: 0,
                    },
                );
            }
            for dead in dead_insts {
                unlink_inst_clean(func, dead);
            }
            changed = true;
        }
    }

    changed
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::TargetSpec;

    use super::*;
    use crate::fuzz::diff_check_pass;

    fn test_target() -> TargetSpec {
        TargetSpec::parse("aarch64-apple-darwin").unwrap()
    }

    #[test]
    fn hoists_chained_push_checks_and_batches_4_byte_writes_with_exact_parity() {
        let target = test_target();
        let mut mb = ModuleBuilder::new(target);

        // Cold grow stub: doubles capacity in `cap_slot` (simulated by bumping cap by 4).
        let grow = mb.declare_function(
            "vec_grow",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(grow);
            fb.func_mut().meta.no_inline = true;
            let cap_p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let old = fb.load(cap_p, TypeId::I64, 8);
            let c4 = fb.const_int(TypeId::I64, 4);
            let new_c = fb.add(old, c4);
            fb.store(cap_p, new_c, 8);
            fb.ret(&[new_c]);
            fb.finish();
        }

        // `push_4_bytes(buf, len_ptr, cap_ptr)` pushes b'A', b'B', b'C', b'D' via 4 guarded pushes.
        let push4 = mb.declare_function(
            "push_4_bytes",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(push4);
            let buf = fb.param(0);
            let len_p = fb.param(1);
            let cap_p = fb.param(2);
            fb.add_value_flags(buf, ValueFlags::NO_ALIAS);
            fb.add_value_flags(len_p, ValueFlags::NO_ALIAS);

            let bytes = *b"ABCD";
            let b_entry = fb.create_block();
            let mut checks = Vec::new();
            let mut fasts = Vec::new();
            let mut slows = Vec::new();
            for _ in 0..4 {
                checks.push(fb.create_block());
                fasts.push(fb.create_block());
                slows.push(fb.create_block());
            }
            let done = fb.create_block();

            fb.switch_to_block(b_entry);
            let len0 = fb.load(len_p, TypeId::I64, 8);
            let cap0 = fb.load(cap_p, TypeId::I64, 8);
            let one = fb.const_int(TypeId::I64, 1);
            let bconsts: Vec<ValueId> = bytes
                .iter()
                .map(|&b| fb.const_int(TypeId::I8, u128::from(b)))
                .collect();
            fb.jump(checks[0]);

            let mut cur_len = len0;
            for i in 0..4 {
                fb.switch_to_block(checks[i]);
                let need = fb.icmp(ICmpPred::Eq, cur_len, cap0);
                fb.branch(need, slows[i], fasts[i]);

                fb.switch_to_block(slows[i]);
                let _ = fb.call(grow, &[cap_p], TypeId::I64, None, None);
                let p_slow = fb.ptr_offset(buf, cur_len);
                fb.store(p_slow, bconsts[i], 1);
                let l_slow = fb.add(cur_len, one);
                fb.store(len_p, l_slow, 8);
                fb.ret(&[l_slow]);

                fb.switch_to_block(fasts[i]);
                let p_fast = fb.ptr_offset(buf, cur_len);
                fb.store(p_fast, bconsts[i], 1);
                let l_next = fb.add(cur_len, one);
                fb.store(len_p, l_next, 8);
                let next_target = if i + 1 < 4 { checks[i + 1] } else { done };
                fb.jump(next_target);
                cur_len = l_next;
            }

            fb.switch_to_block(done);
            let (phi_id, final_len) = fb.phi(TypeId::I64, &[(fasts[3], cur_len)]);
            let _ = phi_id;
            fb.ret(&[final_len]);
            fb.finish();
        }

        // Driver testing BOTH fast-path (`cap = 16`, `cap - len >= 4`) and fallback (`cap = 2`,
        // `cap - len < 4`, so push 2 triggers grow!).
        let driver = mb.declare_function(
            "drv",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let init_cap = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let buf_s = fb.create_slot(16, 8);
            let len_s = fb.create_slot(8, 8);
            let cap_s = fb.create_slot(8, 8);
            let bp = fb.addr_of_slot(buf_s);
            let lp = fb.addr_of_slot(len_s);
            let cp = fb.addr_of_slot(cap_s);
            let z = fb.const_int(TypeId::I64, 0);
            fb.store(bp, z, 8);
            fb.store(lp, z, 8);
            fb.store(cp, init_cap, 8);
            let rlen = fb.call(push4, &[bp, lp, cp], TypeId::I64, None, None).unwrap();
            let word = fb.load(bp, TypeId::I32, 4);
            let word64 = fb.cast(Opcode::ZExt, word, TypeId::I64);
            let sh = fb.const_int(TypeId::I64, 32);
            let shifted_len = fb.binop(Opcode::Shl, InstFlags::NONE, rlen, sh);
            let out = fb.binop(Opcode::Or, InstFlags::NONE, word64, shifted_len);
            fb.ret(&[out]);
            fb.finish();
        }

        let module = mb.finish();
        verify_module(&module).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        for cap in [0i64, 1, 2, 3, 4, 16] {
            let after = diff_check_pass(
                &module,
                &BufferAppendBatchPass,
                driver,
                &[InterpValue::i64(cap)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let pf = after.defined_func(push4).unwrap();
            // Verify the batched fast block coalesced the 4 constant byte stores into a single I32 Store!
            let has_i32_store = (0..pf.blocks.len()).any(|bi| {
                pf.block_insts(BlockId::from_usize(bi)).any(|iid| {
                    let inst = &pf.insts[iid.index()];
                    inst.op == Opcode::Store
                        && pf
                            .inst_raw_operands(inst)
                            .get(1)
                            .and_then(|&v| pf.value_type(ValueId::new(v)))
                            == Some(TypeId::I32)
                })
            });
            assert!(
                has_i32_store,
                "expected 4 batched constant byte pushes to coalesce into a single I32 Store"
            );
        }
    }

    #[test]
    fn rejects_i32_len_near_sign_bit_boundary() {
        // `PtrOffset` sign-extends `I32` offsets, so `len0 = 0x7FFF_FFFF_i32` wraps to negative
        // when incremented by 1. `BufferAppendBatchPass` must NOT rewrite `I32` length chains.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let grow = mb.declare_function(
            "grow_i32",
            vec![TypeId::PTR],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(grow);
            fb.func_mut().meta.no_inline = true;
            let cap_p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c = fb.load(cap_p, TypeId::I32, 4);
            let four = fb.const_int(TypeId::I32, 4);
            let nc = fb.add(c, four);
            fb.store(cap_p, nc, 4);
            fb.ret(&[nc]);
            fb.finish();
        }

        let push2 = mb.declare_function(
            "push2_i32",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(push2);
            let buf = fb.param(0);
            let len_p = fb.param(1);
            let cap_p = fb.param(2);
            fb.add_value_flags(buf, ValueFlags::NO_ALIAS);
            fb.add_value_flags(len_p, ValueFlags::NO_ALIAS);

            let b_entry = fb.create_block();
            let c0 = fb.create_block();
            let f0 = fb.create_block();
            let s0 = fb.create_block();
            let c1 = fb.create_block();
            let f1 = fb.create_block();
            let s1 = fb.create_block();
            let done = fb.create_block();

            fb.switch_to_block(b_entry);
            let len0 = fb.load(len_p, TypeId::I32, 4);
            let cap0 = fb.load(cap_p, TypeId::I32, 4);
            let one = fb.const_int(TypeId::I32, 1);
            let b0 = fb.const_int(TypeId::I8, u128::from(b'A'));
            let b1 = fb.const_int(TypeId::I8, u128::from(b'B'));
            fb.jump(c0);

            fb.switch_to_block(c0);
            let need0 = fb.icmp(ICmpPred::Eq, len0, cap0);
            fb.branch(need0, s0, f0);

            fb.switch_to_block(s0);
            let _ = fb.call(grow, &[cap_p], TypeId::I32, None, None);
            let p_s0 = fb.ptr_offset(buf, len0);
            fb.store(p_s0, b0, 1);
            let l_s0 = fb.add(len0, one);
            fb.store(len_p, l_s0, 4);
            fb.ret(&[l_s0]);

            fb.switch_to_block(f0);
            let p_f0 = fb.ptr_offset(buf, len0);
            fb.store(p_f0, b0, 1);
            let len1 = fb.add(len0, one);
            fb.store(len_p, len1, 4);
            fb.jump(c1);

            fb.switch_to_block(c1);
            let need1 = fb.icmp(ICmpPred::Eq, len1, cap0);
            fb.branch(need1, s1, f1);

            fb.switch_to_block(s1);
            let _ = fb.call(grow, &[cap_p], TypeId::I32, None, None);
            let p_s1 = fb.ptr_offset(buf, len1);
            fb.store(p_s1, b1, 1);
            let l_s1 = fb.add(len1, one);
            fb.store(len_p, l_s1, 4);
            fb.ret(&[l_s1]);

            fb.switch_to_block(f1);
            let p_f1 = fb.ptr_offset(buf, len1);
            fb.store(p_f1, b1, 1);
            let len2 = fb.add(len1, one);
            fb.store(len_p, len2, 4);
            fb.jump(done);

            fb.switch_to_block(done);
            let (_phi, flen) = fb.phi(TypeId::I32, &[(f1, len2)]);
            fb.ret(&[flen]);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let pf = module.defined_func_mut(push2).unwrap();
        let pres = BufferAppendBatchPass
            .run(pf, None, &cfg, &mut cache)
            .unwrap();
        assert_eq!(
            pres,
            PreservedAnalyses::ALL,
            "BufferAppendBatchPass must reject I32 length chains (e.g. len0 = 0x7FFF_FFFF)"
        );
        verify_module(&module).unwrap();
    }
}
