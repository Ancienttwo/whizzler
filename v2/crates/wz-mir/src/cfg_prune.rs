//! Lightweight in-place unreachable-block and dead-EH-pad pruner over `wz-ir`
//! used during `WzCodegenCx::finish` so `wz-mir` does not depend on `wz-opt` and
//! pays zero FFI/serialization overhead at `-O0`.

use rustc_hash::FxHashSet;
use wz_ir::{Block, BlockId, EhAux, Function, Inst, InstFlags, InstId, Opcode, ValueId};

/// Prunes blocks unreachable from `bb0` and EH pads with no valid incoming EH edge,
/// compacts `func.blocks`, scrubs stale personality if EH-free, and returns `Some(remap)`
/// when at least one block was removed.
pub fn prune_dead_blocks_and_eh_pads(func: &mut Function) -> Option<Vec<BlockId>> {
    let n = func.blocks.len();
    if n == 0 {
        return None;
    }

    let mut keep = vec![true; n];
    let mut reachable = vec![false; n];
    let mut stack: Vec<BlockId> = Vec::with_capacity(n);

    loop {
        reachable.fill(false);
        stack.clear();
        if keep[0] {
            reachable[0] = true;
            stack.push(BlockId::new(0));
        }
        while let Some(bb) = stack.pop() {
            let last = func.blocks[bb.index()].last_inst;
            if last.is_invalid() || last.index() >= func.insts.len() {
                continue;
            }
            let term = &func.insts[last.index()];
            func.for_each_terminator_succ(term, |target| {
                if target.is_valid()
                    && target.index() < n
                    && keep[target.index()]
                    && !reachable[target.index()]
                {
                    reachable[target.index()] = true;
                    stack.push(target);
                }
            });
        }
        for i in 0..n {
            if !reachable[i] {
                keep[i] = false;
            }
        }
        keep[0] = true;

        let has_kept_eh_pad = (1..n).any(|bi| {
            if !keep[bi] {
                return false;
            }
            let mut cur = func.blocks[bi].first_inst;
            while cur.is_valid() && func.insts[cur.index()].op == Opcode::Phi {
                cur = func.inst_links[cur.index()].next;
            }
            cur.is_valid() && func.insts[cur.index()].op.is_eh_pad()
        });
        if !has_kept_eh_pad {
            break;
        }

        let mut has_invoke_unwind = vec![false; n];
        let mut has_seh_unwind = vec![false; n];
        let mut catchswitch_handlers: FxHashSet<(ValueId, BlockId)> = FxHashSet::default();

        for (bi, &is_kept) in keep.iter().enumerate() {
            if !is_kept {
                continue;
            }
            let last = func.blocks[bi].last_inst;
            if last.is_invalid() || last.index() >= func.insts.len() {
                continue;
            }
            let term = &func.insts[last.index()];
            let ops = func.inst_raw_operands(term);
            match term.op {
                Opcode::Invoke => {
                    if let Some(&u_raw) = ops.get(1) {
                        let u = BlockId::new(u_raw);
                        if u.is_valid() && u.index() < n && keep[u.index()] {
                            has_invoke_unwind[u.index()] = true;
                        }
                    }
                }
                Opcode::CleanupRet => {
                    if term.flags.contains(InstFlags::HAS_UNWIND_DEST)
                        && let Some(&u_raw) = ops.get(1)
                    {
                        let u = BlockId::new(u_raw);
                        if u.is_valid() && u.index() < n && keep[u.index()] {
                            has_seh_unwind[u.index()] = true;
                        }
                    }
                }
                Opcode::CatchSwitch => {
                    if let Some(EhAux::CatchSwitch {
                        handlers,
                        unwind_dest,
                        ..
                    }) = func.aux_eh.get(term.aux as usize)
                    {
                        for &h in handlers {
                            if h.is_valid() && h.index() < n && keep[h.index()] {
                                catchswitch_handlers.insert((term.result, h));
                            }
                        }
                        if let Some(u) = *unwind_dest
                            && u.is_valid()
                            && u.index() < n
                            && keep[u.index()]
                        {
                            has_seh_unwind[u.index()] = true;
                        }
                    }
                }
                _ => {}
            }
        }

        let mut pruned_pad = false;
        for bi in 1..n {
            if !keep[bi] {
                continue;
            }
            let bb = BlockId::from_usize(bi);
            let Some(first_iid) = func
                .block_insts(bb)
                .find(|&iid| func.insts[iid.index()].op != Opcode::Phi)
            else {
                continue;
            };
            let first_inst = &func.insts[first_iid.index()];
            let dead_pad = match first_inst.op {
                Opcode::LandingPad => !has_invoke_unwind[bi],
                Opcode::CleanupPad | Opcode::CatchSwitch => {
                    !has_invoke_unwind[bi] && !has_seh_unwind[bi]
                }
                Opcode::CatchPad => {
                    let sw_val = func
                        .inst_raw_operands(first_inst)
                        .first()
                        .copied()
                        .map(ValueId::new);
                    !sw_val.is_some_and(|sw| catchswitch_handlers.contains(&(sw, bb)))
                }
                _ => false,
            };
            if dead_pad {
                keep[bi] = false;
                pruned_pad = true;
            }
        }

        if !pruned_pad {
            break;
        }
    }

    if keep.iter().all(|&k| k) {
        clear_stale_personality_if_eh_free(func);
        return None;
    }

    let remap = compact_blocks(func, &keep);
    clear_stale_personality_if_eh_free(func);
    Some(remap)
}

fn clear_stale_personality_if_eh_free(func: &mut Function) {
    if func.meta.personality.is_none() {
        return;
    }
    let has_eh = (0..func.blocks.len()).any(|bi| {
        func.block_insts(BlockId::from_usize(bi)).any(|iid| {
            let op = func.insts[iid.index()].op;
            op == Opcode::Invoke
                || op.is_eh_pad()
                || matches!(op, Opcode::Resume | Opcode::CatchRet | Opcode::CleanupRet)
        })
    });
    if !has_eh {
        func.meta.personality = None;
    }
}

fn compact_blocks(func: &mut Function, keep: &[bool]) -> Vec<BlockId> {
    let old_n = func.blocks.len();
    let mut remap: Vec<BlockId> = vec![BlockId::INVALID; old_n];
    let mut new_count = 0usize;
    for i in 0..old_n {
        if keep[i] {
            remap[i] = BlockId::from_usize(new_count);
            new_count += 1;
        }
    }

    let mut dead_insts: Vec<InstId> = Vec::new();
    for (i, &is_kept) in keep.iter().enumerate() {
        if !is_kept {
            dead_insts.extend(func.block_insts(BlockId::from_usize(i)));
        }
    }
    for &iid in &dead_insts {
        func.unlink_inst(iid);
    }
    if !func.value_ranges.is_empty() && !dead_insts.is_empty() {
        let mut dead_vals: FxHashSet<ValueId> = FxHashSet::default();
        for &iid in &dead_insts {
            let r = func.insts[iid.index()].result;
            if r.is_valid() {
                dead_vals.insert(r);
            }
        }
        if !dead_vals.is_empty() {
            func.value_ranges.retain(|(v, _)| !dead_vals.contains(v));
        }
    }

    let mut remapped_switches = vec![false; func.aux_switches.len()];
    let mut remapped_eh = vec![false; func.aux_eh.len()];
    let mut new_words: Vec<u32> = Vec::new();

    for (i, &is_kept) in keep.iter().enumerate() {
        if !is_kept {
            continue;
        }
        let new_bb = remap[i];
        let mut cur = func.blocks[i].first_inst;
        while cur.is_valid() {
            let next = func.inst_links[cur.index()].next;
            func.inst_links[cur.index()].block = new_bb;
            let inst = func.insts[cur.index()];
            if inst.op == Opcode::Phi {
                let mut changed_phi = false;
                func.for_each_phi_incoming(&inst, |pred, _| {
                    if !pred.is_valid()
                        || pred.index() >= old_n
                        || !keep[pred.index()]
                        || remap[pred.index()] != pred
                    {
                        changed_phi = true;
                    }
                });
                if changed_phi {
                    new_words.clear();
                    func.for_each_phi_incoming(&inst, |pred, val| {
                        if pred.is_valid() && pred.index() < old_n && keep[pred.index()] {
                            new_words.push(remap[pred.index()].raw());
                            new_words.push(val.raw());
                        }
                    });
                    let (ops_start, ops_len) = func.push_operands(&new_words);
                    func.insts[cur.index()].ops_start = ops_start;
                    func.insts[cur.index()].ops_len = ops_len;
                }
            }
            cur = next;
        }

        let last = func.blocks[i].last_inst;
        if last.is_valid() {
            remap_terminator_targets(func, last, &remap, &mut remapped_switches, &mut remapped_eh);
        }
    }

    for (idx, link) in func.inst_links.iter().enumerate() {
        if link.block.is_invalid() {
            func.insts[idx] = Inst {
                op: Opcode::Unreachable,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: 0,
                ops_len: 0,
                aux: 0,
            };
        }
    }
    for (aux, was_remapped) in remapped_switches.iter().enumerate() {
        if !*was_remapped {
            func.aux_switches[aux].cases.clear();
        }
    }
    for (aux, was_remapped) in remapped_eh.iter().enumerate() {
        if !*was_remapped
            && let EhAux::CatchSwitch {
                handlers,
                unwind_dest,
                ..
            } = &mut func.aux_eh[aux]
        {
            handlers.clear();
            *unwind_dest = None;
        }
    }

    let mut new_blocks: Vec<Block> = Vec::with_capacity(new_count);
    for (i, blk) in func.blocks.iter().enumerate() {
        if keep[i] {
            new_blocks.push(*blk);
        }
    }
    func.blocks = new_blocks;

    let mut new_bw: Vec<(BlockId, u32, u32)> = Vec::with_capacity(func.branch_weights.len());
    let mut seen_bw: FxHashSet<BlockId> = FxHashSet::default();
    for &(bb, tw, fw) in &func.branch_weights {
        if bb.is_valid() && bb.index() < old_n && keep[bb.index()] && (tw != 0 || fw != 0) {
            let nbb = remap[bb.index()];
            let last = func.blocks[nbb.index()].last_inst;
            if last.is_valid()
                && func.insts[last.index()].op == Opcode::Branch
                && seen_bw.insert(nbb)
            {
                new_bw.push((nbb, tw, fw));
            }
        }
    }
    func.branch_weights = new_bw;

    func.recompute_cfg();
    remap
}

fn remap_terminator_targets(
    func: &mut Function,
    term_id: InstId,
    remap: &[BlockId],
    remapped_switches: &mut [bool],
    remapped_eh: &mut [bool],
) {
    let inst = func.insts[term_id.index()];
    let start = inst.ops_start as usize;
    let len = inst.ops_len as usize;
    if start.saturating_add(len) > func.operand_pool.len() {
        return;
    }
    let map_raw = |raw: u32| -> u32 {
        let b = BlockId::new(raw);
        if b.is_valid() && b.index() < remap.len() && remap[b.index()].is_valid() {
            remap[b.index()].raw()
        } else {
            raw
        }
    };

    match inst.op {
        Opcode::Jump => {
            if len >= 1 {
                func.operand_pool[start] = map_raw(func.operand_pool[start]);
            }
        }
        Opcode::Branch => {
            if len >= 2 {
                func.operand_pool[start + 1] = map_raw(func.operand_pool[start + 1]);
            }
            if len >= 3 {
                func.operand_pool[start + 2] = map_raw(func.operand_pool[start + 2]);
            }
        }
        Opcode::Switch => {
            if len >= 2 {
                func.operand_pool[start + 1] = map_raw(func.operand_pool[start + 1]);
            }
            let aux = inst.aux as usize;
            if aux < func.aux_switches.len() && !remapped_switches[aux] {
                remapped_switches[aux] = true;
                func.aux_switches[aux].cases.retain_mut(|(_, tgt)| {
                    if tgt.is_valid() && tgt.index() < remap.len() && remap[tgt.index()].is_valid()
                    {
                        *tgt = remap[tgt.index()];
                        true
                    } else {
                        false
                    }
                });
            }
        }
        Opcode::Invoke => {
            if len >= 1 {
                func.operand_pool[start] = map_raw(func.operand_pool[start]);
            }
            if len >= 2 {
                func.operand_pool[start + 1] = map_raw(func.operand_pool[start + 1]);
            }
        }
        Opcode::CatchSwitch => {
            let aux = inst.aux as usize;
            if aux < func.aux_eh.len() && !remapped_eh[aux] {
                remapped_eh[aux] = true;
                if let EhAux::CatchSwitch {
                    handlers,
                    unwind_dest,
                    ..
                } = &mut func.aux_eh[aux]
                {
                    handlers.retain_mut(|h| {
                        if h.is_valid() && h.index() < remap.len() && remap[h.index()].is_valid() {
                            *h = remap[h.index()];
                            true
                        } else {
                            false
                        }
                    });
                    if let Some(u) = unwind_dest {
                        if u.is_valid() && u.index() < remap.len() && remap[u.index()].is_valid() {
                            *u = remap[u.index()];
                        } else {
                            *unwind_dest = None;
                        }
                    }
                }
            }
        }
        Opcode::CatchRet => {
            if len >= 2 {
                func.operand_pool[start + 1] = map_raw(func.operand_pool[start + 1]);
            }
        }
        Opcode::CleanupRet if inst.flags.contains(InstFlags::HAS_UNWIND_DEST) && len >= 2 => {
            func.operand_pool[start + 1] = map_raw(func.operand_pool[start + 1]);
        }
        _ => {}
    }
}

/// Collapses a trivial 2-block straight-line `bb0 -> Jump(bb1)` function into a
/// single entry block `bb0` so `-O0` builds hit `wz-regalloc`'s zero-heap 1-block
/// fast path directly and avoid an unnecessary block jump.
pub(crate) fn collapse_trivial_two_block_func(
    func: &mut Function,
    debug: &mut crate::debuginfo::DebugUnitInfo,
) {
    if func.blocks.len() != 2 || !func.regions.is_empty() || !func.branch_weights.is_empty() {
        return;
    }
    let bb0 = BlockId::new(0);
    let bb1 = BlockId::new(1);
    let last0 = func.blocks[0].last_inst;
    let first1 = func.blocks[1].first_inst;
    let last1 = func.blocks[1].last_inst;
    if last0.is_invalid() || first1.is_invalid() || last1.is_invalid() {
        return;
    }
    let term0 = func.insts[last0.index()];
    if term0.op != Opcode::Jump
        || func.inst_raw_operands(&term0).first().copied() != Some(bb1.raw())
    {
        return;
    }
    let first1_op = func.insts[first1.index()].op;
    if first1_op == Opcode::Phi || first1_op.is_eh_pad() {
        return;
    }
    let term1_op = func.insts[last1.index()].op;
    if !matches!(
        term1_op,
        Opcode::Return | Opcode::Unreachable | Opcode::Trap | Opcode::TailCall | Opcode::Resume
    ) {
        return;
    }
    // Detach `last0` (`Jump(bb1)`) from `bb0`.
    let prev0 = func.inst_links[last0.index()].prev;
    if prev0.is_valid() {
        func.inst_links[prev0.index()].next = InstId::INVALID;
        func.blocks[0].last_inst = prev0;
    } else {
        func.blocks[0].first_inst = InstId::INVALID;
        func.blocks[0].last_inst = InstId::INVALID;
    }
    func.inst_links[last0.index()] = wz_ir::InstLink::default();
    func.insts[last0.index()] = Inst {
        op: Opcode::Unreachable,
        flags: InstFlags::NONE,
        result: ValueId::INVALID,
        ops_start: 0,
        ops_len: 0,
        aux: 0,
    };
    // Splice `bb1`'s linked list onto the tail of `bb0`.
    let mut cur = first1;
    while cur.is_valid() {
        func.inst_links[cur.index()].block = bb0;
        cur = func.inst_links[cur.index()].next;
    }
    let tail0 = func.blocks[0].last_inst;
    if tail0.is_valid() {
        func.inst_links[tail0.index()].next = first1;
        func.inst_links[first1.index()].prev = tail0;
        func.blocks[0].last_inst = last1;
    } else {
        func.blocks[0].first_inst = first1;
        func.blocks[0].last_inst = last1;
    }
    func.blocks.pop();
    func.recompute_cfg();
    if !debug.var_bindings.is_empty() {
        let fid = func.id;
        for b in &mut debug.var_bindings {
            if b.func == fid && b.block == bb1 {
                b.block = bb0;
            }
        }
    }
}
