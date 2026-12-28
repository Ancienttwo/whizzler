use super::*;

/// Computes `(reachable_from_catchret, common_resume_dom)` over parent-color blocks.
///
/// `common_resume_dom[b] == Some(R)` guarantees that `R` is a `CatchRet` target dominating
/// `b` in the parent CFG with no other `CatchRet` target on any path from `R` to `b`, so
/// a single reload at `R`'s entry serves every use and internal Phi edge in `R`'s region.
pub(super) fn compute_catchret_common_regions(
    num_blocks: usize,
    analysis: &SehAnalysis,
    parent_succs: &FxHashMap<BlockId, Vec<BlockId>>,
) -> (Vec<bool>, Vec<Option<BlockId>>) {
    let mut reachable_from_catchret = vec![false; num_blocks];
    let mut common_resume_dom = vec![None; num_blocks];
    if analysis.catch_ret_targets.is_empty() || num_blocks == 0 {
        return (reachable_from_catchret, common_resume_dom);
    }

    let mut work: Vec<BlockId> = analysis.catch_ret_targets.iter().copied().collect();
    for &t in &work {
        if t.index() < num_blocks {
            reachable_from_catchret[t.index()] = true;
        }
    }
    while let Some(bb) = work.pop() {
        if let Some(succs) = parent_succs.get(&bb) {
            for &s in succs {
                if s.index() < num_blocks && !reachable_from_catchret[s.index()] {
                    reachable_from_catchret[s.index()] = true;
                    work.push(s);
                }
            }
        }
    }

    let mut reachable_parent = vec![false; num_blocks];
    let mut p_work = vec![BlockId::new(0)];
    reachable_parent[0] = true;
    while let Some(bb) = p_work.pop() {
        if let Some(succs) = parent_succs.get(&bb) {
            for &s in succs {
                if s.index() < num_blocks && !reachable_parent[s.index()] {
                    reachable_parent[s.index()] = true;
                    p_work.push(s);
                }
            }
        }
    }
    let mut parent_preds: Vec<Vec<BlockId>> = vec![Vec::new(); num_blocks];
    for (&u, succs) in parent_succs {
        if u.index() < num_blocks && reachable_parent[u.index()] {
            for &v in succs {
                if v.index() < num_blocks && reachable_parent[v.index()] {
                    parent_preds[v.index()].push(u);
                }
            }
        }
    }

    #[derive(Copy, Clone, Eq, PartialEq)]
    enum DomState {
        Uninit,
        Single(BlockId),
        Mixed,
    }
    let mut state = vec![DomState::Uninit; num_blocks];
    state[0] = if analysis.catch_ret_targets.contains(&BlockId::new(0)) {
        DomState::Single(BlockId::new(0))
    } else {
        DomState::Mixed
    };
    for &t in &analysis.catch_ret_targets {
        if t.index() < num_blocks && reachable_parent[t.index()] {
            state[t.index()] = DomState::Single(t);
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for bi in 1..num_blocks {
            if !reachable_parent[bi] {
                continue;
            }
            let bb = BlockId::from_usize(bi);
            if analysis.catch_ret_targets.contains(&bb) {
                continue;
            }
            let mut next = DomState::Uninit;
            for &p in &parent_preds[bi] {
                next = match (next, state[p.index()]) {
                    (DomState::Uninit, s) | (s, DomState::Uninit) => s,
                    (DomState::Single(a), DomState::Single(b)) if a == b => DomState::Single(a),
                    _ => DomState::Mixed,
                };
                if next == DomState::Mixed {
                    break;
                }
            }
            if next != state[bi] {
                state[bi] = next;
                changed = true;
            }
        }
    }

    for bi in 0..num_blocks {
        if let DomState::Single(r) = state[bi] {
            common_resume_dom[bi] = Some(r);
        }
    }
    (reachable_from_catchret, common_resume_dom)
}

pub(super) fn compute_catchret_live_ins(
    func: &Function,
    analysis: &SehAnalysis,
    parent_succs: &FxHashMap<BlockId, Vec<BlockId>>,
) -> FxHashSet<ValueId> {
    if analysis.catch_ret_targets.is_empty() {
        return FxHashSet::default();
    }

    let parent_blocks: Vec<BlockId> = (0..func.blocks.len())
        .map(BlockId::from_usize)
        .filter(|&bb| {
            analysis.block_color[bb.index()] == Some(None)
                && !analysis.catch_switches.contains_key(&bb)
        })
        .collect();

    let mut defs: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    let mut phi_defs: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    let mut uses: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    let mut phi_edge_uses: FxHashMap<(BlockId, BlockId), Vec<ValueId>> = FxHashMap::default();

    for &bb in &parent_blocks {
        let mut b_defs = FxHashSet::default();
        let mut b_pdefs = FxHashSet::default();
        let mut b_uses = FxHashSet::default();
        if bb == BlockId::new(0) {
            for &p in &func.params {
                b_defs.insert(p);
            }
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                for (pred, v) in func.phi_incomings(&inst) {
                    phi_edge_uses.entry((pred, bb)).or_default().push(v);
                }
                if inst.result.is_valid() {
                    b_pdefs.insert(inst.result);
                    b_defs.insert(inst.result);
                }
            } else {
                for (_, v, _) in iter_value_uses(func, &inst) {
                    if !b_defs.contains(&v) {
                        b_uses.insert(v);
                    }
                }
                if inst.result.is_valid() {
                    b_defs.insert(inst.result);
                }
            }
        }
        defs.insert(bb, b_defs);
        phi_defs.insert(bb, b_pdefs);
        uses.insert(bb, b_uses);
    }

    let mut live_in: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    for &bb in &parent_blocks {
        live_in.insert(bb, uses[&bb].clone());
    }

    let mut changed = true;
    while changed {
        changed = false;
        for &bb in parent_blocks.iter().rev() {
            let mut new_in = uses[&bb].clone();
            let b_defs = &defs[&bb];
            if let Some(succs) = parent_succs.get(&bb) {
                for &s in succs {
                    if let Some(s_in) = live_in.get(&s) {
                        let s_pdefs = &phi_defs[&s];
                        for &v in s_in {
                            if !s_pdefs.contains(&v) && !b_defs.contains(&v) {
                                new_in.insert(v);
                            }
                        }
                    }
                    if let Some(p_uses) = phi_edge_uses.get(&(bb, s)) {
                        for &v in p_uses {
                            if !b_defs.contains(&v) {
                                new_in.insert(v);
                            }
                        }
                    }
                }
            }
            let cur = live_in.get_mut(&bb).unwrap();
            if new_in.len() != cur.len() || new_in.iter().any(|v| !cur.contains(v)) {
                *cur = new_in;
                changed = true;
            }
        }
    }

    let mut result = FxHashSet::default();
    for &t in &analysis.catch_ret_targets {
        if let Some(li) = live_in.get(&t) {
            result.extend(li.iter().copied());
        }
    }
    result
}

#[derive(Clone, Debug)]
pub(super) struct DemoteStorage {
    pub(super) slot: u32,
    pub(super) ty: TypeId,
    pub(super) align: u32,
}

fn scalar_size_align(ty: TypeId) -> Result<(u32, u32), CodegenError> {
    match ty {
        TypeId::I1 | TypeId::I8 => Ok((1, 1)),
        TypeId::I16 => Ok((2, 2)),
        TypeId::I32 | TypeId::F32 => Ok((4, 4)),
        TypeId::I64 | TypeId::F64 | TypeId::PTR => Ok((8, 8)),
        TypeId::I128 | TypeId::F128 => Ok((16, 16)),
        other => {
            if let Some((w, _, _)) = other.vec_info() {
                match w {
                    wz_ir::VecWidth::V128 => Ok((16, 16)),
                    wz_ir::VecWidth::V256 => Ok((32, 32)),
                    wz_ir::VecWidth::V512 => Ok((64, 64)),
                }
            } else {
                Err(CodegenError::unsupported(&format!(
                    "cross-scope SEH demotion of type {other}"
                )))
            }
        }
    }
}

pub(super) fn alloc_demote_storage(func: &mut Function, ty: TypeId) -> Result<DemoteStorage, CodegenError> {
    if ty.pair_elements().is_some() {
        return Err(CodegenError::unsupported(&format!(
            "cross-scope SEH demotion of pair type {ty}"
        )));
    }
    let (sz, al) = scalar_size_align(ty)?;
    let slot = func.slots.len() as u32;
    func.slots.push(StackSlot::new(sz, al));
    Ok(DemoteStorage {
        slot,
        ty,
        align: al,
    })
}

pub(super) fn emit_demote_store_before(
    func: &mut Function,
    before: InstId,
    storage: &DemoteStorage,
    val: ValueId,
) -> Result<(), CodegenError> {
    let ptr = insert_addr_of_slot_before(func, before, storage.slot);
    let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), val.raw(), storage.align]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    Ok(())
}

pub(super) fn emit_demote_load_before(
    func: &mut Function,
    before: InstId,
    storage: &DemoteStorage,
) -> Result<ValueId, CodegenError> {
    let ptr = insert_addr_of_slot_before(func, before, storage.slot);
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), storage.ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), storage.align]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Load,
            flags: InstFlags::NONE,
            result: vid,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    Ok(vid)
}

fn insert_addr_of_slot_before(func: &mut Function, before: InstId, slot: u32) -> ValueId {
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), TypeId::PTR, ValueFlags::NON_NULL);
    let (ops_start, ops_len) = func.push_operands(&[slot]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::AddrOfSlot,
            flags: InstFlags::NONE,
            result: vid,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    vid
}

pub(super) fn clone_pure_inst_before(func: &mut Function, orig_iid: InstId, before: InstId) -> ValueId {
    let orig = func.insts[orig_iid.index()];
    let orig_meta = func.values[orig.result.index()];
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), orig_meta.ty, orig_meta.flags);
    let (ops_start, ops_len) = if matches!(
        orig.op,
        Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstVec
    ) {
        // `ops_start` indexes `func.aux_consts` directly; `ops_len == 0`.
        (orig.ops_start, orig.ops_len)
    } else {
        let words = func.inst_raw_operands(&orig).to_vec();
        func.push_operands(&words)
    };
    func.insert_inst_before(
        before,
        Inst {
            op: orig.op,
            flags: orig.flags,
            result: vid,
            ops_start,
            ops_len,
            aux: orig.aux,
        },
    );
    vid
}

pub(super) fn first_body_inst_of(func: &Function, bb: BlockId) -> InstId {
    for iid in func.block_insts(bb) {
        let op = func.insts[iid.index()].op;
        if !matches!(op, Opcode::Phi | Opcode::CleanupPad | Opcode::CatchPad) {
            return iid;
        }
    }
    func.blocks[bb.index()].last_inst
}

pub(super) fn is_pure_cloneable(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::ConstVec
            | Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
    )
}

#[derive(Copy, Clone, Debug)]
pub(super) enum UseSite {
    RawOp(usize),
    InlineAsmOp(usize),
}

/// Yields `(use_site, ValueId, optional_phi_pred_block)` for every SSA value use in `inst`.
pub(super) fn iter_value_uses(func: &Function, inst: &Inst) -> Vec<(UseSite, ValueId, Option<BlockId>)> {
    let ops = func.inst_raw_operands(inst);
    let mut out = Vec::new();
    match inst.op {
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::ConstVec
        | Opcode::Jump
        | Opcode::Unreachable
        | Opcode::Trap
        | Opcode::AddrOfSlot
        | Opcode::AddrOfGlobal
        | Opcode::LifetimeStart
        | Opcode::LifetimeEnd
        | Opcode::Fence
        | Opcode::LandingPad
        | Opcode::CatchSwitch
        | Opcode::CleanupPad
        | Opcode::CatchPad
        | Opcode::CatchRet
        | Opcode::CleanupRet => {}
        Opcode::InlineAsm | Opcode::InlineAsmBr => {
            if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                for (idx, op) in asm.operands.iter().enumerate() {
                    match *op {
                        AsmOperandKind::In { value, .. } => {
                            out.push((UseSite::InlineAsmOp(idx), value, None));
                        }
                        AsmOperandKind::InOut { in_value, .. }
                        | AsmOperandKind::InLateOut { in_value, .. } => {
                            out.push((UseSite::InlineAsmOp(idx), in_value, None));
                        }
                        _ => {}
                    }
                }
            }
        }
        Opcode::Phi => {
            let mut i = 0;
            while i + 1 < ops.len() {
                out.push((
                    UseSite::RawOp(i + 1),
                    ValueId::new(ops[i + 1]),
                    Some(BlockId::new(ops[i])),
                ));
                i += 2;
            }
        }
        Opcode::Branch | Opcode::Switch | Opcode::Load | Opcode::AtomicLoad => {
            if let Some(&w) = ops.first() {
                out.push((UseSite::RawOp(0), ValueId::new(w), None));
            }
        }
        Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
            if let Some(&w) = ops.first() {
                out.push((UseSite::RawOp(0), ValueId::new(w), None));
            }
            if let Some(&w) = ops.get(1) {
                out.push((UseSite::RawOp(1), ValueId::new(w), None));
            }
        }
        Opcode::Memcpy
        | Opcode::Memmove
        | Opcode::Memset
        | Opcode::AtomicCmpXchg
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore => {
            for (idx, &w) in ops.iter().enumerate().take(3) {
                out.push((UseSite::RawOp(idx), ValueId::new(w), None));
            }
        }
        Opcode::Invoke => {
            for (idx, &w) in ops.iter().enumerate().skip(2) {
                out.push((UseSite::RawOp(idx), ValueId::new(w), None));
            }
        }
        _ => {
            for (idx, &w) in ops.iter().enumerate() {
                out.push((UseSite::RawOp(idx), ValueId::new(w), None));
            }
        }
    }
    out
}

pub(super) fn rewrite_inst_operand(func: &mut Function, iid: InstId, site: UseSite, new_val: ValueId) {
    match site {
        UseSite::RawOp(op_index) => {
            let mut words = func.inst_raw_operands(&func.insts[iid.index()]).to_vec();
            if op_index < words.len() {
                words[op_index] = new_val.raw();
                let (ops_start, ops_len) = func.push_operands(&words);
                func.insts[iid.index()].ops_start = ops_start;
                func.insts[iid.index()].ops_len = ops_len;
            }
        }
        UseSite::InlineAsmOp(asm_op_idx) => {
            let aux = func.insts[iid.index()].aux as usize;
            if let Some(asm) = func.aux_asm.get_mut(aux)
                && let Some(op) = asm.operands.get_mut(asm_op_idx)
            {
                match op {
                    AsmOperandKind::In { value, .. } => *value = new_val,
                    AsmOperandKind::InOut { in_value, .. }
                    | AsmOperandKind::InLateOut { in_value, .. } => *in_value = new_val,
                    _ => {}
                }
            }
        }
    }
}

pub(super) fn replace_all_uses(func: &mut Function, old: ValueId, new_val: ValueId) {
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        let inst_ids: Vec<InstId> = func.block_insts(bb).collect();
        for iid in inst_ids {
            let inst = func.insts[iid.index()];
            let matches: Vec<UseSite> = iter_value_uses(func, &inst)
                .into_iter()
                .filter_map(|(site, v, _)| if v == old { Some(site) } else { None })
                .collect();
            for site in matches {
                rewrite_inst_operand(func, iid, site, new_val);
            }
        }
    }
}
