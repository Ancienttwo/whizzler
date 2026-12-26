use super::*;

/// Intra-block sinking of `p_next = PtrOffset(p, imm9)` immediately after the last
/// `Load(p)` / non-self `Store(p, v)` where `p` dies, enabling post-indexed addressing
/// modes (`ldrb w, [x], #1`, `ldr x, [x], #8`) without changing the `InstId`/`ValueId`.
pub(super) fn sink_ptr_offsets_past_loads(func: &mut Function) -> bool {
    let mut use_counts: Option<Vec<u32>> = None;
    let mut moved_any = false;
    let mut candidates: Vec<InstId> = Vec::new();

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        candidates.clear();
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op != Opcode::PtrOffset || !inst.result.is_valid() {
                continue;
            }
            let ops = func.inst_raw_operands(inst);
            if ops.len() < 2 {
                continue;
            }
            let off_val = ValueId::new(ops[1]);
            let Some((raw, bits)) = const_int_of(func, off_val) else {
                continue;
            };
            let off = sign_extend_bits(raw, bits);
            if off != 0 && (-256..=255).contains(&off) {
                candidates.push(iid);
            }
        }
        if candidates.is_empty() {
            continue;
        }
        let use_counts = use_counts.get_or_insert_with(|| value_use_counts(func));

        for &p_next_id in &candidates {
            let p_next_inst = func.insts[p_next_id.index()];
            let p_next = p_next_inst.result;
            let p = ValueId::new(func.inst_raw_operands(&p_next_inst)[0]);
            if p == p_next || p.is_invalid() || p.index() >= use_counts.len() {
                continue;
            }
            let total_uses_of_p = use_counts[p.index()];
            if total_uses_of_p < 2 || total_uses_of_p == u32::MAX {
                continue;
            }

            // Count `p` uses inside `p_next` itself (normally 1, since `ops[1]` is ConstInt).
            let mut seen_p_uses: u32 = 0;
            for_each_inst_value_use(func, &p_next_inst, |v| {
                if v == p {
                    seen_p_uses = seen_p_uses.saturating_add(1);
                }
            });
            let mut last_load: Option<(InstId, u32)> = None;
            let mut cur = func.inst_links[p_next_id.index()].next;
            while cur.is_valid() {
                let cinst = &func.insts[cur.index()];
                if cinst.op.is_terminator()
                    || matches!(
                        cinst.op,
                        Opcode::Call
                            | Opcode::TailCall
                            | Opcode::IndirectCall
                            | Opcode::Invoke
                            | Opcode::InlineAsm
                            | Opcode::LandingPad
                            | Opcode::CatchPad
                            | Opcode::CleanupPad
                    )
                {
                    break;
                }
                let mut uses_p_next = false;
                let mut cur_p_uses: u32 = 0;
                for_each_inst_value_use(func, cinst, |v| {
                    if v == p_next {
                        uses_p_next = true;
                    }
                    if v == p {
                        cur_p_uses = cur_p_uses.saturating_add(1);
                    }
                });
                if uses_p_next {
                    break;
                }
                seen_p_uses = seen_p_uses.saturating_add(cur_p_uses);
                let cops = func.inst_raw_operands(cinst);
                let is_mem_on_p = cops.first().copied() == Some(p.raw())
                    && (cinst.op == Opcode::Load
                        || (cinst.op == Opcode::Store && cops.get(1).copied() != Some(p.raw())));
                if is_mem_on_p {
                    last_load = Some((cur, seen_p_uses));
                }
                cur = func.inst_links[cur.index()].next;
            }

            if let Some((target_load, uses_at_load)) = last_load
                && uses_at_load == total_uses_of_p
            {
                move_inst_after(func, p_next_id, target_load);
                moved_any = true;
            }
        }
    }

    moved_any
}

/// Intra-block GPR register-pressure-aware instruction sinking/scheduling.
///
/// When a basic block's peak live GPR count exceeds the target's comfortable GPR budget
/// (`18` on AArch64, `11` on x86-64), sinks long-lived pure GPR-producing definitions
/// (`distance >= 6`, used exclusively inside the same block, and with zero net operand-live
/// extension — e.g. constants, `AddrOfGlobal`, `AddrOfSlot`, and single-operand/const-rhs
/// pure ALU ops whose non-const operand is already live through the first use) down to just
/// before their first use.
///
/// Strictly preserves `ICmp + Branch` adjacency at the end of the block so hardware
/// macro-fusion (`cmp + b.cc` / `cmp + jcc`) is never broken.
pub(super) fn schedule_intra_block_gpr_pressure(func: &mut Function, arch: wz_target::Arch) -> bool {
    let gpr_budget: usize = match arch {
        wz_target::Arch::AArch64 => 18,
        wz_target::Arch::X86_64 => 11,
        wz_target::Arch::Wasm32 => return false,
    };

    let mut moved_any = false;
    let mut use_counts: Option<Vec<u32>> = None;

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let bb_insts: Vec<InstId> = func.block_insts(bb).collect();
        if bb_insts.len() < gpr_budget + 4 {
            continue;
        }

        let n = bb_insts.len();
        let mut def_pos: FxHashMap<ValueId, usize> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut first_use: FxHashMap<ValueId, usize> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut last_use: FxHashMap<ValueId, usize> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut local_use_count: FxHashMap<ValueId, u32> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());

        let is_gpr_val = |v: ValueId| -> bool {
            func.value_type(v)
                .is_some_and(|t| t.is_int() || t == wz_ir::TypeId::PTR)
        };

        for (pos, &iid) in bb_insts.iter().enumerate() {
            let inst = &func.insts[iid.index()];
            if inst.result.is_valid() && is_gpr_val(inst.result) {
                def_pos.insert(inst.result, pos);
            }
            for_each_inst_value_use(func, inst, |v| {
                if v.is_valid() && is_gpr_val(v) {
                    first_use.entry(v).or_insert(pos);
                    last_use.insert(v, pos);
                    *local_use_count.entry(v).or_insert(0) += 1;
                }
            });
        }

        // Sweep-line live GPR count across `bb` (conservative lower bound over block-local +
        // live-in values used in `bb`).
        let mut delta = vec![0i32; n + 1];
        for (&v, &lu) in &last_use {
            let start = def_pos.get(&v).copied().unwrap_or(0);
            if start < lu {
                delta[start] += 1;
                delta[lu] -= 1;
            }
        }
        let mut cur_live = 0i32;
        let mut peak_live = 0usize;
        let mut live_at = vec![0usize; n];
        for pos in 0..n {
            cur_live += delta[pos];
            let l = cur_live.max(0) as usize;
            live_at[pos] = l;
            if l > peak_live {
                peak_live = l;
            }
        }
        if peak_live <= gpr_budget {
            continue;
        }

        // Identify the `ICmp + Branch` macro-fusion pair at the end of `bb` (if any) so we
        // never sink an instruction between them.
        let last_iid = bb_insts[n - 1];
        let macro_fusion_cmp: Option<InstId> = if func.insts[last_iid.index()].op == Opcode::Branch
            && n >= 2
        {
            let prev_iid = bb_insts[n - 2];
            let cond = ValueId::new(func.inst_raw_operands(&func.insts[last_iid.index()])[0]);
            (func.insts[prev_iid.index()].op == Opcode::ICmp
                && func.insts[prev_iid.index()].result == cond)
                .then_some(prev_iid)
        } else {
            None
        };

        let total_uses = use_counts.get_or_insert_with(|| value_use_counts(func));

        // Collect up to 8 profitable long-lived pure defs to sink toward their first use.
        let mut moves: Vec<(InstId, InstId)> = Vec::new();
        for (pos, &iid) in bb_insts.iter().enumerate() {
            if moves.len() >= 8 {
                break;
            }
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() || !is_gpr_val(inst.result) {
                continue;
            }
            let is_cheap_pure = matches!(
                inst.op,
                Opcode::ConstInt
                    | Opcode::ConstZero
                    | Opcode::AddrOfGlobal
                    | Opcode::AddrOfSlot
                    | Opcode::Add
                    | Opcode::Sub
                    | Opcode::And
                    | Opcode::Or
                    | Opcode::Xor
                    | Opcode::Not
                    | Opcode::Shl
                    | Opcode::LShr
                    | Opcode::AShr
                    | Opcode::ZExt
                    | Opcode::SExt
                    | Opcode::Trunc
                    | Opcode::PtrOffset
            );
            if !is_cheap_pure {
                continue;
            }
            // Only sink values used exclusively within `bb` so cross-block liveness never worsens.
            let loc_u = local_use_count.get(&inst.result).copied().unwrap_or(0);
            let tot_u = total_uses.get(inst.result.index()).copied().unwrap_or(u32::MAX);
            if loc_u == 0 || loc_u != tot_u {
                continue;
            }
            let Some(&fu_pos) = first_use.get(&inst.result) else {
                continue;
            };
            if fu_pos <= pos + 5 {
                continue;
            }
            // Require the skipped span `[pos, fu_pos)` to actually cross a high-pressure point.
            if !live_at[pos..fu_pos].iter().any(|&l| l > gpr_budget) {
                continue;
            }
            // Ensure sinking does not extend any non-constant operand's live range past its
            // last use (so net GPR pressure across `[pos, fu_pos)` strictly decreases or ties).
            let mut operand_ok = true;
            for_each_inst_value_use(func, &inst, |op_v| {
                if !operand_ok || !op_v.is_valid() {
                    return;
                }
                if const_int_of(func, op_v).is_some() {
                    return;
                }
                // Check if `op_v` is already live at least up to `fu_pos` via another use.
                if last_use.get(&op_v).copied().unwrap_or(0) < fu_pos {
                    operand_ok = false;
                }
            });
            if !operand_ok {
                continue;
            }

            let mut target_before = bb_insts[fu_pos];
            // Never break `ICmp + Branch` macro-fusion!
            if target_before == last_iid
                && let Some(cmp_iid) = macro_fusion_cmp
            {
                if cmp_iid == iid {
                    continue;
                }
                target_before = cmp_iid;
            }
            if target_before == iid || func.inst_links[iid.index()].next == target_before {
                continue;
            }
            moves.push((iid, target_before));
        }

        for (iid, target_before) in moves {
            if func.inst_links[iid.index()].block == bb
                && func.inst_links[target_before.index()].block == bb
                && iid != target_before
            {
                move_inst_before(func, iid, target_before);
                moved_any = true;
            }
        }
    }

    moved_any
}

pub(super) fn move_inst_after(func: &mut Function, inst_id: InstId, after: InstId) {
    debug_assert_ne!(inst_id, after);
    func.unlink_inst(inst_id);
    let bb = func.inst_links[after.index()].block;
    let next = func.inst_links[after.index()].next;
    func.inst_links[inst_id.index()] = InstLink {
        prev: after,
        next,
        block: bb,
    };
    func.inst_links[after.index()].next = inst_id;
    if next.is_valid() {
        func.inst_links[next.index()].prev = inst_id;
    } else {
        func.blocks[bb.index()].last_inst = inst_id;
    }
}
