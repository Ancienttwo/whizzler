use super::*;

/// Fuses a loop latch final-update block `L` ending in `Jump(G)` with its single-predecessor
/// pure latch-guard block `G` (`<= 6` pure ops + `Branch(cond, header, exit)`), eliminating
/// the redundant unconditional jump and placing `add/icmp/branch` contiguously in one block.
pub(super) fn fuse_final_update_and_latch_guards(
    func: &mut Function,
    cfg: &CfgInfo,
    loops: &crate::analysis::LoopForest,
) -> bool {
    let mut changed = false;
    for lp in &loops.loops {
        if lp.latches.len() != 1 {
            continue;
        }
        let guard_bb = lp.latches[0];
        if guard_bb == lp.header {
            continue;
        }
        let g_preds = cfg.preds(guard_bb);
        if g_preds.len() != 1 {
            continue;
        }
        let update_bb = g_preds[0];
        if update_bb == guard_bb || !lp.blocks.contains(&update_bb) {
            continue;
        }
        let u_last = func.blocks[update_bb.index()].last_inst;
        let g_last = func.blocks[guard_bb.index()].last_inst;
        if !u_last.is_valid()
            || !g_last.is_valid()
            || func.insts[u_last.index()].op != Opcode::Jump
            || func.insts[g_last.index()].op != Opcode::Branch
        {
            continue;
        }
        let g_insts: Vec<InstId> = func.block_insts(guard_bb).collect();
        if g_insts.is_empty() || g_insts.len() > 6 {
            continue;
        }
        // `guard_bb` must contain no `Phi`s and only pure guard/comparison ops + `Branch`.
        let g_pure = g_insts.iter().all(|&iid| {
            iid == g_last
                || matches!(
                    func.insts[iid.index()].op,
                    Opcode::ICmp
                        | Opcode::Add
                        | Opcode::Sub
                        | Opcode::And
                        | Opcode::Or
                        | Opcode::Xor
                        | Opcode::Not
                        | Opcode::ConstInt
                        | Opcode::ConstZero
                )
        });
        if !g_pure {
            continue;
        }
        let br_ops = func.inst_raw_operands(&func.insts[g_last.index()]);
        if br_ops.len() < 3 {
            continue;
        }
        let t_bb = BlockId::new(br_ops[1]);
        let f_bb = BlockId::new(br_ops[2]);
        if t_bb == guard_bb || f_bb == guard_bb || t_bb == f_bb {
            continue;
        }
        if t_bb != lp.header && f_bb != lp.header {
            continue;
        }
        // Ensure `update_bb` is not already a predecessor of `t_bb` or `f_bb` (avoids duplicate Phi edges).
        if cfg.preds(t_bb).contains(&update_bb) || cfg.preds(f_bb).contains(&update_bb) {
            continue;
        }

        // Unlink `update_bb`'s `Jump(guard_bb)` and move all instructions of `guard_bb` into `update_bb`.
        unlink_inst_clean(func, u_last);
        for &gid in &g_insts {
            func.unlink_inst(gid);
            let prev_last = func.blocks[update_bb.index()].last_inst;
            func.inst_links[gid.index()] = wz_ir::InstLink {
                block: update_bb,
                prev: prev_last,
                next: InstId::INVALID,
            };
            if prev_last.is_valid() {
                func.inst_links[prev_last.index()].next = gid;
            } else {
                func.blocks[update_bb.index()].first_inst = gid;
            }
            func.blocks[update_bb.index()].last_inst = gid;
        }
        // Rename `guard_bb` -> `update_bb` in `Phi` nodes of both branch targets.
        for target_bb in [t_bb, f_bb] {
            crate::passes::util::rename_phi_pred(func, target_bb, guard_bb, update_bb);
        }
        // Leave `guard_bb` with a single `Unreachable` terminator so CFG verification stays valid.
        let (us, ul) = func.push_operands(&[]);
        func.append_inst(
            guard_bb,
            Inst {
                op: Opcode::Unreachable,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: us,
                ops_len: ul,
                aux: 0,
            },
        );
        changed = true;
        break;
    }
    changed
}

/// Threads trivial integer reduction `Phi`s through dedicated single-predecessor loop exit
/// blocks (`exit_bb` with only `Phi`s + `Jump(merge_bb)`), rewiring the loop's exit branch
/// directly to `merge_bb` and forwarding the exact integer reduction value into `merge_bb`'s
/// `Phi`s.
pub(super) fn thread_integer_reductions_through_exits(
    func: &mut Function,
    cfg: &CfgInfo,
    _dom: &DomTree,
    loops: &crate::analysis::LoopForest,
) -> bool {
    let mut changed = false;
    for lp in &loops.loops {
        let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
        for &lbb in &lp.blocks {
            let last = func.blocks[lbb.index()].last_inst;
            if !last.is_valid() || func.insts[last.index()].op != Opcode::Branch {
                continue;
            }
            let ops = func.inst_raw_operands(&func.insts[last.index()]).to_vec();
            if ops.len() < 3 {
                continue;
            }
            for &edge_idx in &[1usize, 2usize] {
                let exit_bb = BlockId::new(ops[edge_idx]);
                if loop_set.contains(&exit_bb) || exit_bb == BlockId::new(0) {
                    continue;
                }
                // `exit_bb` must have single predecessor `lbb`, end in `Jump(merge_bb)`, and
                // contain ONLY single-incoming `Phi`s carrying integer reduction values.
                if cfg.preds(exit_bb) != [lbb] {
                    continue;
                }
                let e_last = func.blocks[exit_bb.index()].last_inst;
                if !e_last.is_valid() || func.insts[e_last.index()].op != Opcode::Jump {
                    continue;
                }
                let merge_bb = BlockId::new(func.inst_raw_operands(&func.insts[e_last.index()])[0]);
                if merge_bb == exit_bb || merge_bb == lbb || loop_set.contains(&merge_bb) {
                    continue;
                }
                if cfg.preds(merge_bb).contains(&lbb) {
                    continue;
                }
                let e_insts: Vec<InstId> = func.block_insts(exit_bb).collect();
                let mut phi_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
                let mut all_int_phis = true;
                for &eid in &e_insts {
                    if eid == e_last {
                        continue;
                    }
                    let einst = func.insts[eid.index()];
                    if einst.op != Opcode::Phi || !einst.result.is_valid() {
                        all_int_phis = false;
                        break;
                    }
                    if !func
                        .value_type(einst.result)
                        .is_some_and(wz_ir::TypeId::is_int)
                    {
                        all_int_phis = false;
                        break;
                    }
                    let incs = func.phi_incomings(&einst);
                    if incs.len() != 1 || incs[0].0 != lbb {
                        all_int_phis = false;
                        break;
                    }
                    phi_map.insert(einst.result, incs[0].1);
                }
                if !all_int_phis || phi_map.is_empty() {
                    continue;
                }
                // Verify none of `exit_bb`'s Phi results are used outside `merge_bb`'s Phis.
                let mut safe = true;
                for bi in 0..func.blocks.len() {
                    let bb = BlockId::from_usize(bi);
                    if bb == exit_bb {
                        continue;
                    }
                    for iid in func.block_insts(bb) {
                        let inst = &func.insts[iid.index()];
                        if bb == merge_bb && inst.op == Opcode::Phi {
                            func.for_each_phi_incoming(inst, |p, v| {
                                if phi_map.contains_key(&v) && p != exit_bb {
                                    safe = false;
                                }
                            });
                        } else {
                            for_each_inst_value_use(func, inst, |v| {
                                if phi_map.contains_key(&v) {
                                    safe = false;
                                }
                            });
                        }
                    }
                    if !safe {
                        break;
                    }
                }
                if !safe {
                    continue;
                }

                // Thread `lbb`'s exit edge directly to `merge_bb` and substitute `phi_map`
                // inside `merge_bb`'s `Phi`s!
                let br_start = func.insts[last.index()].ops_start as usize;
                func.operand_pool[br_start + edge_idx] = merge_bb.raw();

                let m_phis: Vec<InstId> = func
                    .block_insts(merge_bb)
                    .take_while(|&id| func.insts[id.index()].op == Opcode::Phi)
                    .collect();
                for pid in m_phis {
                    let p = func.insts[pid.index()];
                    let start = p.ops_start as usize;
                    let len = p.ops_len as usize;
                    for pair in (0..len).step_by(2) {
                        if func.operand_pool[start + pair] == exit_bb.raw() {
                            func.operand_pool[start + pair] = lbb.raw();
                            let old_v = ValueId::new(func.operand_pool[start + pair + 1]);
                            if let Some(&mapped_v) = phi_map.get(&old_v) {
                                func.operand_pool[start + pair + 1] = mapped_v.raw();
                            }
                        }
                    }
                }

                // Replace `exit_bb` with a clean `Unreachable` so `CfgSimplifyPass` prunes it.
                for &eid in &e_insts {
                    unlink_inst_clean(func, eid);
                }
                let (us, ul) = func.push_operands(&[]);
                func.append_inst(
                    exit_bb,
                    Inst {
                        op: Opcode::Unreachable,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start: us,
                        ops_len: ul,
                        aux: 0,
                    },
                );
                changed = true;
                return changed;
            }
        }
    }
    changed
}

/// A limit read only on entry to the body must be defined even if the
/// loop is empty. Recognize a wrapping counter from an earlier loop, e.g.
/// a vector length produced by successive pushes.
pub(super) fn defined_loop_limit(func: &Function, limit: ValueId) -> bool {
    use crate::passes::util::const_int_of;
    let Some(meta) = func.value_meta(limit) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::NO_UNDEF) || const_int_of(func, limit).is_some() {
        return true;
    }
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let phi = func.insts[meta.def as usize];
    if phi.op != Opcode::Phi || phi.ops_len != 4 {
        return false;
    }
    let mut initialized = false;
    for (_, v) in func.phi_incomings(&phi) {
        if const_int_of(func, v).is_some() {
            initialized = true;
            continue;
        }
        let Some(src) = func.value_meta(v) else {
            return false;
        };
        if src.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let step = func.insts[src.def as usize];
        if step.op != Opcode::Add || step.flags != InstFlags::NONE {
            return false;
        }
        let ops = func.inst_raw_operands(&step);
        if ops[0] != limit.raw() || const_int_of(func, ValueId::new(ops[1])).is_none() {
            return false;
        }
    }
    initialized
}
