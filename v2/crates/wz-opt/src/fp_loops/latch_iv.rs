//! Sink header IV updates (`iv + step` / `iv - step`) onto a unique exiting
//! latch when `next` is only used by the latch compare and backedge phi, so
//! `iv` and `next` coalesce without a backedge copy or trampoline branch.
use super::*;
use crate::analysis::{DomTree, LoopForest};
use crate::passes::util::value_use_counts;
use wz_ir::InstLink;

fn is_non_eh(f: &Function, bb: BlockId) -> bool {
    first_non_phi_inst(f, bb).is_some_and(|id| {
        let op = f.insts[id.index()].op;
        !op.is_eh_pad() && op != Opcode::CatchSwitch
    })
}

fn is_invariant_step(f: &Function, dom: &DomTree, lp: &LoopInfo, step: ValueId) -> bool {
    let Some(m) = f.value_meta(step) else {
        return false;
    };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let Some(bb) = f.inst_links.get(m.def as usize).map(|l| l.block) else {
        return false;
    };
    let op = f.insts[m.def as usize].op;
    bb.is_valid()
        && op != Opcode::Invoke
        && dom.dominates(bb, lp.header)
        && (op == Opcode::ConstInt || !lp.blocks.contains(&bb))
}

fn latch_cmp(f: &Function, loops: &LoopForest, lp: &LoopInfo) -> Option<(BlockId, InstId)> {
    let [latch] = *lp.latches.as_slice() else {
        return None;
    };
    let head = lp.header;
    if latch == head
        || loops.loop_of(latch) != Some(lp.id)
        || f.blocks[head.index()].cold
        || f.blocks[latch.index()].cold
        || lp.blocks.len() > 96
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
        || !is_non_eh(f, head)
        || !is_non_eh(f, latch)
    {
        return None;
    }
    let term = f.blocks[latch.index()].last_inst;
    if !term.is_valid() || f.insts[term.index()].op != Opcode::Branch {
        return None;
    }
    let &[cond, t_raw, e_raw] = f.inst_raw_operands(&f.insts[term.index()]) else {
        return None;
    };
    let (t_bb, e_bb) = (BlockId::new(t_raw), BlockId::new(e_raw));
    if t_bb == e_bb
        || (t_bb != head && e_bb != head)
        || lp.blocks.contains(if t_bb == head { &e_bb } else { &t_bb })
    {
        return None;
    }
    let cm = f.value_meta(ValueId::new(cond))?;
    if cm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let cmp_id = InstId::new(cm.def);
    (f.inst_links.get(cmp_id.index()).map(|l| l.block) == Some(latch)
        && f.insts[cmp_id.index()].op == Opcode::ICmp)
        .then_some((latch, cmp_id))
}

fn find_candidate(
    f: &Function,
    dom: &DomTree,
    loops: &LoopForest,
    lp: &LoopInfo,
    counts: &mut Option<Vec<u32>>,
) -> Option<(InstId, InstId)> {
    let (latch, cmp_id) = latch_cmp(f, loops, lp)?;
    let head = lp.header;
    let &[lhs_raw, rhs_raw] = f.inst_raw_operands(&f.insts[cmp_id.index()]) else {
        return None;
    };
    let (lhs, rhs) = (ValueId::new(lhs_raw), ValueId::new(rhs_raw));
    for next_val in [lhs, rhs] {
        let Some(nm) = f.value_meta(next_val) else {
            continue;
        };
        let next_id = InstId::new(nm.def);
        if nm.flags.contains(ValueFlags::IS_PARAM)
            || f.inst_links.get(next_id.index()).map(|l| l.block) != Some(head)
        {
            continue;
        }
        let next_inst = f.insts[next_id.index()];
        if next_inst.flags != InstFlags::NONE
            || !matches!(next_inst.op, Opcode::Add | Opcode::Sub)
            || !matches!(
                f.value_type(next_val),
                Some(TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64)
            )
        {
            continue;
        }
        let &[a_raw, b_raw] = f.inst_raw_operands(&next_inst) else {
            continue;
        };
        let (a, b) = (ValueId::new(a_raw), ValueId::new(b_raw));
        let cands = [(a, b), (b, a)];
        let pairs = if next_inst.op == Opcode::Add {
            &cands[..]
        } else {
            &cands[..1]
        };
        let Some((iv, _)) = pairs.iter().copied().find(|&(iv, step)| {
            if iv == step || iv == lhs || iv == rhs {
                return false;
            }
            let Some(im) = f.value_meta(iv) else {
                return false;
            };
            let iv_id = InstId::new(im.def);
            if im.flags.contains(ValueFlags::IS_PARAM)
                || f.inst_links.get(iv_id.index()).map(|l| l.block) != Some(head)
                || f.insts[iv_id.index()].op != Opcode::Phi
            {
                return false;
            }
            let (mut from_latch, mut other_edge) = (false, false);
            f.for_each_phi_incoming(&f.insts[iv_id.index()], |pred, val| {
                if val == next_val {
                    if pred == latch {
                        from_latch = true;
                    } else {
                        other_edge = true;
                    }
                }
            });
            from_latch && !other_edge && is_invariant_step(f, dom, lp, step)
        }) else {
            continue;
        };
        let (mut cur, mut blocked) = (f.inst_links[cmp_id.index()].next, false);
        while cur.is_valid() && !blocked {
            let ci = &f.insts[cur.index()];
            blocked |= matches!(
                ci.op,
                Opcode::Call
                    | Opcode::IndirectCall
                    | Opcode::TailCall
                    | Opcode::Invoke
                    | Opcode::InlineAsm
            );
            for_each_inst_value_use(f, ci, |v| blocked |= v == iv);
            cur = f.inst_links[cur.index()].next;
        }
        for id in f.block_insts(head) {
            let hi = f.insts[id.index()];
            if hi.op != Opcode::Phi || blocked {
                break;
            }
            f.for_each_phi_incoming(&hi, |pred, val| blocked |= pred == latch && val == iv);
        }
        if blocked {
            continue;
        }
        let uses = counts.get_or_insert_with(|| value_use_counts(f));
        if uses.get(next_val.index()).copied() != Some(2) {
            continue;
        }
        let (mut early, mut cur) = (1u32, f.blocks[head.index()].first_inst);
        while cur.is_valid() && cur != next_id {
            let ci = &f.insts[cur.index()];
            if ci.op != Opcode::Phi {
                for_each_inst_value_use(f, ci, |v| {
                    early = early.saturating_add(u32::from(v == iv))
                });
            }
            cur = f.inst_links[cur.index()].next;
        }
        if uses.get(iv.index()).copied().unwrap_or(0) <= early {
            continue;
        }
        return Some((next_id, cmp_id));
    }
    None
}

pub(super) fn move_inst_before(f: &mut Function, id: InstId, before: InstId) {
    f.unlink_inst(id);
    let (bb, prev) = (
        f.inst_links[before.index()].block,
        f.inst_links[before.index()].prev,
    );
    f.inst_links[id.index()] = InstLink {
        prev,
        next: before,
        block: bb,
    };
    f.inst_links[before.index()].prev = id;
    if prev.is_valid() {
        f.inst_links[prev.index()].next = id;
    } else {
        f.blocks[bb.index()].first_inst = id;
    }
}

pub(super) fn run(
    f: &mut Function,
    module: Option<&Module>,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if !f.insts.iter().any(|i| i.op == Opcode::Phi) {
        return false;
    }
    let (_, _, loops) = analyses.cfg_dom_loops(f);
    if !loops
        .loops
        .iter()
        .any(|lp| latch_cmp(f, loops, lp).is_some())
    {
        return false;
    }
    let (_, dom, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
    let (mut counts, mut moves) = (None, Vec::new());
    for lp in &loops.loops {
        let [latch] = *lp.latches.as_slice() else {
            continue;
        };
        if tiers.tier(lp.header) == crate::Tier::Hot
            && tiers.tier(latch) == crate::Tier::Hot
            && let Some(pair) = find_candidate(f, dom, loops, lp, &mut counts)
        {
            moves.push(pair);
        }
    }
    if moves.is_empty() {
        return false;
    }
    for (next_id, cmp_id) in moves {
        move_inst_before(f, next_id, cmp_id);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{
        CallingConv, InterpConfig, InterpValue, ModuleBuilder, RegionId, RegionKind, TargetSpec,
        verify_module,
    };
    use wz_target::OptLevel;

    #[test]
    fn sinks_header_iv_update_onto_latch_and_respects_guards() {
        let (target, i) = (
            TargetSpec::parse("aarch64-apple-darwin").unwrap(),
            TypeId::I64,
        );
        for (call, extra, cold, region, use_iv, expect) in [
            (false, false, false, false, true, true),
            (true, false, false, false, true, true),
            (false, true, false, false, true, false),
            (false, false, true, false, true, false),
            (false, false, false, true, true, false),
            (false, false, false, false, false, false),
        ] {
            let mut m = ModuleBuilder::new(target);
            let callee = m.declare_function("bump", vec![i, i], vec![i], CallingConv::C);
            let mut cb = m.build_function(callee);
            let cb0 = cb.create_block();
            cb.switch_to_block(cb0);
            let (p0, p1) = (cb.param(0), cb.param(1));
            let r = cb.add(p0, p1);
            cb.ret(&[r]);
            cb.finish();
            let id = m.declare_function("scan", vec![i, i], vec![i], CallingConv::C);
            let mut b = m.build_function(id);
            let [pre, hdr, body, skip, latch, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let ((n, seed), (z, one)) = (
                (b.param(0), b.param(1)),
                (b.const_int(i, 0), b.const_int(i, 1)),
            );
            b.jump(hdr);
            b.switch_to_block(hdr);
            let ((ji, j), (ai, acc)) = (b.phi(i, &[(pre, z)]), b.phi(i, &[(pre, seed)]));
            let (next, idx) = (b.add(j, one), if use_iv { j } else { seed });
            let cond = b.icmp(ICmpPred::Eq, idx, z);
            b.branch(cond, skip, body);
            b.switch_to_block(skip);
            b.jump(latch);
            b.switch_to_block(body);
            let arg = if extra { next } else { idx };
            let upd = if call {
                b.call(callee, &[acc, arg], i, None, None).unwrap()
            } else {
                b.add(acc, arg)
            };
            b.jump(latch);
            b.switch_to_block(latch);
            let (_, acc2) = b.phi(i, &[(skip, acc), (body, upd)]);
            let more = b.icmp(ICmpPred::Slt, next, n);
            b.add_phi_incoming(ji, latch, next);
            b.add_phi_incoming(ai, latch, acc2);
            b.branch(more, hdr, exit);
            b.switch_to_block(exit);
            b.ret(&[acc2]);
            if cold {
                b.set_block_cold(hdr, true);
            }
            if region {
                let r = b.create_region(RegionId::INVALID, RegionKind::Cold);
                b.set_block_region(body, r);
            }
            b.finish();
            let before = m.finish();
            verify_module(&before).unwrap();
            let (cfg, args) = (
                OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                [6, 3].map(InterpValue::i64),
            );
            let after = diff_check_pass(
                &before,
                &FpLoops,
                id,
                &args,
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(id).unwrap();
            let (next_id, cmp_id) = (
                InstId::new(f.values[next.index()].def),
                InstId::new(f.values[more.index()].def),
            );
            assert_eq!(
                f.inst_links[next_id.index()].block,
                if expect { latch } else { hdr }
            );
            if expect {
                assert_eq!(f.inst_links[next_id.index()].next, cmp_id);
                let (mut again, mut cache) = (f.clone(), FunctionAnalysisCache::new());
                assert_eq!(
                    FpLoops
                        .run(&mut again, Some(&after), &cfg, &mut cache)
                        .unwrap(),
                    PreservedAnalyses::ALL
                );
            }
        }
    }
}
