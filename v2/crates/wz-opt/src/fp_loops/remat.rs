//! Rematerialize one-use loop-invariant immediate `ICmp` and `Add`/`Sub` defs
//! into hot loops with calls when live values approach ARM64's callee-saved cap.
use super::*;
use crate::analysis::DomTree;
use crate::passes::util::{const_int_of, sign_extend_bits, value_use_counts};
use wz_ir::ICmpPred;

const MAX_BLOCKS: usize = 32;
const MAX_INSTS: usize = 128;
const PRESSURE_MIN: usize = 9; // AArch64 has 10 callee-saved GPRs (x19..x28).

fn is_call(op: Opcode) -> bool {
    matches!(op, Opcode::Call | Opcode::IndirectCall | Opcode::Invoke)
}

fn is_const(f: &Function, v: ValueId) -> bool {
    def(f, v).is_some_and(|i| {
        matches!(
            i.op,
            Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::ConstFloat
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::ConstVec
        )
    })
}

fn imm12(f: &Function, v: ValueId, neg: bool) -> bool {
    const_int_of(f, v).is_some_and(|(r, b)| {
        matches!(b, 32 | 64) && (r < 4096 || (neg && (-4095..0).contains(&sign_extend_bits(r, b))))
    })
}

fn dominates_val(f: &Function, dom: &DomTree, v: ValueId, target: BlockId) -> bool {
    let Some(m) = f.value_meta(v) else {
        return false;
    };
    m.flags.contains(ValueFlags::IS_PARAM)
        || f.inst_links.get(m.def as usize).is_some_and(|l| {
            l.block.is_valid()
                && l.block != target
                && f.insts[m.def as usize].op != Opcode::Invoke
                && dom.dominates(l.block, target)
        })
}

fn candidate_input(
    f: &Function,
    dom: &DomTree,
    inst: Inst,
    target: BlockId,
    cmp: bool,
) -> Option<ValueId> {
    let &[a, b] = f.inst_raw_operands(&inst) else {
        return None;
    };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    let ty = if cmp {
        f.value_type(a)
    } else {
        f.value_type(inst.result)
    };
    if !matches!(ty, Some(TypeId::I32 | TypeId::I64))
        || !dominates_val(f, dom, a, target)
        || !dominates_val(f, dom, b, target)
    {
        return None;
    }
    let pair = |neg| {
        (!is_const(f, a) && imm12(f, b, neg))
            .then_some(a)
            .or_else(|| (!is_const(f, b) && imm12(f, a, neg)).then_some(b))
    };
    match inst.op {
        Opcode::ICmp if cmp => pair(!matches!(
            ICmpPred::from_u16(inst.aux)?,
            ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Ugt | ICmpPred::Uge
        )),
        Opcode::Add if !cmp => pair(true),
        Opcode::Sub if !cmp => (!is_const(f, a) && imm12(f, b, true)).then_some(a),
        _ => None,
    }
}

fn loop_has_hot_call(f: &Function, lp: &LoopInfo) -> bool {
    lp.children.is_empty()
        && (2..=MAX_BLOCKS).contains(&lp.blocks.len())
        && !f.blocks[lp.header.index()].cold
        && !lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
        && lp.blocks.iter().any(|&b| {
            !f.blocks[b.index()].cold && f.block_insts(b).any(|id| is_call(f.insts[id.index()].op))
        })
}

pub(super) fn run(
    f: &mut Function,
    module: Option<&Module>,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if !f.insts.iter().any(|i| is_call(i.op))
        || !crate::pipeline::cfg_has_rpo_back_edge(analyses.cfg(f))
        || !analyses
            .loop_forest(f)
            .loops
            .iter()
            .any(|lp| loop_has_hot_call(f, lp))
    {
        return false;
    }
    let (_, dom, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
    let (mut counts, mut changed) = (None, false);
    for lp in loops.loops.iter().rev() {
        if tiers.tier(lp.header) == crate::Tier::Hot
            && loop_has_hot_call(f, lp)
            && sink(f, dom, lp, &mut counts)
        {
            changed = true;
        }
    }
    changed
}

fn sink(f: &mut Function, dom: &DomTree, lp: &LoopInfo, counts: &mut Option<Vec<u32>>) -> bool {
    let in_lp = |b: BlockId| lp.blocks.contains(&b);
    let (mut insts, mut header_phis, mut live_ins) = (0usize, 0usize, FxHashSet::default());
    let mut note_live = |f: &Function, v: ValueId| {
        if !is_const(f, v)
            && let Some(m) = f.value_meta(v)
            && (m.flags.contains(ValueFlags::IS_PARAM)
                || f.inst_links
                    .get(m.def as usize)
                    .is_some_and(|l| l.block.is_valid() && !in_lp(l.block)))
        {
            live_ins.insert(v);
        }
    };
    for &bb in &lp.blocks {
        if f.blocks[bb.index()].cold {
            continue;
        }
        for iid in f.block_insts(bb) {
            insts += 1;
            if insts > MAX_INSTS {
                return false;
            }
            let inst = f.insts[iid.index()];
            if inst.op == Opcode::Phi {
                header_phis += usize::from(bb == lp.header);
                f.for_each_phi_incoming(&inst, |p, v| {
                    if in_lp(p) {
                        note_live(f, v);
                    }
                });
            } else {
                for_each_inst_value_use(f, &inst, |v| note_live(f, v));
            }
        }
    }
    if live_ins.len() + header_phis < PRESSURE_MIN {
        return false;
    }
    let uses = counts.get_or_insert_with(|| value_use_counts(f));
    let (mut cands, mut input_counts, func) = (Vec::new(), FxHashMap::default(), &*f);
    let mut try_add = |val: ValueId, target: BlockId, before: InstId, cmp: bool| {
        let Some(m) = func.value_meta(val) else {
            return;
        };
        if m.flags.contains(ValueFlags::IS_PARAM) || uses.get(val.index()).copied() != Some(1) {
            return;
        }
        let id = InstId::new(m.def);
        let Some(def_bb) = func.inst_links.get(id.index()).map(|l| l.block) else {
            return;
        };
        if !def_bb.is_valid()
            || in_lp(def_bb)
            || func.blocks[def_bb.index()].cold
            || func.blocks[def_bb.index()].region.is_valid()
            || !dom.dominates(def_bb, lp.header)
        {
            return;
        }
        if let Some(input) = candidate_input(func, dom, func.insts[id.index()], target, cmp) {
            *input_counts.entry(input).or_insert(0u32) += 1;
            cands.push((id, val, input, before));
        }
    };
    for &bb in &lp.blocks {
        if func.blocks[bb.index()].cold {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Phi {
                break;
            }
            func.for_each_phi_incoming(&inst, |p, val| {
                if in_lp(p) && p != lp.header && !func.blocks[p.index()].cold {
                    let term = func.blocks[p.index()].last_inst;
                    if term.is_valid()
                        && matches!(func.insts[term.index()].op, Opcode::Jump | Opcode::Branch)
                    {
                        try_add(val, p, term, false);
                    }
                }
            });
        }
        let term = func.blocks[bb.index()].last_inst;
        if bb != lp.header
            && term.is_valid()
            && func.insts[term.index()].op == Opcode::Branch
            && let &[cond, y, n] = func.inst_raw_operands(&func.insts[term.index()])
            && y != n
        {
            try_add(ValueId::new(cond), bb, term, true);
        }
    }
    cands.retain(|c| live_ins.contains(&c.2) || input_counts[&c.2] >= 2);
    if cands.is_empty() {
        return false;
    }
    for (id, res, _, before) in cands {
        let inst = f.insts[id.index()];
        f.unlink_inst(id);
        f.values[res.index()].def = f.insert_inst_before(before, inst).raw();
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
    fn sinks_one_use_invariants_across_hot_call_loop_and_respects_guards() {
        let (target, i) = (
            TargetSpec::parse("aarch64-apple-darwin").unwrap(),
            TypeId::I64,
        );
        for (with_call, cold, region, expect) in [
            (true, false, false, true),
            (false, false, false, false),
            (true, true, false, false),
            (true, false, true, false),
        ] {
            let mut m = ModuleBuilder::new(target);
            let callee = m.declare_function("step", vec![i, i], vec![i], CallingConv::C);
            let mut cb = m.build_function(callee);
            let cb0 = cb.create_block();
            cb.switch_to_block(cb0);
            let (p0, p1) = (cb.param(0), cb.param(1));
            let s = cb.add(p0, p1);
            cb.ret(&[s]);
            cb.finish();
            let id = m.declare_function("driver", vec![i; 6], vec![i], CallingConv::C);
            let mut b = m.build_function(id);
            let [pre, hdr, cmp0, arm0, cmp1, arm1, join, latch, exit] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let [x, a, k0, k1, k2, k3] = std::array::from_fn(|idx| b.param(idx));
            let [z, one, four, lim, step] = [0, 1, 4, 30, 8].map(|n| b.const_int(i, n));
            let (c0, c1) = (
                b.icmp(ICmpPred::Slt, x, lim),
                b.icmp(ICmpPred::Sge, x, step),
            );
            let (v0, v1) = (b.add(x, one), b.sub(x, step));
            b.jump(hdr);
            b.switch_to_block(hdr);
            let ((ji, j), (ai, acc)) = (b.phi(i, &[(pre, z)]), b.phi(i, &[(pre, a)]));
            let (next, is_z) = (b.add(j, one), b.icmp(ICmpPred::Eq, j, z));
            b.branch(is_z, cmp0, cmp1);
            b.switch_to_block(cmp0);
            b.branch(c0, arm0, latch);
            b.switch_to_block(arm0);
            b.jump(join);
            b.switch_to_block(cmp1);
            b.branch(c1, arm1, latch);
            b.switch_to_block(arm1);
            b.jump(join);
            b.switch_to_block(join);
            let (_, picked) = b.phi(i, &[(arm0, v0), (arm1, v1)]);
            let t = [k0, k1, k2, k3]
                .into_iter()
                .fold(picked, |p, k| b.add(p, k));
            let got = if with_call {
                b.call(callee, &[acc, t], i, None, None).unwrap()
            } else {
                b.add(acc, t)
            };
            b.jump(latch);
            b.switch_to_block(latch);
            let (_, acc2) = b.phi(i, &[(cmp0, acc), (cmp1, acc), (join, got)]);
            b.add_phi_incoming(ji, latch, next);
            b.add_phi_incoming(ai, latch, acc2);
            let more = b.icmp(ICmpPred::Slt, next, four);
            b.branch(more, hdr, exit);
            b.switch_to_block(exit);
            b.ret(&[acc2]);
            if cold {
                b.set_block_cold(hdr, true);
            }
            if region {
                let r = b.create_region(RegionId::INVALID, RegionKind::Cold);
                b.set_block_region(join, r);
            }
            b.finish();
            let before = m.finish();
            verify_module(&before).unwrap();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let args = [12, 5, 1, 2, 3, 4].map(InterpValue::i64);
            let after = diff_check_pass(&before, &FpLoops, id, &args, cfg, InterpConfig::default())
                .unwrap();
            let f = after.defined_func(id).unwrap();
            let bb_of = |v: ValueId| f.inst_links[f.values[v.index()].def as usize].block;
            assert_eq!(
                [bb_of(c0), bb_of(c1), bb_of(v0), bb_of(v1)],
                if expect {
                    [cmp0, cmp1, arm0, arm1]
                } else {
                    [pre; 4]
                }
            );
        }
    }
}
