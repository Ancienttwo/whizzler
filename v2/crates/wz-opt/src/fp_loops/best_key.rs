//! A sequence of conditional arg-min / arg-max updates often reloads
//! the winning element through a just-selected index. Version a complete
//! guarded chain when all candidates participate and are in range. Keep
//! its key as well as its index in SSA. Preserve every comparison, in
//! order, including its choice on ties and unordered operands.
use super::*;
use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{const_int_of, unlink_inst_clean};
use wz_ir::{FCmpPred, FunctionBuilder, ICmpPred};

struct Stage {
    gate: ValueId,
    candidate: ValueId,
    old: ValueId,
    base: ValueId,
    len: ValueId,
    result: ValueId,
    pred: FCmpPred,
    selected: ValueId,
    join: BlockId,
    arms: [BlockId; 5],
}

fn branch(f: &Function, bb: BlockId) -> Option<(ValueId, BlockId, BlockId)> {
    let t = f.insts[f.blocks[bb.index()].last_inst.index()];
    let &[c, y, n] = f.inst_raw_operands(&t) else {
        return None;
    };
    (t.op == Opcode::Branch && y != n).then_some((
        ValueId::new(c),
        BlockId::new(y),
        BlockId::new(n),
    ))
}

fn stage(f: &Function, cfg: &CfgInfo, start: BlockId) -> Option<Stage> {
    let (gate, test, skip) = branch(f, start)?;
    let ops = |bb: BlockId, from| {
        if cfg.preds(bb) != [from] || f.blocks[bb.index()].region.is_valid() {
            return None;
        }
        let insts: Vec<_> = f
            .block_insts(bb)
            .take(7)
            .map(|id| f.insts[id.index()])
            .collect();
        insts
            .iter()
            .all(|i| i.flags == InstFlags::NONE)
            .then_some(insts)
    };
    let jump = |i: &Inst| (i.op == Opcode::Jump).then(|| BlockId::new(f.inst_raw_operands(i)[0]));
    let (nonnegative, bounds, join) = branch(f, test)?;
    let [pass] = ops(skip, start)?[..] else {
        return None;
    };
    if jump(&pass)? != join {
        return None;
    }
    let cmp = |inst: Inst, v: ValueId, p: ICmpPred| {
        let &[i, n] = f.inst_raw_operands(&inst) else {
            return None;
        };
        (inst.result == v && inst.op == Opcode::ICmp && inst.aux == p as u16)
            .then_some((ValueId::new(i), ValueId::new(n)))
    };
    let [sign, _] = ops(test, start)?[..] else {
        return None;
    };
    let (candidate, z) = cmp(sign, nonnegative, ICmpPred::Sge)?;
    if const_int_of(f, z)?.0 != 0 || f.value_type(candidate) != Some(TypeId::I64) {
        return None;
    }
    let (ok, load_new, _) = branch(f, bounds)?;
    let [check, _] = ops(bounds, test)?[..] else {
        return None;
    };
    let (k, len) = cmp(check, ok, ICmpPred::Ult)?;
    if k != candidate {
        return None;
    }
    let (ok, load_old, _) = branch(f, load_new)?;
    let [scale, ptr, new_key, idx_check, _] = ops(load_new, bounds)?[..] else {
        return None;
    };
    let (old, n) = cmp(idx_check, ok, ICmpPred::Ult)?;
    let [scale2, ptr2, old_key, compare, select, to] = ops(load_old, load_new)?[..] else {
        return None;
    };
    if len != n
        || jump(&to)? != join
        || cfg.preds(join).len() != 3
        || f.blocks[join.index()].region.is_valid()
    {
        return None;
    }
    let input = |i: ValueId, m: Inst, p: Inst, v: Inst| {
        let (base, idx, 3) = fields::parts(f, p)? else {
            return None;
        };
        (m.op == Opcode::Shl
            && f.inst_raw_operands(&p)[1] == m.result.raw()
            && idx == i
            && v.op == Opcode::Load
            && f.inst_raw_operands(&v) == [p.result.raw(), 8]
            && f.value_type(v.result) == Some(TypeId::F64))
        .then_some(base)
    };
    let base = input(k, scale, ptr, new_key)?;
    if input(old, scale2, ptr2, old_key)? != base
        || compare.op != Opcode::FCmp
        || f.inst_raw_operands(&compare) != [new_key.result.raw(), old_key.result.raw()]
        || select.op != Opcode::Select
        || f.inst_raw_operands(&select) != [compare.result.raw(), k.raw(), old.raw()]
    {
        return None;
    }
    let pred = FCmpPred::from_u16(compare.aux)?;
    let mut insts = f.block_insts(join);
    let phi = f.insts[insts.next()?.index()];
    if phi.op != Opcode::Phi
        || phi.ops_len != 6
        || f.insts[insts.next()?.index()].op == Opcode::Phi
        || incoming(f, phi, skip)? != old
        || incoming(f, phi, test)? != old
        || incoming(f, phi, load_old)? != select.result
    {
        return None;
    }
    Some(Stage {
        gate,
        candidate,
        old,
        base,
        len,
        result: phi.result,
        pred,
        selected: select.result,
        join,
        arms: [test, skip, bounds, load_new, load_old],
    })
}

fn collect(f: &Function, cfg: &CfgInfo, dom: &DomTree, lp: &LoopInfo) -> Option<Vec<Stage>> {
    let h = lp.header;
    let mut steps: Vec<Stage> = Vec::new();
    let mut bb = h;
    let available = |x| {
        f.value_meta(x).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || dom.dominates(f.inst_links[m.def as usize].block, h)
        })
    };
    while steps.len() < 8 {
        if bb != h && f.block_insts(bb).take(3).count() != 2 {
            break;
        }
        let Some(s) = stage(f, cfg, bb) else { break };
        if s.join == h
            || !lp.blocks.contains(&s.join)
            || !available(s.gate)
            || !available(s.candidate)
        {
            break;
        }
        if let Some(prev) = steps.last() {
            if s.base != prev.base || s.len != prev.len || s.old != prev.result {
                break;
            }
        } else {
            let (length, 64) = const_int_of(f, s.len)? else {
                return None;
            };
            if !available(s.old)
                || !available(s.len)
                || !available(s.base)
                || !length.is_power_of_two()
                || length > 1 << 59
            {
                return None;
            }
        }
        bb = s.join;
        steps.push(s);
    }
    if steps.len() < 3 {
        return None;
    }
    // On the original path we split a select into two edges. Its result
    // must be consumed only by the index phi on that edge.
    let uses = crate::passes::util::value_use_counts(f);
    if steps.iter().any(|s| uses[s.selected.index()] != 1) {
        return None;
    }
    // Check the bypassed region has no live-outs other than its final
    // index. Original panic paths remain reachable only from slow arms.
    let mut region = FxHashSet::default();
    for s in &steps {
        region.extend(s.arms);
        if s.join != bb {
            region.insert(s.join);
        }
    }
    if region.contains(&h) || region.contains(&bb) || region.len() != steps.len() * 6 - 1 {
        return None;
    }
    let mut skipped = FxHashSet::default();
    for &b in &region {
        for id in f.block_insts(b) {
            let v = f.insts[id.index()].result;
            if v.is_valid() {
                skipped.insert(v);
            }
        }
    }
    for &outer in cfg.rpo() {
        if region.contains(&outer)
            || (outer != bb && cfg.preds(outer).iter().all(|b| region.contains(b)))
        {
            continue;
        }
        for id in f.block_insts(outer) {
            let op = f.insts[id.index()];
            if outer == bb && op.op == Opcode::Phi {
                continue;
            }
            let mut live = false;
            for_each_inst_value_use(f, &op, |v| live |= skipped.contains(&v));
            if live {
                return None;
            }
        }
    }
    Some(steps)
}

pub(super) fn transform(f: &mut Function, cfg: &CfgInfo, dom: &DomTree, lp: &LoopInfo) -> bool {
    let Some(steps) = collect(f, cfg, dom, lp) else {
        return false;
    };
    let first = &steps[0];
    let last = steps.last().unwrap();
    let h = lp.header;
    let old_end = f.blocks[h.index()].last_inst;
    let old = f.insts[old_end.index()];
    let slow = f.create_block();
    let fast = f.create_block();
    unlink_inst_clean(f, old_end);
    f.append_inst(slow, old);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(h);
    // For a power-of-two limit, OR of the indices has no high bits iff
    // all of them are below the limit. This proves the signed tests too.
    let mut all = first.old;
    let mut enabled = first.gate;
    for (i, s) in steps.iter().enumerate() {
        all = b.binop(Opcode::Or, InstFlags::NONE, all, s.candidate);
        if i != 0 {
            enabled = b.binop(Opcode::And, InstFlags::NONE, enabled, s.gate);
        }
    }
    let in_bounds = b.icmp(ICmpPred::Ult, all, first.len);
    let ok = b.binop(Opcode::And, InstFlags::NONE, enabled, in_bounds);
    b.branch(ok, fast, slow);
    b.switch_to_block(fast);
    let shift = b.const_int(TypeId::I64, 3);
    let mut key = |index| {
        let bytes = b.binop(Opcode::Shl, InstFlags::NONE, index, shift);
        let ptr = b.ptr_offset(first.base, bytes);
        b.load(ptr, TypeId::F64, 8)
    };
    let mut best = key(first.old);
    let values: Vec<_> = steps.iter().map(|s| key(s.candidate)).collect();
    // A conditional select in this recurrence serializes every compare
    // on the previous winning key. Branches allow speculation down the
    // unchanged path while both keys and indices stay in registers.
    let mut idx = first.old;
    let mut here = fast;
    for (i, (s, x)) in steps.iter().zip(values).enumerate() {
        let better = b.fcmp(s.pred, x, best);
        let take = b.create_block();
        let next = b.create_block();
        b.branch(better, take, next);
        b.switch_to_block(take);
        b.jump(next);
        b.switch_to_block(next);
        let (_, result) = b.phi(TypeId::I64, &[(here, idx), (take, s.candidate)]);
        idx = result;
        if i + 1 != steps.len() {
            let (_, result) = b.phi(TypeId::F64, &[(here, best), (take, x)]);
            best = result;
        }
        here = next;
    }
    b.jump(last.join);
    add_edge(f, last.result, here, idx);
    for s in steps {
        split_selection(f, s);
    }
    f.recompute_cfg();
    true
}

// At an edge of the search space, keep every gate and bounds check
// in place. A branch also breaks up the load-to-index dependency here.
fn split_selection(f: &mut Function, s: Stage) {
    let arm = s.arms[4];
    let tail = f.blocks[arm.index()].last_inst;
    let sid = InstId::new(f.values[s.selected.index()].def);
    let sel = f.insts[sid.index()];
    let c = ValueId::new(f.inst_raw_operands(&sel)[0]);
    let take = f.create_block();
    let phi = f.blocks[s.join.index()].first_inst;
    let mut v = f.inst_raw_operands(&f.insts[phi.index()]).to_vec();
    for pair in v.as_chunks_mut::<2>().0 {
        if pair[0] == arm.raw() {
            pair[1] = s.old.raw();
        }
    }
    v.extend([take.raw(), s.candidate.raw()]);
    let (start, len) = f.push_operands(&v);
    f.insts[phi.index()].ops_start = start;
    f.insts[phi.index()].ops_len = len;
    unlink_inst_clean(f, tail);
    unlink_inst_clean(f, sid);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(arm);
    b.branch(c, take, s.join);
    b.switch_to_block(take);
    b.jump(s.join);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::LoopForest;
    use crate::fuzz::diff_check_module;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module};

    #[test]
    fn guarded_keys_preserve_ties_unordered_skips_and_error_order() {
        let i = TypeId::I64;
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (limit, extra, live_out, enabled) in [
            (8, false, false, true),
            (7, false, false, false),
            (8, true, false, false),
            (8, false, true, false),
        ] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("choose", vec![i; 5], vec![i], CallingConv::C);
            let mut b = m.build_function(id);
            let [pre, h, back, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let z = b.const_int(i, 0);
            let one = b.const_int(i, 1);
            let two = b.const_int(i, 2);
            let n = b.const_int(i, limit);
            let shift = b.const_int(i, 3);
            let slot = b.create_slot(64, 8);
            let base = b.addr_of_slot(slot);
            for (idx, x) in [0.5, -2.0, 1., -2., -0., 0., f64::NAN, 4.]
                .into_iter()
                .enumerate()
            {
                let off = b.const_int(i, (idx * 8) as u128);
                let ptr = b.ptr_offset(base, off);
                let val = b.const_f64(x);
                b.store(ptr, val, 8);
            }
            let candidates = [b.param(1), b.param(2), b.param(3)];
            let gates = [0, 1, 2].map(|d| {
                let k = b.const_int(i, d);
                b.icmp(ICmpPred::Ne, b.param(4), k)
            });
            b.jump(h);
            b.switch_to_block(h);
            let (phi, t) = b.phi(i, &[(pre, z)]);
            let mut old = b.param(0);
            let mut prior = old;
            for (k, gate) in candidates.into_iter().zip(gates) {
                let [test, skip, bounds, a, c, join, err_a, err_b] =
                    std::array::from_fn(|_| b.create_block());
                b.branch(gate, test, skip);
                b.switch_to_block(skip);
                b.jump(join);
                b.switch_to_block(test);
                let ok = b.icmp(ICmpPred::Sge, k, z);
                b.branch(ok, bounds, join);
                b.switch_to_block(bounds);
                let ok = b.icmp(ICmpPred::Ult, k, n);
                b.branch(ok, a, err_a);
                b.switch_to_block(a);
                let off = b.binop(Opcode::Shl, InstFlags::NONE, k, shift);
                let p = b.ptr_offset(base, off);
                let x = b.load(p, TypeId::F64, 8);
                if extra {
                    b.store(p, x, 8);
                }
                let ok = b.icmp(ICmpPred::Ult, old, n);
                b.branch(ok, c, err_b);
                b.switch_to_block(c);
                let off = b.binop(Opcode::Shl, InstFlags::NONE, old, shift);
                let p = b.ptr_offset(base, off);
                let y = b.load(p, TypeId::F64, 8);
                let better = b.fcmp(FCmpPred::Olt, x, y);
                let chosen = b.select(better, k, old);
                b.jump(join);
                for (failure, index) in [(err_a, k), (err_b, old)] {
                    b.switch_to_block(failure);
                    b.ret(&[index]);
                }
                b.switch_to_block(join);
                let (_, winner) = b.phi(i, &[(test, old), (skip, old), (c, chosen)]);
                prior = old;
                old = winner;
            }
            b.jump(back);
            b.switch_to_block(back);
            let next = b.add(t, one);
            let more = b.icmp(ICmpPred::Slt, next, two);
            b.add_phi_incoming(phi, back, next);
            b.branch(more, h, exit);
            b.switch_to_block(exit);
            b.ret(&[if live_out { prior } else { old }]);
            b.finish();
            let before = m.finish();
            let mut after = before.clone();
            let f = after.defined_func_mut(id).unwrap();
            let cfg = CfgInfo::compute(f);
            let dom = DomTree::compute(f, &cfg);
            let loops = LoopForest::compute(f, &cfg, &dom);
            assert_eq!(transform(f, &cfg, &dom, &loops.loops[0]), enabled);
            verify_module(&after).unwrap();
            for skip in -1..=2 {
                for [a, b, c, d] in [
                    [0, 1, 2, 3],
                    [0, 3, 2, 1],
                    [6, 1, 2, 3],
                    [7, 6, 4, 5],
                    [5, 4, 0, 2],
                    [7, 7, 7, 7],
                    [0, -1, 2, 3],
                    [0, 8, 9, 3],
                    [11, 1, 2, 3],
                    [-1, -2, -3, -4],
                    [0, 3, 12, -2],
                ] {
                    let args = [a, b, c, d, skip].map(InterpValue::i64);
                    diff_check_module(&before, &after, id, &args, InterpConfig::default()).unwrap();
                }
            }
        }
    }
}
