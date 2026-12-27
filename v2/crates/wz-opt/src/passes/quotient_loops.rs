//! Recover a loop nest from a flattened counter. For 0 <= i < N, i / D
//! is invariant for D iterations, as is i / (D*k). Split at these exact
//! boundaries to compute the quotient-dependent expressions once per group.
//! Keep the original iteration order, state updates and every memory access.
use super::*;
use crate::analysis::DomTree;
use crate::passes::range_inclusive::index_ranges::counter;
use crate::passes::util::unlink_inst_clean;
use wz_ir::FunctionBuilder;

fn divisor(f: &Function, inst: &Inst, iv: ValueId) -> Option<u128> {
    if !matches!(inst.op, Opcode::SDiv | Opcode::UDiv) || inst.flags != InstFlags::NONE {
        return None;
    }
    let &[x, k] = f.inst_raw_operands(inst) else {
        return None;
    };
    let (d, 64) = const_int_of(f, ValueId::new(k))? else {
        return None;
    };
    (x == iv.raw() && (4..=i64::MAX as u128).contains(&d)).then_some(d)
}

fn liftable(f: &Function, i: &Inst) -> bool {
    match i.op {
        Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::And
        | Opcode::SIToFP
        | Opcode::UIToFP
        | Opcode::FAdd
        | Opcode::FSub
        | Opcode::FMul => true,
        Opcode::SRem | Opcode::URem => {
            let k = ValueId::new(f.inst_raw_operands(i)[1]);
            matches!(const_int_of(f, k), Some((1..=9223372036854775807, 64)))
        }
        _ => false,
    }
}

pub(super) fn run(
    f: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    tier: crate::Tier,
) -> Option<()> {
    if tier != crate::Tier::Hot || lp.blocks.len() > 128 || lp.blocks.len() < 3 {
        return None;
    }
    let h = lp.header;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let bottom = f.blocks[back.index()].last_inst;
    if f.insts[bottom.index()].op != Opcode::Jump || cfg.preds(h).len() != 2 {
        return None;
    }
    let (iv, range) = counter(f, cfg, dom, lp)?;
    if range.lo != 0 || range.hi < 128 || f.value_type(iv) != Some(TypeId::I64) {
        return None;
    }
    let mut states = vec![];
    let mut header = f.block_insts(h).peekable();
    while let Some(&id) = header.peek() {
        let p = f.insts[id.index()];
        if p.op != Opcode::Phi {
            break;
        }
        if p.ops_len != 4 || states.len() >= 6 {
            return None;
        }
        let x = f.phi_incomings(&p).into_iter().find(|(b, _)| *b == back)?.1;
        let ty = f.value_type(p.result)?;
        if !matches!(ty, TypeId::I64 | TypeId::I32 | TypeId::F64 | TypeId::F32) {
            return None;
        }
        states.push((p.result, ty, x));
        header.next();
    }
    let compare = f.insts[header.next()?.index()];
    let term = f.insts[header.next()?.index()];
    if header.next().is_some()
        || compare.op != Opcode::ICmp
        || f.inst_raw_operands(&term)[0] != compare.result.raw()
    {
        return None;
    }
    let next = states.iter().find(|x| x.0 == iv)?.2;
    if states
        .iter()
        .any(|(_, _, n)| states.iter().any(|x| x.0 == *n))
    {
        return None;
    }
    let body = BlockId::new(f.inst_raw_operands(&term)[1]);
    let exit = BlockId::new(f.inst_raw_operands(&term)[2]);
    if cfg.preds(exit) != [h]
        || lp.blocks.contains(&exit)
        || f.insts[f.blocks[body.index()].first_inst.index()].op == Opcode::Phi
        || [h, body, back]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let n = range.hi as u128;
    let width = f
        .block_insts(body)
        .take(48)
        .filter_map(|id| divisor(f, &f.insts[id.index()], iv))
        .filter(|&d| n.is_multiple_of(d) && n / d >= 4)
        .min()?;
    let inside: FxHashSet<_> = lp.blocks.iter().copied().collect();
    let mut ready = FxHashSet::default();
    let mut lifted = vec![];
    let mut divides = 0;
    let mut fp_ops = 0;
    for id in f.block_insts(body).take(128) {
        let i = f.insts[id.index()];
        if i.flags != InstFlags::NONE || !i.result.is_valid() {
            continue;
        }
        if let Some(d) = divisor(f, &i, iv) {
            if !d.is_multiple_of(width) {
                continue;
            }
            let k = ValueId::new(f.inst_raw_operands(&i)[1]);
            if inside.contains(&f.inst_links[f.value_meta(k)?.def as usize].block) {
                continue;
            }
            divides += 1;
        } else {
            if !liftable(f, &i) {
                continue;
            }
            let mut derived = false;
            let mut valid = true;
            for_each_inst_value_use(f, &i, |x| {
                if ready.contains(&x) {
                    derived = true;
                } else if let Some(m) = f.value_meta(x) {
                    if !m.flags.contains(ValueFlags::IS_PARAM)
                        && inside.contains(&f.inst_links[m.def as usize].block)
                    {
                        valid = false
                    }
                } else {
                    valid = false
                }
            });
            if !derived || !valid {
                continue;
            }
            fp_ops += usize::from(matches!(i.op, Opcode::FAdd | Opcode::FSub | Opcode::FMul));
        }
        ready.insert(i.result);
        lifted.push(id);
    }
    if divides < 2 || fp_ops < 4 {
        return None;
    }
    // Outside uses must see either the ordinary final values or the
    // current iteration. Reject ambiguous joins after early exits.
    let mut uses = Vec::new();
    for &bb in cfg.rpo() {
        if bb == h || dom.dominates(exit, bb) {
            continue;
        }
        let current = dom.dominates(body, bb);
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if ready.contains(&i.result) {
                continue;
            }
            let mut valid = true;
            for_each_inst_value_use(f, &i, |v| {
                if states.iter().any(|s| s.0 == v) {
                    valid &= current;
                    uses.push((id, v));
                }
            });
            if !valid {
                return None;
            }
        }
    }
    // The group is entered only on a successful header test. There is
    // no partial last group, and iv + width never exceeds the original N.
    let group = f.create_block();
    replace_terminator_target(f, h, body, group);
    let k = append_const(f, group, TypeId::I64, width);
    let limit = append_val(f, group, Opcode::Add, TypeId::I64, &[iv.raw(), k.raw()], 0);
    for id in lifted {
        let i = f.insts[id.index()];
        f.unlink_inst(id);
        let fresh = f.append_inst(group, i);
        f.values[i.result.index()].def = fresh.raw();
    }
    append_void(f, group, Opcode::Jump, &[body.raw()]);
    for (old, ty, x) in states {
        let new = insert_phi_at_top(f, body, ty, &[(group, old), (back, x)]);
        for &(id, v) in &uses {
            if v == old {
                replace_use_in_inst(f, id, v, new);
            }
        }
    }
    unlink_inst_clean(f, bottom);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(back);
    let more = b.icmp(ICmpPred::Ult, next, limit);
    b.branch(more, body, h);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::LoopForest;
    use crate::fuzz::diff_check_module;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module};
    #[test]
    fn grouped_quotients_keep_the_counter_and_accumulator_on_all_exits() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (count, stride, enabled) in [
            (144, 9, true),
            (145, 9, false),
            (144, 12, true),
            (144, 11, false),
        ] {
            let mut m = ModuleBuilder::new(target);
            let i = TypeId::I64;
            let real = TypeId::F64;
            let id = m.declare_function("rows", vec![i], vec![i], CallingConv::C);
            let mut b = m.build_function(id);
            let [pre, h, body, back, early, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let zero = b.const_int(i, 0);
            let one = b.const_int(i, 1);
            let width = b.const_int(i, stride);
            let plane = b.const_int(i, stride * 3);
            let n = b.const_int(i, count);
            let init = b.const_f64(0.5);
            b.jump(h);
            b.switch_to_block(h);
            let (counter, iv) = b.phi(i, &[(pre, zero)]);
            let (acc, sum) = b.phi(real, &[(pre, init)]);
            let more = b.icmp(ICmpPred::Slt, iv, n);
            b.branch(more, body, exit);
            b.switch_to_block(body);
            let next = b.add(iv, one);
            let q1 = b.binop(Opcode::SDiv, InstFlags::NONE, iv, width);
            let q2 = b.binop(Opcode::UDiv, InstFlags::NONE, iv, plane);
            let a = b.cast(Opcode::SIToFP, q1, real);
            let c = b.cast(Opcode::UIToFP, q2, real);
            let a = b.binop(Opcode::FAdd, InstFlags::NONE, a, init);
            let c = b.binop(Opcode::FSub, InstFlags::NONE, c, init);
            let x = b.binop(Opcode::FMul, InstFlags::NONE, a, a);
            let y = b.binop(Opcode::FMul, InstFlags::NONE, c, c);
            let xy = b.binop(Opcode::FAdd, InstFlags::NONE, x, y);
            let updated = b.binop(Opcode::FAdd, InstFlags::NONE, sum, xy);
            let stop = b.icmp(ICmpPred::Eq, iv, b.param(0));
            b.branch(stop, early, back);
            b.switch_to_block(back);
            b.add_phi_incoming(counter, back, next);
            b.add_phi_incoming(acc, back, updated);
            b.jump(h);
            for bb in [early, exit] {
                b.switch_to_block(bb);
                let bits = b.cast(Opcode::Bitcast, sum, i);
                let result = b.binop(Opcode::Xor, InstFlags::NONE, bits, iv);
                b.ret(&[result]);
            }
            b.finish();
            let before = m.finish();
            let mut after = before.clone();
            let f = after.defined_func_mut(id).unwrap();
            let graph = CfgInfo::compute(f);
            let dom = DomTree::compute(f, &graph);
            let loops = LoopForest::compute(f, &graph, &dom);
            assert_eq!(
                run(f, &graph, &dom, &loops.loops[0], crate::Tier::Hot).is_some(),
                enabled
            );
            f.recompute_cfg();
            verify_module(&after).unwrap();
            for stop in [-1, 0, 1, 8, 9, 10, 11, 12, 26, 27, 28, 116, 143, 144, 145] {
                diff_check_module(
                    &before,
                    &after,
                    id,
                    &[InterpValue::i64(stop)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
