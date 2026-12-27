//! Range proof for shrinking indices. A nonnegative cursor stays in
//! [0, max(start, 1)] if it moves at most one place before division
//! by two or more. Signed division rounds -1 toward zero.
use super::*;
use crate::analysis::LoopInfo;

fn defining(f: &Function, v: ValueId) -> Option<(Inst, BlockId)> {
    let m = f.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    Some((f.insts[m.def as usize], f.inst_links[m.def as usize].block))
}

// A true branch with a unique destination constrains this execution
// of the subtraction, even if the source is zero on a different path.
fn positive(f: &Function, cfg: &CfgInfo, bb: BlockId, iv: ValueId) -> Option<()> {
    let &[pred] = cfg.preds(bb) else { return None };
    let br = f.insts[f.blocks[pred.index()].last_inst.index()];
    let &[cond, t, n] = f.inst_raw_operands(&br) else {
        return None;
    };
    if br.op != Opcode::Branch || t == n || t != bb.raw() || bb.index() == 0 {
        return None;
    }
    let c = ValueId::new(cond);
    let (x, one) = operands(f, c, Opcode::ICmp)?;
    if defining(f, c)?.0.aux != ICmpPred::Eq as u16 || const_int_of(f, one)?.0 != 1 {
        return None;
    }
    let (a, b) = operands(f, x, Opcode::SRem).or_else(|| operands(f, x, Opcode::And))?;
    (a == iv && const_int_of(f, b)?.0 > 0).then_some(())
}

fn check(
    r: &mut Ranges<'_>,
    cfg: &CfgInfo,
    lp: &LoopInfo,
    back: BlockId,
    id: InstId,
) -> Option<()> {
    let f = r.f;
    let phi = f.insts[id.index()];
    let iv = phi.result;
    let bits = f.value_type(iv)?.int_bits()?;
    if !(8..=64).contains(&bits)
        || phi.flags != InstFlags::NONE
        || f.inst_raw_operands(&phi).len() != 4
        || r.counters.contains_key(&iv)
    {
        return None;
    }
    let entries = f.phi_incomings(&phi);
    let &(pre, init) = entries.iter().find(|(b, _)| !lp.blocks.contains(b))?;
    let &(_, step) = entries.iter().find(|(b, _)| *b == back)?;
    let (adjusted, by) = operands(f, step, Opcode::SDiv)?;
    let divisor = const_int_of(f, by)?.0;
    if divisor < 2 || divisor >= sign_bit(bits) || !lp.blocks.contains(&defining(f, step)?.1) {
        return None;
    }
    let (join, bb) = defining(f, adjusted)?;
    if join.op != Opcode::Phi
        || bb == lp.header
        || !lp.blocks.contains(&bb)
        || join.flags != InstFlags::NONE
        || f.inst_raw_operands(&join).len() != 4
    {
        return None;
    }
    let mut roots = f.phi_incomings(&join).into_iter().map(|(_, v)| v);
    let (a, b) = (roots.next()?, roots.next()?);
    let update = if a == iv {
        b
    } else if b == iv {
        a
    } else {
        return None;
    };
    let (op, arm) = defining(f, update)?;
    if !lp.blocks.contains(&arm) || !matches!(op.op, Opcode::Add | Opcode::Sub) {
        return None;
    }
    let (x, y) = operands(f, update, op.op)?;
    if x != iv || const_int_of(f, y)?.0 != 1 {
        return None;
    }
    let initial = r.get(init, 10, pre)?;
    let hi = initial.hi.max(1);
    if hi + 1 >= sign_bit(bits) as i128 {
        return None;
    }
    let range = Interval { lo: 0, hi };
    if initial.lo >= 0 {
        r.cache.insert(iv, Some(range));
    } else {
        // At the header the initial value can be negative. The taken
        // edge, and only that edge, establishes the nonnegative bound.
        let br = f.insts[f.blocks[lp.header.index()].last_inst.index()];
        let &[cond, t, n] = f.inst_raw_operands(&br) else {
            return None;
        };
        let body = BlockId::new(t);
        if br.op != Opcode::Branch
            || t == n
            || t == 0
            || body == lp.header
            || cfg.preds(body) != [lp.header]
            || ![arm, bb, back]
                .iter()
                .all(|&use_bb| r.dom.dominates(body, use_bb))
        {
            return None;
        }
        let c = ValueId::new(cond);
        let (left, right) = operands(f, c, Opcode::ICmp)?;
        if right != iv
            || defining(f, c)?.0.aux != ICmpPred::Slt as u16
            || r.get(left, 10, lp.header)?.lo < 0
        {
            return None;
        }
        r.guarded.insert(iv, (body, range));
    }
    let changed = if op.op == Opcode::Add {
        Interval { lo: 1, hi: hi + 1 }
    } else {
        Interval {
            lo: if positive(f, cfg, arm, iv).is_some() {
                0
            } else {
                -1
            },
            hi: hi - 1,
        }
    };
    r.cache.insert(update, Some(changed));
    r.cache.insert(
        adjusted,
        Some(Interval {
            lo: changed.lo.min(0),
            hi: changed.hi.max(hi),
        }),
    );
    Some(())
}

pub(super) fn infer(r: &mut Ranges<'_>, cfg: &CfgInfo, loops: &LoopForest) {
    for lp in &loops.loops {
        let &[back] = lp.latches.as_slice() else {
            continue;
        };
        if lp.blocks.len() > 32 || cfg.preds(lp.header).len() != 2 {
            continue;
        }
        let mut retry = Vec::new();
        for id in
            r.f.block_insts(lp.header)
                .take_while(|id| r.f.insts[id.index()].op == Opcode::Phi)
        {
            if check(r, cfg, lp, back, id).is_none() {
                retry.push(id)
            }
        }
        // The other endpoint may appear later in the phi list.
        for id in retry {
            check(r, cfg, lp, back, id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder};
    use wz_target::TargetSpec;

    #[test]
    fn shrinking_cursor_only_nonnegative_on_guarded_path() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for guarded in [false, true] {
            let mut mb = ModuleBuilder::new(target);
            let i = TypeId::I64;
            let fid = mb.declare_function("halving", vec![i], vec![i], CallingConv::Rust);
            let mut b = mb.build_function(fid);
            let [pre, h, test, dec, keep, latch, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let arg = b.param(0);
            let zero = b.const_int(i, 0);
            let one = b.const_int(i, 1);
            let two = b.const_int(i, 2);
            let limit = b.const_int(i, 64);
            let input = b.binop(Opcode::SRem, InstFlags::NONE, arg, limit);
            b.jump(h);
            b.switch_to_block(h);
            let (cursor, v) = b.phi(i, &[(pre, input)]);
            let (acc, sum) = b.phi(i, &[(pre, zero)]);
            let more = if guarded {
                b.icmp(ICmpPred::Slt, zero, v)
            } else {
                b.icmp(ICmpPred::Ne, v, zero)
            };
            b.branch(more, test, exit);
            b.switch_to_block(test);
            let rem = b.binop(Opcode::SRem, InstFlags::NONE, v, two);
            let odd = b.icmp(ICmpPred::Eq, rem, one);
            b.branch(odd, dec, keep);
            b.switch_to_block(dec);
            let smaller = b.sub(v, one);
            let fits = b.icmp(ICmpPred::Ult, smaller, limit);
            let selected = b.select(fits, smaller, one);
            b.jump(latch);
            b.switch_to_block(keep);
            b.jump(latch);
            b.switch_to_block(latch);
            let (_, next) = b.phi(i, &[(dec, smaller), (keep, v)]);
            let (_, term) = b.phi(i, &[(dec, selected), (keep, rem)]);
            let half = b.binop(Opcode::SDiv, InstFlags::NONE, next, two);
            let updated = b.add(sum, term);
            b.add_phi_incoming(acc, latch, updated);
            b.add_phi_incoming(cursor, latch, half);
            b.jump(h);
            b.switch_to_block(exit);
            let tail = b.binop(Opcode::SDiv, InstFlags::NONE, v, two);
            let result = b.add(tail, sum);
            b.ret(&[result]);
            b.finish();
            let m = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &m,
                &RangeInclusiveOptPass,
                fid,
                &[InterpValue::i64(61)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(fid).unwrap();
            let op = |v| defining(f, v).unwrap().0.op;
            assert_eq!(op(tail), Opcode::SDiv);
            assert_eq!(op(half) == Opcode::LShr, guarded);
            assert_eq!(const_int_of(f, fits) == Some((1, 1)), guarded);
            for n in [-65, -63, -13, -1, 0, 1, 2, 17, 63, 64, 129, i64::MAX] {
                diff_check_module(
                    &m,
                    &after,
                    fid,
                    &[InterpValue::i64(n)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
