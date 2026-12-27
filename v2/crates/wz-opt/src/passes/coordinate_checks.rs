//! Combine interleaved signed checks with a common failure edge.
//! In a chain of pure tests, x < 0 || ... || x >= N is x >=u N
//! when N is a nonnegative signed constant. Keep the tests at the
//! end of the chain, where every operand is already available.
use super::*;
use crate::passes::util::replace_use_in_inst;

#[derive(Clone, Copy)]
struct Check {
    term: InstId,
    cond: ValueId,
    pred: ICmpPred,
    input: ValueId,
    limit: ValueId,
    fail: BlockId,
    next: BlockId,
}

fn check(f: &Function, bb: BlockId) -> Option<Check> {
    let term = f.blocks[bb.index()].last_inst;
    let br = f.insts.get(term.index())?;
    if br.op != Opcode::Branch || f.blocks[bb.index()].region.is_valid() {
        return None;
    }
    let &[cond, fail, next] = f.inst_raw_operands(br) else {
        return None;
    };
    let cond = ValueId::new(cond);
    let meta = f.value_meta(cond)?;
    if fail == next || meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let cmp = &f.insts[meta.def as usize];
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let &[input, limit] = f.inst_raw_operands(cmp) else {
        return None;
    };
    let input = ValueId::new(input);
    let limit = ValueId::new(limit);
    let (c, width) = const_int_of(f, limit)?;
    let pred = ICmpPred::from_u16(cmp.aux)?;
    match pred {
        ICmpPred::Slt | ICmpPred::Sle if c == 0 => {}
        ICmpPred::Sge if c < sign_bit(width) => {}
        _ => return None,
    }
    Some(Check {
        term,
        cond,
        pred,
        input,
        limit,
        fail: BlockId::new(fail),
        next: BlockId::new(next),
    })
}

fn insert_test(
    f: &mut Function,
    before: InstId,
    op: Opcode,
    aux: u16,
    lhs: ValueId,
    rhs: ValueId,
) -> ValueId {
    let result = f.alloc_value(f.insts.len() as u32, TypeId::I1, ValueFlags::NONE);
    let (ops_start, ops_len) = f.push_operands(&[lhs.raw(), rhs.raw()]);
    f.insert_inst_before(
        before,
        Inst {
            op,
            flags: InstFlags::NONE,
            aux,
            result,
            ops_start,
            ops_len,
        },
    );
    result
}

// After a successful check, derive a conservative nonnegative range
// for a linearized index. Stop before any wrapping or sign change.
fn maximum(f: &Function, chain: &[Check], value: ValueId, depth: u8) -> Option<u128> {
    if let Some(c) = chain
        .iter()
        .find(|c| c.pred == ICmpPred::Sge && c.input == value)
    {
        return const_int_of(f, c.limit)?.0.checked_sub(1);
    }
    if let Some((c, _)) = const_int_of(f, value) {
        return Some(c);
    }
    let meta = f.value_meta(value)?;
    if depth == 0 || meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = &f.insts[meta.def as usize];
    if !matches!(inst.op, Opcode::Add | Opcode::Mul) {
        return None;
    }
    let &[lhs, rhs] = f.inst_raw_operands(inst) else {
        return None;
    };
    let a = maximum(f, chain, ValueId::new(lhs), depth - 1)?;
    let b = maximum(f, chain, ValueId::new(rhs), depth - 1)?;
    let result = if inst.op == Opcode::Add {
        a.checked_add(b)?
    } else {
        a.checked_mul(b)?
    };
    (result < sign_bit(meta.ty.int_bits()?)).then_some(result)
}

// Sink a series of pure comparisons with the same failure arm into
// the last block. A select retains short-circuit poison semantics.
fn fold_signs(f: &mut Function, cfg: &CfgInfo, bb: BlockId, first: Check) -> bool {
    if !matches!(first.pred, ICmpPred::Sle | ICmpPred::Sge)
        || !matches!(const_int_of(f, first.limit), Some((0, 32 | 64)))
        || cfg.preds(first.next).len() < 3
        || f.insts[f.blocks[first.next.index()].first_inst.index()].op == Opcode::Phi
    {
        return false;
    }
    let mut chain = vec![first];
    let mut prev = bb;
    while chain.len() < 6 {
        let arm = chain.last().unwrap().fail;
        if arm.index() == 0
            || arm == bb
            || cfg.preds(arm) != [prev]
            || !f
                .block_insts(arm)
                .all(|id| matches!(f.insts[id.index()].op, Opcode::ICmp | Opcode::Branch))
        {
            break;
        }
        let Some(c) = check(f, arm) else { break };
        if c.pred != first.pred || c.next != first.next || c.limit != first.limit {
            break;
        }
        chain.push(c);
        prev = arm;
    }
    if chain.len() < 3 {
        return false;
    }
    let last = chain.pop().unwrap();
    let no = insert_const_int_before(f, last.term, TypeId::I1, 0);
    let mut cond = last.cond;
    for c in chain.into_iter().rev() {
        let yes = insert_const_int_before(f, c.term, TypeId::I1, 1);
        replace_use_in_inst(f, c.term, c.cond, yes);
        let result = f.alloc_value(f.insts.len() as u32, TypeId::I1, ValueFlags::NONE);
        let (ops_start, ops_len) = f.push_operands(&[c.cond.raw(), cond.raw(), no.raw()]);
        f.insert_inst_before(
            last.term,
            Inst {
                op: Opcode::Select,
                flags: InstFlags::NONE,
                aux: 0,
                ops_start,
                ops_len,
                result,
            },
        );
        cond = result;
    }
    replace_use_in_inst(f, last.term, last.cond, cond);
    true
}

pub(super) fn fold(f: &mut Function, cfg: &CfgInfo) -> bool {
    let mut changed = false;
    for &start in cfg.rpo() {
        let Some(first) = check(f, start) else {
            continue;
        };
        if fold_signs(f, cfg, start, first) {
            changed = true;
            continue;
        }
        if first.pred != ICmpPred::Slt
            || cfg.preds(first.fail).len() < 4
            || f.block_insts(first.fail)
                .next()
                .is_some_and(|id| f.insts[id.index()].op == Opcode::Phi)
        {
            continue;
        }
        let mut pending = vec![first.input];
        let mut chain = vec![first];
        let mut bb = start;
        while chain.len() < 8 {
            let next = chain.last().unwrap().next;
            if next == start
                || next.index() == 0
                || cfg.preds(next) != [bb]
                || !f
                    .block_insts(next)
                    .all(|id| matches!(f.insts[id.index()].op, Opcode::ICmp | Opcode::Branch))
            {
                break;
            }
            let Some(c) = check(f, next) else { break };
            if c.pred == ICmpPred::Sle || c.fail != first.fail {
                break;
            }
            if c.pred == ICmpPred::Slt {
                if pending.contains(&c.input) {
                    break;
                }
                pending.push(c.input);
            } else if let Some(i) = pending.iter().position(|x| *x == c.input) {
                pending.swap_remove(i);
            } else {
                break;
            }
            chain.push(c);
            bb = next;
            if pending.is_empty() {
                break;
            }
        }
        if !pending.is_empty() || chain.len() < 4 {
            continue;
        }
        let last = *chain.last().unwrap();
        if last.next.index() != 0
            && cfg.preds(last.next) == [bb]
            && last.next != start
            && let Some(sign) = check(f, last.next)
            && sign.pred == ICmpPred::Sge
            && const_int_of(f, sign.limit).is_some_and(|(c, _)| c == 0)
            && let Some(width) = f.value_type(sign.input).and_then(|ty| ty.int_bits())
            && maximum(f, &chain, sign.input, 3).is_some_and(|hi| hi < sign_bit(width))
        {
            let yes = insert_const_int_before(f, sign.term, TypeId::I1, 1);
            replace_use_in_inst(f, sign.term, sign.cond, yes);
        }
        let mut combined = None;
        for c in &chain {
            if c.pred == ICmpPred::Sge {
                let bad = insert_test(
                    f,
                    last.term,
                    Opcode::ICmp,
                    ICmpPred::Uge as u16,
                    c.input,
                    c.limit,
                );
                combined = Some(match combined {
                    Some(v) => insert_test(f, last.term, Opcode::Or, 0, v, bad),
                    None => bad,
                });
            }
        }
        let no = insert_const_int_before(f, first.term, TypeId::I1, 0);
        for c in &chain[..chain.len() - 1] {
            replace_use_in_inst(f, c.term, c.cond, no);
        }
        replace_use_in_inst(f, last.term, last.cond, combined.unwrap());
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_module;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::TargetSpec;

    #[test]
    fn interleaved_checks_preserve_extremes_and_failure_phis() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (stride, phi) in [(11, false), (i64::MAX, false), (11, true)] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "bounds",
                vec![TypeId::I64; 2],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let mut fb = mb.build_function(fid);
            let (x, y) = (fb.param(0), fb.param(1));
            let checks: [BlockId; 4] = std::array::from_fn(|_| fb.create_block());
            let calc = fb.create_block();
            let fail = fb.create_block();
            let ok = fb.create_block();
            let negative = fb.create_block();
            fb.switch_to_block(checks[0]);
            let z = fb.const_int(TypeId::I64, 0);
            let a = fb.const_int(TypeId::I64, 11);
            let b = fb.const_int(TypeId::I64, 9);
            let scale = fb.const_int(TypeId::I64, stride as u128);
            for (i, (pred, var, bound)) in [
                (ICmpPred::Slt, x, z),
                (ICmpPred::Slt, y, z),
                (ICmpPred::Sge, x, a),
                (ICmpPred::Sge, y, b),
            ]
            .into_iter()
            .enumerate()
            {
                fb.switch_to_block(checks[i]);
                let cond = fb.icmp(pred, var, bound);
                fb.branch(cond, fail, checks.get(i + 1).copied().unwrap_or(calc));
            }
            fb.switch_to_block(fail);
            let code = if phi {
                fb.phi(
                    TypeId::I64,
                    &[
                        (checks[0], a),
                        (checks[1], b),
                        (checks[2], a),
                        (checks[3], b),
                    ],
                )
                .1
            } else {
                a
            };
            fb.ret(&[code]);
            fb.switch_to_block(calc);
            let product = fb.binop(Opcode::Mul, InstFlags::NONE, y, scale);
            let idx = fb.add(x, product);
            let valid = fb.icmp(ICmpPred::Sge, idx, z);
            fb.branch(valid, ok, negative);
            fb.switch_to_block(ok);
            fb.ret(&[idx]);
            fb.switch_to_block(negative);
            fb.ret(&[b]);
            fb.finish();
            let m = mb.finish();
            verify_module(&m).unwrap();
            let mut after = m.clone();
            let f = after.defined_func_mut(fid).unwrap();
            let graph = CfgInfo::compute(f);
            assert_eq!(fold(f, &graph), !phi);
            let cond = f.inst_raw_operands(&f.insts[f.blocks[calc.index()].last_inst.index()])[0];
            assert_eq!(
                const_int_of(f, ValueId::new(cond)).is_some(),
                !phi && stride == 11
            );
            verify_module(&after).unwrap();
            for x in [i64::MIN, -1, 0, 1, 10, 11, i64::MAX] {
                for y in [-1, 0, 1, 8, 9, i64::MAX] {
                    diff_check_module(
                        &m,
                        &after,
                        fid,
                        &[InterpValue::i64(x), InterpValue::i64(y)],
                        InterpConfig::default(),
                    )
                    .unwrap();
                }
            }
        }
    }
}

#[cfg(test)]
mod sign_tests {
    use super::*;
    use crate::fuzz::diff_check_module;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::TargetSpec;
    #[test]
    fn preserve_short_circuit_comparisons_and_join_phis() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let i = TypeId::I64;
        for (test, phi) in [
            (ICmpPred::Sle, false),
            (ICmpPred::Sge, false),
            (ICmpPred::Sge, true),
        ] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("edges", vec![i; 3], vec![i], CallingConv::Rust);
            let mut b = m.build_function(id);
            let blocks: [BlockId; 3] = std::array::from_fn(|_| b.create_block());
            let ok = b.create_block();
            let fail = b.create_block();
            b.switch_to_block(blocks[0]);
            let zero = b.const_int(i, 0);
            let one = b.const_int(i, 1);
            for (n, bb) in blocks.into_iter().enumerate() {
                b.switch_to_block(bb);
                let x = b.param(n);
                let c = b.icmp(test, x, zero);
                b.branch(c, blocks.get(n + 1).copied().unwrap_or(ok), fail);
            }
            b.switch_to_block(fail);
            let result = if phi {
                b.phi(i, &[(blocks[0], one), (blocks[1], zero), (blocks[2], one)])
                    .1
            } else {
                zero
            };
            b.ret(&[result]);
            b.switch_to_block(ok);
            b.ret(&[one]);
            b.finish();
            let m = m.finish();
            let mut after = m.clone();
            let f = after.defined_func_mut(id).unwrap();
            let cfg = CfgInfo::compute(f);
            assert_eq!(fold(f, &cfg), !phi);
            verify_module(&after).unwrap();
            for a in [i64::MIN, 0, 1] {
                for b in [-1, 0, i64::MAX] {
                    for c in [-1, 0, 1] {
                        diff_check_module(
                            &m,
                            &after,
                            id,
                            &[a, b, c].map(InterpValue::i64),
                            InterpConfig::default(),
                        )
                        .unwrap();
                    }
                }
            }
        }
    }
}
