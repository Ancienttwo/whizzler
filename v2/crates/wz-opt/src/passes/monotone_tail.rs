//! A counted search may have a side effect on matches only while a
//! nested range is nonempty. Once a nondecreasing lower bound reaches
//! the upper limit, subsequent matches can be counted in parallel.
//! Leave the entire side-effecting prefix and the scalar tail intact.
use super::*;
use crate::analysis::DomTree;
use crate::passes::util::{const_int_of, unlink_inst_clean};
use wz_ir::FunctionBuilder;

const I: TypeId = TypeId::I64;
const V: TypeId = TypeId::V128_I64;
const PLAIN: InstFlags = InstFlags::NONE;

struct Plan {
    header: BlockId,
    index: InstId,
    counter: InstId,
    work: BlockId,
    inner: BlockId,
    start: ValueId,
    limit: ValueId,
    end: ValueId,
    next: ValueId,
    total: ValueId,
    length: ValueId,
    base: ValueId,
    align: u32,
    needle: ValueId,
}

// Only inspect the fixed-size control sequence. The contents of the
// inner loop are immaterial because the fast path never enters its body.
fn block(f: &Function, bb: BlockId) -> Option<Vec<Inst>> {
    if f.blocks[bb.index()].region.is_valid() {
        return None;
    }
    let v: Vec<_> = f
        .block_insts(bb)
        .take(9)
        .map(|i| f.insts[i.index()])
        .collect();
    (v.len() < 9 && v.iter().all(|i| i.flags == PLAIN)).then_some(v)
}

fn compare(
    f: &Function,
    i: &Inst,
    pred: ICmpPred,
    t: &Inst,
) -> Option<(ValueId, ValueId, BlockId, BlockId)> {
    let &[x, y] = f.inst_raw_operands(i) else {
        return None;
    };
    let &[c, yes, no] = f.inst_raw_operands(t) else {
        return None;
    };
    (i.op == Opcode::ICmp
        && i.aux == pred as u16
        && t.op == Opcode::Branch
        && i.result.raw() == c
        && yes != no)
        .then_some((
            ValueId::new(x),
            ValueId::new(y),
            BlockId::new(yes),
            BlockId::new(no),
        ))
}
fn jump(f: &Function, i: &Inst) -> Option<BlockId> {
    (i.op == Opcode::Jump).then(|| BlockId::new(f.inst_raw_operands(i)[0]))
}
fn incoming(f: &Function, i: &Inst, pred: BlockId) -> Option<ValueId> {
    if i.op != Opcode::Phi {
        return None;
    }
    f.phi_incomings(i)
        .into_iter()
        .find_map(|(b, v)| (b == pred).then_some(v))
}

// For 0 <= i < 2^31 all of i*i, i+c, i*c with 0 <= c <= 2^31
// are nondecreasing and fit in a signed 64-bit word.
fn monotone(f: &Function, i: &Inst, index: ValueId) -> bool {
    let &[x, y] = f.inst_raw_operands(i) else {
        return false;
    };
    let other = if x == index.raw() {
        y
    } else if y == index.raw() {
        x
    } else {
        return false;
    };
    matches!(i.op, Opcode::Mul | Opcode::Add)
        && (other == index.raw()
            || matches!(
                const_int_of(f, ValueId::new(other)),
                Some((0..=2147483648, 64))
            ))
}

fn plan(f: &Function, cfg: &CfgInfo, dom: &DomTree, lp: &LoopInfo) -> Option<Plan> {
    let h = lp.header;
    let &[join] = lp.latches.as_slice() else {
        return None;
    };
    let header = block(f, h)?;
    let [a, b, cmp, br] = header.as_slice() else {
        return None;
    };
    let (iv, end, read, exit) = compare(f, cmp, ICmpPred::Slt, br)?;
    if f.value_type(iv) != Some(I) || lp.blocks.contains(&exit) || cfg.preds(read) != [h] {
        return None;
    }
    let (i, sum) = if a.result == iv {
        (a, b)
    } else if b.result == iv {
        (b, a)
    } else {
        return None;
    };
    let advance = incoming(f, i, join)?;
    let merged = incoming(f, sum, join)?;
    let invariant = |v| {
        f.value_meta(v).is_some_and(|m| {
            if m.flags.contains(ValueFlags::IS_PARAM) {
                return true;
            }
            let def = f.inst_links[m.def as usize].block;
            def != h && dom.dominates(def, h)
        })
    };
    if !invariant(end) || f.value_type(sum.result) != Some(I) {
        return None;
    }
    let read_ops = block(f, read)?;
    let [step, meta @ .., bound, t] = read_ops.as_slice() else {
        return None;
    };
    let (j, length, body, _) = compare(f, bound, ICmpPred::Ult, t)?;
    if j != iv
        || step.result != advance
        || step.op != Opcode::Add
        || !is_step_one(f, advance, iv)
        || cfg.preds(body) != [read]
    {
        return None;
    }
    // Ordinary loads of slice metadata can be reused because there are
    // no writes in the suffix. Reject volatile accesses and changing bases.
    for m in meta {
        let &[p, _] = f.inst_raw_operands(m) else {
            return None;
        };
        if m.op != Opcode::Load || !invariant(ValueId::new(p)) {
            return None;
        }
    }
    let stable = |v| invariant(v) || meta.iter().any(|m| m.result == v);
    let search = block(f, body)?;
    let [scale, addr, key, test, branch] = search.as_slice() else {
        return None;
    };
    let &[x, k] = f.inst_raw_operands(scale) else {
        return None;
    };
    let &[p, off] = f.inst_raw_operands(addr) else {
        return None;
    };
    let &[src, align] = f.inst_raw_operands(key) else {
        return None;
    };
    let base = ValueId::new(p);
    let (value, needle, work, skip) = compare(f, test, ICmpPred::Eq, branch)?;
    if scale.op != Opcode::Shl
        || x != iv.raw()
        || const_int_of(f, ValueId::new(k))?.0 != 3
        || addr.op != Opcode::PtrOffset
        || off != scale.result.raw()
        || key.op != Opcode::Load
        || src != addr.result.raw()
        || key.result != value
        || f.value_type(value) != Some(I)
        || !stable(base)
        || !stable(length)
        || !invariant(needle)
        || cfg.preds(work) != [body]
        || cfg.preds(skip) != [body]
    {
        return None;
    }
    let action = block(f, work)?;
    let [increment, start_expr, into] = action.as_slice() else {
        return None;
    };
    let total = increment.result;
    if increment.op != Opcode::Add
        || !is_step_one(f, total, sum.result)
        || !monotone(f, start_expr, iv)
    {
        return None;
    }
    let inner = jump(f, into)?;
    let guard = block(f, inner)?;
    let [phis @ .., cond, term] = guard.as_slice() else {
        return None;
    };
    let (lower, limit, _, done) = compare(f, cond, ICmpPred::Slt, term)?;
    if !invariant(limit)
        || !phis.iter().all(|p| p.op == Opcode::Phi)
        || cfg.preds(done) != [inner]
        || !phis
            .iter()
            .any(|p| p.result == lower && incoming(f, p, work) == Some(start_expr.result))
    {
        return None;
    }
    for bb in [skip, done] {
        let ops = block(f, bb)?;
        let [j] = ops.as_slice() else { return None };
        if jump(f, j)? != join {
            return None;
        }
    }
    let latch = block(f, join)?;
    let [merge, back] = latch.as_slice() else {
        return None;
    };
    if cfg.preds(join).len() != 2
        || merge.result != merged
        || incoming(f, merge, skip)? != sum.result
        || incoming(f, merge, done)? != total
        || jump(f, back)? != h
    {
        return None;
    }
    Some(Plan {
        header: h,
        index: InstId::new(f.value_meta(iv)?.def),
        counter: InstId::new(f.value_meta(sum.result)?.def),
        work,
        inner,
        start: start_expr.result,
        limit,
        end,
        next: advance,
        total,
        length,
        base,
        align,
        needle,
    })
}
pub(super) fn run(
    f: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    tier: crate::Tier,
) -> Option<()> {
    if lp.children.is_empty() || tier != crate::Tier::Hot {
        return None;
    }
    let p = plan(f, cfg, dom, lp)?;
    let term = f.blocks[p.work.index()].last_inst;
    let slow = f.create_block();
    rename_phi_pred_in_block(f, p.inner, p.work, slow);
    unlink_inst_clean(f, term);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(slow);
    b.jump(p.inner);
    let pre = b.create_block();
    let body = b.create_block();
    let finish = b.create_block();
    b.switch_to_block(p.work);
    // The unsigned bounds test before the match does not exclude a
    // negative signed index when the slice length is extremely large.
    let safe = b.const_int(I, 1 << 31);
    let eight = b.const_int(I, 8);
    let zero = b.const_int(I, 0);
    let one = b.const_int(I, 1);
    let plus = b.add(p.next, eight);
    let empty = b.icmp(ICmpPred::Sge, p.start, p.limit);
    let mut ok = empty;
    for (a, c) in [
        (p.end, safe),
        (p.end, p.length),
        (one, p.next),
        (p.next, p.end),
        (plus, p.end),
    ] {
        let yes = b.icmp(ICmpPred::Ule, a, c);
        ok = b.binop(Opcode::And, PLAIN, ok, yes);
    }
    b.branch(ok, pre, slow);
    b.switch_to_block(pre);
    let keys = b.vec_splat(p.needle, V);
    let zeros = b.vec_splat(zero, V);
    let bound = b.sub(p.end, eight);
    let shift = b.const_int(I, 3);
    b.jump(body);
    b.switch_to_block(body);
    let (ii, idx) = b.phi(I, &[(pre, p.next)]);
    let mut acc: [_; 4] = std::array::from_fn(|_| b.phi(V, &[(pre, zeros)]));
    let bytes = b.binop(Opcode::Shl, PLAIN, idx, shift);
    let ptr = b.ptr_offset(p.base, bytes);
    for (j, (phi, v)) in acc.iter_mut().enumerate() {
        let off = b.const_int(I, (j * 16) as u128);
        let src = b.ptr_offset(ptr, off);
        let a = b.load(src, V, p.align.min(8));
        let eq = b.icmp(ICmpPred::Eq, a, keys);
        *v = b.sub(*v, eq);
        b.add_phi_incoming(*phi, body, *v);
    }
    let plus = b.add(idx, eight);
    b.add_phi_incoming(ii, body, plus);
    let more = b.icmp(ICmpPred::Ule, plus, bound);
    b.branch(more, body, finish);
    b.switch_to_block(finish);
    let low = b.add(acc[0].1, acc[1].1);
    let high = b.add(acc[2].1, acc[3].1);
    let together = b.add(low, high);
    let hits = b.vec_reduce(Opcode::VecReduceAdd, together);
    let new_total = b.add(p.total, hits);
    b.add_phi_incoming(p.index, finish, plus);
    b.add_phi_incoming(p.counter, finish, new_total);
    b.jump(p.header);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::LoopForest;
    use crate::fuzz::diff_check_module;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module};

    #[test]
    fn skips_only_empty_ranges_and_preserves_scalar_exits() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (mul, offset, extra, applies) in [
            (true, 0, false, true),
            (false, 3, false, true),
            (false, -1, false, false),
            (true, 0, true, false),
        ] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("scan", vec![I; 5], vec![I], CallingConv::C);
            let mut b = m.build_function(id);
            let [
                entry,
                h,
                read,
                search,
                work,
                inner,
                body,
                done,
                skip,
                join,
                err,
                exit,
            ] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let [begin, end, length, stop, initial] = [0, 1, 2, 3, 4].map(|v| b.param(v));
            let one = b.const_int(I, 1);
            let zero = b.const_int(I, 0);
            let shift = b.const_int(I, 3);
            let add = b.const_int(I, offset as i64 as u64 as u128);
            let slot = b.create_slot(320, 8);
            let base = b.addr_of_slot(slot);
            for j in 0..40 {
                let off = b.const_int(I, j * 8);
                let addr = b.ptr_offset(base, off);
                b.store(addr, if j % 5 == 3 { zero } else { one }, 8);
            }
            b.jump(h);
            b.switch_to_block(h);
            let (ii, index) = b.phi(I, &[(entry, begin)]);
            let (cc, count) = b.phi(I, &[(entry, initial)]);
            let in_range = b.icmp(ICmpPred::Slt, index, end);
            b.branch(in_range, read, exit);
            b.switch_to_block(read);
            let next = b.add(index, one);
            let valid = b.icmp(ICmpPred::Ult, index, length);
            b.branch(valid, search, err);
            b.switch_to_block(search);
            let at = b.binop(Opcode::Shl, PLAIN, index, shift);
            let addr = b.ptr_offset(base, at);
            let value = b.load(addr, I, 8);
            let eq = b.icmp(ICmpPred::Eq, value, one);
            b.branch(eq, work, skip);
            b.switch_to_block(skip);
            b.jump(join);
            b.switch_to_block(work);
            let more = b.add(count, one);
            let low = if mul {
                b.mul(index, index)
            } else {
                b.add(index, add)
            };
            b.jump(inner);
            b.switch_to_block(inner);
            let (it, j) = b.phi(I, &[(work, low)]);
            if extra {
                b.store(base, zero, 8);
            }
            let live = b.icmp(ICmpPred::Slt, j, stop);
            b.branch(live, body, done);
            b.switch_to_block(body);
            let bytes = b.binop(Opcode::Shl, PLAIN, j, shift);
            let pos = b.ptr_offset(base, bytes);
            b.store(pos, zero, 8);
            let jnext = b.add(j, one);
            b.add_phi_incoming(it, body, jnext);
            b.jump(inner);
            b.switch_to_block(done);
            b.jump(join);
            b.switch_to_block(join);
            let (_, merge) = b.phi(I, &[(skip, count), (done, more)]);
            b.add_phi_incoming(ii, join, next);
            b.add_phi_incoming(cc, join, merge);
            b.jump(h);
            b.switch_to_block(err);
            let err_code = b.sub(count, index);
            b.ret(&[err_code]);
            b.switch_to_block(exit);
            b.ret(&[count]);
            b.finish();
            let before = m.finish();
            let mut after = before.clone();
            let f = after.defined_func_mut(id).unwrap();
            let cfg = CfgInfo::compute(f);
            let dom = DomTree::compute(f, &cfg);
            let nest = LoopForest::compute(f, &cfg, &dom);
            let outer = nest.loops.iter().find(|l| l.header == h).unwrap();
            assert_eq!(
                run(f, &cfg, &dom, outer, crate::Tier::Hot).is_some(),
                applies
            );
            f.recompute_cfg();
            verify_module(&after).unwrap();
            if applies {
                for n in 0..=40 {
                    for (i, len, limit, init) in [
                        (0, 40, 0, 0),
                        (2, 40, 7, i64::MAX),
                        (2, 17, 13, 1),
                        (3, 40, 38, -7),
                        (-2, 30, 2, 4),
                    ] {
                        let args = [i, n, len, limit, init].map(InterpValue::i64);
                        diff_check_module(&before, &after, id, &args, InterpConfig::default())
                            .unwrap();
                    }
                }
            }
        }
    }
}
