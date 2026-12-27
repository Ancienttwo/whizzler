//! Fold pure integer diamonds and ladders of already computed FP
//! comparisons. Selecting false keeps an unobserved poison condition
//! from propagating when an earlier comparison failed.
use super::*;
use crate::analysis::{CfgInfo, ColdTierMap};
use crate::passes::util::{const_int_of, insert_const_int_before};

// A branch on a small residue often leads to two short arms of pure
// arithmetic. Keep the original signed remainder for every live use.
pub(super) fn dispatch(f: &mut Function, g: &CfgInfo, tiers: &ColdTierMap) -> bool {
    let mut changed = false;
    for &bb in g.rpo() {
        let block = &f.blocks[bb.index()];
        if block.cold
            || block.region.is_valid()
            || !block.last_inst.is_valid()
            || tiers.tier(bb) != crate::Tier::Hot
        {
            continue;
        }
        let br = f.insts[block.last_inst.index()];
        if br.op != Opcode::Branch {
            continue;
        }
        let &[c, t, n] = f.inst_raw_operands(&br) else {
            continue;
        };
        let (cond, yes, no) = (ValueId::new(c), BlockId::new(t), BlockId::new(n));
        if t == n
            || t == 0
            || n == 0
            || yes == bb
            || no == bb
            || g.preds(no) != [bb]
            || g.preds(yes) != [bb]
        {
            continue;
        }
        let Some(i) = def(f, cond) else { continue };
        if i.op != Opcode::ICmp
            || !matches!(ICmpPred::from_u16(i.aux), Some(ICmpPred::Eq | ICmpPred::Ne))
        {
            continue;
        }
        let &[x, k] = f.inst_raw_operands(&i) else {
            continue;
        };
        if const_int_of(f, ValueId::new(k)).is_none()
            || !def(f, ValueId::new(x)).is_some_and(|r| r.op == Opcode::SRem)
        {
            continue;
        }
        changed |= fold(f, g, bb, yes, no, cond).is_some();
    }
    changed
}

pub(super) fn run(f: &mut Function, g: &CfgInfo, tiers: &ColdTierMap) -> bool {
    let mut changed = false;
    for &bb in g.rpo() {
        let block = &f.blocks[bb.index()];
        if block.cold || block.region.is_valid() || tiers.tier(bb) != crate::Tier::Hot {
            continue;
        }
        let term = block.last_inst;
        if !term.is_valid() {
            continue;
        }
        let i = f.insts[term.index()];
        if i.op != Opcode::Branch {
            continue;
        }
        let &[c, yes, no] = f.inst_raw_operands(&i) else {
            continue;
        };
        let exit = BlockId::new(no);
        if yes == no
            || exit == bb
            || f.blocks[exit.index()].region.is_valid()
            || f.block_insts(exit)
                .next()
                .is_none_or(|id| f.insts[id.index()].op == Opcode::Phi)
        {
            continue;
        }
        let local = |v: ValueId| {
            def(f, v).is_some_and(|i| {
                i.op == Opcode::FCmp
                    && i.flags == InstFlags::NONE
                    && f.inst_links[f.values[v.index()].def as usize].block == bb
            })
        };
        let mut active = ValueId::new(c);
        if !local(active) {
            continue;
        }
        let mut rest = Vec::new();
        let (mut pred, mut curr) = (bb, BlockId::new(yes));
        while curr != bb && curr != exit && rest.len() < 7 && g.preds(curr) == [pred] {
            let b = &f.blocks[curr.index()];
            if b.region.is_valid()
                || b.cold
                || b.first_inst != b.last_inst
                || !b.last_inst.is_valid()
            {
                break;
            }
            let t = f.insts[b.last_inst.index()];
            let &[x, next, fail] = f.inst_raw_operands(&t) else {
                break;
            };
            if t.op != Opcode::Branch || fail != no || next == no || !local(ValueId::new(x)) {
                break;
            }
            rest.push((curr, ValueId::new(x)));
            (pred, curr) = (curr, BlockId::new(next));
        }
        if rest.is_empty() || g.preds(exit).len() != rest.len() + 1 {
            continue;
        }
        let zero = insert_const_int_before(f, term, TypeId::I1, 0);
        let mut prev = bb;
        for &(next, cond) in &rest {
            active = before(
                f,
                term,
                Opcode::Select,
                TypeId::I1,
                &[active.raw(), cond.raw(), zero.raw()],
                0,
            );
            let (ops_start, ops_len) = f.push_operands(&[next.raw()]);
            let id = f.blocks[prev.index()].last_inst;
            f.insts[id.index()] = Inst {
                op: Opcode::Jump,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start,
                ops_len,
                aux: 0,
            };
            prev = next;
        }
        let last = f.blocks[prev.index()].last_inst;
        let (start, len) = f.push_operands(&[active.raw(), curr.raw(), no]);
        let t = &mut f.insts[last.index()];
        (t.ops_start, t.ops_len) = (start, len);
        fold(f, g, prev, curr, exit, active);
        f.branch_weights
            .retain(|&(id, _, _)| id != bb && !rest.iter().any(|&(b, _)| b == id));
        changed = true;
    }
    changed
}

// Both outcomes can often be computed before the branch. Keep the CFG
// intact here and let the regular simplifier discard the empty diamond.
fn fold(
    f: &mut Function,
    g: &CfgInfo,
    last: BlockId,
    yes: BlockId,
    no: BlockId,
    active: ValueId,
) -> Option<()> {
    use Opcode::*;
    let jump = |bb: BlockId| {
        let block = &f.blocks[bb.index()];
        if block.cold || block.region.is_valid() || !block.last_inst.is_valid() {
            return None;
        }
        let t = f.insts[block.last_inst.index()];
        let &[target] = f.inst_raw_operands(&t) else {
            return None;
        };
        if t.op != Jump {
            return None;
        }
        Some(BlockId::new(target))
    };
    if g.preds(yes) != [last] {
        return None;
    }
    let merge = jump(yes)?;
    if jump(no)? != merge || g.preds(merge).len() != 2 || f.blocks[merge.index()].region.is_valid()
    {
        return None;
    }
    let mut body = Vec::new();
    for bb in [yes, no] {
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.op == Jump {
                break;
            }
            if body.len() >= 8
                || i.flags != InstFlags::NONE
                || !matches!(i.op, Mul | Add | Sub | And | Or | Xor | ICmp | Select)
            {
                return None;
            }
            body.push(id);
        }
    }
    let mut phis = Vec::new();
    for id in f.block_insts(merge) {
        let i = f.insts[id.index()];
        if i.op != Phi {
            break;
        }
        let ty = f.value_type(i.result)?;
        if !matches!(ty, TypeId::I64 | TypeId::I32) || phis.len() >= 3 {
            return None;
        }
        phis.push((id, ty, incoming(f, i, yes)?, incoming(f, i, no)?));
    }
    if phis.is_empty() {
        return None;
    }
    let pos = f.blocks[last.index()].last_inst;
    for id in body {
        latch_iv::move_inst_before(f, id, pos);
    }
    for (id, ty, x, y) in phis {
        let r = before(f, pos, Select, ty, &[active.raw(), x.raw(), y.raw()], 0);
        let ops = f.push_operands(&[yes.raw(), r.raw(), no.raw(), r.raw()]);
        let phi = &mut f.insts[id.index()];
        (phi.ops_start, phi.ops_len) = ops;
    }
    Some(())
}

// Short-circuit tests sometimes share a store with an earlier arm.
// The last test can still be branchless when one store is private to
// it. Change only its value, keeping all conditional loads guarded.
pub(super) fn select_store(f: &mut Function, graph: &CfgInfo, bb: BlockId) -> Option<()> {
    use Opcode::*;
    let block = &f.blocks[bb.index()];
    let term = block.last_inst;
    let br = f.insts[term.index()];
    if br.op != Branch || block.cold || block.region.is_valid() {
        return None;
    }
    let &[cond, yes, no] = f.inst_raw_operands(&br) else {
        return None;
    };
    let arm = |mut a: BlockId| {
        // A jump-only edge block cannot introduce new definitions.
        let mut b = &f.blocks[a.index()];
        if b.first_inst == b.last_inst {
            let jump = f.insts[b.last_inst.index()];
            if jump.op != Jump || b.region.is_valid() {
                return None;
            }
            a = BlockId::new(*f.inst_raw_operands(&jump).first()?);
            b = &f.blocks[a.index()];
        }
        if b.cold || b.region.is_valid() || f.inst_links[b.first_inst.index()].next != b.last_inst {
            return None;
        }
        let s = f.insts[b.first_inst.index()];
        let j = f.insts[b.last_inst.index()];
        if s.op != Store || s.flags != InstFlags::NONE || j.op != Jump {
            return None;
        }
        let &[ptr, val, align] = f.inst_raw_operands(&s) else {
            return None;
        };
        Some((
            a,
            b.first_inst,
            val,
            (ptr, align, s.aux, *f.inst_raw_operands(&j).first()?),
        ))
    };
    let (y, yt, left, dst) = arm(BlockId::new(yes))?;
    let (n, nt, right, other) = arm(BlockId::new(no))?;
    if dst != other || y == n || left == right {
        return None;
    }
    // Routing both paths through a single store must also preserve
    // the value of every phi in the common successor.
    for id in f.block_insts(BlockId::new(dst.3)) {
        let phi = f.insts[id.index()];
        if phi.op != Phi {
            break;
        }
        if incoming(f, phi, y)? != incoming(f, phi, n)? {
            return None;
        }
    }
    // Both values dominate bb's branch since neither path defines a
    // value between the branch and the store, even for a shared arm.
    let ty = f.value_type(ValueId::new(left))?;
    if !matches!(ty, TypeId::I32 | TypeId::I64 | TypeId::F32 | TypeId::F64)
        || f.value_type(ValueId::new(right))? != ty
    {
        return None;
    }
    let (path, store) = if y.raw() == yes && graph.preds(y) == [bb] {
        (yes, yt)
    } else if n.raw() == no && graph.preds(n) == [bb] {
        (no, nt)
    } else {
        return None;
    };
    let value = before(f, term, Select, ty, &[cond, left, right], 0);
    let ops = f.push_operands(&[dst.0, value.raw(), dst.1]);
    (
        f.insts[store.index()].ops_start,
        f.insts[store.index()].ops_len,
    ) = ops;
    let (ops_start, ops_len) = f.push_operands(&[path]);
    f.insts[term.index()] = Inst {
        op: Jump,
        flags: InstFlags::NONE,
        result: ValueId::INVALID,
        ops_start,
        ops_len,
        aux: 0,
    };
    f.branch_weights.retain(|&(id, _, _)| id != bb);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, FCmpPred, InterpConfig, InterpValue, ModuleBuilder};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn shared_store_keeps_the_short_circuit_edge() {
        const I: TypeId = TypeId::I64;
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (same, observes_edge) in [(true, false), (false, false), (true, true)] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function("update", vec![I], vec![I, I], CallingConv::Rust);
            let mut b = mb.build_function(fid);
            let [entry, head, test, skip, left, right, latch, exit] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let n = b.param(0);
            let slot = b.create_slot(16, 8);
            let p = b.addr_of_slot(slot);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let end = b.const_int(I, 8);
            let q = b.ptr_offset(p, end);
            b.store(p, zero, 8);
            b.store(q, zero, 8);
            b.jump(head);
            b.switch_to_block(head);
            let (id, i) = b.phi(I, &[(entry, zero)]);
            let bypass = b.icmp(ICmpPred::Eq, i, n);
            b.branch(bypass, left, test);
            b.switch_to_block(test);
            let cond = b.icmp(ICmpPred::Slt, n, i);
            b.branch(cond, skip, right);
            b.switch_to_block(skip);
            b.jump(left);
            b.switch_to_block(left);
            b.store(p, i, 8);
            b.jump(latch);
            b.switch_to_block(right);
            b.store(if same { p } else { q }, n, 8);
            b.jump(latch);
            b.switch_to_block(latch);
            let observed = if observes_edge {
                b.phi(I, &[(left, one), (right, zero)]).1
            } else {
                zero
            };
            let next = b.add(i, one);
            b.add_phi_incoming(id, latch, next);
            let more = b.icmp(ICmpPred::Slt, next, end);
            b.branch(more, head, exit);
            b.switch_to_block(exit);
            let a = b.load(p, I, 8);
            let c = b.load(q, I, 8);
            let out = b.add(c, observed);
            b.ret(&[a, out]);
            b.finish();
            let before = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &before,
                &FpLoops,
                fid,
                &[InterpValue::i64(5)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(test)
                    .any(|id| f.insts[id.index()].op == Opcode::Select),
                same && !observes_edge
            );
            for x in [-1, 0, 2, 7, 8, i64::MAX] {
                diff_check_module(
                    &before,
                    &after,
                    fid,
                    &[InterpValue::i64(x)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn chained_guards_preserve_short_circuit_results() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function(
            "interval",
            vec![TypeId::F64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(id);
        let [init, head, check, yes, no, join, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(init);
        let x = b.param(0);
        let lo = b.const_f64(0.5);
        let hi = b.const_f64(1.5);
        let one = b.const_int(TypeId::I64, 1);
        let limit = b.const_int(TypeId::I64, 4);
        b.jump(head);
        b.switch_to_block(head);
        let (iv, i) = b.phi(TypeId::I64, &[(init, one)]);
        let next = b.add(i, one);
        let a = b.binop(Opcode::FMul, InstFlags::NONE, x, hi);
        let above = b.fcmp(FCmpPred::Olt, lo, a);
        let below = b.fcmp(FCmpPred::Olt, a, hi);
        b.branch(above, check, no);
        b.switch_to_block(check);
        b.branch(below, yes, no);
        b.switch_to_block(yes);
        let value = b.mul(i, limit);
        b.jump(join);
        b.switch_to_block(no);
        let default = b.add(i, limit);
        b.jump(join);
        b.switch_to_block(join);
        let (_, answer) = b.phi(TypeId::I64, &[(yes, value), (no, default)]);
        b.add_phi_incoming(iv, join, next);
        let more = b.icmp(ICmpPred::Slt, next, limit);
        b.branch(more, head, exit);
        b.switch_to_block(exit);
        b.ret(&[answer]);
        b.finish();
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &m,
            &FpLoops,
            id,
            &[InterpValue::f64(0.75)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        let f = after.defined_func(id).unwrap();
        assert_eq!(
            f.insts[f.blocks[head.index()].last_inst.index()].op,
            Opcode::Jump
        );
        for x in [0., -0., 1., 0.5, -5., f64::NAN, f64::INFINITY] {
            diff_check_module(
                &m,
                &after,
                id,
                &[InterpValue::f64(x)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}

#[cfg(test)]
#[test]
fn signed_dispatch_keeps_negative_remainders_and_arithmetic_in_order() {
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder};
    use wz_target::{OptLevel, TargetSpec};
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let ty = TypeId::I64;
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("dispatch", vec![ty], vec![ty], CallingConv::Rust);
    let mut b = mb.build_function(fid);
    let [entry, head, a, b_arm, latch, exit] = std::array::from_fn(|_| b.create_block());
    b.switch_to_block(entry);
    let x = b.param(0);
    let zero = b.const_int(ty, 0);
    let one = b.const_int(ty, 1);
    let four = b.const_int(ty, 4);
    b.jump(head);
    b.switch_to_block(head);
    let (counter, i) = b.phi(ty, &[(entry, zero)]);
    let (sum, v) = b.phi(ty, &[(entry, x)]);
    let rem = b.binop(Opcode::SRem, InstFlags::NONE, v, four);
    let take = b.icmp(ICmpPred::Eq, rem, zero);
    b.branch(take, a, b_arm);
    b.switch_to_block(a);
    let add = b.add(v, one);
    b.jump(latch);
    b.switch_to_block(b_arm);
    let dec = b.sub(v, one);
    let lt = b.icmp(ICmpPred::Slt, rem, zero);
    let neg = b.sub(zero, v);
    let other = b.select(lt, neg, dec);
    b.jump(latch);
    b.switch_to_block(latch);
    let (_, res) = b.phi(ty, &[(a, add), (b_arm, other)]);
    let next = b.add(i, one);
    b.add_phi_incoming(sum, latch, res);
    b.add_phi_incoming(counter, latch, next);
    let more = b.icmp(ICmpPred::Slt, next, four);
    b.branch(more, head, exit);
    b.switch_to_block(exit);
    b.ret(&[res]);
    b.finish();
    let m = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let after = diff_check_pass(
        &m,
        &FpLoops,
        fid,
        &[InterpValue::i64(12)],
        cfg,
        InterpConfig::default(),
    )
    .unwrap();
    let f = after.defined_func(fid).unwrap();
    let phi = def(f, res).unwrap();
    assert_eq!(incoming(f, phi, a), incoming(f, phi, b_arm));
    for n in [i64::MIN, -7, -1, 0, 1, 4, 7, i64::MAX] {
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

// Put the unsigned check first in an indexed scan. For a positive signed
// bound, x <u n implies x <s n. Only the unsigned failure needs to tell
// a normal end (x >= n) from the original bounds error (x < 0).
pub(super) fn checked_end(
    f: &mut Function,
    g: &CfgInfo,
    lp: &LoopInfo,
    uses: &mut Option<Vec<u32>>,
) -> Option<()> {
    use super::sparse_store::branch;
    use crate::passes::util::value_use_counts;
    let head = lp.header;
    let (x, limit, guard, end) = branch(f, head, ICmpPred::Slt)?;
    let (n, 64) = const_int_of(f, limit)? else {
        return None;
    };
    if (n as i64) <= 0 || guard == head || g.preds(guard) != [head] {
        return None;
    }
    let (y, size, body, error) = branch(f, guard, ICmpPred::Ult)?;
    if (x, limit) != (y, size)
        || !lp.blocks.contains(&body)
        || lp.blocks.contains(&end)
        || lp.blocks.contains(&error)
        || end == error
        || body == head
        || !f.blocks[error.index()].cold
        || [head, guard, body, end, error]
            .iter()
            .any(|b| b.index() == 0 || f.blocks[b.index()].region.is_valid())
        || [body, end].iter().any(|b| {
            f.block_insts(*b)
                .next()
                .is_none_or(|i| f.insts[i.index()].op == Opcode::Phi)
        })
    {
        return None;
    }
    // The hot edge bypasses the entire guard. Neither comparison may
    // have any other use, and no side effect can move past the check.
    let top = f.blocks[head.index()].last_inst;
    let inner = f.blocks[guard.index()].last_inst;
    let first = f.inst_links[top.index()].prev;
    let second = f.inst_links[inner.index()].prev;
    if !first.is_valid() || !second.is_valid() || second != f.blocks[guard.index()].first_inst {
        return None;
    }
    let counts = uses.get_or_insert_with(|| value_use_counts(f));
    for (test, term) in [(first, top), (second, inner)] {
        let cond = f.insts[test.index()].result;
        if !cond.is_valid()
            || cond.raw() != f.inst_raw_operands(&f.insts[term.index()])[0]
            || counts.get(cond.index()) != Some(&1)
        {
            return None;
        }
    }
    for (test, term, pred, yes, no) in [
        (first, top, ICmpPred::Ult, body, guard),
        (second, inner, ICmpPred::Slt, error, end),
    ] {
        let cond = f.insts[test.index()].result;
        f.insts[test.index()].aux = pred as u16;
        let ops = f.push_operands(&[cond.raw(), yes.raw(), no.raw()]);
        let br = &mut f.insts[term.index()];
        (br.ops_start, br.ops_len) = ops;
    }
    f.branch_weights
        .retain(|&(bb, _, _)| bb != head && bb != guard);
    Some(())
}

// Two signed tests with equivalent skip edges can share one unsigned
// range test. Keep all other uses of either comparison unchanged.
pub(super) fn interval(
    f: &mut Function,
    g: &CfgInfo,
    head: BlockId,
    uses: &mut Option<Vec<u32>>,
) -> Option<()> {
    use super::sparse_store::branch;
    use crate::passes::util::{replace_use_in_inst, value_use_counts};
    let (v, low, mid, skip) = branch(f, head, ICmpPred::Sgt)?;
    if mid == head || skip == head || g.preds(mid) != [head] || g.preds(skip) != [head] {
        return None;
    }
    let (x, high, yes, other) = branch(f, mid, ICmpPred::Sle)?;
    let (a, 64) = const_int_of(f, low)? else {
        return None;
    };
    let (b, 64) = const_int_of(f, high)? else {
        return None;
    };
    if v != x
        || (b as i64) <= (a as i64)
        || g.preds(other) != [mid]
        || yes == mid
        || other == mid
        || yes == head
    {
        return None;
    }
    let &[join] = g.succs(skip) else {
        return None;
    };
    if [skip, other].iter().any(|&bb| {
        g.succs(bb) != [join]
            || f.block_insts(bb).count() != 1
            || f.insts[f.blocks[bb.index()].first_inst.index()].op != Opcode::Jump
    }) || [skip, other, mid, head]
        .iter()
        .any(|bb| bb.index() == 0 || f.blocks[bb.index()].region.is_valid())
    {
        return None;
    }
    let test = f.blocks[mid.index()].first_inst;
    let inner = f.blocks[mid.index()].last_inst;
    if f.inst_links[test.index()].next != inner
        || f.insts[test.index()].result.raw() != f.inst_raw_operands(&f.insts[inner.index()])[0]
    {
        return None;
    }
    let counts = uses.get_or_insert_with(|| value_use_counts(f));
    let old = f.insts[test.index()].result;
    if counts.get(old.index()) != Some(&1) {
        return None;
    }
    for id in f.block_insts(join) {
        let i = f.insts[id.index()];
        if i.op != Opcode::Phi {
            break;
        }
        if incoming(f, i, skip)? != incoming(f, i, other)? {
            return None;
        }
    }
    let top = f.blocks[head.index()].last_inst;
    let cond = ValueId::new(f.inst_raw_operands(&f.insts[top.index()])[0]);
    let base = insert_const_int_before(f, top, TypeId::I64, (a as u64).wrapping_add(1) as u128);
    let len = insert_const_int_before(
        f,
        top,
        TypeId::I64,
        (b as u64).wrapping_sub(a as u64) as u128,
    );
    let idx = before(f, top, Opcode::Sub, TypeId::I64, &[v.raw(), base.raw()], 0);
    let active = before(
        f,
        top,
        Opcode::ICmp,
        TypeId::I1,
        &[idx.raw(), len.raw()],
        ICmpPred::Ult as u16,
    );
    replace_use_in_inst(f, top, cond, active);
    let always = insert_const_int_before(f, inner, TypeId::I1, 1);
    replace_use_in_inst(f, inner, old, always);
    f.branch_weights
        .retain(|&(bb, _, _)| bb != head && bb != mid);
    Some(())
}

#[cfg(test)]
mod interval_tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};
    #[test]
    fn reject_distinct_false_values_and_keep_signed_extremes() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let t = TypeId::I64;
        for (lo, hi, equal) in [
            (0i64, 7i64, true),
            (-6, 4, true),
            (-9, -1, true),
            (i64::MIN, i64::MAX, true),
            (2, 9, false),
        ] {
            let mut m = ModuleBuilder::new(target);
            let fid = m.declare_function("between", vec![t], vec![t], CallingConv::Rust);
            let mut b = m.build_function(fid);
            let [entry, h, mid, skip, other, yes, tail, out] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let seed = b.param(0);
            let zero = b.const_int(t, 0);
            let one = b.const_int(t, 1);
            let lower = b.const_int(t, lo as u64 as u128);
            let upper = b.const_int(t, hi as u64 as u128);
            let stop = b.const_int(t, 24);
            b.jump(h);
            b.switch_to_block(h);
            let (driver, i) = b.phi(t, &[(entry, zero)]);
            let (acc, s) = b.phi(t, &[(entry, zero)]);
            let x = b.add(seed, i);
            let a = b.icmp(ICmpPred::Sgt, x, lower);
            b.branch(a, mid, skip);
            b.switch_to_block(mid);
            let z = b.icmp(ICmpPred::Sle, x, upper);
            b.branch(z, yes, other);
            b.switch_to_block(skip);
            b.jump(tail);
            b.switch_to_block(other);
            b.jump(tail);
            b.switch_to_block(yes);
            let incr = b.add(s, one);
            b.jump(tail);
            b.switch_to_block(tail);
            let (_, sum) = b.phi(
                t,
                &[
                    (skip, s),
                    (other, if equal { s } else { zero }),
                    (yes, incr),
                ],
            );
            let next = b.add(i, one);
            let more = b.icmp(ICmpPred::Slt, next, stop);
            b.add_phi_incoming(driver, tail, next);
            b.add_phi_incoming(acc, tail, sum);
            b.branch(more, h, out);
            b.switch_to_block(out);
            b.ret(&[sum]);
            b.finish();
            let orig = m.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &orig,
                &FpLoops,
                fid,
                &[InterpValue::i64(3)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            assert_eq!(
                after
                    .defined_func(fid)
                    .unwrap()
                    .insts
                    .iter()
                    .any(|i| i.op == Opcode::ICmp && i.aux == ICmpPred::Ult as u16),
                equal
            );
            for n in [i64::MIN, i64::MAX, lo, hi, -20, -9, -1, 0, 1, 7, 12] {
                diff_check_module(
                    &orig,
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
