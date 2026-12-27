//! Clamp a counted loop to an invariant unsigned bounds check. Reaching
//! the clamp transfers control to the original failing edge with the
//! first invalid index. Earlier updates must run even on the failure path.
use super::sparse_store::{args, branch};
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{
    const_int_of, rename_phi_pred, replace_terminator_target, replace_use_in_inst, value_use_counts,
};
use wz_ir::FunctionBuilder;

const I: TypeId = TypeId::I64;
pub(super) fn run(
    f: &mut Function,
    g: &CfgInfo,
    lp: &LoopInfo,
    uses: &mut Option<Vec<u32>>,
) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let pre = lp.preheader?;
    if back == h
        || h.index() == 0
        || g.preds(h).len() != 2
        || f.blocks[pre.index()].region.is_valid()
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let start = f.blocks[pre.index()].last_inst;
    if f.insts[start.index()].op != Jump {
        return None;
    }
    let (i, len, body, fail) = branch(f, h, ICmpPred::Ult)?;
    let (next, limit, again, out) = branch(f, back, ICmpPred::Slt)?;
    if !lp.blocks.contains(&body)
        || lp.blocks.contains(&fail)
        || lp.blocks.contains(&out)
        || again != h
        || out == fail
        || g.preds(fail) != [h]
        || fail.index() == 0
        || f.blocks[fail.index()].region.is_valid()
    {
        return None;
    }
    let id = f.blocks[h.index()].first_inst;
    let phi = f.insts[id.index()];
    // Header arithmetic can stay in the loop if the failure path
    // cannot observe its result (it now bypasses the header).
    let mut cmp = f.inst_links[id.index()].next;
    let mut offset = None;
    if cmp.is_valid() {
        let instr = f.insts[cmp.index()];
        if matches!(instr.op, Add | Sub) && instr.flags == InstFlags::NONE {
            offset = Some(instr.result);
            cmp = f.inst_links[cmp.index()].next;
        }
    }
    let top = f.blocks[h.index()].last_inst;
    let tail = f.blocks[back.index()].last_inst;
    if phi.op != Phi
        || phi.result != i
        || phi.ops_len != 4
        || !cmp.is_valid()
        || f.inst_links[cmp.index()].next != top
        || f.insts[cmp.index()].result.raw() != f.inst_raw_operands(&f.insts[top.index()])[0]
    {
        return None;
    }
    let zero = incoming(f, phi, pre)?;
    let (iv, step) = args(f, next, Add)?;
    if incoming(f, phi, back)? != next
        || iv != i
        || const_int_of(f, zero)? != (0, 64)
        || const_int_of(f, step)? != (1, 64)
        || !matches!(const_int_of(f, limit), Some((8..=0x7fff_ffff, 64)))
        || f.inst_links[f.values[next.index()].def as usize].block != back
        || const_int_of(f, len).is_some()
    {
        return None;
    }
    for val in [len, limit] {
        let m = f.value_meta(val)?;
        if !m.flags.contains(ValueFlags::IS_PARAM)
            && lp.blocks.contains(&f.inst_links[m.def as usize].block)
        {
            return None;
        }
    }
    let counts = uses.get_or_insert_with(|| value_use_counts(f));
    let mut local = 0;
    let mut uses_inside = 0;
    for b in lp.blocks.iter().copied().chain([fail]) {
        for id in f.block_insts(b) {
            for_each_inst_value_use(f, &f.insts[id.index()], |v| {
                local += u32::from(v == i);
                uses_inside += u32::from(b != fail && Some(v) == offset);
            });
        }
    }
    // A value used only on a failing path may now be observed at
    // entry, before the original header has ever executed.
    if counts[i.index()] != local
        || offset.is_some_and(|v| counts[v.index()] != uses_inside)
        || counts[f.insts[cmp.index()].result.index()] != 1
    {
        return None;
    }
    let [done, error] = std::array::from_fn(|_| f.create_block());
    let short = before(
        f,
        start,
        ICmp,
        TypeId::I1,
        &[len.raw(), limit.raw()],
        ICmpPred::Ult as u16,
    );
    let end = before(
        f,
        start,
        Select,
        I,
        &[short.raw(), len.raw(), limit.raw()],
        0,
    );
    let any = before(
        f,
        start,
        ICmp,
        TypeId::I1,
        &[len.raw(), zero.raw()],
        ICmpPred::Ne as u16,
    );
    let more = before(
        f,
        tail,
        ICmp,
        TypeId::I1,
        &[next.raw(), end.raw()],
        ICmpPred::Ult as u16,
    );
    let old = ValueId::new(f.inst_raw_operands(&f.insts[tail.index()])[0]);
    replace_terminator_target(f, back, out, done);
    replace_use_in_inst(f, tail, old, more);
    rename_phi_pred(f, out, back, done);
    for (id, op, args) in [
        (start, Branch, &[any.raw(), h.raw(), error.raw()][..]),
        (top, Jump, &[body.raw()][..]),
    ] {
        let ops = f.push_operands(args);
        let t = &mut f.insts[id.index()];
        t.op = op;
        (t.ops_start, t.ops_len) = ops;
    }
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(done);
    b.branch(old, error, out);
    b.switch_to_block(error);
    let (_, bad) = b.phi(I, &[(pre, zero), (done, next)]);
    b.jump(fail);
    f.blocks[error.index()].cold = true;
    rename_phi_pred(f, fail, h, error);
    for id in f.block_insts(fail).collect::<Vec<_>>() {
        replace_use_in_inst(f, id, i, bad);
    }
    f.branch_weights.retain(|&(bb, _, _)| bb != h && bb != pre);
    Some(())
}

// A backward slice ending at the current outer index never runs past
// the start of its array when the inner count is capped by row + 1.
// Only discard the guard for a pair of zero-based, unit-step counters.
// The two add instructions cannot wrap before the corresponding exit.
pub(super) fn backward_slice(
    f: &mut Function,
    g: &CfgInfo,
    inner: &LoopInfo,
    outer: &LoopInfo,
) -> Option<()> {
    use crate::passes::util::insert_const_int_before;
    use Opcode::*;
    let row = outer.header;
    let col = inner.header;
    let &[done] = outer.latches.as_slice() else {
        return None;
    };
    let &[body] = inner.latches.as_slice() else {
        return None;
    };
    if inner.blocks.len() != 2
        || row.index() == 0
        || col.index() == 0
        || row == done
        || body == col
        || g.preds(row).len() != 2
        || g.preds(col).len() != 2
        || g.preds(body) != [col]
        || outer
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let &entry = g.preds(row).iter().find(|&&b| b != done)?;
    if outer.blocks.contains(&entry) {
        return None;
    }
    let (index, bound, valid, fail) = branch(f, col, ICmpPred::Ult)?;
    let (last, n, repeat, exit) = branch(f, done, ICmpPred::Slt)?;
    let (next, cap, again, finish) = branch(f, body, ICmpPred::Slt)?;
    let (i, j) = args(f, index, Sub)?;
    if bound != n
        || !matches!(const_int_of(f, n), Some((1..=0x7fff_ffff_ffff_ffff, 64)))
        || valid != body
        || outer.blocks.contains(&fail)
        || repeat != row
        || outer.blocks.contains(&exit)
        || again != col
        || finish != done
    {
        return None;
    }
    let counter = |iv: ValueId, step: ValueId, h: BlockId, start: BlockId, latch: BlockId| {
        let phi = def(f, iv)?;
        let (source, one) = args(f, step, Add)?;
        (phi.op == Phi
            && phi.ops_len == 4
            && f.inst_links[f.value_meta(iv)?.def as usize].block == h
            && const_int_of(f, incoming(f, phi, start)?)? == (0, 64)
            && incoming(f, phi, latch)? == step
            && source == iv
            && const_int_of(f, one)? == (1, 64))
            .then_some(())
    };
    counter(i, last, row, entry, done)?;
    counter(j, next, col, row, body)?;
    // For either order of a signed minimum, cap <= last. Even
    // a nonpositive cap allows only the safe first index j=0.
    if cap != last {
        let sel = def(f, cap)?;
        let &[test, a, b] = f.inst_raw_operands(&sel) else {
            return None;
        };
        let test = ValueId::new(test);
        if sel.op != Select
            || sel.flags != InstFlags::NONE
            || ![a, b].contains(&last.raw())
            || def(f, test)?.aux != ICmpPred::Slt as u16
            || args(f, test, ICmp)? != (ValueId::new(a), ValueId::new(b))
        {
            return None;
        }
    }
    let term = f.blocks[col.index()].last_inst;
    let observed = ValueId::new(f.inst_raw_operands(&f.insts[term.index()])[0]);
    let pass = insert_const_int_before(f, term, TypeId::I1, 1);
    replace_use_in_inst(f, term, observed, pass);
    f.branch_weights.retain(|&(b, _, _)| b != col);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};
    #[test]
    fn short_slice_keeps_prior_effects_and_first_failing_index() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for step in [1, 2] {
            let mut m = ModuleBuilder::new(target);
            let fid = m.declare_function("prefix", vec![I], vec![I], CallingConv::Rust);
            let mut b = m.build_function(fid);
            let [entry, h, body, odd, tail, fail, out] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let len = b.param(0);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let inc = b.const_int(I, step);
            let count = b.const_int(I, 32);
            let slot = b.create_slot(8, 8);
            let p = b.addr_of_slot(slot);
            b.store(p, zero, 8);
            b.jump(h);
            b.switch_to_block(h);
            let (driver, i) = b.phi(I, &[(entry, zero)]);
            let shifted = b.add(i, one);
            let ok = b.icmp(ICmpPred::Ult, i, len);
            b.branch(ok, body, fail);
            b.switch_to_block(body);
            let bit = b.binop(Opcode::And, InstFlags::NONE, i, one);
            let yes = b.icmp(ICmpPred::Eq, bit, one);
            b.branch(yes, odd, tail);
            b.switch_to_block(odd);
            let old = b.load(p, I, 8);
            let sum = b.add(old, shifted);
            b.store(p, sum, 8);
            b.jump(tail);
            b.switch_to_block(tail);
            let next = b.add(i, inc);
            let again = b.icmp(ICmpPred::Slt, next, count);
            b.add_phi_incoming(driver, tail, next);
            b.branch(again, h, out);
            b.set_block_cold(fail, true);
            b.switch_to_block(fail);
            let partial = b.load(p, I, 8);
            let result = b.sub(partial, i);
            b.ret(&[result]);
            b.switch_to_block(out);
            let final_sum = b.load(p, I, 8);
            b.ret(&[final_sum]);
            b.finish();
            let orig = m.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &orig,
                &FpLoops,
                fid,
                &[InterpValue::i64(17)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            assert_eq!(after.defined_func(fid).unwrap().blocks.len() > 7, step == 1);
            for n in [-1, 0, 1, 2, 9, 17, 30, 31, 32, 33, i64::MAX] {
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
    #[test]
    fn backward_slice_requires_the_outer_bound_and_the_inner_minimum() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (minimum, short, step) in [
            (true, false, 1),
            (false, false, 1),
            (true, true, 1),
            (true, false, 2),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("triangular", vec![I], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let [entry, row, col, body, finish, fail, exit] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let [zero, one, n, inc] = [0, 1, 19, step].map(|v| b.const_int(I, v));
            let cap = b.param(0);
            let bound = if short { b.const_int(I, 15) } else { n };
            b.jump(row);
            b.switch_to_block(row);
            let (outer, i) = b.phi(I, &[(entry, zero)]);
            let (carry, total) = b.phi(I, &[(entry, zero)]);
            let last = b.add(i, one);
            let smaller = b.icmp(ICmpPred::Slt, cap, last);
            let limit = if minimum {
                b.select(smaller, cap, last)
            } else {
                b.select(smaller, last, cap)
            };
            let positive = b.icmp(ICmpPred::Slt, zero, limit);
            b.branch(positive, col, finish);
            b.switch_to_block(col);
            let (inner, j) = b.phi(I, &[(row, zero)]);
            let (sum, subtotal) = b.phi(I, &[(row, total)]);
            let delta = b.sub(i, j);
            let safe = b.icmp(ICmpPred::Ult, delta, bound);
            b.branch(safe, body, fail);
            b.switch_to_block(body);
            let after = b.add(subtotal, delta);
            let next = b.add(j, inc);
            b.add_phi_incoming(inner, body, next);
            b.add_phi_incoming(sum, body, after);
            let more = b.icmp(ICmpPred::Slt, next, limit);
            b.branch(more, col, finish);
            b.switch_to_block(finish);
            let (_, result) = b.phi(I, &[(row, total), (body, after)]);
            b.add_phi_incoming(outer, finish, last);
            b.add_phi_incoming(carry, finish, result);
            let repeat = b.icmp(ICmpPred::Slt, last, n);
            b.branch(repeat, row, exit);
            b.switch_to_block(fail);
            b.ret(&[delta]);
            b.switch_to_block(exit);
            b.ret(&[result]);
            b.finish();
            let orig = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let new = diff_check_pass(
                &orig,
                &FpLoops,
                id,
                &[InterpValue::i64(7)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&new).unwrap();
            let f = new.defined_func(id).unwrap();
            let br = f.insts[f.blocks[col.index()].last_inst.index()];
            assert_eq!(
                f.inst_raw_operands(&br)[0] != safe.raw(),
                minimum && !short && step == 1
            );
            for size in [i64::MIN, -1, 0, 1, 3, 18, 19, 20, i64::MAX] {
                diff_check_module(
                    &orig,
                    &new,
                    id,
                    &[InterpValue::i64(size)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
