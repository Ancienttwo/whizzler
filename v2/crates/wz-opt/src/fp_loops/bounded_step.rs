//! Keep the first bounds check on a cursor, but let the latch
//! return directly to the body when every later index is in range.
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{
    const_int_of, insert_const_int_before, rename_phi_pred, replace_terminator_target,
    replace_use_in_inst, value_use_counts,
};

fn pair(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let i = def(f, v)?;
    let &[x, y] = f.inst_raw_operands(&i) else {
        return None;
    };
    (i.op == op && i.flags == InstFlags::NONE).then_some((ValueId::new(x), ValueId::new(y)))
}

pub(super) fn hoist(
    f: &mut Function,
    g: &CfgInfo,
    lp: &LoopInfo,
    counts: &mut Option<Vec<u32>>,
) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    let top = f.blocks[h.index()].last_inst;
    let &[ok, y, n] = f.inst_raw_operands(&f.insts[top.index()]) else {
        return None;
    };
    if f.insts[top.index()].op != Branch {
        return None;
    }
    let body = BlockId::new(y);
    if h.index() == 0
        || body.index() == 0
        || !lp.blocks.contains(&body)
        || lp.blocks.len() != if body == latch { 2 } else { 3 }
        || body == h
        || g.preds(h).len() != 2
        || g.preds(body) != [h]
        || lp
            .blocks
            .iter()
            .any(|bb| f.blocks[bb.index()].cold || f.blocks[bb.index()].region.is_valid())
    {
        return None;
    }
    let &pre = g.preds(h).iter().find(|&&b| b != latch)?;
    let tail = f.blocks[latch.index()].last_inst;
    if f.insts[tail.index()].op != Branch {
        return None;
    }
    let &[more, again, out] = f.inst_raw_operands(&f.insts[tail.index()]) else {
        return None;
    };
    let fail = BlockId::new(n);
    if fail.index() == 0
        || latch == h
        || again != h.raw()
        || lp.blocks.contains(&BlockId::new(out))
        || lp.blocks.contains(&fail)
        || g.preds(fail) != [h]
        || f.blocks[fail.index()].region.is_valid()
    {
        return None;
    }
    let cmp = first_non_phi_inst(f, h)?;
    let c = f.insts[cmp.index()];
    if c.result.raw() != ok
        || f.inst_links[cmp.index()].next != top
        || c.aux != ICmpPred::Ult as u16
    {
        return None;
    }
    let (iv, bound) = pair(f, c.result, ICmp)?;
    let (len, 64) = const_int_of(f, bound)? else {
        return None;
    };
    let phi = def(f, iv)?;
    if len == 0
        || len > 1 << 62
        || phi.op != Phi
        || f.inst_links[f.value_meta(iv)?.def as usize].block != h
    {
        return None;
    }
    let step = incoming(f, phi, latch)?;
    let op = def(f, step)?.op;
    let (x, bit) = pair(f, step, op)?;
    if x != iv || f.inst_links[f.value_meta(step)?.def as usize].block != latch {
        return None;
    }
    let mut secondary = None;
    let mut clear = None;
    if body != latch && op == Sub {
        // An unsigned first check bounds the incoming index to [0,len).
        // Subtracting a positive signed stride cannot overflow. Only a
        // nonnegative value returns to the loop, and it is below len.
        let test = ValueId::new(more);
        let (v, zero) = pair(f, test, ICmp)?;
        let (stride, 64) = const_int_of(f, bit)? else {
            return None;
        };
        if g.preds(latch) != [body]
            || v != step
            || !(1..=i64::MAX as u128).contains(&stride)
            || const_int_of(f, zero)? != (0, 64)
            || def(f, test)?.aux != ICmpPred::Sge as u16
        {
            return None;
        }
    } else if body != latch {
        // start <= i < len on every successful iteration. The unit step
        // cannot wrap, and 0 <= i - start <= i, so the relative access
        // is in range too. Keep the original first failure edge.
        if op != Add || const_int_of(f, bit) != Some((1, 64)) || g.preds(latch) != [body] {
            return None;
        }
        let test = ValueId::new(more);
        if pair(f, test, ICmp)? != (step, bound)
            || !matches!(
                ICmpPred::from_u16(def(f, test)?.aux),
                Some(ICmpPred::Slt | ICmpPred::Ult)
            )
        {
            return None;
        }
        let last = f.blocks[body.index()].last_inst;
        let br = f.insts[last.index()];
        let &[check, yes, no] = f.inst_raw_operands(&br) else {
            return None;
        };
        let check = ValueId::new(check);
        if br.op != Branch
            || yes != latch.raw()
            || lp.blocks.contains(&BlockId::new(no))
            || def(f, check)?.aux != ICmpPred::Ult as u16
        {
            return None;
        }
        let (off, len2) = pair(f, check, ICmp)?;
        if len2 != bound || pair(f, off, Sub)? != (iv, incoming(f, phi, pre)?) {
            return None;
        }
        secondary = Some((last, check));
    } else {
        let (a, neg) = pair(f, bit, And)?;
        let minus = def(f, neg)?;
        if a != iv
            || minus.op != Neg
            || minus.flags != InstFlags::NONE
            || f.inst_raw_operands(&minus) != [iv.raw()]
        {
            return None;
        }
        // For 0 <= x < len, x & -x is in [0,x]. Subtracting stays in
        // range. Adding cannot overflow, and must pass the latch limit.
        match op {
            Sub => {
                clear = Some(neg);
            }
            Add => {
                let more = ValueId::new(more);
                let (v, b) = pair(f, more, ICmp)?;
                let (max, 64) = const_int_of(f, b)? else {
                    return None;
                };
                if v != step
                    || max >= len
                    || !matches!(
                        ICmpPred::from_u16(def(f, more)?.aux),
                        Some(ICmpPred::Sle | ICmpPred::Ule)
                    )
                {
                    return None;
                }
            }
            _ => return None,
        }
    }
    let first = f.blocks[body.index()].first_inst;
    if f.insts[first.index()].op == Phi
        || f.insts[first.index()].op.is_eh_pad()
        || f.block_insts(fail).take(25).count() > 24
    {
        return None;
    }
    let mut phis = Vec::new();
    for id in f.block_insts(h).take_while(|&id| id != cmp) {
        let i = f.insts[id.index()];
        if i.op != Phi || i.ops_len != 4 || phis.len() == 8 {
            return None;
        }
        phis.push((id, i.result, incoming(f, i, pre)?));
    }
    let uses = counts.get_or_insert_with(|| value_use_counts(f));
    let mut local = FxHashMap::default();
    for bb in lp.blocks.iter().copied().chain([fail]) {
        for id in f.block_insts(bb) {
            for_each_inst_value_use(f, &f.insts[id.index()], |v| {
                *local.entry(v).or_insert(0u32) += 1
            });
        }
    }
    // Only the initial values are available on a failing entry edge.
    if phis
        .iter()
        .any(|&(_, v, _)| uses[v.index()] != local.get(&v).copied().unwrap_or(0))
    {
        return None;
    }
    if let Some((_, check)) = secondary {
        rebase(f, lp, body, check, ValueId::new(more), uses);
    }
    let failure = f.block_insts(fail).collect::<Vec<_>>();
    for (id, v, initial) in phis {
        replace_use_in_inst(f, cmp, v, initial);
        for &user in &failure {
            replace_use_in_inst(f, user, v, initial);
        }
        latch_iv::move_inst_before(f, id, first);
    }
    rename_phi_pred(f, body, pre, h);
    replace_terminator_target(f, latch, h, body);
    if let Some((last, check)) = secondary {
        let yes = insert_const_int_before(f, last, TypeId::I1, 1);
        replace_use_in_inst(f, last, check, yes);
    }
    if let Some(neg) = clear
        && uses[bit.index()] == 1
        && uses[neg.index()] == 1
    {
        // x - (x & -x) clears the lowest set bit.
        let id = InstId::new(f.value_meta(step)?.def);
        let one = insert_const_int_before(f, id, TypeId::I64, 1);
        let prev = before(f, id, Sub, TypeId::I64, &[iv.raw(), one.raw()], 0);
        let ops = f.push_operands(&[iv.raw(), prev.raw()]);
        let i = &mut f.insts[id.index()];
        i.op = And;
        (i.ops_start, i.ops_len) = ops;
    }
    // The cleared value is still nonnegative. Expose a direct branch
    // on nonzero when only the latch observes the signed comparison.
    if op == Sub
        && let Some((v, z)) = pair(f, ValueId::new(more), ICmp)
        && v == step
        && const_int_of(f, z) == Some((0, 64))
        && uses[more as usize] == 1
    {
        let cmp_id = f.values[more as usize].def as usize;
        if f.insts[cmp_id].aux == ICmpPred::Sgt as u16 && f.inst_links[cmp_id].block == body {
            f.insts[cmp_id].aux = ICmpPred::Ne as u16;
        }
    }
    f.branch_weights.retain(|&(id, _, _)| id != h);
    Some(())
}

// If the absolute index only feeds one address, move the initial
// displacement into that base. Both streams can then share an index
// starting at zero. The original entry guard still sees the absolute
// index, and on the successful edge 0 < bound - start <= bound.
fn rebase(
    f: &mut Function,
    lp: &LoopInfo,
    body: BlockId,
    check: ValueId,
    more: ValueId,
    uses: &[u32],
) -> Option<()> {
    use Opcode::*;
    let (rel, bound) = pair(f, check, ICmp)?;
    let (iv, start) = pair(f, rel, Sub)?;
    let (step, _) = pair(f, more, ICmp)?;
    // Uses in the first failure block are replaced by start below.
    let term = f.insts[f.blocks[lp.header.index()].last_inst.index()];
    let fail = BlockId::new(f.inst_raw_operands(&term)[2]);
    let mut allowed = 4;
    for id in f.block_insts(fail) {
        for_each_inst_value_use(f, &f.insts[id.index()], |v| allowed += u32::from(v == iv));
    }
    if uses[iv.index()] != allowed || uses[step.index()] != 2 {
        return None;
    }
    let (ptr, base, shift) = f.block_insts(body).find_map(|id| {
        let i = f.insts[id.index()];
        if i.op != PtrOffset {
            return None;
        }
        let (base, bytes) = pair(f, i.result, PtrOffset)?;
        let (idx, scale) = pair(f, bytes, Shl)?;
        if idx != iv || uses[bytes.index()] != 1 {
            return None;
        }
        let (shift, 64) = const_int_of(f, scale)? else {
            return None;
        };
        (shift < 64).then_some((id, base, shift))
    })?;
    let meta = f.value_meta(base)?;
    if f.value_type(base)? != TypeId::PTR
        || (!meta.flags.contains(ValueFlags::IS_PARAM)
            && lp.blocks.contains(&f.inst_links[meta.def as usize].block))
    {
        return None;
    }
    let phi = InstId::new(f.value_meta(iv)?.def);
    let diff = InstId::new(f.value_meta(rel)?.def);
    let test = InstId::new(f.value_meta(more)?.def);
    let top = f.blocks[lp.header.index()].last_inst;
    let ty = TypeId::I64;
    let zero = insert_const_int_before(f, top, ty, 0);
    let scale = insert_const_int_before(f, top, ty, shift);
    let off = before(f, top, Shl, ty, &[start.raw(), scale.raw()], 0);
    let origin = before(f, top, PtrOffset, TypeId::PTR, &[base.raw(), off.raw()], 0);
    let span = before(f, top, Sub, ty, &[bound.raw(), start.raw()], 0);
    replace_use_in_inst(f, phi, start, zero);
    replace_use_in_inst(f, diff, start, zero);
    replace_use_in_inst(f, ptr, base, origin);
    replace_use_in_inst(f, test, bound, span);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};
    #[test]
    fn first_check_and_out_of_range_backedges_are_preserved() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let t = TypeId::I64;
        for (op, max, expect) in [
            (Opcode::Add, 32, true),
            (Opcode::Sub, 0, true),
            (Opcode::Add, 64, false),
        ] {
            let mut m = ModuleBuilder::new(target);
            let fid = m.declare_function("walk", vec![t], vec![t], CallingConv::Rust);
            let mut b = m.build_function(fid);
            let [entry, h, body, fail, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let start = b.param(0);
            let zero = b.const_int(t, 0);
            let end = b.const_int(t, 33);
            let bound = b.const_int(t, max);
            let positive = b.icmp(ICmpPred::Ne, start, zero);
            let inactive = b.create_block();
            b.branch(positive, h, inactive);
            b.switch_to_block(inactive);
            b.ret(&[zero]);
            b.switch_to_block(h);
            let (iv, i) = b.phi(t, &[(entry, start)]);
            let (acc, sum) = b.phi(t, &[(entry, zero)]);
            let ok = b.icmp(ICmpPred::Ult, i, end);
            b.branch(ok, body, fail);
            b.switch_to_block(fail);
            let miss = b.sub(sum, i);
            b.ret(&[miss]);
            b.switch_to_block(body);
            let x = b.add(sum, i);
            let minus = b.neg(i);
            let bit = b.binop(Opcode::And, InstFlags::NONE, i, minus);
            let next = b.binop(op, InstFlags::NONE, i, bit);
            b.add_phi_incoming(iv, body, next);
            b.add_phi_incoming(acc, body, x);
            let pred = if op == Opcode::Add {
                ICmpPred::Sle
            } else {
                ICmpPred::Sgt
            };
            let more = b.icmp(pred, next, bound);
            b.branch(more, h, exit);
            b.switch_to_block(exit);
            b.ret(&[x]);
            b.finish();
            let before = m.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &before,
                &FpLoops,
                fid,
                &[InterpValue::i64(7)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(fid).unwrap();
            assert_eq!(
                f.inst_links[iv.index()].block,
                if expect { body } else { h }
            );
            for n in [
                i64::MIN,
                -1,
                0,
                1,
                3,
                4,
                15,
                16,
                17,
                31,
                32,
                33,
                34,
                i64::MAX,
            ] {
                diff_check_module(
                    &before,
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
    fn absolute_and_relative_addresses_share_a_counter_unless_it_escapes() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let t = TypeId::I64;
        for escape in [false, true] {
            let mut m = ModuleBuilder::new(target);
            let fid = m.declare_function("update", vec![t], vec![t], CallingConv::Rust);
            let mut b = m.build_function(fid);
            let [entry, h, body, tail, fail, miss, out] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let start = b.param(0);
            let [one, three, n] = [1, 3, 21].map(|i| b.const_int(t, i));
            let slot = b.create_slot(21 * 8, 8);
            let base = b.addr_of_slot(slot);
            for k in 0..21 {
                let bytes = b.const_int(t, k * 8);
                let addr = b.ptr_offset(base, bytes);
                let val = b.const_int(t, 2 * k + 3);
                b.store(addr, val, 8);
            }
            b.jump(h);
            b.switch_to_block(h);
            let (iv, i) = b.phi(t, &[(entry, start)]);
            let ok = b.icmp(ICmpPred::Ult, i, n);
            b.branch(ok, body, fail);
            b.switch_to_block(body);
            let offset = b.binop(Opcode::Shl, InstFlags::NONE, i, three);
            let dest = b.ptr_offset(base, offset);
            let x = b.load(dest, t, 8);
            let relative = b.sub(i, start);
            let valid = b.icmp(ICmpPred::Ult, relative, n);
            b.branch(valid, tail, miss);
            b.switch_to_block(tail);
            let offset = b.binop(Opcode::Shl, InstFlags::NONE, relative, three);
            let src = b.ptr_offset(base, offset);
            let y = b.load(src, t, 8);
            let sum = b.add(x, y);
            b.store(dest, sum, 8);
            let next = b.add(i, one);
            let more = b.icmp(ICmpPred::Slt, next, n);
            b.add_phi_incoming(iv, tail, next);
            b.branch(more, h, out);
            b.switch_to_block(fail);
            b.ret(&[i]);
            b.switch_to_block(miss);
            b.ret(&[relative]);
            b.switch_to_block(out);
            b.ret(&[if escape { next } else { sum }]);
            b.finish();
            let orig = m.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &orig,
                &FpLoops,
                fid,
                &[InterpValue::i64(1)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(fid).unwrap();
            let init = incoming(f, def(f, i).unwrap(), h).unwrap();
            assert_eq!(init == start, escape);
            for x in [i64::MIN, -1, 0, 2, 7, 19, 20, 21, 22, i64::MAX] {
                diff_check_module(
                    &orig,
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
    fn relative_index_needs_same_start_and_upper_limit() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let t = TypeId::I64;
        for (use_start, limit, want) in [(true, 21, true), (false, 21, false), (true, 22, false)] {
            let mut m = ModuleBuilder::new(target);
            let fid = m.declare_function("rel", vec![t], vec![t], CallingConv::Rust);
            let mut b = m.build_function(fid);
            let [entry, h, body, tail, fail, miss, out] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let start = b.param(0);
            let one = b.const_int(t, 1);
            let n = b.const_int(t, 21);
            let bound = if limit == 21 {
                n
            } else {
                b.const_int(t, limit)
            };
            b.jump(h);
            b.switch_to_block(h);
            let (iv, i) = b.phi(t, &[(entry, start)]);
            let next = b.add(i, one);
            let ok = b.icmp(ICmpPred::Ult, i, n);
            b.branch(ok, body, fail);
            b.switch_to_block(body);
            let relative = b.sub(i, if use_start { start } else { one });
            let valid = b.icmp(ICmpPred::Ult, relative, n);
            b.branch(valid, tail, miss);
            b.switch_to_block(tail);
            let more = b.icmp(ICmpPred::Slt, next, bound);
            b.add_phi_incoming(iv, tail, next);
            b.branch(more, h, out);
            b.switch_to_block(fail);
            b.ret(&[i]);
            b.switch_to_block(miss);
            b.ret(&[relative]);
            b.switch_to_block(out);
            b.ret(&[relative]);
            b.finish();
            let orig = m.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &orig,
                &FpLoops,
                fid,
                &[InterpValue::i64(2)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            assert_eq!(
                after.defined_func(fid).unwrap().inst_links[iv.index()].block == body,
                want
            );
            for x in [i64::MIN, -1, 0, 1, 18, 19, 20, 21, 22, i64::MAX] {
                diff_check_module(
                    &orig,
                    &after,
                    fid,
                    &[InterpValue::i64(x)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
#[cfg(test)]
#[test]
fn descending_search_checks_first_index_and_declines_negative_backedges() {
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let t = TypeId::I64;
    for (stride, floor, accept) in [
        (1, 0, true),
        (7, 0, true),
        (1, u64::MAX, false),
        (u64::MAX, 0, false),
    ] {
        let mut m = ModuleBuilder::new(target);
        let id = m.declare_function("cursor", vec![t], vec![t], CallingConv::Rust);
        let mut b = m.build_function(id);
        let [pre, h, body, back, fail, done, found] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let start = b.param(0);
        let [end, step, low, stop] = [24, stride, floor, 5].map(|x| b.const_int(t, x as u128));
        b.jump(h);
        b.switch_to_block(h);
        let (counter, i) = b.phi(t, &[(pre, start)]);
        let ok = b.icmp(ICmpPred::Ult, i, end);
        b.branch(ok, body, fail);
        b.switch_to_block(fail);
        b.ret(&[i]);
        b.switch_to_block(body);
        let hit = b.icmp(ICmpPred::Eq, i, stop);
        b.branch(hit, found, back);
        b.switch_to_block(back);
        let next = b.sub(i, step);
        b.add_phi_incoming(counter, back, next);
        let more = b.icmp(ICmpPred::Sge, next, low);
        b.branch(more, h, done);
        b.switch_to_block(done);
        b.ret(&[end]);
        b.switch_to_block(found);
        b.ret(&[stop]);
        b.finish();
        let orig = m.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &orig,
            &FpLoops,
            id,
            &[InterpValue::i64(21)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        verify_module(&after).unwrap();
        let f = after.defined_func(id).unwrap();
        assert_eq!(CfgInfo::compute(f).preds(h).len() == 1, accept);
        for v in [-1, 0, 4, 5, 6, 23, 24, 99, i64::MIN, i64::MAX] {
            diff_check_module(
                &orig,
                &after,
                id,
                &[InterpValue::i64(v)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
