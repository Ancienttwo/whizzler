//! Elide neighbor checks implied by a guard on a zero-based counter
//! or its column number. Only rewrite the dominated branch edge, since
//! the same unsigned comparison can be false elsewhere in the loop.
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, insert_const_int_before};

fn with_constant(f: &Function, x: ValueId, op: Opcode) -> Option<(ValueId, u128)> {
    let i = def(f, x)?;
    if i.op != op || i.flags != InstFlags::NONE {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(&i) else {
        return None;
    };
    let (k, 64) = const_int_of(f, ValueId::new(b))? else {
        return None;
    };
    (k <= i64::MAX as u128).then_some((ValueId::new(a), k))
}

fn branch(f: &Function, bb: BlockId) -> Option<(ValueId, ICmpPred, u128, BlockId)> {
    let term = f.insts[f.blocks[bb.index()].last_inst.index()];
    let &[c, t, n] = f.inst_raw_operands(&term) else {
        return None;
    };
    if term.op != Opcode::Branch || t == n {
        return None;
    }
    let c = ValueId::new(c);
    let (a, k) = with_constant(f, c, Opcode::ICmp)?;
    Some((a, ICmpPred::from_u16(def(f, c)?.aux)?, k, BlockId::new(t)))
}

fn implied(f: &Function, g: &CfgInfo, bb: BlockId, iv: ValueId, n: u128) -> Option<()> {
    use ICmpPred::*;
    let (index, Ult, limit, _) = branch(f, bb)? else {
        return None;
    };
    let &[guard] = g.preds(bb) else { return None };
    let (lhs, p, k, active) = branch(f, guard)?;
    if active != bb || limit < n {
        return None;
    }
    let width = if lhs == iv {
        n
    } else {
        let (source, w) = with_constant(f, lhs, Opcode::SRem)?;
        if source != iv || w == 0 || !n.is_multiple_of(w) {
            return None;
        }
        w
    };
    // On the taken edge the position in its complete row (or the
    // complete array) has a lower bound or an exclusive upper bound.
    match p {
        Sgt | Sge => {
            let (v, step) = with_constant(f, index, Opcode::Sub)?;
            (v == iv && step <= k + u128::from(p == Sgt)).then_some(())
        }
        Slt | Sle => {
            let (v, step) = with_constant(f, index, Opcode::Add)?;
            (v == iv && step + k + u128::from(p == Sle) <= width).then_some(())
        }
        _ => None,
    }
}

pub(super) fn run(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    let h = lp.header;
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    if h == latch || g.preds(h).len() != 2 || !g.preds(h).contains(&latch) {
        return None;
    }
    let (next, ICmpPred::Slt, n, back) = branch(f, latch)? else {
        return None;
    };
    if back != h || n == 0 {
        return None;
    }
    let (iv, 1) = with_constant(f, next, Opcode::Add)? else {
        return None;
    };
    let phi = def(f, iv)?;
    let &entry = g.preds(h).iter().find(|&&p| p != latch)?;
    if phi.op != Opcode::Phi
        || phi.ops_len != 4
        || lp.blocks.contains(&entry)
        || f.inst_links[f.values[iv.index()].def as usize].block != h
        || incoming(f, phi, latch)? != next
        || const_int_of(f, incoming(f, phi, entry)?)? != (0, 64)
    {
        return None;
    }
    let mut changed = false;
    for &bb in &lp.blocks {
        if bb != h
            && bb != latch
            && !f.blocks[bb.index()].region.is_valid()
            && implied(f, g, bb, iv, n).is_some()
        {
            let term = f.blocks[bb.index()].last_inst;
            let yes = insert_const_int_before(f, term, TypeId::I1, 1);
            f.operand_pool[f.insts[term.index()].ops_start as usize] = yes.raw();
            changed = true;
        }
    }
    changed.then_some(())
}

// A variable-rate writer can advance several times per iteration. Bound
// every intermediate cursor on every path from the loop header. Merges
// must be local and all paths must derive from the same header phi.
fn advance(
    f: &Function,
    lp: &LoopInfo,
    x: ValueId,
    cache: &mut FxHashMap<ValueId, u128>,
    depth: u8,
) -> Option<u128> {
    if let Some(&known) = cache.get(&x) {
        return Some(known);
    }
    if depth == 0 || cache.len() >= 128 {
        return None;
    }
    let i = def(f, x)?;
    if i.flags != InstFlags::NONE
        || !lp
            .blocks
            .contains(&f.inst_links[f.values[x.index()].def as usize].block)
    {
        return None;
    }
    let delta = match i.op {
        Opcode::Add => {
            let (prev, k) = with_constant(f, x, Opcode::Add)?;
            advance(f, lp, prev, cache, depth - 1)?.checked_add(k)?
        }
        Opcode::Phi
            if i.ops_len > 0
                && i.ops_len <= 16
                && f.inst_links[f.values[x.index()].def as usize].block != lp.header =>
        {
            let mut upper = 0;
            for (_, incoming) in f.phi_incomings(&i) {
                upper = upper.max(advance(f, lp, incoming, cache, depth - 1)?);
            }
            upper
        }
        _ => return None,
    };
    cache.insert(x, delta);
    Some(delta)
}

pub(super) fn cursors(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    let h = lp.header;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    if h == back || g.preds(h).len() != 2 || !g.preds(h).contains(&back) || lp.blocks.len() > 128 {
        return None;
    }
    let &entry = g.preds(h).iter().find(|&&p| p != back)?;
    if lp.blocks.contains(&entry) {
        return None;
    }
    let end = f.insts[f.blocks[back.index()].last_inst.index()];
    let &[c, to, other] = f.inst_raw_operands(&end) else {
        return None;
    };
    if end.op != Opcode::Branch || to != h.raw() || other == to {
        return None;
    }
    let cmp = def(f, ValueId::new(c))?;
    if cmp.op != Opcode::ICmp || cmp.aux != ICmpPred::Slt as u16 || cmp.flags != InstFlags::NONE {
        return None;
    }
    let &[next, limit] = f.inst_raw_operands(&cmp) else {
        return None;
    };
    let (n, bits) = const_int_of(f, ValueId::new(limit))?;
    if !matches!(bits, 32 | 64) || n == 0 || n >= 1 << (bits - 1) {
        return None;
    }
    let step = def(f, ValueId::new(next))?;
    let &[driver, one] = f.inst_raw_operands(&step) else {
        return None;
    };
    if step.op != Opcode::Add
        || step.flags != InstFlags::NONE
        || const_int_of(f, ValueId::new(one))? != (1, bits)
    {
        return None;
    }
    let iv = ValueId::new(driver);
    let counter = def(f, iv)?;
    if counter.op != Opcode::Phi
        || counter.ops_len != 4
        || f.inst_links[f.values[iv.index()].def as usize].block != h
        || incoming(f, counter, back)?.raw() != next
        || const_int_of(f, incoming(f, counter, entry)?)? != (0, bits)
    {
        return None;
    }
    let mut remove = Vec::new();
    for id in f.block_insts(h).take(8) {
        let p = f.insts[id.index()];
        if p.op != Opcode::Phi {
            break;
        }
        if p.result == iv || p.ops_len != 4 || f.value_type(p.result)? != TypeId::I64 {
            continue;
        }
        let Some((start, 64)) = const_int_of(f, incoming(f, p, entry)?) else {
            continue;
        };
        let mut cache = FxHashMap::from_iter([(p.result, 0u128)]);
        let Some(stride) = advance(f, lp, incoming(f, p, back)?, &mut cache, 48) else {
            continue;
        };
        let Some(last) = stride
            .checked_mul(n - 1)
            .and_then(|steps| start.checked_add(steps))
        else {
            continue;
        };
        for &bb in &lp.blocks {
            if let Some((idx, ICmpPred::Ult, length, _)) = branch(f, bb)
                && !f.blocks[bb.index()].region.is_valid()
                && let Some(off) = advance(f, lp, idx, &mut cache, 4)
                && last.checked_add(off).is_some_and(|max| max < length)
            {
                remove.push(f.blocks[bb.index()].last_inst);
            }
        }
    }
    if remove.is_empty() {
        return None;
    }
    for term in remove {
        let ok = insert_const_int_before(f, term, TypeId::I1, 1);
        f.operand_pool[f.insts[term.index()].ops_start as usize] = ok.raw();
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn only_eliminates_proven_neighbor_checks() {
        use ICmpPred::*;
        const I: TypeId = TypeId::I64;
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (n, column, guard, threshold, step, allowed) in [
            (48, false, Sge, 8, -8, true),
            (48, false, Sge, 7, -8, false),
            (48, false, Slt, 40, 8, true),
            (48, false, Sle, 40, 8, false),
            (48, true, Sgt, 0, -1, true),
            (48, true, Sge, 0, -1, false),
            (48, true, Slt, 7, 1, true),
            (47, true, Slt, 7, 1, false),
            (48, true, Slt, 7, 2, false),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function("check_neighbors", vec![I], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(fid);
            let [entry, head, check, access, bad, latch, exit] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let arg = b.param(0);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let shift = b.const_int(I, 3);
            let limit = b.const_int(I, n);
            let row = b.const_int(I, 8);
            let k = b.const_int(I, threshold);
            let offset = b.const_int(I, i64::unsigned_abs(step) as u128);
            let slot = b.create_slot(48 * 8, 8);
            let base = b.addr_of_slot(slot);
            b.store(base, zero, 8);
            b.jump(head);
            b.switch_to_block(head);
            let (counter, i) = b.phi(I, &[(entry, zero)]);
            let next = b.add(i, one);
            let x = if column {
                b.binop(Opcode::SRem, InstFlags::NONE, i, row)
            } else {
                i
            };
            let take = b.icmp(guard, x, k);
            b.branch(take, check, latch);
            b.switch_to_block(check);
            let neighbor = if step < 0 {
                b.sub(i, offset)
            } else {
                b.add(i, offset)
            };
            let ok = b.icmp(Ult, neighbor, limit);
            b.branch(ok, access, bad);
            b.switch_to_block(bad);
            b.ret(&[limit]);
            b.switch_to_block(access);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, neighbor, shift);
            let addr = b.ptr_offset(base, off);
            b.store(addr, arg, 8);
            b.jump(latch);
            b.switch_to_block(latch);
            b.add_phi_incoming(counter, latch, next);
            let more = b.icmp(Slt, next, limit);
            b.branch(more, head, exit);
            b.switch_to_block(exit);
            let result = b.load(base, I, 8);
            b.ret(&[result]);
            b.finish();
            let before = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &before,
                &FpLoops,
                fid,
                &[InterpValue::i64(27)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(fid).unwrap();
            let br = f.insts[f.blocks[check.index()].last_inst.index()];
            let condition = ValueId::new(f.inst_raw_operands(&br)[0]);
            assert_eq!(
                const_int_of(f, condition) == Some((1, 1)),
                allowed,
                "{n} {guard:?} {threshold} {step}"
            );
        }
    }

    #[test]
    fn bounded_writer_includes_the_longest_path_and_last_offset() {
        const I: TypeId = TypeId::I64;
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (capacity, start, elide) in [
            (16, 0, true),
            (15, 0, false),
            (16, 1, false),
            (17, 1, true),
            (16, u64::MAX as u128, false),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function("writer", vec![I], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(fid);
            let [entry, head, extra, join, write, fail, latch, end] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let flag = b.param(0);
            let zero = b.const_int(TypeId::I32, 0);
            let init = b.const_int(I, start);
            let cap = b.const_int(I, capacity);
            let one = b.const_int(I, 1);
            let step = b.const_int(TypeId::I32, 1);
            let limit = b.const_int(TypeId::I32, 8);
            let slot = b.create_slot(8, 8);
            let base = b.addr_of_slot(slot);
            let extended = b.icmp(ICmpPred::Eq, flag, one);
            b.jump(head);
            b.switch_to_block(head);
            let (counter, i) = b.phi(TypeId::I32, &[(entry, zero)]);
            let (cursor, x) = b.phi(I, &[(entry, init)]);
            b.branch(extended, extra, join);
            b.switch_to_block(extra);
            let y = b.add(x, one);
            b.jump(join);
            b.switch_to_block(join);
            let (_, p) = b.phi(I, &[(head, x), (extra, y)]);
            let ok = b.icmp(ICmpPred::Ult, p, cap);
            b.branch(ok, write, fail);
            b.switch_to_block(fail);
            b.ret(&[one]);
            b.switch_to_block(write);
            b.store(base, p, 8);
            let advance = b.add(p, one);
            b.jump(latch);
            b.switch_to_block(latch);
            let next = b.add(i, step);
            b.add_phi_incoming(counter, latch, next);
            b.add_phi_incoming(cursor, latch, advance);
            let more = b.icmp(ICmpPred::Slt, next, limit);
            b.branch(more, head, end);
            b.switch_to_block(end);
            b.ret(&[advance]);
            b.finish();
            let before = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &before,
                &FpLoops,
                fid,
                &[InterpValue::i64(1)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(fid).unwrap();
            let term = f.insts[f.blocks[join.index()].last_inst.index()];
            let c = ValueId::new(f.inst_raw_operands(&term)[0]);
            assert_eq!(const_int_of(f, c) == Some((1, 1)), elide);
        }
    }
}
