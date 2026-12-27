//! Enumerate the selected bits of an invariant word in ascending order.
//! The body may have effects or early exits. Only the empty, side-effect
//! free skip edge can be bypassed. No final counter may escape the loop.
use super::sparse_store::branch;
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, insert_const_int_before, replace_use_in_inst};

pub(super) fn run(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    let pre = lp.preheader?;
    let &[tail] = lp.latches.as_slice() else {
        return None;
    };
    let (next, end, again, exit) = branch(f, tail, ICmpPred::Slt)?;
    let (iv, unit) = binary_args(f, next, Add)?;
    let phi = def(f, iv)?;
    let first = f.blocks[h.index()].first_inst;
    let prep = f.blocks[pre.index()].last_inst;
    if again != h
        || h == tail
        || lp.blocks.contains(&exit)
        || g.preds(h).len() != 2
        || f.insts[prep.index()].op != Jump
        || phi.op != Phi
        || phi.ops_len != 4
        || f.insts[first.index()].result != iv
        || incoming(f, phi, tail)? != next
        || const_int_of(f, unit)? != (1, 64)
        || f.blocks[pre.index()].region.is_valid()
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let (start, 64) = const_int_of(f, incoming(f, phi, pre)?)? else {
        return None;
    };
    let (limit, 64) = const_int_of(f, end)? else {
        return None;
    };
    let (test, zero, yes, no) = branch(f, h, ICmpPred::Eq)?;
    let (lhs, rhs) = binary_args(f, test, And)?;
    let (word, bit) = if def(f, rhs).is_some_and(|op| op.op == Shl) {
        (lhs, rhs)
    } else {
        (rhs, lhs)
    };
    let (one, shift) = binary_args(f, bit, Shl)?;
    let ty = f.value_type(word)?;
    let width = ty.int_bits()? as u128;
    if !matches!(ty, TypeId::I32 | TypeId::I64)
        || const_int_of(f, one)?.0 != 1
        || const_int_of(f, zero)?.0 != 0
        || limit > width
        || start >= limit
        || limit - start < 5
    {
        return None;
    }
    let amount = if ty == TypeId::I32 {
        let trunc = def(f, shift)?;
        let &[v] = f.inst_raw_operands(&trunc) else {
            return None;
        };
        if trunc.op != Trunc {
            return None;
        }
        ValueId::new(v)
    } else {
        shift
    };
    if amount != iv {
        let (cursor, mask) = binary_args(f, amount, And)?;
        if cursor != iv || const_int_of(f, mask)? != (width - 1, 64) {
            return None;
        }
    }
    let m = f.value_meta(word)?;
    if !m.flags.contains(ValueFlags::IS_PARAM)
        && lp.blocks.contains(&f.inst_links[m.def as usize].block)
    {
        return None;
    }
    let skips = |bb: BlockId| {
        let block = &f.blocks[bb.index()];
        let jump = f.insts[block.last_inst.index()];
        bb == tail
            || (block.first_inst == block.last_inst
                && jump.op == Jump
                && f.inst_raw_operands(&jump) == [tail.raw()])
    };
    let free = skips(no);
    if free == skips(yes) || !lp.blocks.contains(&yes) || !lp.blocks.contains(&no) {
        return None;
    }
    // There must be no other carried state and the skipped path must
    // not touch memory, trap, or affect the exit value.
    for bb in [h, tail] {
        for id in f.block_insts(bb) {
            let op = f.insts[id.index()];
            if id != first
                && (op.flags != InstFlags::NONE
                    || !matches!(
                        op.op,
                        Add | And | ICmp | Shl | Trunc | ConstInt | ConstZero | Branch
                    ))
            {
                return None;
            }
        }
    }
    for (inst, link) in f.insts.iter().zip(&f.inst_links) {
        if !link.block.is_valid() || lp.blocks.contains(&link.block) {
            continue;
        }
        let mut live = false;
        for_each_inst_value_use(f, inst, |v| {
            if let Some(m) = f.value_meta(v)
                && !m.flags.contains(ValueFlags::IS_PARAM)
                && [h, tail].contains(&f.inst_links[m.def as usize].block)
            {
                live = true;
            }
        });
        if live {
            return None;
        }
    }
    let mask = insert_const_int_before(f, prep, ty, (1u128 << limit) - (1u128 << start));
    let enabled = before(f, prep, And, ty, &[word.raw(), mask.raw()], 0);
    let init = if free {
        before(f, prep, Xor, ty, &[enabled.raw(), mask.raw()], 0)
    } else {
        enabled
    };
    let zero = insert_const_int_before(f, prep, ty, 0);
    let one = insert_const_int_before(f, prep, ty, 1);
    let bits = before(f, first, Phi, ty, &[pre.raw(), init.raw()], 0);
    let (code, value) = if ty == TypeId::I32 {
        (ZExt, before(f, first, Ctz, ty, &[bits.raw()], 0))
    } else {
        (Ctz, bits)
    };
    let ops = f.push_operands(&[value.raw()]);
    let op = &mut f.insts[first.index()];
    (op.op, op.aux, op.ops_start, op.ops_len) = (code, 0, ops.0, ops.1);
    let dec = before(f, first, Sub, ty, &[bits.raw(), one.raw()], 0);
    let rest = before(f, first, And, ty, &[bits.raw(), dec.raw()], 0);
    add_edge(f, bits, tail, rest);
    for (bb, x, pred) in [
        (h, bits, if free { ICmpPred::Ne } else { ICmpPred::Eq }),
        (tail, rest, ICmpPred::Ne),
    ] {
        let term = f.blocks[bb.index()].last_inst;
        let old = ValueId::new(f.inst_raw_operands(&f.insts[term.index()])[0]);
        let cond = before(
            f,
            term,
            ICmp,
            TypeId::I1,
            &[x.raw(), zero.raw()],
            pred as u16,
        );
        replace_use_in_inst(f, term, old, cond);
    }
    Some(())
}
