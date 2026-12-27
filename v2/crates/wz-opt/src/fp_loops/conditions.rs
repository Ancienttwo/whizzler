//! Collapse integer sign tests and move independent operands out of
//! floating-point accumulator chains. Both transforms keep bitwise
//! semantics, including signed zero and NaN operand order.
use super::*;
use crate::passes::util::{const_int_of, value_use_counts};

fn fold(f: &mut Function, id: InstId, counts: &mut Option<Vec<u32>>) -> Option<()> {
    use Opcode::*;
    let op = f.insts[id.index()];
    if op.flags != InstFlags::NONE {
        return None;
    }
    let raw = f.inst_raw_operands(&op);
    let (new, aux, words) = match op.op {
        And | Or if f.value_type(op.result)? == TypeId::I1 => {
            let &[x, y] = raw else { return None };
            let (a, b) = (ValueId::new(x), ValueId::new(y));
            let (lhs, zero) = binary_args(f, a, ICmp)?;
            let (rhs, z) = binary_args(f, b, ICmp)?;
            let pred = ICmpPred::from_u16(def(f, a)?.aux)?;
            let ty = f.value_type(lhs)?;
            if !matches!(pred, ICmpPred::Slt | ICmpPred::Sge)
                || def(f, b)?.aux != pred as u16
                || f.value_type(rhs)? != ty
                || !matches!(ty, TypeId::I64 | TypeId::I32)
                || const_int_of(f, zero)?.0 != 0
                || const_int_of(f, z)?.0 != 0
            {
                return None;
            }
            let uses = counts.get_or_insert_with(|| value_use_counts(f));
            if uses[a.index()] != 1 || uses[b.index()] != 1 {
                return None;
            }
            // Negative iff the high bit is set. Nonnegative tests use
            // De Morgan's dual, allowing larger trees to fold bottom-up.
            let combine = if (op.op == And) == (pred == ICmpPred::Slt) {
                And
            } else {
                Or
            };
            let sign = before(f, id, combine, ty, &[lhs.raw(), rhs.raw()], 0);
            (ICmp, pred as u16, [sign.raw(), zero.raw()])
        }
        Select if f.value_type(op.result)? == TypeId::F64 => {
            let &[cond, x, y] = raw else { return None };
            let (a, b) = (ValueId::new(x), ValueId::new(y));
            let (acc, u) = binary_args(f, a, FMul)?;
            let (same, v) = binary_args(f, b, FMul)?;
            if acc != same
                || u == v
                || def(f, acc)?.op != Phi
                || incoming(f, def(f, acc)?, f.inst_links[id.index()].block)? != op.result
            {
                return None;
            }
            let uses = counts.get_or_insert_with(|| value_use_counts(f));
            if uses[a.index()] != 1 || uses[b.index()] != 1 {
                return None;
            }
            let factor = before(f, id, Select, TypeId::F64, &[cond, u.raw(), v.raw()], 0);
            (FMul, 0, [acc.raw(), factor.raw()])
        }
        _ => return None,
    };
    let ops = f.push_operands(&words);
    let i = &mut f.insts[id.index()];
    (i.op, i.aux, i.ops_start, i.ops_len) = (new, aux, ops.0, ops.1);
    Some(())
}

pub(super) fn run(f: &mut Function, blocks: &[BlockId]) -> bool {
    let mut changed = false;
    let mut counts = None;
    for &bb in blocks {
        if f.blocks[bb.index()].cold || f.blocks[bb.index()].region.is_valid() {
            continue;
        }
        let mut id = f.blocks[bb.index()].first_inst;
        while id.is_valid() {
            if matches!(
                f.insts[id.index()].op,
                Opcode::And | Opcode::Or | Opcode::Select
            ) {
                changed |= fold(f, id, &mut counts).is_some();
            }
            id = f.inst_links[id.index()].next;
        }
    }
    changed
}

// Fold (a < 0 && b > 0) || (a > 0 && b < 0) into one exit test.
// Keep strict comparisons: a plain XOR sign test mishandles zero.
pub(super) fn opposite_signs(
    f: &mut Function,
    g: &crate::analysis::CfgInfo,
    lp: &LoopInfo,
) -> Option<()> {
    use super::sparse_store::branch;
    use Opcode::*;
    let h = lp.header;
    let pre = lp.preheader?;
    let (x, zero, l, r) = branch(f, h, ICmpPred::Slt)?;
    let (y, z, hit, next) = branch(f, l, ICmpPred::Sgt)?;
    let (x2, z2, t, miss) = branch(f, r, ICmpPred::Sgt)?;
    let (y2, z3, ok, other) = branch(f, t, ICmpPred::Slt)?;
    if x != x2
        || y != y2
        || z != zero
        || z2 != zero
        || z3 != zero
        || next != r
        || ok != hit
        || other != miss
        || hit == miss
        || f.value_type(x) != Some(TypeId::I64)
        || const_int_of(f, zero)? != (0, 64)
        || ![l, r, t, miss].iter().all(|b| lp.blocks.contains(b))
        || lp.blocks.contains(&hit)
        || g.preds(l) != [h]
        || g.preds(t) != [r]
        || g.preds(r).len() != 2
        || f.block_insts(l).count() != 1
        || f.block_insts(t).count() != 1
        || f.block_insts(r).count() != 2
        || f.insts[f.blocks[r.index()].first_inst.index()].op != ICmp
        || [hit, miss]
            .iter()
            .any(|b| f.insts[f.blocks[b.index()].first_inst.index()].op == Phi)
        || [h, l, r, t, hit, miss]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let cond = |bb: BlockId| {
        ValueId::new(f.inst_raw_operands(&f.insts[f.blocks[bb.index()].last_inst.index()])[0])
    };
    let (neg, positive, gt, negative) = (cond(h), cond(l), cond(r), cond(t));
    if f.inst_links[f.value_meta(gt)?.def as usize].block != r
        || [positive, negative]
            .iter()
            .any(|&v| f.inst_links[f.value_meta(v).unwrap().def as usize].block != pre)
        || value_use_counts(f)[gt.index()] != 1
    {
        return None;
    }
    let term = f.blocks[h.index()].last_inst;
    let right = before(
        f,
        term,
        ICmp,
        TypeId::I1,
        &[x.raw(), zero.raw()],
        ICmpPred::Sgt as u16,
    );
    let a = before(f, term, And, TypeId::I1, &[neg.raw(), positive.raw()], 0);
    let b = before(f, term, And, TypeId::I1, &[right.raw(), negative.raw()], 0);
    let take = before(f, term, Or, TypeId::I1, &[a.raw(), b.raw()], 0);
    let args = f.push_operands(&[take.raw(), hit.raw(), miss.raw()]);
    (
        f.insts[term.index()].ops_start,
        f.insts[term.index()].ops_len,
    ) = args;
    f.recompute_cfg();
    crate::passes::cfg_simplify::prune_dead_blocks_and_eh_pads(f);
    Some(())
}
