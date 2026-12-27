//! Prove unsigned bounds on a descending traversal. Starting below a
//! signed limit, each step takes a scaled index plus one of two offsets.
//! The larger offset is available only on the smaller-index edge.
//! Reason in u128 and prove every intermediate fits before using the
//! signed latch comparison to close the induction.
use super::sparse_store::{args, branch};
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{
    batch_unlink_insts_clean, const_int_of, insert_const_int_before, replace_use_in_inst,
};

const I: TypeId = TypeId::I64;

fn number(f: &Function, v: ValueId) -> Option<u128> {
    let (n, 64) = const_int_of(f, v)? else {
        return None;
    };
    (n <= i64::MAX as u128).then_some(n)
}

fn owner(f: &Function, v: ValueId) -> Option<BlockId> {
    def(f, v)?;
    Some(f.inst_links[f.value_meta(v)?.def as usize].block)
}

fn safe(f: &Function, bb: BlockId, bounds: &[(ValueId, u128)]) -> Option<()> {
    let (idx, size, ..) = branch(f, bb, ICmpPred::Ult)?;
    let (_, max) = bounds.iter().find(|&&(v, _)| v == idx)?;
    (number(f, size)? > *max).then_some(())
}

pub(super) fn run(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let (left, cut, yes, no) = branch(f, h, ICmpPred::Slt)?;
    let (next, limit, again, exit) = branch(f, back, ICmpPred::Slt)?;
    let (scaled, a) = args(f, left, Add)?;
    let (iv, shift) = args(f, scaled, Shl)?;
    let phi = def(f, iv)?;
    let merge = def(f, next)?;
    if again != h
        || g.preds(h).len() != 2
        || h.index() == 0
        || lp.blocks.contains(&exit)
        || phi.op != Phi
        || phi.ops_len != 4
        || owner(f, iv)? != h
        || incoming(f, phi, back)? != next
        || merge.op != Phi
        || merge.ops_len != 4
        || incoming(f, merge, no)? != left
        || g.preds(yes) != [h]
        || g.preds(no) != [h]
        || !lp.blocks.contains(&yes)
        || !lp.blocks.contains(&no)
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let pre = lp.preheader?;
    let join = owner(f, next)?;
    if !lp.blocks.contains(&join) || g.preds(join).len() != 2 {
        return None;
    }
    let &take = g.preds(join).iter().find(|&&b| b != no)?;
    let choice = incoming(f, merge, take)?;
    let sel = def(f, choice)?;
    if sel.op != Select || sel.flags != InstFlags::NONE {
        return None;
    }
    let &[pred, r, l] = f.inst_raw_operands(&sel) else {
        return None;
    };
    let right = ValueId::new(r);
    let (same, b) = args(f, right, Add)?;
    if l != left.raw() || same != scaled || owner(f, right)? != yes || owner(f, choice)? != take {
        return None;
    }
    let (n, k, a, b, c) = (
        number(f, limit)?,
        number(f, shift)?,
        number(f, a)?,
        number(f, b)?,
        number(f, cut)?,
    );
    if n == 0 || c == 0 || k > 8 || a >= b || number(f, incoming(f, phi, pre)?)? >= n {
        return None;
    }
    let high = (n - 1) << k;
    if high + b > i64::MAX as u128 {
        return None;
    }
    let low_max = high + a;
    let high_max = low_max.min(c - 1) + (b - a);
    let largest = low_max.max(high_max);
    let ranges = [
        (iv, n - 1),
        (left, low_max),
        (right, high_max),
        (next, largest),
    ];
    let mut checks = lp
        .blocks
        .iter()
        .copied()
        .filter(|&bb| safe(f, bb, &ranges).is_some())
        .collect::<Vec<_>>();
    if checks.is_empty() {
        return None;
    }
    // Also cover a common exit that merges the current and next indices.
    if g.succs(exit).len() == 1 && f.insts[f.blocks[exit.index()].last_inst.index()].op == Jump {
        let out = g.succs(exit)[0];
        if let Some((v, _, _, _)) = branch(f, out, ICmpPred::Ult)
            && let Some(p) = def(f, v)
            && p.op == Phi
            && owner(f, v) == Some(out)
            && p.ops_len == 4
            && g.preds(out).len() == 2
            && g.preds(out)
                .iter()
                .all(|&bb| incoming(f, p, bb).is_some_and(|x| x == iv || x == next))
            && safe(f, out, &[(v, largest.max(n - 1))]).is_some()
        {
            checks.push(out);
        }
    }
    if checks.contains(&join) {
        let path = Path {
            yes,
            no,
            take,
            join,
            left,
            right,
            next,
            pred: ValueId::new(pred),
        };
        path.forward(f, g, lp);
    }
    for bb in checks {
        let pos = f.blocks[bb.index()].last_inst;
        let cond = ValueId::new(f.inst_raw_operands(&f.insts[pos.index()])[0]);
        let t = insert_const_int_before(f, pos, TypeId::I1, 1);
        replace_use_in_inst(f, pos, cond, t);
    }
    Some(())
}

struct Path {
    yes: BlockId,
    no: BlockId,
    take: BlockId,
    join: BlockId,
    left: ValueId,
    right: ValueId,
    next: ValueId,
    pred: ValueId,
}
fn load(f: &Function, v: ValueId, idx: ValueId) -> Option<ValueId> {
    let i = def(f, v)?;
    if i.op != Opcode::Load || i.flags != InstFlags::NONE || f.value_type(v)? != I {
        return None;
    }
    let &[p, 8] = f.inst_raw_operands(&i) else {
        return None;
    };
    let (base, x, 3) = fields::parts(f, def(f, ValueId::new(p))?)? else {
        return None;
    };
    (x == idx).then_some(base)
}
impl Path {
    // Replace a second read of the selected element with a select of
    // the values already compared. On the other edge there is no earlier
    // read: move the original one there, only past a proven guard.
    fn forward(&self, f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
        use Opcode::*;
        let Self {
            yes,
            no,
            take,
            join,
            left,
            right,
            next,
            pred,
        } = *self;
        let (r, l) = args(f, pred, ICmp)?;
        let base = load(f, r, right)?;
        let mid = owner(f, r)?;
        let (idx, _, body, _) = branch(f, join, ICmpPred::Ult)?;
        if idx != next
            || load(f, l, left)? != base
            || owner(f, l)? != take
            || g.preds(mid) != [yes]
            || g.preds(take) != [mid]
            || g.preds(body) != [join]
            || !lp.blocks.contains(&body)
            || owner(f, base).is_some_and(|b| lp.blocks.contains(&b))
            || [take, no]
                .iter()
                .any(|&b| f.insts[f.blocks[b.index()].last_inst.index()].op != Jump)
        {
            return None;
        }
        let id = f
            .block_insts(body)
            .find(|id| f.insts[id.index()].op == Load)?;
        let old = f.insts[id.index()].result;
        if load(f, old, next)? != base {
            return None;
        }
        // No intervening writers, atomics, or other effects. The early
        // edge must not acquire a load ahead of a potential side exit.
        for bb in [mid, take, join, body] {
            for at in f.block_insts(bb) {
                if at == id {
                    break;
                }
                let i = f.insts[at.index()];
                if i.flags != InstFlags::NONE
                    || !(matches!(
                        i.op,
                        Phi | Shl | PtrOffset | Select | ICmp | Branch | Jump | ConstInt
                    ) || (i.op == Load && (i.result == l || i.result == r)))
                {
                    return None;
                }
            }
        }
        let pos = f.blocks[no.index()].last_inst;
        let k = insert_const_int_before(f, pos, I, 3);
        let shift = before(f, pos, Shl, I, &[left.raw(), k.raw()], 0);
        let ptr = before(
            f,
            pos,
            PtrOffset,
            TypeId::PTR,
            &[base.raw(), shift.raw()],
            0,
        );
        let single = before(f, pos, Load, I, &[ptr.raw(), 8], 0);
        let pair = before(
            f,
            f.blocks[take.index()].last_inst,
            Select,
            I,
            &[pred.raw(), r.raw(), l.raw()],
            0,
        );
        let chosen = before(
            f,
            f.blocks[join.index()].first_inst,
            Phi,
            I,
            &[no.raw(), single.raw(), take.raw(), pair.raw()],
            0,
        );
        batch_replace_uses(f, &[(old, chosen)].into_iter().collect());
        batch_unlink_insts_clean(f, &[id]);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn bounded_selection_retains_failing_checks_and_intervening_writes() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (cap, cut, limit, write, remaining) in [
            (16, 15, 8, false, 0),
            (16, 15, 8, true, 1),
            (15, 15, 8, false, 1),
            (16, 16, 8, false, 1),
            (16, 15, 1 << 62, false, 1),
        ] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("walk", vec![I], vec![I], CallingConv::Rust);
            let mut b = m.build_function(id);
            let [pre, h, yes, no, mid, take, join, body, back, out, bad] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let seed = b.param(0);
            let slot = b.create_slot(16 * 8, 8);
            let base = b.addr_of_slot(slot);
            let [zero, one, two, three, bound, end, stop] =
                [0, 1, 2, 3, cap, limit, cut].map(|c| b.const_int(I, c));
            for k in 0..16 {
                let bytes = b.const_int(I, k * 8);
                let addr = b.ptr_offset(base, bytes);
                let a = b.const_int(I, (k * 19 + 11) % 23);
                let x = b.binop(Opcode::Xor, InstFlags::NONE, seed, a);
                b.store(addr, x, 8);
            }
            b.jump(h);
            b.switch_to_block(h);
            let (index, i) = b.phi(I, &[(pre, zero)]);
            let first = b.binop(Opcode::Shl, InstFlags::NONE, i, one);
            let left = b.add(first, one);
            let both = b.icmp(ICmpPred::Slt, left, stop);
            b.branch(both, yes, no);
            b.switch_to_block(no);
            b.jump(join);
            b.switch_to_block(yes);
            let right = b.add(first, two);
            let ok = b.icmp(ICmpPred::Ult, right, bound);
            b.branch(ok, mid, bad);
            b.switch_to_block(mid);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, right, three);
            let a = b.ptr_offset(base, off);
            let r = b.load(a, I, 8);
            let ok = b.icmp(ICmpPred::Ult, left, bound);
            b.branch(ok, take, bad);
            b.switch_to_block(take);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, left, three);
            let p = b.ptr_offset(base, off);
            let l = b.load(p, I, 8);
            let better = b.icmp(ICmpPred::Slt, r, l);
            let chosen = b.select(better, right, left);
            if write {
                b.store(p, seed, 8);
            }
            b.jump(join);
            b.switch_to_block(join);
            let (_, next) = b.phi(I, &[(take, chosen), (no, left)]);
            let ok = b.icmp(ICmpPred::Ult, next, bound);
            b.branch(ok, body, bad);
            b.switch_to_block(body);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, next, three);
            let addr = b.ptr_offset(base, off);
            let result = b.load(addr, I, 8);
            b.jump(back);
            b.switch_to_block(back);
            let more = b.icmp(ICmpPred::Slt, next, end);
            b.add_phi_incoming(index, back, next);
            b.branch(more, h, out);
            b.switch_to_block(out);
            b.ret(&[result]);
            b.switch_to_block(bad);
            b.ret(&[bound]);
            b.finish();
            let orig = m.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &orig,
                &FpLoops,
                id,
                &[InterpValue::i64(11)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(id).unwrap();
            assert_eq!(
                f.block_insts(body)
                    .filter(|at| f.insts[at.index()].op == Opcode::Load)
                    .count(),
                remaining
            );
            for v in [-1, 0, 1, 2, 6, 13, 20, 31, i64::MIN, i64::MAX] {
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
}
