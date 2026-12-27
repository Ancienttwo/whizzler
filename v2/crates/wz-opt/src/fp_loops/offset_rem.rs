//! A signed remainder r modulo positive m lies in (−m, m). After adding
//! a constant 0 <= k <= m, at most one subtraction is necessary. Negative
//! dividends stay negative, as required by Rust's truncating remainder.
use super::*;
use crate::passes::util::{const_int_of, insert_const_int_before};

const I: TypeId = TypeId::I64;

fn shifted(
    f: &Function,
    op: Inst,
    bounded: Option<(ValueId, u128)>,
) -> Option<(ValueId, ValueId, u128)> {
    use Opcode::*;
    let &[x, d] = f.inst_raw_operands(&op) else {
        return None;
    };
    if op.op != SRem || op.flags != InstFlags::NONE || f.value_type(op.result)? != I {
        return None;
    }
    let divisor = ValueId::new(d);
    let (m, 64) = const_int_of(f, divisor)? else {
        return None;
    };
    if !(2..=1 << 62).contains(&m) || m.is_power_of_two() {
        return None;
    }
    let mut value = ValueId::new(x);
    let mut k = 0u64;
    // Fold a short chain of wrapping adds/subtracts modulo 2^64.
    for _ in 0..=3 {
        if let Some((iv, limit)) = bounded
            && value == iv
            && limit <= m
            && k as u128 <= m
        {
            return Some((value, divisor, k as u128));
        }
        let i = def(f, value)?;
        if i.flags != InstFlags::NONE {
            return None;
        }
        let &[a, b] = f.inst_raw_operands(&i) else {
            return None;
        };
        let (a, b) = (ValueId::new(a), ValueId::new(b));
        if i.op == SRem && bounded.is_none() {
            return (const_int_of(f, b)? == (m, 64) && k as u128 <= m)
                .then_some((value, divisor, k as u128));
        }
        let (base, c) = if i.op == Add && const_int_of(f, a).is_some() {
            (b, a)
        } else {
            (a, b)
        };
        let (n, 64) = const_int_of(f, c)? else {
            return None;
        };
        k = match i.op {
            Add => k.wrapping_add(n as u64),
            Sub => k.wrapping_sub(n as u64),
            _ => return None,
        };
        value = base;
    }
    None
}

pub(super) fn run(f: &mut Function, blocks: &[BlockId]) -> bool {
    let mut plans = Vec::new();
    for &bb in blocks {
        if f.blocks[bb.index()].cold || f.blocks[bb.index()].region.is_valid() {
            continue;
        }
        for id in f.block_insts(bb) {
            let op = f.insts[id.index()];
            if op.op == Opcode::SRem
                && let Some(args) = shifted(f, op, None)
            {
                plans.push((id, args));
            }
        }
    }
    for &(id, (r, m, k)) in &plans {
        wrap(f, id, r, m, k);
    }
    !plans.is_empty()
}

fn wrap(f: &mut Function, id: InstId, r: ValueId, m: ValueId, k: u128) {
    // Compare r with m-k in parallel with the two candidate sums.

    let threshold = const_int_of(f, m).unwrap().0 - k;
    let t = insert_const_int_before(f, id, I, threshold);
    let offset = insert_const_int_before(f, id, I, k);
    let small = before(
        f,
        id,
        Opcode::ICmp,
        TypeId::I1,
        &[r.raw(), t.raw()],
        ICmpPred::Slt as u16,
    );
    let a = before(f, id, Opcode::Add, I, &[r.raw(), offset.raw()], 0);
    let b = before(f, id, Opcode::Sub, I, &[r.raw(), t.raw()], 0);
    let ops = f.push_operands(&[small.raw(), a.raw(), b.raw()]);
    let inst = &mut f.insts[id.index()];
    inst.op = Opcode::Select;
    inst.aux = 0;
    (inst.ops_start, inst.ops_len) = ops;
}

// A zero-based counted IV is already reduced modulo its trip count.
// This also works for conditional neighbor reads in multi-block loops.
pub(super) fn counted(f: &mut Function, lp: &LoopInfo) -> Option<bool> {
    use Opcode::*;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let pre = lp.preheader?;
    let h = lp.header;
    let (next, limit, again, out) = super::sparse_store::branch(f, back, ICmpPred::Slt)?;
    let (iv, step) = binary_args(f, next, Add)?;
    let (n, 64) = const_int_of(f, limit)? else {
        return None;
    };
    let phi = def(f, iv)?;
    if again != h
        || lp.blocks.contains(&out)
        || !(2..=i64::MAX as u128).contains(&n)
        || phi.op != Phi
        || phi.ops_len != 4
        || phi.flags != InstFlags::NONE
        || f.inst_links[f.value_meta(iv)?.def as usize].block != h
        || const_int_of(f, step)? != (1, 64)
        || incoming(f, phi, back)? != next
        || const_int_of(f, incoming(f, phi, pre)?)? != (0, 64)
    {
        return None;
    }
    let mut plans = Vec::new();
    for &bb in &lp.blocks {
        if f.blocks[bb.index()].cold || f.blocks[bb.index()].region.is_valid() {
            continue;
        }
        for id in f.block_insts(bb) {
            let op = f.insts[id.index()];
            if op.op == SRem
                && let Some((r, m, k)) = shifted(f, op, Some((iv, n)))
            {
                plans.push((id, r, m, k));
            }
        }
    }
    for &(id, r, m, k) in &plans {
        wrap(f, id, r, m, k);
    }
    Some(!plans.is_empty())
}

// For a power-of-two divisor, a signed remainder is out of bounds
// exactly when the dividend is negative and its low bits are nonzero.
// The sign and low bits form a single wrapping AArch64 logical immediate.
// Leave the memory address independent of the sign check and compute
// the negative remainder only on the failing edge.
pub(super) fn indices(f: &mut Function, g: &crate::analysis::CfgInfo) -> bool {
    use crate::passes::util::{replace_use_in_inst, value_use_counts};
    use Opcode::*;
    let mut counts = None;
    let mut changed = false;
    for &bb in g.rpo() {
        if f.blocks[bb.index()].cold || f.blocks[bb.index()].region.is_valid() {
            continue;
        }
        let Some((r, limit, yes, no)) = sparse_store::branch(f, bb, ICmpPred::Ult) else {
            continue;
        };
        let Some((x, d)) = sparse_store::args(f, r, SRem) else {
            continue;
        };
        let Some((m, 64)) = const_int_of(f, d) else {
            continue;
        };
        if d != limit
            || !(2..=1 << 62).contains(&m)
            || !m.is_power_of_two()
            || yes == bb
            || no == bb
            || !f.blocks[no.index()].cold
            || [yes, no].into_iter().any(|b| {
                let block = &f.blocks[b.index()];
                let first = f.insts[block.first_inst.index()].op;
                g.preds(b) != [bb]
                    || b.index() == 0
                    || block.region.is_valid()
                    || first == Phi
                    || first.is_eh_pad()
            })
        {
            continue;
        }
        let term = f.insts[f.blocks[bb.index()].last_inst.index()];
        let condition = ValueId::new(f.inst_raw_operands(&term)[0]);
        let at = InstId::new(f.values[condition.index()].def);
        if f.inst_links[at.index()].block != bb
            || f.inst_links[f.values[r.index()].def as usize].block != bb
        {
            continue;
        }
        let uses = counts.get_or_insert_with(|| value_use_counts(f));
        let mut seen = 1u32;
        let mut sites = [yes, no].map(|b| {
            f.block_insts(b)
                .filter(|id| {
                    let old = seen;
                    for_each_inst_value_use(f, &f.insts[id.index()], |v| seen += u32::from(v == r));
                    old != seen
                })
                .collect::<Vec<_>>()
        });
        // An index can also be the payload of a later scatter. Follow
        // only single-entry success edges, stopping before a merge.
        let mut cursor = yes;
        for _ in 0..6 {
            if uses.get(r.index()) == Some(&seen) {
                break;
            }
            let mut edges = g
                .succs(cursor)
                .iter()
                .copied()
                .filter(|id| !f.blocks[id.index()].cold);
            let Some(next) = edges.next() else {
                break;
            };
            if edges.next().is_some()
                || next == bb
                || next.index() == 0
                || g.preds(next) != [cursor]
                || f.blocks[next.index()].region.is_valid()
            {
                break;
            }
            cursor = next;
            for id in f.block_insts(cursor) {
                let old = seen;
                for_each_inst_value_use(f, &f.insts[id.index()], |v| seen += u32::from(v == r));
                if old != seen {
                    sites[0].push(id);
                }
            }
        }
        if sites[0].is_empty() || uses.get(r.index()) != Some(&seen) {
            continue;
        }
        let sign = 1u128 << 63;
        let top = insert_const_int_before(f, at, I, sign);
        let mask = insert_const_int_before(f, at, I, sign | (m - 1));
        let low = insert_const_int_before(f, at, I, m - 1);
        let bits = before(f, at, And, I, &[x.raw(), mask.raw()], 0);
        let index = before(f, at, And, I, &[x.raw(), low.raw()], 0);
        let operands = f.push_operands(&[bits.raw(), top.raw()]);
        let check = &mut f.insts[at.index()];
        (check.ops_start, check.ops_len) = operands;
        check.aux = ICmpPred::Ule as u16;
        for &id in &sites[0] {
            replace_use_in_inst(f, id, r, index);
        }
        if !sites[1].is_empty() {
            let first = f.blocks[no.index()].first_inst;
            let negative = before(f, first, Sub, I, &[index.raw(), d.raw()], 0);
            for &id in &sites[1] {
                replace_use_in_inst(f, id, r, negative);
            }
        }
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
    fn shifts_of_signed_remainders_preserve_negative_dividends() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (m, k, optimized) in [
            (7i64, 1i64, true),
            (37, 0, true),
            (101, 101, true),
            (25, 26, false),
            (19, -1, false),
            ((1 << 62) - 1, 45, true),
            ((1 << 62) + 1, 17, false),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("shift", vec![I], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let entry = b.create_block();
            b.switch_to_block(entry);
            let arg = b.param(0);
            let divisor = b.const_int(I, m as u128);
            let sub = b.const_int(I, (m - k) as u128);
            let r = b.binop(Opcode::SRem, InstFlags::NONE, arg, divisor);
            let sum = b.add(r, divisor);
            let offset = b.binop(Opcode::Sub, InstFlags::NONE, sum, sub);
            let result = b.binop(Opcode::SRem, InstFlags::NONE, offset, divisor);
            b.ret(&[result]);
            b.finish();
            let before = mb.finish();
            let mut after = before.clone();
            assert_eq!(
                run(after.defined_func_mut(id).unwrap(), &[entry]),
                optimized
            );
            verify_module(&after).unwrap();
            for n in [
                i64::MIN,
                -m - 1,
                -m,
                1 - m,
                -1,
                0,
                1,
                m - 1,
                m,
                m + 1,
                i64::MAX,
            ] {
                diff_check_module(
                    &before,
                    &after,
                    id,
                    &[InterpValue::i64(n)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn negative_multiples_pass_the_unsigned_index_guard() {
        use crate::analysis::CfgInfo;
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (m, other) in [
            (2i64, false),
            (16, true),
            (16, false),
            (1 << 62, false),
            (33, false),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("index", vec![I], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let [entry, pass, fail] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let d = b.const_int(I, m as u128);
            let r = b.binop(Opcode::SRem, InstFlags::NONE, b.param(0), d);
            let tag = if other { b.add(r, d) } else { d };
            let ok = b.icmp(ICmpPred::Ult, r, d);
            b.branch(ok, pass, fail);
            b.switch_to_block(pass);
            let val = b.add(r, tag);
            b.ret(&[val]);
            b.switch_to_block(fail);
            b.ret(&[r]);
            b.finish();
            let mut old = mb.finish();
            old.defined_func_mut(id).unwrap().blocks[fail.index()].cold = true;
            let mut new = old.clone();
            let f = new.defined_func_mut(id).unwrap();
            let g = CfgInfo::compute(f);
            assert_eq!(indices(f, &g), !other && m != 33);
            verify_module(&new).unwrap();
            for x in [
                i64::MIN,
                i64::MIN + 1,
                -m - 1,
                -m,
                -m + 1,
                -1,
                0,
                1,
                m - 1,
                m,
                m + 1,
                i64::MAX,
            ] {
                diff_check_module(
                    &old,
                    &new,
                    id,
                    &[InterpValue::i64(x)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
