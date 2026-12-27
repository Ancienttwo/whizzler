//! Evaluate a run of equal-length sliding dot products in parallel.
//! Each SIMD lane computes one output, in strict left-to-right order.
//! Retain the growing prefix and at least one final row on the original
//! path. No loads or stores cross the alias check.
use super::*;
const WIDTH: u128 = 8;

pub(in super::super) fn run(f: &mut Function, g: &CfgInfo, outer: &LoopInfo) -> Option<()> {
    use Opcode::*;
    let h = outer.header;
    let pre = outer.preheader?;
    let &[tail] = outer.latches.as_slice() else {
        return None;
    };
    let (i, zero, n, exit) = counter(f, h, pre, tail)?;
    let next = incoming(f, def(f, i)?, tail)?;
    let (start, cap, col, empty) = branch(f, h, ICmpPred::Slt)?;
    let (index, bound, body, fail) = branch(f, col, ICmpPred::Ult)?;
    if h == tail
        || col == body
        || [col, body]
            .iter()
            .any(|&b| b == h || b == tail || !outer.blocks.contains(&b))
        || g.preds(h).len() != 2
        || g.preds(col).len() != 2
        || g.preds(body) != [col]
        || g.preds(tail).len() != 2
        || outer.blocks.contains(&exit)
        || outer.blocks.contains(&fail)
        || start != zero
        || empty != tail
        || const_int_of(f, bound)? != (n, 64)
        || outer
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let (row, j) = args(f, index, Sub)?;
    let (updated, limit, again, out) = branch(f, body, ICmpPred::Slt)?;
    let (iv, unit) = args(f, updated, Add)?;
    if row != i
        || j != iv
        || limit != cap
        || again != col
        || out != tail
        || const_int_of(f, unit)? != (1, 64)
    {
        return None;
    }
    let top = def(f, cap)?;
    let &[c, x, y] = f.inst_raw_operands(&top) else {
        return None;
    };
    let c = ValueId::new(c);
    let (a, b) = args(f, c, ICmp)?;
    if top.op != Select
        || def(f, c)?.aux != ICmpPred::Slt as u16
        || [a.raw(), b.raw()] != [x, y]
        || ![a, b].contains(&next)
    {
        return None;
    }
    let (taps, 64) = const_int_of(f, if a == next { b } else { a })? else {
        return None;
    };
    if !(4..=512).contains(&taps) || n < taps + WIDTH * 4 {
        return None;
    }
    let mut acc = None;
    let mut slot = None;
    let mut write = None;
    let mut reads = Vec::new();
    for &bb in &outer.blocks {
        for id in f.block_insts(bb) {
            let op = f.insts[id.index()];
            if op.flags != InstFlags::NONE {
                return None;
            }
            match op.op {
                Phi if bb == h && op.result == i => (),
                Phi if bb == col
                    && op.result == j
                    && op.ops_len == 4
                    && incoming(f, op, h)? == zero
                    && incoming(f, op, body)? == updated => {}
                Phi if bb == col && acc.is_none() => acc = Some(op),
                Phi if bb == tail && slot.is_none() => slot = Some(op),
                Load if op.aux == 0 => reads.push(op.result),
                Store if bb == tail && op.aux == 0 && write.is_none() => write = Some(op),
                Add | Sub | Shl | PtrOffset | ICmp | Select | FMul | FAdd | Branch | ConstInt
                | ConstZero => (),
                _ => return None,
            }
        }
    }
    let (acc, slot) = (acc?, slot?);
    let seed = incoming(f, acc, h)?;
    let sum = incoming(f, acc, body)?;
    let (prev, prod) = args(f, sum, FAdd)?;
    let (weight, sample) = args(f, prod, FMul)?;
    let (weights, t) = load(f, weight)?;
    let (input, k) = load(f, sample)?;
    let &[p, v, 8] = f.inst_raw_operands(&write?) else {
        return None;
    };
    let (dest, r) = array(f, ValueId::new(p))?;
    let external = |v| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || !outer.blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    if t != j
        || k != index
        || r != i
        || v != slot.result.raw()
        || incoming(f, slot, body)? != sum
        || prev != acc.result
        || reads.len() != 2
        || !reads.contains(&weight)
        || !reads.contains(&sample)
        || weight == sample
        || ![seed, weights, input, dest].into_iter().all(external)
        || def(f, j)?.op != Phi
        || f.inst_links[f.value_meta(j)?.def as usize].block != col
    {
        return None;
    }
    let [check, guard, rows, dots, store, resume] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, tail, h, check);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(check);
    let width = b.const_int(I, taps);
    let ready = b.icmp(ICmpPred::Eq, next, width);
    b.branch(ready, guard, resume);
    b.switch_to_block(guard);
    let dst = b.cast(PtrToInt, dest, I);
    let mask = b.const_int(I, (1 << 56) - 1);
    let [matrix, coefficients] = [(input, n), (weights, taps)].map(|(ptr, len)| {
        let src = b.cast(PtrToInt, ptr, I);
        let last = b.const_int(I, len * 8 - 1);
        let span = b.const_int(I, (len + n) * 8 - 1);
        let gap = b.sub(src, dst);
        let gap = b.add(gap, last);
        let delta = b.binop(And, InstFlags::NONE, gap, mask);
        b.icmp(ICmpPred::Uge, delta, span)
    });
    let ok = b.binop(And, InstFlags::NONE, matrix, coefficients);
    let init = b.vec_splat(seed, V);
    let step = b.const_int(I, WIDTH);
    let one = b.const_int(I, 1);
    let scale = b.const_int(I, 3);
    let first = b.const_int(I, 0);
    b.branch(ok, rows, resume);
    b.switch_to_block(rows);
    let (cursor, pos) = b.phi(I, &[(guard, next)]);
    b.jump(dots);
    b.switch_to_block(dots);
    let (count, s) = b.phi(I, &[(rows, first)]);
    let sums: [_; 4] = std::array::from_fn(|_| b.phi(V, &[(rows, init)]));
    let offset = b.binop(Shl, InstFlags::NONE, s, scale);
    let tap = b.ptr_offset(weights, offset);
    let factor = b.load(tap, F, 8);
    let wide = b.vec_splat(factor, V);
    let ix = b.sub(pos, s);
    let off = b.binop(Shl, InstFlags::NONE, ix, scale);
    let base = b.ptr_offset(input, off);
    let lanes: [_; 4] = std::array::from_fn(|lane| {
        let offset = b.const_int(I, 16 * lane as u128);
        let src = b.ptr_offset(base, offset);
        let vals = b.load(src, V, 8);
        let mul = b.binop(FMul, InstFlags::NONE, wide, vals);
        let total = b.binop(FAdd, InstFlags::NONE, sums[lane].1, mul);
        b.add_phi_incoming(sums[lane].0, dots, total);
        total
    });
    let s1 = b.add(s, one);
    b.add_phi_incoming(count, dots, s1);
    let more = b.icmp(ICmpPred::Ult, s1, width);
    b.branch(more, dots, store);
    b.switch_to_block(store);
    let off = b.binop(Shl, InstFlags::NONE, pos, scale);
    let output = b.ptr_offset(dest, off);
    for (lane, result) in lanes.into_iter().enumerate() {
        let bytes = b.const_int(I, 16 * lane as u128);
        let p = b.ptr_offset(output, bytes);
        b.store(p, result, 8);
    }
    let pos1 = b.add(pos, step);
    b.add_phi_incoming(cursor, store, pos1);
    let end = b.const_int(I, n - WIDTH);
    let again = b.icmp(ICmpPred::Ult, pos1, end);
    b.branch(again, rows, resume);
    b.switch_to_block(resume);
    let (_, restart) = b.phi(I, &[(check, next), (guard, next), (store, pos1)]);
    b.jump(h);
    let args = f.push_operands(&[pre.raw(), zero.raw(), resume.raw(), restart.raw()]);
    let phi = &mut f.insts[f.values[i.index()].def as usize];
    (phi.ops_start, phi.ops_len) = args;
    Some(())
}
