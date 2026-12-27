//! Integer minima and maxima on contiguous streams. A vector prefix
//! consumes only proven in-range elements. The original loop always
//! executes at least once, preserving every live-out and error edge.
use super::sparse_store::branch;
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use wz_ir::FunctionBuilder;
const I: TypeId = TypeId::I64;
const V: TypeId = TypeId::V128_I64;
const WIDTH: u128 = 8;

fn external(f: &Function, lp: &LoopInfo, v: ValueId) -> bool {
    f.value_meta(v).is_some_and(|m| {
        m.flags.contains(ValueFlags::IS_PARAM)
            || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
    })
}

fn load_ptr(f: &Function, v: ValueId) -> Option<ValueId> {
    let load = def(f, v)?;
    let &[ptr, 8] = f.inst_raw_operands(&load) else {
        return None;
    };
    (load.op == Opcode::Load
        && load.flags == InstFlags::NONE
        && load.aux == 0
        && f.value_type(v) == Some(I))
    .then_some(ValueId::new(ptr))
}

fn extrema(f: &Function, v: ValueId) -> Option<(ValueId, ValueId, ICmpPred)> {
    let sel = def(f, v)?;
    let &[c, x, y] = f.inst_raw_operands(&sel) else {
        return None;
    };
    let cmp = ValueId::new(c);
    let pred = ICmpPred::from_u16(def(f, cmp)?.aux)?;
    let (a, b) = binary_args(f, cmp, Opcode::ICmp)?;
    (sel.op == Opcode::Select
        && sel.flags == InstFlags::NONE
        && f.value_type(v)? == I
        && [a.raw(), b.raw()] == [x, y]
        && matches!(
            pred,
            ICmpPred::Slt | ICmpPred::Sgt | ICmpPred::Ult | ICmpPred::Ugt
        ))
    .then_some((a, b, pred))
}

fn continue_with(
    f: &mut Function,
    v: ValueId,
    pre: BlockId,
    first: ValueId,
    latch: BlockId,
    next: ValueId,
) {
    let id = f.values[v.index()].def as usize;
    let ops = f.push_operands(&[pre.raw(), first.raw(), latch.raw(), next.raw()]);
    (f.insts[id].ops_start, f.insts[id].ops_len) = ops;
}

fn choose(b: &mut FunctionBuilder<'_>, p: ICmpPred, x: ValueId, y: ValueId) -> ValueId {
    let c = b.icmp(p, x, y);
    b.vec_select(c, x, y, false)
}

// min/max of a[i] + b[end-i] + m*i - c. The affine term is an exact
// wrapping ramp, so the loop needs no vector i64 multiplication.
pub(super) fn opposing(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let &pre = g.preds(h).iter().find(|&&bb| bb != back)?;
    if f.aux_shuffles.len() > u16::MAX as usize - 4
        || lp.blocks.len() != 2
        || h.index() == 0
        || g.preds(h).len() != 2
        || g.preds(back) != [h]
        || lp.blocks.contains(&pre)
        || [h, pre, back]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let (start, end, enter, skip) = branch(f, pre, ICmpPred::Slt)?;
    let (j, bound, ok, fail) = branch(f, h, ICmpPred::Ult)?;
    let (next, stop, again, out) = branch(f, back, ICmpPred::Slt)?;
    let (iv, one) = binary_args(f, next, Add)?;
    let (n, 64) = const_int_of(f, bound)? else {
        return None;
    };
    let (begin, 64) = const_int_of(f, start)? else {
        return None;
    };
    if n > 1 << 60
        || begin >= n
        || enter != h
        || skip != out
        || ok != back
        || lp.blocks.contains(&fail)
        || stop != end
        || again != h
        || lp.blocks.contains(&out)
        || const_int_of(f, one)? != (1, 64)
        || binary_args(f, j, Sub)? != (end, iv)
    {
        return None;
    }
    let mut acc = None;
    let mut counter = false;
    let mut loads = Vec::new();
    for bb in [h, back] {
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.flags != InstFlags::NONE {
                return None;
            }
            match i.op {
                Phi if bb == h && i.ops_len == 4 && i.result == iv => {
                    counter = incoming(f, i, pre)? == start && incoming(f, i, back)? == next
                }
                Phi if bb == h && i.ops_len == 4 && acc.is_none() => acc = Some(i),
                Load => loads.push(i.result),
                Branch | ICmp | Add | Sub | Mul | Shl | PtrOffset | Select | ConstInt
                | ConstZero => (),
                _ => return None,
            }
        }
    }
    let acc = acc?;
    let init = incoming(f, acc, pre)?;
    let result = incoming(f, acc, back)?;
    let (carry, term, pred) = extrema(f, result)?;
    let (sum, c) = binary_args(f, term, Sub)?;
    let (part, y) = binary_args(f, sum, Add)?;
    let (x, scale) = binary_args(f, part, Add)?;
    let (k, m) = binary_args(f, scale, Mul)?;
    let (a, ia) = array_index_8(f, load_ptr(f, x)?)?;
    let (b, ib) = array_index_8(f, load_ptr(f, y)?)?;
    if !counter
        || k != iv
        || carry != acc.result
        || ia != iv
        || ib != j
        || loads != [x, y]
        || ![a, b, m, c, end, bound]
            .into_iter()
            .all(|v| external(f, lp, v))
    {
        return None;
    }
    let [check, setup, group, finish, resume] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, check);
    let mut fb = FunctionBuilder::new(f);
    fb.switch_to_block(check);
    let n = fb.sub(end, start);
    let width = fb.const_int(I, WIDTH);
    let enough = fb.icmp(ICmpPred::Ugt, n, width);
    let safe = fb.icmp(ICmpPred::Ult, n, bound);
    let fast = fb.binop(And, InstFlags::NONE, enough, safe);
    fb.branch(fast, setup, resume);
    fb.switch_to_block(setup);
    let initial = fb.vec_splat(init, V);
    let z = fb.mul(start, m);
    let base = fb.sub(z, c);
    let second = fb.add(base, m);
    let v = fb.vec_splat(base, V);
    let first = fb.vec_insert_lane(v, 1, second);
    let two = fb.add(m, m);
    let stride = fb.vec_splat(two, V);
    let shift = fb.const_int(I, 3);
    fb.jump(group);
    fb.switch_to_block(group);
    let (ii, i) = fb.phi(I, &[(setup, start)]);
    let (rr, offset) = fb.phi(V, &[(setup, first)]);
    let sums: [_; 4] = std::array::from_fn(|_| fb.phi(V, &[(setup, initial)]));
    let other = fb.sub(end, i);
    let ax = fb.binop(Shl, InstFlags::NONE, i, shift);
    let bx = fb.binop(Shl, InstFlags::NONE, other, shift);
    let ap = fb.ptr_offset(a, ax);
    let bp = fb.ptr_offset(b, bx);
    let mut ramp = offset;
    let mut values = [initial; 4];
    for (lane, (id, total)) in sums.into_iter().enumerate() {
        let off = fb.const_int(I, lane as u128 * 16);
        let neg = fb.const_int(I, (-(lane as i64 * 16 + 8)) as u64 as u128);
        let p = fb.ptr_offset(ap, off);
        let q = fb.ptr_offset(bp, neg);
        let x = fb.load(p, V, 8);
        let y = fb.load(q, V, 8);
        let y = fb.vec_shuffle(y, y, &[1, 0]);
        let t = fb.add(x, ramp);
        let val = fb.add(t, y);
        let best = choose(&mut fb, pred, total, val);
        fb.add_phi_incoming(id, group, best);
        values[lane] = best;
        ramp = fb.add(ramp, stride);
    }
    fb.add_phi_incoming(rr, group, ramp);
    let updated = fb.add(i, width);
    fb.add_phi_incoming(ii, group, updated);
    let rem = fb.sub(end, updated);
    let more = fb.icmp(ICmpPred::Ugt, rem, width);
    fb.branch(more, group, finish);
    fb.switch_to_block(finish);
    let lo = choose(&mut fb, pred, values[0], values[1]);
    let hi = choose(&mut fb, pred, values[2], values[3]);
    let best = choose(&mut fb, pred, lo, hi);
    let x = fb.vec_extract_lane(best, 0);
    let y = fb.vec_extract_lane(best, 1);
    let cmp = fb.icmp(pred, x, y);
    let win = fb.select(cmp, x, y);
    fb.jump(resume);
    fb.switch_to_block(resume);
    let (_, cursor) = fb.phi(I, &[(check, start), (finish, updated)]);
    let (_, subtotal) = fb.phi(I, &[(check, init), (finish, win)]);
    fb.jump(h);
    continue_with(f, iv, resume, cursor, back, next);
    continue_with(f, acc.result, resume, subtotal, back, result);
    Some(())
}

// Update one stream in place from another plus a broadcast scalar.
// The backward form reads the same array at a nonpositive displacement.
// The forward form needs either disjoint streams or identical rows.
pub(super) fn update(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let &pre = g.preds(h).iter().find(|&&b| b != back)?;
    let reverse = lp.blocks.len() == 3;
    if !matches!(lp.blocks.len(), 1 | 3)
        || h.index() == 0
        || g.preds(h).len() != 2
        || lp.blocks.contains(&pre)
        || f.blocks[pre.index()].region.is_valid()
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let (next, n, again, out) = branch(f, back, ICmpPred::Slt)?;
    let (iv, one) = binary_args(f, next, Add)?;
    let phi = def(f, iv)?;
    let start = incoming(f, phi, pre)?;
    if phi.op != Phi
        || phi.ops_len != 4
        || again != h
        || lp.blocks.contains(&out)
        || const_int_of(f, one)? != (1, 64)
        || incoming(f, phi, back)? != next
        || const_int_of(f, start)? != (0, 64)
        || f.inst_links[f.value_meta(iv)?.def as usize].block != h
        || !external(f, lp, n)
    {
        return None;
    }
    let mut store = None;
    let mut loads = Vec::new();
    for &bb in &lp.blocks {
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.flags != InstFlags::NONE {
                return None;
            }
            match i.op {
                Phi if i.result == iv => (),
                Load => loads.push(i.result),
                Store if store.is_none() && i.aux == 0 && bb == back => store = Some(i),
                Branch | ICmp | Add | Sub | Shl | PtrOffset | Select | ConstInt | ConstZero => (),
                _ => return None,
            }
        }
    }
    let &[p, val, 8] = f.inst_raw_operands(&store?) else {
        return None;
    };
    let (x, y, pred) = extrema(f, ValueId::new(val))?;
    let (bias, source) = binary_args(f, y, Add)?;
    if load_ptr(f, x)?.raw() != p
        || loads.len() != 3
        || ![x, bias, source].iter().all(|v| loads.contains(v))
    {
        return None;
    }
    let (dst, j) = array_index_8(f, ValueId::new(p))?;
    let (src, k) = array_index_8(f, load_ptr(f, source)?)?;
    let scalar = load_ptr(f, bias)?;
    if ![dst, src, scalar].into_iter().all(|v| external(f, lp, v)) {
        return None;
    }
    let (left, right) = if reverse {
        let (j0, size, mid, fail) = branch(f, h, ICmpPred::Ult)?;
        if !lp.blocks.contains(&mid)
            || mid == h
            || mid == back
            || g.preds(mid) != [h]
            || g.preds(back) != [mid]
        {
            return None;
        }
        let (k0, size2, ok, bad) = branch(f, mid, ICmpPred::Ult)?;
        let (last, counter) = binary_args(f, j, Sub)?;
        let (idx, shift) = binary_args(f, k, Sub)?;
        let (limit, 64) = const_int_of(f, size)? else {
            return None;
        };
        if branch(f, pre, ICmpPred::Slt)? != (start, n, h, out)
            || counter != iv
            || idx != j
            || !(WIDTH + 1..=1 << 52).contains(&limit)
            || const_int_of(f, last)? != (limit - 1, 64)
            || binary_args(f, n, Sub)? != (size, shift)
            || j != j0
            || k != k0
            || size2 != size
            || ok != back
            || dst != src
            || lp.blocks.contains(&fail)
            || lp.blocks.contains(&bad)
            || !external(f, lp, size)
        {
            return None;
        }
        (size, shift)
    } else {
        let (a, b) = binary_args(f, j, Add)?;
        let (c, d) = binary_args(f, k, Add)?;
        if a != iv
            || c != iv
            || !external(f, lp, b)
            || !external(f, lp, d)
            || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
            || !matches!(const_int_of(f, n), Some((32..=0x100000, 64)))
        {
            return None;
        }
        (b, d)
    };
    let [check, enter, group, resume] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, check);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(check);
    let width = b.const_int(I, WIDTH);
    let shift = b.const_int(I, 3);
    let bytes = |b: &mut FunctionBuilder<'_>, v| b.binop(Shl, InstFlags::NONE, v, shift);
    let span = bytes(&mut b, n);
    // Top-byte tags on AArch64 do not distinguish storage. Compare
    // aligned offsets modulo the untagged address space.
    let mask = b.const_int(I, (1 << 56) - 1);
    let distance = |b: &mut FunctionBuilder<'_>, x, y| {
        let delta = b.sub(x, y);
        b.binop(And, InstFlags::NONE, delta, mask)
    };
    let num = b.cast(PtrToInt, scalar, I);
    let (dp, sp, fast) = if reverse {
        // 0 < n = size - displacement <= size proves both subtractions
        // and unsigned bounds checks for the entire descending prefix.
        let ok = b.icmp(ICmpPred::Ule, n, left);
        let enough = b.icmp(ICmpPred::Ugt, n, width);
        let ok = b.binop(And, InstFlags::NONE, ok, enough);
        let dst_i = b.cast(PtrToInt, dst, I);
        let offset = distance(&mut b, num, dst_i);
        let total = bytes(&mut b, left);
        let separate = b.icmp(ICmpPred::Uge, offset, total);
        let safe = b.binop(And, InstFlags::NONE, ok, separate);
        let x = b.sub(left, width);
        let y = b.sub(x, right);
        let a = bytes(&mut b, x);
        let c = bytes(&mut b, y);
        (b.ptr_offset(dst, a), b.ptr_offset(src, c), safe)
    } else {
        let x = bytes(&mut b, left);
        let y = bytes(&mut b, right);
        let dp = b.ptr_offset(dst, x);
        let sp = b.ptr_offset(src, y);
        let a = b.cast(PtrToInt, dp, I);
        let c = b.cast(PtrToInt, sp, I);
        let ac = distance(&mut b, a, c);
        let ca = distance(&mut b, c, a);
        let before = b.icmp(ICmpPred::Uge, ac, span);
        let after = b.icmp(ICmpPred::Uge, ca, span);
        let apart = b.binop(And, InstFlags::NONE, before, after);
        let same = b.icmp(ICmpPred::Eq, ac, start);
        let independent = b.binop(Or, InstFlags::NONE, apart, same);
        // If the scalar is itself an element of the destination, prove
        // that the update at its position leaves it unchanged. Both
        // arrays are unconditionally read in the original fixed loop.
        let pos = distance(&mut b, num, a);
        let separate = b.icmp(ICmpPred::Uge, pos, span);
        let off = b.select(separate, start, pos);
        let at = b.ptr_offset(sp, off);
        let rhs = b.load(at, I, 8);
        let key = b.load(scalar, I, 8);
        let sum = b.add(key, rhs);
        let changes = b.icmp(pred, sum, key);
        let zero = b.const_int(TypeId::I1, 0);
        let no_change = b.icmp(ICmpPred::Eq, changes, zero);
        let stays = b.binop(Or, InstFlags::NONE, separate, no_change);
        (dp, sp, b.binop(And, InstFlags::NONE, independent, stays))
    };
    b.branch(fast, enter, resume);
    b.switch_to_block(enter);
    let val = b.load(scalar, I, 8);
    let spread = b.vec_splat(val, V);
    let stride = b.const_int(I, if reverse { (-64i64) as u64 as u128 } else { 64 });
    b.jump(group);
    b.switch_to_block(group);
    let (px, x) = b.phi(TypeId::PTR, &[(enter, dp)]);
    let (py, y) = b.phi(TypeId::PTR, &[(enter, sp)]);
    let (count, i) = b.phi(I, &[(enter, start)]);
    // A short displacement can make the source of a high pair alias
    // the destination of a low pair. Read high pairs first on descent.
    for pair in 0..WIDTH / 2 {
        let lane = if reverse { WIDTH / 2 - 1 - pair } else { pair };
        let off = b.const_int(I, lane * 16);
        let p = b.ptr_offset(x, off);
        let q = b.ptr_offset(y, off);
        let left = b.load(p, V, 8);
        let right = b.load(q, V, 8);
        let sum = b.add(spread, right);
        let best = choose(&mut b, pred, left, sum);
        b.store(p, best, 8);
    }
    let xx = b.ptr_offset(x, stride);
    let yy = b.ptr_offset(y, stride);
    let cursor = b.add(i, width);
    b.add_phi_incoming(px, group, xx);
    b.add_phi_incoming(py, group, yy);
    b.add_phi_incoming(count, group, cursor);
    let remaining = b.sub(n, cursor);
    let more = b.icmp(ICmpPred::Ugt, remaining, width);
    b.branch(more, group, resume);
    b.switch_to_block(resume);
    let (_, tail) = b.phi(I, &[(check, start), (group, cursor)]);
    b.jump(h);
    continue_with(f, iv, resume, tail, back, next);
    Some(())
}
