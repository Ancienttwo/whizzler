//! A guarded stencil is a chain of conditional neighbor reads merged
//! into a running value. Group iterations only where every tap is active.
//! Leave borders, partial groups, overlap, and the last iteration scalar.
use super::sparse_store::branch;
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use wz_ir::FunctionBuilder;

const I: TypeId = TypeId::I64;
const V: TypeId = TypeId::V128_I64;
const WIDTH: u128 = 4;

fn read(f: &Function, v: ValueId) -> Option<(ValueId, ValueId)> {
    let op = def(f, v)?;
    let &[p, 8] = f.inst_raw_operands(&op) else {
        return None;
    };
    if op.op != Opcode::Load || op.aux != 0 || f.value_type(v)? != I {
        return None;
    }
    array_index_8(f, ValueId::new(p))
}

fn constant(f: &Function, v: ValueId) -> Option<u128> {
    let (k, 64) = const_int_of(f, v)? else {
        return None;
    };
    (k <= i64::MAX as u128).then_some(k)
}

fn condition(f: &Function, bb: BlockId) -> Option<(ICmpPred, ValueId, ValueId, BlockId, BlockId)> {
    let term = f.insts[f.blocks[bb.index()].last_inst.index()];
    let &[cond, _, _] = f.inst_raw_operands(&term) else {
        return None;
    };
    if term.op != Opcode::Branch {
        return None;
    }
    let pred = ICmpPred::from_u16(def(f, ValueId::new(cond))?.aux)?;
    let (x, y, t, n) = branch(f, bb, pred)?;
    Some((pred, x, y, t, n))
}

struct Window {
    lo: u128,
    hi: u128,
}
impl Window {
    fn intersect(&mut self, p: ICmpPred, k: u128) -> Option<()> {
        match p {
            ICmpPred::Sge => self.lo = self.lo.max(k),
            ICmpPred::Sgt => self.lo = self.lo.max(k + 1),
            ICmpPred::Slt => self.hi = self.hi.min(k),
            ICmpPred::Sle => self.hi = self.hi.min(k + 1),
            _ => return None,
        }
        (self.lo + WIDTH <= self.hi).then_some(())
    }
    fn contains(&self, b: &mut FunctionBuilder<'_>, index: ValueId) -> ValueId {
        let lower = b.const_int(I, self.lo);
        let pos = b.sub(index, lower);
        let count = b.const_int(I, self.hi - self.lo - WIDTH + 1);
        b.icmp(ICmpPred::Ult, pos, count)
    }
}

pub(super) fn run(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    let pre = lp.preheader?;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let (next, end, again, out) = branch(f, back, ICmpPred::Slt)?;
    let (iv, one) = binary_args(f, next, Add)?;
    let n = constant(f, end)?;
    let phi = def(f, iv)?;
    if !(64..=1 << 28).contains(&n)
        || again != h
        || lp.blocks.contains(&out)
        || g.preds(h).len() != 2
        || f.blocks[pre.index()].region.is_valid()
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
        || constant(f, one)? != 1
        || phi.op != Phi
        || phi.ops_len != 4
        || incoming(f, phi, back)? != next
        || f.inst_links[f.value_meta(iv)?.def as usize].block != h
    {
        return None;
    }
    let zero = incoming(f, phi, pre)?;
    if constant(f, zero)? != 0 {
        return None;
    }
    let mut store = None;
    let mut loads = 0;
    let mut merges = 0;
    for &bb in &lp.blocks {
        if f.blocks[bb.index()].region.is_valid() || f.blocks[bb.index()].cold {
            return None;
        }
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.flags != InstFlags::NONE {
                return None;
            }
            match i.op {
                Phi if bb == h && i.result == iv => (),
                Phi if bb != h => merges += 1,
                Load => loads += 1,
                Store if bb == back && i.aux == 0 && store.is_none() => {
                    let &[ptr, v, 8] = f.inst_raw_operands(&i) else {
                        return None;
                    };
                    store = Some((ValueId::new(ptr), ValueId::new(v)));
                }
                SRem if constant(f, binary_args(f, i.result, SRem)?.1)? > 0 => (),
                Add | Sub | Shl | ICmp | Jump | PtrOffset | ConstInt | ConstZero | Branch => (),
                _ => return None,
            }
        }
    }
    if !(2..=6).contains(&merges) || loads != merges + 1 {
        return None;
    }
    let (ptr, result) = store?;
    let (dst, index) = array_index_8(f, ptr)?;
    let external = |v| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    if index != iv || !external(dst) {
        return None;
    }
    let mut rows = Window { lo: 0, hi: n - 1 };
    let mut columns = Window { lo: 0, hi: n };
    let mut period = None;
    let mut src = None;
    let mut taps = Vec::new();
    let mut bb = h;
    let mut current = None;
    let mut visited = FxHashSet::default();
    while bb != back {
        if !visited.insert(bb) || !lp.blocks.contains(&bb) {
            return None;
        }
        let (pred, x, y, arm, join) = condition(f, bb)?;
        let k = constant(f, y)?;
        if x == iv {
            rows.intersect(pred, k)?;
        } else {
            let (base, divisor) = binary_args(f, x, SRem)?;
            let w = constant(f, divisor)?;
            if base != iv || w == 0 || w > n || *period.get_or_insert(w) != w {
                return None;
            }
            columns.hi = columns.hi.min(w);
            columns.intersect(pred, k)?;
        }
        if !lp.blocks.contains(&arm)
            || !lp.blocks.contains(&join)
            || g.preds(arm) != [bb]
            || !visited.insert(arm)
        {
            return None;
        }
        // A bounds proof may leave an always-taken branch until CFG cleanup.
        let term = f.insts[f.blocks[arm.index()].last_inst.index()];
        let take = if term.op == Branch {
            let &[c, t, _] = f.inst_raw_operands(&term) else {
                return None;
            };
            let t = BlockId::new(t);
            if const_int_of(f, ValueId::new(c))? != (1, 1)
                || !lp.blocks.contains(&t)
                || g.preds(t) != [arm]
                || !visited.insert(t)
            {
                return None;
            }
            t
        } else {
            arm
        };
        if g.succs(take) != [join]
            || g.preds(join).len() != 2
            || f.insts[f.blocks[take.index()].last_inst.index()].op != Jump
        {
            return None;
        }
        let merge = f.insts[f.blocks[join.index()].first_inst.index()];
        if merge.op != Phi || merge.ops_len != 4 {
            return None;
        }
        let old = incoming(f, merge, bb)?;
        if current.is_some_and(|v| old != v) {
            return None;
        }
        let (prior, other) = binary_args(f, incoming(f, merge, take)?, Add)?;
        let (p, j) = read(f, other)?;
        if prior != old || p == dst || !external(p) || *src.get_or_insert(p) != p {
            return None;
        }
        let op = def(f, j)?.op;
        let (base, d) = binary_args(f, j, op)?;
        let delta = constant(f, d)?;
        if base != iv || delta >= n {
            return None;
        }
        let offset = match op {
            Add => {
                rows.hi = rows.hi.min(n - delta);
                delta as i64
            }
            Sub => {
                rows.lo = rows.lo.max(delta);
                -(delta as i64)
            }
            _ => return None,
        };
        taps.push(offset);
        current = Some(merge.result);
        bb = join;
    }
    if visited.len() + 1 != lp.blocks.len()
        || current? != result
        || taps.len() != merges
        || rows.lo + WIDTH > rows.hi
        || columns.lo + WIDTH > columns.hi
    {
        return None;
    }
    let src = src?;
    let (_, _, _, _, join) = condition(f, h)?;
    let seed = incoming(f, f.insts[f.blocks[join.index()].first_inst.index()], h)?;
    let (v, modulus) = if let Some((val, k)) = binary_args(f, seed, SRem) {
        let m = constant(f, k)?;
        if m < 2 || !m.is_power_of_two() {
            return None;
        }
        (val, Some(m))
    } else {
        (seed, None)
    };
    if read(f, v)? != (dst, iv) {
        return None;
    }
    let [guard, check, group] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, guard);
    replace_terminator_target(f, back, h, check);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(guard);
    let size = b.const_int(I, 8 * n);
    let safe = crate::passes::util::aarch64_ranges_disjoint(&mut b, src, dst, size, size);
    let width = b.const_int(I, WIDTH);
    let shift = b.const_int(I, 3);
    let params = modulus.map(|m| {
        [63, 64 - m.trailing_zeros() as u128, m - 1].map(|k| {
            let c = b.const_int(I, k);
            b.vec_splat(c, V)
        })
    });
    b.jump(check);
    b.switch_to_block(check);
    let (cursor, pos) = b.phi(I, &[(guard, zero), (back, next)]);
    let room = rows.contains(&mut b, pos);
    let mut allowed = b.binop(And, InstFlags::NONE, room, safe);
    if let Some(w) = period {
        let span = b.const_int(I, w);
        let col = b.binop(URem, InstFlags::NONE, pos, span);
        let interior = columns.contains(&mut b, col);
        allowed = b.binop(And, InstFlags::NONE, allowed, interior);
    }
    b.branch(allowed, group, h);
    b.switch_to_block(group);
    let byte = b.binop(Shl, InstFlags::NONE, pos, shift);
    let from = b.ptr_offset(src, byte);
    let to = b.ptr_offset(dst, byte);
    for j in (0..WIDTH as i64).step_by(2) {
        let offset = b.const_int(I, (j * 8) as u128);
        let loc = b.ptr_offset(to, offset);
        let mut value = b.load(loc, V, 8);
        if let Some([s, k, m]) = params {
            let sign = b.binop(AShr, InstFlags::NONE, value, s);
            let bias = b.binop(LShr, InstFlags::NONE, sign, k);
            let biased = b.add(value, bias);
            let bits = b.binop(And, InstFlags::NONE, biased, m);
            value = b.sub(bits, bias);
        }
        for &delta in &taps {
            let step = b.const_int(I, ((delta + j) * 8) as u64 as u128);
            let addr = b.ptr_offset(from, step);
            let x = b.load(addr, V, 8);
            value = b.add(value, x);
        }
        b.store(loc, value, 8);
    }
    let after = b.add(pos, width);
    b.add_phi_incoming(cursor, group, after);
    b.jump(check);
    let ops = f.push_operands(&[check.raw(), pos.raw()]);
    let idx = f.value_meta(iv).unwrap().def as usize;
    (f.insts[idx].ops_start, f.insts[idx].ops_len) = ops;
    Some(())
}
