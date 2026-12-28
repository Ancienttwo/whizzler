//! Short-circuit scans and conditional memory updates.
use super::sparse_store::branch;
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::replace_terminator_target;
use Opcode::*;
use wz_ir::FunctionBuilder;
const I: TypeId = TypeId::I64;

// A conditional update of two parallel arrays often immediately reloads
// the first field. Both stores are 8-byte aligned, so they are identical
// or disjoint. Compare the bases to account for aliasing at the same index.
pub(super) fn forward(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    for &join in &lp.blocks {
        let &[a, b] = g.preds(join) else { continue };
        let reload = f.blocks[join.index()].first_inst;
        if f.insts[reload.index()].op != Load {
            continue;
        }
        for (take, skip) in [(a, b), (b, a)] {
            if update(f, g, reload, take, skip).is_some() {
                return Some(());
            }
        }
    }
    None
}

fn update(
    f: &mut Function,
    g: &CfgInfo,
    reload: InstId,
    take: BlockId,
    skip: BlockId,
) -> Option<()> {
    let &[head] = g.preds(take) else { return None };
    let join = f.inst_links[reload.index()].block;
    if g.preds(skip) != [head]
        || f.block_insts(skip).count() != 1
        || [join, head, take, skip]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
        || f.insts[f.blocks[skip.index()].last_inst.index()].op != Jump
    {
        return None;
    }
    let term = f.blocks[head.index()].last_inst;
    let test = f.inst_links[term.index()].prev;
    if !test.is_valid() || f.insts[term.index()].op != Branch || f.insts[test.index()].op != ICmp {
        return None;
    }
    let prev = f.inst_links[test.index()].prev;
    if !prev.is_valid() {
        return None;
    }
    let old = f.insts[prev.index()];
    let new = f.insts[reload.index()];
    let &[addr, 8] = f.inst_raw_operands(&new) else {
        return None;
    };
    if old.op != Load
        || [old, new]
            .iter()
            .any(|i| i.aux != 0 || i.flags != InstFlags::NONE || f.value_type(i.result) != Some(I))
        || f.inst_raw_operands(&old) != [addr, 8]
    {
        return None;
    }
    let mut ops = f.block_insts(take);
    let [first, offset, second, jump] =
        std::array::from_fn(|_| ops.next().map(|id| f.insts[id.index()]));
    if ops.next().is_some() || jump?.op != Jump || offset?.op != PtrOffset {
        return None;
    }

    let (a, b) = (first?, second?);
    if [a, b]
        .iter()
        .any(|i| i.op != Store || i.aux != 0 || i.flags != InstFlags::NONE)
    {
        return None;
    }
    let &[p, x, 8] = f.inst_raw_operands(&a) else {
        return None;
    };
    let &[q, y, 8] = f.inst_raw_operands(&b) else {
        return None;
    };
    let (left, index) = binary_args(f, ValueId::new(p), PtrOffset)?;
    let (right, j) = binary_args(f, ValueId::new(q), PtrOffset)?;
    if p != addr
        || index != j
        || [x, y]
            .iter()
            .any(|&v| f.value_type(ValueId::new(v)) != Some(I))
    {
        return None;
    }
    let end = f.blocks[take.index()].last_inst;
    // Ignore top-byte tags when comparing AArch64 addresses.
    let l = before(f, end, PtrToInt, I, &[left.raw()], 0);
    let r = before(f, end, PtrToInt, I, &[right.raw()], 0);
    let diff = before(f, end, Xor, I, &[l.raw(), r.raw()], 0);
    let mask = crate::passes::util::insert_const_int_before(f, end, I, (1 << 56) - 1);
    let low = before(f, end, And, I, &[diff.raw(), mask.raw()], 0);
    let zero = crate::passes::util::insert_const_int_before(f, end, I, 0);
    let same = before(
        f,
        end,
        ICmp,
        TypeId::I1,
        &[low.raw(), zero.raw()],
        ICmpPred::Eq as u16,
    );
    let value = before(f, end, Select, I, &[same.raw(), y, x], 0);
    let args = f.push_operands(&[take.raw(), value.raw(), skip.raw(), old.result.raw()]);
    let i = &mut f.insts[reload.index()];
    i.op = Phi;
    (i.ops_start, i.ops_len) = args;
    Some(())
}

// Reuse a successful checked lookup when a scan distinguishes its two
// exits with another equality test. A hit implies both i != end and an
// in-bounds index. Preserve the full checked lookup on the other edge,
// where an oversized initial cursor could still take the error path.
pub(super) fn reuse_hit(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    use crate::passes::util::{batch_replace_uses, split_block_before, value_use_counts};
    if lp.blocks.len() != 4 {
        return None;
    }
    let h = lp.header;
    let (iv, end, bounds, exit) = branch(f, h, ICmpPred::Slt)?;
    let (idx, limit, probe, bad) = branch(f, bounds, ICmpPred::Ult)?;
    let (v, _, back, hit) = branch(f, probe, ICmpPred::Eq)?;
    let &[join] = g.succs(hit) else { return None };
    let (a, b, _, check) = branch(f, join, ICmpPred::Eq)?;
    let (other, len, read, fail) = branch(f, check, ICmpPred::Ult)?;
    if (a, b) != (iv, end)
        || len != limit
        || !lp.blocks.contains(&back)
        || [exit, bad, hit, join, check, read, fail]
            .iter()
            .any(|b| lp.blocks.contains(b))
        || [h, bounds, probe, hit, join, check, read]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
        || !lp.blocks.contains(&bounds)
        || !lp.blocks.contains(&probe)
        || g.preds(exit) != [h]
        || g.succs(exit) != [join]
        || f.block_insts(exit).count() != 1
        || f.insts[f.blocks[exit.index()].last_inst.index()].op != Jump
        || g.preds(bounds) != [h]
        || g.preds(probe) != [bounds]
        || g.preds(hit) != [probe]
        || g.preds(check) != [join]
        || g.preds(read) != [check]
        || g.preds(join).len() != 2
        || f.block_insts(hit).count() != 1
        || f.insts[f.blocks[hit.index()].last_inst.index()].op != Jump
        || f.block_insts(join).count() != 2
        || f.block_insts(check).count() != 3
        || binary_args(f, idx, Add)? != binary_args(f, other, Add)?
        || f.inst_links[f.value_meta(idx)?.def as usize].block != bounds
    {
        return None;
    }
    if [hit, join, check, read]
        .iter()
        .any(|b| f.blocks[b.index()].cold)
    {
        return None;
    }
    let mut it = f.block_insts(read);
    let [shift, ptr, load, next] = [it.next()?, it.next()?, it.next()?, it.next()?];
    let op = def(f, v)?;
    let &[p, 8] = f.inst_raw_operands(&op) else {
        return None;
    };
    let p = ValueId::new(p);
    let (base, offset) = binary_args(f, p, PtrOffset)?;
    let (index, scale) = binary_args(f, offset, Shl)?;
    let [q, u, z] = [shift, ptr, load].map(|id| f.insts[id.index()].result);
    if index != idx
        || op.op != Load
        || op.aux != 0
        || op.flags != InstFlags::NONE
        || f.inst_links[f.value_meta(v)?.def as usize].block != probe
        || f.inst_links[f.value_meta(other)?.def as usize].block != check
        || binary_args(f, q, Shl)? != (other, scale)
        || binary_args(f, u, PtrOffset)? != (base, q)
        || f.value_type(z)? != I
        || f.value_type(v)? != I
        || f.insts[load.index()].op != Load
        || f.insts[load.index()].aux != 0
        || f.insts[load.index()].flags != InstFlags::NONE
        || f.inst_raw_operands(&f.insts[load.index()]) != [u.raw(), 8]
    {
        return None;
    }
    let compare = f.inst_links[f.blocks[probe.index()].last_inst.index()].prev;
    if !compare.is_valid()
        || f.insts[compare.index()].op != ICmp
        || f.inst_links[compare.index()].prev.raw() != f.value_meta(v)?.def
    {
        return None;
    }
    let counts = value_use_counts(f);
    for bb in [join, check] {
        let term = f.blocks[bb.index()].last_inst;
        let cmp = f.insts[f.inst_links[term.index()].prev.index()];
        if cmp.op != ICmp
            || cmp.result.raw() != f.inst_raw_operands(&f.insts[term.index()])[0]
            || counts[cmp.result.index()] != 1
        {
            return None;
        }
    }
    if counts[q.index()] != 1 {
        return None;
    }
    // The duplicate index may also be used by the cold error path.
    // Move its wrapping addition to the common dominator.
    let (x, y) = binary_args(f, other, Add)?;
    for val in [x, y] {
        let m = f.value_meta(val)?;
        if !m.flags.contains(ValueFlags::IS_PARAM) && f.inst_links[m.def as usize].block == bounds {
            return None;
        }
    }
    let term = f.blocks[h.index()].last_inst;
    let addr = before(f, term, Add, I, &[x.raw(), y.raw()], 0);
    let cont = split_block_before(f, read, next);
    let mut fb = FunctionBuilder::new(f);
    fb.switch_to_block(read);
    fb.jump(cont);
    replace_terminator_target(f, hit, join, cont);
    let pointer = before(f, next, Phi, TypeId::PTR, &[], 0);
    let value = before(f, next, Phi, I, &[], 0);
    let mut map = FxHashMap::default();
    map.insert(other, addr);
    map.insert(idx, addr);
    map.insert(u, pointer);
    map.insert(z, value);
    // Keep the original pointer for the load on the slow path.
    batch_replace_uses(f, &map);
    let raw = f.push_operands(&[u.raw(), 8]);
    (
        f.insts[load.index()].ops_start,
        f.insts[load.index()].ops_len,
    ) = raw;
    for (phi, fast, slow) in [(pointer, p, u), (value, v, z)] {
        let args = f.push_operands(&[hit.raw(), fast.raw(), read.raw(), slow.raw()]);
        let i = &mut f.insts[f.values[phi.index()].def as usize];
        (i.ops_start, i.ops_len) = args;
    }
    Some(())
}

// After load forwarding, an in-place prefix sum has one stream and a
// scalar carry. Amortize the loop control and keep the last iteration
// scalar so that all externally used values still come from the original.
pub(super) fn rolling_sum(f: &mut Function, lp: &LoopInfo) -> Option<()> {
    use crate::passes::util::const_int_of;
    const WIDTH: u128 = 8;
    let h = lp.header;
    let pre = lp.preheader?;
    let (next, end, again, exit) = branch(f, h, ICmpPred::Slt)?;
    let (iv, one) = binary_args(f, next, Add)?;
    let phi = def(f, iv)?;
    if again != h
        || h == exit
        || phi.op != Phi
        || phi.ops_len != 4
        || f.inst_links[f.value_meta(iv)?.def as usize].block != h
        || f.blocks[h.index()].region.is_valid()
        || f.blocks[pre.index()].region.is_valid()
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
        || incoming(f, phi, h)? != next
        || const_int_of(f, one)? != (1, 64)
    {
        return None;
    }
    let first = incoming(f, phi, pre)?;
    let (lo, 64) = const_int_of(f, first)? else {
        return None;
    };
    let (hi, 64) = const_int_of(f, end)? else {
        return None;
    };
    if hi > 1 << 30 || lo + 64 > hi {
        return None;
    }
    let mut state = None;
    let mut read = None;
    let mut write = None;
    for id in f.block_insts(h) {
        let op = f.insts[id.index()];
        if op.flags != InstFlags::NONE {
            return None;
        }
        match op.op {
            Phi if op.result == iv => (),
            Phi if state.is_none() && op.ops_len == 4 && f.value_type(op.result)? == I => {
                state = Some(op)
            }
            Load if read.is_none() && op.aux == 0 && f.value_type(op.result)? == I => {
                read = Some(op)
            }
            Store if write.is_none() && op.aux == 0 && read.is_some() => write = Some(op),
            Add | Sub | Shl | PtrOffset | ICmp | Branch => (),
            _ => return None,
        }
    }
    let (state, read) = (state?, read?);
    let seed = incoming(f, state, pre)?;
    let sum = incoming(f, state, h)?;
    let &[p, 8] = f.inst_raw_operands(&read) else {
        return None;
    };
    let (base, index) = array_index_8(f, ValueId::new(p))?;
    let m = f.value_meta(base)?;
    let (x, y) = binary_args(f, sum, Add)?;
    if (!m.flags.contains(ValueFlags::IS_PARAM) && f.inst_links[m.def as usize].block == h)
        || index != iv
        || f.inst_raw_operands(&write?) != [p, sum.raw(), 8]
        || ![(x, y), (y, x)].contains(&(read.result, state.result))
    {
        return None;
    }
    let group = f.create_block();
    replace_terminator_target(f, pre, h, group);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(group);
    let (idx, start) = b.phi(I, &[(pre, first)]);
    let (acc, mut carry) = b.phi(I, &[(pre, seed)]);
    let scale = b.const_int(I, 3);
    let bytes = b.binop(Shl, InstFlags::NONE, start, scale);
    let row = b.ptr_offset(base, bytes);
    for t in 0..WIDTH {
        let offset = b.const_int(I, t * 8);
        let dst = b.ptr_offset(row, offset);
        let value = b.load(dst, I, 8);
        carry = b.add(carry, value);
        b.store(dst, carry, 8);
    }
    let stride = b.const_int(I, WIDTH);
    let bound = b.const_int(I, hi - WIDTH);
    let pos = b.add(start, stride);
    b.add_phi_incoming(idx, group, pos);
    b.add_phi_incoming(acc, group, carry);
    let more = b.icmp(ICmpPred::Ult, pos, bound);
    b.branch(more, group, h);
    for (v, new, old) in [(iv, pos, next), (state.result, carry, sum)] {
        let raw = f.push_operands(&[group.raw(), new.raw(), h.raw(), old.raw()]);
        let op = &mut f.insts[f.values[v.index()].def as usize];
        (op.ops_start, op.ops_len) = raw;
    }
    Some(())
}
