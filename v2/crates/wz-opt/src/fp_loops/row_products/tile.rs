//! Keep a short strip of output in registers over several consecutive
//! scaled row additions. Only vectorize across columns. Within one column
//! each multiply and add is rounded separately and in the original order.
use super::*;
use crate::passes::util::aarch64_ranges_disjoint;

const DEPTH: usize = 4;
const PAIRS: usize = 4;

pub(in crate::pipeline::fp_loops) fn run(
    f: &mut Function,
    g: &CfgInfo,
    outer: &LoopInfo,
) -> Option<()> {
    use Opcode::*;
    let h = outer.header;
    let pre = outer.preheader?;
    let &[back] = outer.latches.as_slice() else {
        return None;
    };
    let &[inner] = g.succs(h) else { return None };
    let (k, zero, rows, out) = counter(f, h, pre, back)?;
    let (j, _, cols, latch) = counter(f, inner, h, inner)?;
    if h == back
        || h == inner
        || inner == back
        || latch != back
        || outer.blocks.contains(&out)
        || g.preds(h).len() != 2
        || g.preds(inner).len() != 2
        || g.preds(back) != [inner]
        || !outer.blocks.contains(&inner)
        || !outer.blocks.contains(&back)
        || rows < 16
        || !cols.is_multiple_of(2 * PAIRS as u128)
        || f.blocks[pre.index()].region.is_valid()
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
    {
        return None;
    }
    let mut store = None;
    let mut loads = 0;
    for &bb in &outer.blocks {
        if f.blocks[bb.index()].region.is_valid() || f.blocks[bb.index()].cold {
            return None;
        }
        for id in f.block_insts(bb) {
            let op = f.insts[id.index()];
            if op.flags != InstFlags::NONE {
                return None;
            }
            match op.op {
                Store if bb == inner && op.aux == 0 && store.is_none() => store = Some(op),
                Load if op.aux == 0 => loads += 1,
                Phi if op.result == j || op.result == k => (),
                Shl | Mul | Add | PtrOffset | FAdd | FMul | ICmp | Jump | Branch | ConstInt => (),
                _ => return None,
            }
        }
    }
    let &[p, v, 8] = f.inst_raw_operands(&store?) else {
        return None;
    };
    let (acc, prod) = args(f, ValueId::new(v), FAdd)?;
    let (factor, element) = args(f, prod, FMul)?;
    let (weights, s) = load(f, factor)?;
    let (matrix, r) = load(f, element)?;
    let (dst, d) = load(f, acc)?;
    let (iv, first) = args(f, s, Add)?;
    let (col, row) = args(f, r, Add)?;
    let (col2, start) = args(f, d, Add)?;
    let (q, stride) = args(f, row, Mul)?;
    if loads != 3
        || array(f, ValueId::new(p))? != (dst, d)
        || iv != k
        || q != k
        || col != j
        || col2 != j
        || first != start
        || const_int_of(f, stride)? != (cols, 64)
        || weights == dst
        || matrix == dst
    {
        return None;
    }
    for v in [weights, matrix, dst, start, zero] {
        let m = f.value_meta(v)?;
        if !m.flags.contains(ValueFlags::IS_PARAM)
            && outer.blocks.contains(&f.inst_links[m.def as usize].block)
        {
            return None;
        }
    }
    let knext = incoming(f, def(f, k)?, back)?;
    let id = f.value_meta(k)?.def as usize;
    let [guard, block, tile, step] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, guard);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(guard);
    let shift = b.const_int(I, 3);
    let bytes = b.binop(Shl, InstFlags::NONE, start, shift);
    let a = b.ptr_offset(weights, bytes);
    let c = b.ptr_offset(dst, bytes);
    let len = b.const_int(I, cols * 8);
    let alen = b.const_int(I, rows * 8);
    let blen = b.const_int(I, rows * cols * 8);
    let clear_a = aarch64_ranges_disjoint(&mut b, a, c, alen, len);
    let clear_b = aarch64_ranges_disjoint(&mut b, matrix, c, blen, len);
    let clear = b.binop(And, InstFlags::NONE, clear_a, clear_b);
    b.branch(clear, block, h);
    b.switch_to_block(block);
    let (kid, ik) = b.phi(I, &[(guard, zero)]);
    let weight_index = b.binop(Shl, InstFlags::NONE, ik, shift);
    let weight = b.ptr_offset(a, weight_index);
    let weights: [_; DEPTH] = std::array::from_fn(|u| {
        let offset = b.const_int(I, u as u128 * 8);
        let addr = b.ptr_offset(weight, offset);
        let scalar = b.load(addr, F, 8);
        b.vec_splat(scalar, V)
    });
    let matrix_index = b.mul(ik, len);
    let row = b.ptr_offset(matrix, matrix_index);
    b.jump(tile);
    b.switch_to_block(tile);
    let (jid, offset) = b.phi(I, &[(block, zero)]);
    let input = b.ptr_offset(row, offset);
    let output = b.ptr_offset(c, offset);
    for u in 0..PAIRS {
        let delta = b.const_int(I, u as u128 * 16);
        let ptr = b.ptr_offset(output, delta);
        let mut sum = b.load(ptr, V, 8);
        for (t, &w) in weights.iter().enumerate() {
            let off = b.const_int(I, t as u128 * cols * 8 + u as u128 * 16);
            let p = b.ptr_offset(input, off);
            let val = b.load(p, V, 8);
            let prod = b.binop(FMul, InstFlags::NONE, w, val);
            sum = b.binop(FAdd, InstFlags::NONE, sum, prod);
        }
        b.store(ptr, sum, 8);
    }
    let width = b.const_int(I, PAIRS as u128 * 16);
    let next = b.add(offset, width);
    b.add_phi_incoming(jid, tile, next);
    let more = b.icmp(ICmpPred::Ult, next, len);
    b.branch(more, tile, step);
    // Finish in the original loop so all live-outs, including indices and
    // the final scalar operands, still dominate the exit.
    b.switch_to_block(step);
    let group = b.const_int(I, DEPTH as u128);
    let after = b.add(ik, group);
    b.add_phi_incoming(kid, step, after);
    let bound = b.const_int(I, rows - DEPTH as u128);
    let again = b.icmp(ICmpPred::Ult, after, bound);
    b.branch(again, block, h);
    let ops = f.push_operands(&[
        guard.raw(),
        zero.raw(),
        step.raw(),
        after.raw(),
        back.raw(),
        knext.raw(),
    ]);
    (f.insts[id].ops_start, f.insts[id].ops_len) = ops;
    Some(())
}
