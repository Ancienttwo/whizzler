//! Batch a column-wise projection followed by a rank-one update.
//! For each column, accumulate dot(x, A[:,col]) in increasing row order,
//! then subtract x * (factor * dot) from that column. Adjacent columns
//! are independent when rows don't overlap and x is outside the matrix.
use super::*;
use crate::passes::util::aarch64_ranges_disjoint;

struct Columns {
    row: ValueId,
    col: ValueId,
    first: ValueId,
    rows: u128,
    cols: u128,
    stride: u128,
    matrix: ValueId,
    vector: ValueId,
    init: ValueId,
    factor: ValueId,
}

fn induction(
    f: &Function,
    head: BlockId,
    pre: BlockId,
    tail: BlockId,
    exit: BlockId,
) -> Option<(ValueId, ValueId, u128)> {
    let (next, end, h, out) = branch(f, tail, ICmpPred::Slt)?;
    let (iv, one) = args(f, next, Opcode::Add)?;
    let (limit, 64) = const_int_of(f, end)? else {
        return None;
    };
    let phi = def(f, iv)?;
    if h != head
        || out != exit
        || !(2..=1 << 20).contains(&limit)
        || const_int_of(f, one)? != (1, 64)
        || phi.op != Opcode::Phi
        || phi.ops_len != 4
        || f.inst_links[f.value_meta(iv)?.def as usize].block != head
        || incoming(f, phi, tail)? != next
    {
        return None;
    }
    Some((iv, incoming(f, phi, pre)?, limit))
}

fn column(f: &Function, index: ValueId, row: ValueId, col: ValueId) -> Option<u128> {
    let (a, b) = args(f, index, Opcode::Add)?;
    let off = if a == col {
        b
    } else if b == col {
        a
    } else {
        return None;
    };
    let (i, k) = args(f, off, Opcode::Mul)?;
    let (stride, 64) = const_int_of(f, k)? else {
        return None;
    };
    (i == row && stride <= 1 << 20).then_some(stride)
}

fn analyze(f: &Function, g: &CfgInfo, lp: &LoopInfo) -> Option<Columns> {
    use Opcode::*;
    let head = lp.header;
    let pre = lp.preheader?;
    let &[tail] = lp.latches.as_slice() else {
        return None;
    };
    let (start, bound, dot, mid) = branch(f, head, ICmpPred::Slt)?;
    let (a, b, update, join) = branch(f, mid, ICmpPred::Slt)?;
    let (_, _, _, exit) = branch(f, tail, ICmpPred::Slt)?;
    let blocks = [head, dot, mid, update, tail];
    if (start, bound, tail) != (a, b, join)
        || lp.blocks.len() != blocks.len()
        || blocks
            .iter()
            .enumerate()
            .any(|(k, x)| !lp.blocks.contains(x) || blocks[..k].contains(x))
        || lp.blocks.contains(&exit)
        || f.blocks[pre.index()].region.is_valid()
        || g.succs(pre) != [head]
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
        || blocks
            .iter()
            .any(|&bb| g.preds(bb).len() != 2 || f.blocks[bb.index()].region.is_valid())
    {
        return None;
    }
    let (col, first, cols) = induction(f, head, pre, tail, exit)?;
    let (i, row, rows) = induction(f, dot, head, dot, mid)?;
    let (j, other, n) = induction(f, update, mid, update, tail)?;
    if row != start
        || row != other
        || n != rows
        || cols <= 4
        || const_int_of(f, bound)? != (rows, 64)
    {
        return None;
    }
    let mut store = None;
    let mut loads = 0;
    let mut phis = 0;
    for bb in blocks {
        for id in f.block_insts(bb) {
            let ins = f.insts[id.index()];
            if ins.flags != InstFlags::NONE {
                return None;
            }
            match ins.op {
                Store if bb == update && store.is_none() => store = Some(ins),
                Load if bb == dot || bb == update => loads += 1,
                Phi => phis += 1,
                Add | Shl | Mul | PtrOffset | FAdd | FSub | FMul | ICmp | Branch => {}
                _ => return None,
            }
        }
    }
    if loads != 4 || phis != 5 {
        return None;
    }
    let local = |v, bb| {
        f.value_meta(v).is_some_and(|m| {
            !m.flags.contains(ValueFlags::IS_PARAM) && f.inst_links[m.def as usize].block == bb
        })
    };
    let &[p, val, 8] = f.inst_raw_operands(&store?) else {
        return None;
    };
    let (old, delta) = args(f, ValueId::new(val), FSub)?;
    let (matrix, idx) = load(f, old)?;
    if !local(old, update) || f.inst_raw_operands(&def(f, old)?)[0] != p {
        return None;
    }
    let stride = column(f, idx, j, col)?;
    let (scale, xj) = args(f, delta, FMul)?;
    let (vector, r) = load(f, xj)?;
    let (factor, total) = args(f, scale, FMul)?;
    let merge = def(f, total)?;
    if stride < cols
        || r != j
        || !local(xj, update)
        || !local(total, mid)
        || merge.op != Phi
        || merge.ops_len != 4
    {
        return None;
    }
    let sum = incoming(f, merge, dot)?;
    let (acc, product) = args(f, sum, FAdd)?;
    let phi = def(f, acc)?;
    if !local(acc, dot) || phi.op != Phi || phi.ops_len != 4 || incoming(f, phi, dot)? != sum {
        return None;
    }
    let init = incoming(f, phi, head)?;
    let (xi, elem) = args(f, product, FMul)?;
    let (base, at) = load(f, elem)?;
    if !local(xi, dot)
        || !local(elem, dot)
        || load(f, xi)? != (vector, i)
        || base != matrix
        || column(f, at, i, col)? != stride
    {
        return None;
    }
    for v in [row, first, matrix, vector, factor, init] {
        if blocks.iter().any(|&bb| local(v, bb)) {
            return None;
        }
    }
    Some(Columns {
        row,
        col,
        first,
        rows,
        cols,
        stride,
        matrix,
        vector,
        init,
        factor,
    })
}

fn inputs(
    b: &mut FunctionBuilder<'_>,
    p: &Columns,
    col: ValueId,
    row: ValueId,
    stride: ValueId,
) -> (ValueId, [(ValueId, ValueId); 2]) {
    let three = b.const_int(I, 3);
    let off = b.binop(Opcode::Shl, InstFlags::NONE, row, three);
    let ptr = b.ptr_offset(p.vector, off);
    let value = b.load(ptr, F, 8);
    let weight = b.vec_splat(value, V);
    let base = b.mul(row, stride);
    let k = b.add(base, col);
    let off = b.binop(Opcode::Shl, InstFlags::NONE, k, three);
    let ptr = b.ptr_offset(p.matrix, off);
    let bytes = b.const_int(I, 16);
    let next = b.ptr_offset(ptr, bytes);
    (weight, [ptr, next].map(|q| (q, b.load(q, V, 8))))
}

pub(in super::super) fn run(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    use Opcode::*;
    let p = analyze(f, g, lp)?;
    let pre = lp.preheader?;
    let [guard, columns, dots, scale, update, step, resume] =
        std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, lp.header, guard);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(guard);
    let matrix_len = b.const_int(I, 8 * p.stride * p.rows);
    let vector_len = b.const_int(I, 8 * p.rows);
    let separate = aarch64_ranges_disjoint(&mut b, p.matrix, p.vector, matrix_len, vector_len);
    let end = b.const_int(I, p.rows);
    let stride = b.const_int(I, p.stride);
    let stop = b.const_int(I, p.cols - 4);
    let one = b.const_int(I, 1);
    let four = b.const_int(I, 4);
    let valid = b.icmp(ICmpPred::Ult, p.row, end);
    let enough = b.icmp(ICmpPred::Ult, p.first, stop);
    let fits = b.binop(And, InstFlags::NONE, valid, enough);
    let ok = b.binop(And, InstFlags::NONE, separate, fits);
    b.branch(ok, columns, resume);
    b.switch_to_block(columns);
    let (k, col) = b.phi(I, &[(guard, p.first)]);
    let init = b.vec_splat(p.init, V);
    b.jump(dots);
    b.switch_to_block(dots);
    let (i, row) = b.phi(I, &[(columns, p.row)]);
    let sums = [0, 1].map(|_| b.phi(V, &[(columns, init)]));
    let (weight, values) = inputs(&mut b, &p, col, row, stride);
    let result = [0, 1].map(|lane| {
        let prod = b.binop(FMul, InstFlags::NONE, weight, values[lane].1);
        let sum = b.binop(FAdd, InstFlags::NONE, sums[lane].1, prod);
        b.add_phi_incoming(sums[lane].0, dots, sum);
        sum
    });
    let next = b.add(row, one);
    b.add_phi_incoming(i, dots, next);
    let more = b.icmp(ICmpPred::Ult, next, end);
    b.branch(more, dots, scale);
    b.switch_to_block(scale);
    let factor = b.vec_splat(p.factor, V);
    let scales = result.map(|s| b.binop(FMul, InstFlags::NONE, factor, s));
    b.jump(update);
    b.switch_to_block(update);
    let (j, row) = b.phi(I, &[(scale, p.row)]);
    let (weight, values) = inputs(&mut b, &p, col, row, stride);
    for (s, (ptr, value)) in scales.into_iter().zip(values) {
        let delta = b.binop(FMul, InstFlags::NONE, s, weight);
        let v = b.binop(FSub, InstFlags::NONE, value, delta);
        b.store(ptr, v, 8);
    }
    let next = b.add(row, one);
    b.add_phi_incoming(j, update, next);
    let more = b.icmp(ICmpPred::Ult, next, end);
    b.branch(more, update, step);
    b.switch_to_block(step);
    let after = b.add(col, four);
    b.add_phi_incoming(k, step, after);
    let again = b.icmp(ICmpPred::Ult, after, stop);
    b.branch(again, columns, resume);
    // At least one original scalar iteration always runs. This also
    // preserves any values consumed by the original exit block.
    b.switch_to_block(resume);
    let (_, start) = b.phi(I, &[(guard, p.first), (step, after)]);
    b.jump(lp.header);
    let id = f.value_meta(p.col)?.def as usize;
    let tail = lp.latches[0];
    let carry = incoming(f, f.insts[id], tail).unwrap();
    let ops = f.push_operands(&[resume.raw(), start.raw(), tail.raw(), carry.raw()]);
    (f.insts[id].ops_start, f.insts[id].ops_len) = ops;
    Some(())
}
