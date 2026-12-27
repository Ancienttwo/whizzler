//! Calculate four independent row products in parallel. Lanes are rows,
//! not columns, so each dot product and the final sum of squares preserve
//! the original rounding sequence. The scalar loop handles the last rows,
//! short input slices and possible overlap with either input.
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use wz_ir::FunctionBuilder;
const I: TypeId = TypeId::I64;
const F: TypeId = TypeId::F64;
const V: TypeId = TypeId::V128_F64;

struct Rows {
    pre: BlockId,
    head: BlockId,
    tail: BlockId,
    row: ValueId,
    sum: ValueId,
    rows: u128,
    cols: u128,
    a: ValueId,
    x: ValueId,
    dst: ValueId,
    len: ValueId,
    init: ValueId,
    start: ValueId,
    zero: ValueId,
}

fn args(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let i = def(f, v)?;
    if i.op != op || i.flags != InstFlags::NONE {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(&i) else {
        return None;
    };
    Some((ValueId::new(a), ValueId::new(b)))
}

fn array(f: &Function, ptr: ValueId) -> Option<(ValueId, ValueId)> {
    let (base, bytes) = args(f, ptr, Opcode::PtrOffset)?;
    let (idx, scale) = args(f, bytes, Opcode::Shl)?;
    (const_int_of(f, scale)? == (3, 64) && f.value_type(idx)? == I).then_some((base, idx))
}

fn load(f: &Function, v: ValueId) -> Option<(ValueId, ValueId)> {
    let i = def(f, v)?;
    let &[ptr, 8] = f.inst_raw_operands(&i) else {
        return None;
    };
    if i.op != Opcode::Load || f.value_type(v)? != F || i.flags != InstFlags::NONE {
        return None;
    }
    array(f, ValueId::new(ptr))
}

fn branch(f: &Function, bb: BlockId, p: ICmpPred) -> Option<(ValueId, ValueId, BlockId, BlockId)> {
    let i = f.insts[f.blocks[bb.index()].last_inst.index()];
    let &[c, t, n] = f.inst_raw_operands(&i) else {
        return None;
    };
    let c = ValueId::new(c);
    if t == n || i.op != Opcode::Branch || def(f, c)?.aux != p as u16 {
        return None;
    }
    let (a, b) = args(f, c, Opcode::ICmp)?;
    Some((a, b, BlockId::new(t), BlockId::new(n)))
}

fn counter(
    f: &Function,
    head: BlockId,
    pre: BlockId,
    tail: BlockId,
) -> Option<(ValueId, ValueId, u128, BlockId)> {
    let (next, end, h, exit) = branch(f, tail, ICmpPred::Slt)?;
    let (iv, one) = args(f, next, Opcode::Add)?;
    let (n, 64) = const_int_of(f, end)? else {
        return None;
    };
    let phi = def(f, iv)?;
    let zero = incoming(f, phi, pre)?;
    if head != h
        || !(8..=1 << 20).contains(&n)
        || const_int_of(f, one)? != (1, 64)
        || phi.op != Opcode::Phi
        || phi.ops_len != 4
        || f.inst_links[f.values[iv.index()].def as usize].block != head
        || incoming(f, phi, tail)? != next
        || const_int_of(f, zero)? != (0, 64)
    {
        return None;
    }
    Some((iv, zero, n, exit))
}

fn analyze(f: &Function, g: &CfgInfo, outer: &LoopInfo) -> Option<Rows> {
    use Opcode::*;
    let head = outer.header;
    let pre = outer.preheader?;
    let &[tail] = outer.latches.as_slice() else {
        return None;
    };
    let &[inner] = g.succs(head) else { return None };
    let (row, zero, rows, exit) = counter(f, head, pre, tail)?;
    let (checked, len, body, fail) = branch(f, inner, ICmpPred::Ult)?;
    let (col, _, cols, out) = counter(f, inner, head, body)?;
    if outer.blocks.len() != 4
        || [head, inner, body, tail]
            .iter()
            .any(|b| !outer.blocks.contains(b))
        || head == inner
        || head == tail
        || body == tail
        || inner == tail
        || inner == body
        || head == body
        || outer.blocks.contains(&fail)
        || outer.blocks.contains(&exit)
        || checked != col
        || out != tail
        || g.preds(head).len() != 2
        || g.preds(inner).len() != 2
        || g.preds(body) != [inner]
        || g.preds(tail) != [body]
        || g.succs(pre) != [head]
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
        || f.insts[f.blocks[head.index()].last_inst.index()].op != Jump
        || f.blocks[pre.index()].region.is_valid()
        || !cols.is_multiple_of(2)
        || f.aux_shuffles.len() > u16::MAX as usize - 6
    {
        return None;
    }
    let mut store = None;
    let mut norm = None;
    let mut loads = 0;
    let mut phis = 0;
    for &bb in &outer.blocks {
        if f.blocks[bb.index()].region.is_valid() {
            return None;
        }
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.flags != InstFlags::NONE {
                return None;
            }
            match i.op {
                Store if bb == tail && store.is_none() => store = Some(i),
                Load if bb == inner || bb == body => loads += 1,
                Phi if bb == head || bb == inner => {
                    phis += 1;
                    if bb == head && i.result != row {
                        norm = Some(i)
                    }
                }
                PtrOffset | Shl | Add | Mul | ICmp | FMul | FAdd | Jump | Branch => {}
                _ => return None,
            }
        }
    }
    let sum_phi = norm?;
    if phis != 4 || loads != 2 || sum_phi.ops_len != 4 || f.value_type(sum_phi.result)? != F {
        return None;
    }
    let start = incoming(f, sum_phi, pre)?;
    let (sum, sq) = args(f, incoming(f, sum_phi, tail)?, FAdd)?;
    let &[ptr, dot, 8] = f.inst_raw_operands(&store?) else {
        return None;
    };
    let (dst, idx) = array(f, ValueId::new(ptr))?;
    let dot = ValueId::new(dot);
    if idx != row || sum != sum_phi.result || args(f, sq, FMul)? != (dot, dot) {
        return None;
    }
    let (acc, prod) = args(f, dot, FAdd)?;
    let phi = def(f, acc)?;
    if phi.op != Phi
        || phi.ops_len != 4
        || incoming(f, phi, body)? != dot
        || f.inst_links[f.values[acc.index()].def as usize].block != inner
    {
        return None;
    }
    let init = incoming(f, phi, head)?;
    let (l, r) = args(f, prod, FMul)?;
    let (a, offset) = load(f, l)?;
    let (x, j) = load(f, r)?;
    let (u, v) = args(f, offset, Add)?;
    let stride = if u == col {
        v
    } else if v == col {
        u
    } else {
        return None;
    };
    let (ridx, size) = args(f, stride, Mul)?;
    if ridx != row
        || const_int_of(f, size)? != (cols, 64)
        || j != col
        || f.inst_links[f.values[l.index()].def as usize].block != inner
        || f.inst_links[f.values[r.index()].def as usize].block != body
    {
        return None;
    }
    for val in [a, x, dst, len, init, start, zero] {
        let m = f.value_meta(val)?;
        if !m.flags.contains(ValueFlags::IS_PARAM)
            && outer.blocks.contains(&f.inst_links[m.def as usize].block)
        {
            return None;
        }
    }
    Some(Rows {
        pre,
        head,
        tail,
        row,
        sum,
        rows,
        cols,
        a,
        x,
        dst,
        len,
        init,
        start,
        zero,
    })
}

fn emit(f: &mut Function, p: Rows) {
    use Opcode::*;
    let [check, alias, rows, dots, finish, resume] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, p.pre, p.head, check);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(check);
    let cols = b.const_int(I, p.cols);
    let enough = b.icmp(ICmpPred::Uge, p.len, cols);
    b.branch(enough, alias, resume);
    b.switch_to_block(alias);
    let dst = b.cast(PtrToInt, p.dst, I);
    let bytes = b.const_int(I, p.rows * 8);
    let [m_ok, v_ok] = [(p.a, p.rows * p.cols), (p.x, p.cols)].map(|(ptr, n)| {
        let src = b.cast(PtrToInt, ptr, I);
        let extent = b.const_int(I, n * 8);
        let span = b.sub(dst, src);
        let forward = b.icmp(ICmpPred::Uge, span, extent);
        let span = b.sub(src, dst);
        let reverse = b.icmp(ICmpPred::Uge, span, bytes);
        b.binop(And, InstFlags::NONE, forward, reverse)
    });
    let disjoint = b.binop(And, InstFlags::NONE, m_ok, v_ok);
    b.branch(disjoint, rows, resume);
    b.switch_to_block(rows);
    let (row_id, i) = b.phi(I, &[(alias, p.zero)]);
    let (norm_id, mut norm) = b.phi(F, &[(alias, p.start)]);
    let two = b.const_int(I, 2);
    let three = b.const_int(I, 3);
    let four = b.const_int(I, 4);
    let stop = b.const_int(I, p.rows - 4);
    let initial = b.vec_splat(p.init, V);
    let row_index = b.mul(i, cols);
    let start = b.binop(Shl, InstFlags::NONE, row_index, three);
    let first = b.ptr_offset(p.a, start);
    let bases = [0, 1, 2, 3].map(|n| {
        let off = b.const_int(I, n * p.cols * 8);
        b.ptr_offset(first, off)
    });
    b.jump(dots);
    b.switch_to_block(dots);
    let (col_id, j) = b.phi(I, &[(rows, p.zero)]);
    let states = [0, 1].map(|_| b.phi(V, &[(rows, initial)]));
    let off = b.binop(Shl, InstFlags::NONE, j, three);
    let inputs = bases.map(|ptr| {
        let q = b.ptr_offset(ptr, off);
        b.load(q, V, 8)
    });
    let q = b.ptr_offset(p.x, off);
    let weights = b.load(q, V, 8);
    let w = [0, 1].map(|k| b.vec_shuffle(weights, weights, &[k, k]));
    let results = [0, 1].map(|n| {
        let mut s = states[n].1;
        for (j, v) in w.iter().enumerate() {
            let lane = j as u8;
            let z = b.vec_shuffle(inputs[2 * n], inputs[2 * n + 1], &[lane, lane + 2]);
            let product = b.binop(FMul, InstFlags::NONE, z, *v);
            s = b.binop(FAdd, InstFlags::NONE, s, product);
        }
        b.add_phi_incoming(states[n].0, dots, s);
        s
    });
    let next = b.add(j, two);
    b.add_phi_incoming(col_id, dots, next);
    let more = b.icmp(ICmpPred::Ult, next, cols);
    b.branch(more, dots, finish);
    b.switch_to_block(finish);
    let out = b.binop(Shl, InstFlags::NONE, i, three);
    let q = b.ptr_offset(p.dst, out);
    for (k, v) in results.into_iter().enumerate() {
        let index = b.const_int(I, k as u128 * 16);
        let ptr = b.ptr_offset(q, index);
        b.store(ptr, v, 8);
        let squares = b.binop(FMul, InstFlags::NONE, v, v);
        for n in [0, 1] {
            let square = b.vec_extract_lane(squares, n);
            norm = b.binop(FAdd, InstFlags::NONE, norm, square);
        }
    }
    let after = b.add(i, four);
    b.add_phi_incoming(row_id, finish, after);
    b.add_phi_incoming(norm_id, finish, norm);
    let more = b.icmp(ICmpPred::Ult, after, stop);
    b.branch(more, rows, resume);
    b.switch_to_block(resume);
    let (_, prefix) = b.phi(I, &[(check, p.zero), (alias, p.zero), (finish, after)]);
    let (_, total) = b.phi(F, &[(check, p.start), (alias, p.start), (finish, norm)]);
    b.jump(p.head);
    for (v, init) in [(p.row, prefix), (p.sum, total)] {
        let id = f.values[v.index()].def as usize;
        let carry = incoming(f, f.insts[id], p.tail).unwrap();
        let ops = f.push_operands(&[resume.raw(), init.raw(), p.tail.raw(), carry.raw()]);
        (f.insts[id].ops_start, f.insts[id].ops_len) = ops;
    }
}
pub(super) fn run(f: &mut Function, g: &CfgInfo, outer: &LoopInfo) -> Option<()> {
    let p = analyze(f, g, outer)?;
    emit(f, p);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn independent_rows_and_ordered_norm_preserve_aliases_and_short_vectors() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (rows, cols, alias, volatile) in [
            (8, 10, 0, false),
            (11, 8, 0, false),
            (9, 10, 1, false),
            (10, 12, 2, false),
            (9, 9, 0, false),
            (9, 8, 0, true),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function("matvec", vec![I], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(fid);
            let [entry, head, inner, body, tail, fail, exit] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let len = b.param(0);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let eight = b.const_int(I, 8);
            let m = b.const_int(I, rows);
            let n = b.const_int(I, cols);
            let init = b.const_float_bits(F, 0.25_f64.to_bits() as u128);
            let [a, x, y] = [rows * cols, 16, 16].map(|size| {
                let slot = b.create_slot((size * 8) as u32, 8);
                let base = b.addr_of_slot(slot);
                for k in 0..size {
                    let off = b.const_int(I, 8 * k);
                    let p = b.ptr_offset(base, off);
                    let f = match k % 7 {
                        0 => 1e8,
                        2 => -1e8,
                        _ => ((k * 29 + 1) % 37) as f64 / 13.0,
                    };
                    let v = b.const_float_bits(F, f.to_bits() as u128);
                    b.store(p, v, 8);
                }
                base
            });
            let dst = match alias {
                1 => b.ptr_offset(x, eight),
                2 => {
                    let offset = b.const_int(I, 8 * cols);
                    b.ptr_offset(a, offset)
                }
                _ => y,
            };
            b.jump(head);
            b.switch_to_block(head);
            let (row, i) = b.phi(I, &[(entry, zero)]);
            let (sum, s) = b.phi(F, &[(entry, init)]);
            let next = b.add(i, one);
            let start = b.mul(i, n);
            b.jump(inner);
            b.switch_to_block(inner);
            let (col, j) = b.phi(I, &[(head, zero)]);
            let (acc, v) = b.phi(F, &[(head, init)]);
            let step = b.add(j, one);
            let idx = b.add(j, start);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, idx, three);
            let ptr = b.ptr_offset(a, off);
            let lhs = b.load_with_flags(
                ptr,
                F,
                8,
                if volatile {
                    InstFlags::VOLATILE
                } else {
                    InstFlags::NONE
                },
            );
            let valid = b.icmp(ICmpPred::Ult, j, len);
            b.branch(valid, body, fail);
            b.switch_to_block(fail);
            b.ret(&[j]);
            b.switch_to_block(body);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, j, three);
            let ptr = b.ptr_offset(x, off);
            let rhs = b.load(ptr, F, 8);
            let prod = b.binop(Opcode::FMul, InstFlags::NONE, lhs, rhs);
            let dot = b.binop(Opcode::FAdd, InstFlags::NONE, v, prod);
            b.add_phi_incoming(col, body, step);
            b.add_phi_incoming(acc, body, dot);
            let more = b.icmp(ICmpPred::Slt, step, n);
            b.branch(more, inner, tail);
            b.switch_to_block(tail);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, i, three);
            let ptr = b.ptr_offset(dst, off);
            b.store(ptr, dot, 8);
            let square = b.binop(Opcode::FMul, InstFlags::NONE, dot, dot);
            let total = b.binop(Opcode::FAdd, InstFlags::NONE, s, square);
            b.add_phi_incoming(sum, tail, total);
            b.add_phi_incoming(row, tail, next);
            let more = b.icmp(ICmpPred::Slt, next, m);
            b.branch(more, head, exit);
            b.switch_to_block(exit);
            let mut hash = b.cast(Opcode::Bitcast, total, I);
            for k in 0..rows {
                let off = b.const_int(I, 8 * k);
                let ptr = b.ptr_offset(dst, off);
                let v = b.load(ptr, I, 8);
                let times = b.mul(hash, three);
                hash = b.add(times, v);
            }
            b.ret(&[hash]);
            b.finish();
            let before = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &before,
                &FpLoops,
                fid,
                &[InterpValue::i64(16)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(fid).unwrap();
            assert_eq!(
                f.insts.iter().any(|i| i.op == Opcode::VecShuffle),
                cols % 2 == 0 && !volatile
            );
            for width in [0, 1, cols as i64 - 1, cols as i64] {
                diff_check_module(
                    &before,
                    &after,
                    fid,
                    &[InterpValue::i64(width)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
