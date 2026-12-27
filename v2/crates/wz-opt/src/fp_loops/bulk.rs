//! Vector prefixes for large constant fills and pairs of adjacent
//! streams. A possible overlap keeps the original interleaved order.
use super::sparse_store::branch;
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use wz_ir::FunctionBuilder;
const I: TypeId = TypeId::I64;
const V: TypeId = TypeId::V128_I64;

pub(super) fn run(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    use Opcode::*;
    let pre = lp.preheader?;
    let h = lp.header;
    if lp.blocks.len() != 1
        || lp.parent.is_none()
        || g.preds(h).len() != 2
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
        || [pre, h]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let (next, limit, again, out) = branch(f, h, ICmpPred::Slt)?;
    let (i, one) = binary_args(f, next, Add)?;
    let phi = def(f, i)?;
    let (n, 64) = const_int_of(f, limit)? else {
        return None;
    };
    if again != h
        || out == h
        || !(256..=1 << 24).contains(&n)
        || const_int_of(f, one)? != (1, 64)
        || phi.op != Phi
        || phi.ops_len != 4
        || incoming(f, phi, h)? != next
        || f.inst_links[f.value_meta(i)?.def as usize].block != h
    {
        return None;
    }
    let zero = incoming(f, phi, pre)?;
    if const_int_of(f, zero)? != (0, 64) {
        return None;
    }
    let invariant = |v| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM) || f.inst_links[m.def as usize].block != h
        })
    };
    let base = |p| {
        let (b, k) = array_index_8(f, ValueId::new(p))?;
        (k == i && invariant(b)).then_some(b)
    };
    let mut loads = Vec::new();
    let mut writes = Vec::new();
    for id in f.block_insts(h) {
        let op = f.insts[id.index()];
        if op.flags != InstFlags::NONE {
            return None;
        }
        match op.op {
            Phi if op.result == i => (),
            Add | Shl | PtrOffset | Branch | ICmp | ConstInt | ConstZero => (),
            Load if op.aux == 0 && loads.len() < 2 && f.value_type(op.result) == Some(I) => {
                let &[p, 8] = f.inst_raw_operands(&op) else {
                    return None;
                };
                loads.push((op.result, base(p)?));
            }
            Store if op.aux == 0 && writes.len() < 2 => {
                let &[p, v, 8] = f.inst_raw_operands(&op) else {
                    return None;
                };
                let value = ValueId::new(v);
                if f.value_type(value) != Some(I) {
                    return None;
                }
                writes.push((base(p)?, value));
            }
            _ => return None,
        }
    }
    let (bases, fill) = match (&loads[..], &writes[..]) {
        ([], [(a, v)]) if invariant(*v) => (vec![*a], Some(*v)),
        ([(x, p), (y, q)], [(a, u), (b, v)]) if x == u && y == v => (vec![*a, *b, *p, *q], None),
        _ => return None,
    };
    let [guard, body, resume] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, guard);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(guard);
    let width = b.const_int(I, 8);
    let stop = b.const_int(I, n - 8);
    let shift = b.const_int(I, 3);
    let splat = if let Some(v) = fill {
        let vec = b.vec_splat(v, V);
        b.jump(body);
        Some(vec)
    } else {
        let mask = b.const_int(I, (1 << 56) - 1);
        let bias = b.const_int(I, n * 8 - 1);
        let span = b.const_int(I, n * 16 - 1);
        let addresses = bases
            .iter()
            .map(|&p| b.cast(PtrToInt, p, I))
            .collect::<Vec<_>>();
        let mut ok = b.const_int(TypeId::I1, 1);
        for (a, c) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)] {
            let d = b.sub(addresses[a], addresses[c]);
            let biased = b.add(d, bias);
            let dist = b.binop(And, InstFlags::NONE, biased, mask);
            let apart = b.icmp(ICmpPred::Uge, dist, span);
            ok = b.binop(And, InstFlags::NONE, ok, apart);
        }
        b.branch(ok, body, resume);
        None
    };
    b.switch_to_block(body);
    let (cursor, idx) = b.phi(I, &[(guard, zero)]);
    let off = b.binop(Shl, InstFlags::NONE, idx, shift);
    let pointers = bases
        .iter()
        .map(|&p| b.ptr_offset(p, off))
        .collect::<Vec<_>>();
    for stream in 0..writes.len() {
        for lane in 0..4 {
            let bytes = b.const_int(I, lane * 16);
            let v = splat.unwrap_or_else(|| {
                let ptr = b.ptr_offset(pointers[stream + 2], bytes);
                b.load(ptr, V, 8)
            });
            let dst = b.ptr_offset(pointers[stream], bytes);
            b.store(dst, v, 8);
        }
    }
    let after = b.add(idx, width);
    b.add_phi_incoming(cursor, body, after);
    let more = b.icmp(ICmpPred::Ult, after, stop);
    b.branch(more, body, resume);
    b.switch_to_block(resume);
    let tail = if splat.is_some() {
        after
    } else {
        b.phi(I, &[(guard, zero), (body, after)]).1
    };
    b.jump(h);
    let ops = f.push_operands(&[resume.raw(), tail.raw(), h.raw(), next.raw()]);
    let op = &mut f.insts[f.values[i.index()].def as usize];
    (op.ops_start, op.ops_len) = ops;
    Some(())
}
