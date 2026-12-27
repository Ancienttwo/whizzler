//! Reuse overlapping loads across successive integer stencil outputs.
//! The endpoints still use the original circular indexing. Only the
//! contiguous interior of disjoint arrays is evaluated in groups.
use super::sparse_store::branch;
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use wz_ir::FunctionBuilder;

const I: TypeId = TypeId::I64;
const GROUP: usize = 4;

fn tap(f: &Function, index: ValueId, iv: ValueId, n: u128) -> Option<usize> {
    if index == iv {
        return Some(1);
    }
    let op = def(f, index)?.op;
    let (mut base, d) = binary_args(f, index, op)?;
    let (k, 64) = const_int_of(f, d)? else {
        return None;
    };
    if !matches!((op,k),(Opcode::And,x) if x==n-1)
        && !(matches!(op, Opcode::SRem | Opcode::URem) && k == n)
    {
        return None;
    }
    let mut delta = 0i128;
    for _ in 0..2 {
        if base == iv {
            break;
        }
        let op = def(f, base)?.op;
        let (a, c) = binary_args(f, base, op)?;
        let (off, 64) = const_int_of(f, c)? else {
            return None;
        };
        let off = off as u64 as i64 as i128;
        delta += match op {
            Opcode::Add => off,
            Opcode::Sub => -off,
            _ => return None,
        };
        base = a;
    }
    if base != iv {
        return None;
    }
    match delta {
        1 => Some(2),
        x if x == n as i128 - 1 => Some(0),
        _ => None,
    }
}

pub(super) fn run(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    let pre = lp.preheader?;
    let (next, end, again, exit) = branch(f, h, ICmpPred::Slt)?;
    let (iv, one) = binary_args(f, next, Add)?;
    let (n, 64) = const_int_of(f, end)? else {
        return None;
    };
    if again != h
        || exit == h
        || g.preds(h).len() != 2
        || !n.is_power_of_two()
        || !(64..=1 << 20).contains(&n)
        || const_int_of(f, one)? != (1, 64)
        || [h, pre]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
    {
        return None;
    }
    let invariant = |v| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM) || f.inst_links[m.def as usize].block != h
        })
    };
    if !invariant(one) {
        return None;
    }
    let mut taps = [ValueId::INVALID; 3];
    let mut src = None;
    let mut store = None;
    let mut acc = None;
    let mut start = None;
    let mut values = FxHashSet::default();
    let mut ops = Vec::new();
    for id in f.block_insts(h) {
        let ins = f.insts[id.index()];
        if ins.flags != InstFlags::NONE {
            return None;
        }
        match ins.op {
            Phi if ins.ops_len == 4 && ins.result == iv && incoming(f, ins, h)? == next => {
                start = Some(incoming(f, ins, pre)?);
            }
            Phi if ins.ops_len == 4 && acc.is_none() && f.value_type(ins.result) == Some(I) => {
                acc = Some(ins)
            }
            Load if ins.aux == 0 && f.value_type(ins.result) == Some(I) => {
                let &[p, 8] = f.inst_raw_operands(&ins) else {
                    return None;
                };
                let (ptr, idx) = array_index_8(f, ValueId::new(p))?;
                if !invariant(ptr) || *src.get_or_insert(ptr) != ptr || store.is_some() {
                    return None;
                }
                let t = tap(f, idx, iv, n)?;
                if taps[t].is_valid() {
                    return None;
                }
                taps[t] = ins.result;
                values.insert(ins.result);
            }
            Store if store.is_none() && ins.aux == 0 => {
                let &[p, v, 8] = f.inst_raw_operands(&ins) else {
                    return None;
                };
                let (dst, idx) = array_index_8(f, ValueId::new(p))?;
                if idx != iv || !invariant(dst) {
                    return None;
                }
                store = Some((dst, ValueId::new(v)));
            }
            Add | Sub | And | Or | Xor | Mul | Shl | LShr | AShr => {
                let (x, y) = binary_args(f, ins.result, ins.op)?;
                let key = |v| {
                    invariant(v) || values.contains(&v) || acc.is_some_and(|a: Inst| a.result == v)
                };
                if key(x) && key(y) && f.value_type(ins.result) == Some(I) {
                    values.insert(ins.result);
                    ops.push((ins.op, ins.result, x, y));
                }
            }
            SRem | URem if tap(f, ins.result, iv, n).is_some() => (),
            PtrOffset | ConstInt | ConstZero | ICmp | Branch => (),
            _ => return None,
        }
    }
    let (src, (dst, out), acc, zero) = (src?, store?, acc?, start?);
    let init = incoming(f, acc, pre)?;
    let result = incoming(f, acc, h)?;
    if src == dst
        || taps.iter().any(|t| !t.is_valid())
        || !values.contains(&out)
        || !values.contains(&result)
        || ops.len() > 9
        || const_int_of(f, zero)? != (0, 64)
    {
        return None;
    }
    let [guard, begin, group, resume] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, guard);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(guard);
    let a = b.cast(PtrToInt, src, I);
    let c = b.cast(PtrToInt, dst, I);
    let size = b.const_int(I, n * 8);
    let mask = b.const_int(I, (1 << 56) - 1);
    let separated = [(a, c), (c, a)].map(|(x, y)| {
        let d = b.sub(x, y);
        let d = b.binop(And, InstFlags::NONE, d, mask);
        b.icmp(ICmpPred::Uge, d, size)
    });
    let disjoint = b.binop(And, InstFlags::NONE, separated[0], separated[1]);
    b.branch(disjoint, begin, resume);
    let evaluate = |b: &mut FunctionBuilder<'_>, xs: [ValueId; 3], carry, ptr| {
        let mut map = FxHashMap::default();
        map.extend(taps.into_iter().zip(xs));
        map.insert(acc.result, carry);
        for &(op, v, x, y) in &ops {
            let x = map.get(&x).copied().unwrap_or(x);
            let y = map.get(&y).copied().unwrap_or(y);
            map.insert(v, b.binop(op, InstFlags::NONE, x, y));
        }
        b.store(ptr, map[&out], 8);
        map[&result]
    };
    let read = |b: &mut FunctionBuilder<'_>, ptr, idx: usize| {
        let off = b.const_int(I, idx as u128 * 8);
        let p = b.ptr_offset(ptr, off);
        b.load(p, I, 8)
    };
    b.switch_to_block(begin);
    let head = [n as usize - 1, 0, 1].map(|j| read(&mut b, src, j));
    let initial = evaluate(&mut b, head, init, dst);
    let shift = b.const_int(I, 3);
    let stride = b.const_int(I, GROUP as u128);
    let limit = b.const_int(I, n - GROUP as u128);
    b.jump(group);
    b.switch_to_block(group);
    let (cursor, i) = b.phi(I, &[(begin, one)]);
    let (sum, mut carry) = b.phi(I, &[(begin, initial)]);
    let off = b.binop(Shl, InstFlags::NONE, i, shift);
    let p = b.ptr_offset(src, off);
    let minus = b.const_int(I, (-8i64) as u64 as u128);
    let base = b.ptr_offset(p, minus);
    let target = b.ptr_offset(dst, off);
    let data: [_; GROUP + 2] = std::array::from_fn(|j| read(&mut b, base, j));
    for j in 0..GROUP {
        let off = b.const_int(I, j as u128 * 8);
        let ptr = b.ptr_offset(target, off);
        carry = evaluate(&mut b, [data[j], data[j + 1], data[j + 2]], carry, ptr);
    }
    let step = b.add(i, stride);
    b.add_phi_incoming(cursor, group, step);
    b.add_phi_incoming(sum, group, carry);
    let more = b.icmp(ICmpPred::Ult, step, limit);
    b.branch(more, group, resume);
    b.switch_to_block(resume);
    let (_, tail) = b.phi(I, &[(guard, zero), (group, step)]);
    let (_, total) = b.phi(I, &[(guard, init), (group, carry)]);
    b.jump(h);
    for (value, entry, latch) in [(iv, tail, next), (acc.result, total, result)] {
        let args = f.push_operands(&[resume.raw(), entry.raw(), h.raw(), latch.raw()]);
        let inst = &mut f.insts[f.values[value.index()].def as usize];
        (inst.ops_start, inst.ops_len) = args;
    }
    Some(())
}
