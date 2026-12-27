//! Pair adjacent strict floating-point stores when the same values also
//! feed a conditional count. Each compare produces zero or all ones, so
//! the negative horizontal sum is exactly the number of matching lanes.
use super::*;
use crate::passes::util::const_int_of;
use wz_ir::{ConstData, FCmpPred};

const F: TypeId = TypeId::F64;
const V: TypeId = TypeId::V128_F64;
const M: TypeId = TypeId::V128_I64;
const I: TypeId = TypeId::I32;

struct Lane {
    store: InstId,
    ptr: ValueId,
    value: ValueId,
    count: InstId,
}

// Match consecutive [store x, compare x, optional increment, select] groups.
// Only arithmetic that cannot trap may lie between stores. Both operands
// of a pair are already observed by unconditional scalar stores. In
// particular, a select upstream of a stored value is an opaque leaf.
fn group(f: &Function, ids: &[InstId]) -> Option<(Vec<Lane>, ValueId)> {
    use Opcode as Op;
    let mut it = ids.iter().copied().take(192).peekable();
    let mut lanes = Vec::new();
    let mut expected = None;
    let mut zero = None;
    let mut last = None;
    let plain = |id: InstId| {
        let i = f.insts[id.index()];
        (i.flags == InstFlags::NONE).then_some(i)
    };
    while lanes.len() < 16 {
        while let Some(&id) = it.peek() {
            match plain(id)?.op {
                Op::Store => break,
                Op::FAdd
                | Op::FSub
                | Op::FMul
                | Op::FDiv
                | Op::SIToFP
                | Op::UIToFP
                | Op::Add
                | Op::Sub
                | Op::Mul
                | Op::PtrOffset
                | Op::ConstInt
                | Op::ConstFloat => {
                    it.next();
                }
                _ => return Some((lanes, zero?)),
            }
        }
        let Some(store) = it.next() else { break };
        let st = plain(store)?;
        let &[addr, val, 8] = f.inst_raw_operands(&st) else {
            return None;
        };
        let (ptr, value) = (ValueId::new(addr), ValueId::new(val));
        let offset = def(f, ptr)?;
        if f.value_type(value) != Some(F)
            || offset.op != Op::PtrOffset
            || offset.flags != InstFlags::NONE
        {
            return None;
        }
        let &[base, index] = f.inst_raw_operands(&offset) else {
            return None;
        };
        let (delta, 64) = const_int_of(f, ValueId::new(index))? else {
            return None;
        };
        let delta = delta as i64;
        if expected.is_some_and(|pair| pair != (base, delta)) {
            return None;
        }
        expected = Some((base, delta.checked_add(8)?));
        let cmp = plain(it.next()?)?;
        let &[lhs, rhs] = f.inst_raw_operands(&cmp) else {
            return None;
        };
        if cmp.op != Op::FCmp || cmp.aux != FCmpPred::Olt as u16 || lhs != val {
            return None;
        }
        let threshold = ValueId::new(rhs);
        if let Some(prev) = zero {
            if threshold != prev {
                return None;
            }
        } else {
            let z = def(f, threshold)?;
            if z.op != Op::ConstZero
                && !(z.op == Op::ConstFloat
                    && matches!(
                        f.aux_consts.get(z.ops_start as usize),
                        Some(ConstData::Float(0))
                    ))
            {
                return None;
            }
            zero = Some(threshold);
        }
        let step = if let Some(prev) = last {
            let add = plain(it.next()?)?;
            let &[x, y] = f.inst_raw_operands(&add) else {
                return None;
            };
            if add.op != Op::Add || x != prev || const_int_of(f, ValueId::new(y)) != Some((1, 32)) {
                return None;
            }
            Some(add.result.raw())
        } else {
            None
        };
        let count = it.next()?;
        let sel = plain(count)?;
        let &[cond, yes, no] = f.inst_raw_operands(&sel) else {
            return None;
        };
        if sel.op != Op::Select || f.value_type(sel.result) != Some(I) || cond != cmp.result.raw() {
            return None;
        }
        if let Some(step) = step {
            if yes != step || Some(no) != last {
                return None;
            }
        } else if const_int_of(f, ValueId::new(yes)) != Some((1, 32))
            || const_int_of(f, ValueId::new(no)) != Some((0, 32))
        {
            return None;
        }
        last = Some(sel.result.raw());
        lanes.push(Lane {
            store,
            ptr,
            value,
            count,
        });
    }
    Some((lanes, zero?))
}

type Pair = (ValueId, ValueId);

// Stop at gathers. Reuse common subexpressions without commuting or
// reassociating either lane, including when both products share an input.
fn children(f: &Function, bb: BlockId, (a, b): Pair) -> Option<(Opcode, Pair, Pair)> {
    let local = |v| {
        let i = def(f, v)?;
        (f.inst_links[f.value_meta(v)?.def as usize].block == bb && i.flags == InstFlags::NONE)
            .then_some(i)
    };
    let (lo, hi) = (local(a)?, local(b)?);
    if a == b
        || lo.op != hi.op
        || !matches!(
            lo.op,
            Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv
        )
    {
        return None;
    }
    let &[ax, ay] = f.inst_raw_operands(&lo) else {
        return None;
    };
    let &[bx, by] = f.inst_raw_operands(&hi) else {
        return None;
    };
    let v = ValueId::new;
    Some((lo.op, (v(ax), v(bx)), (v(ay), v(by))))
}

struct Pack<'a> {
    dom: &'a crate::analysis::DomTree,
    pre: Option<BlockId>,
    bb: BlockId,
    at: InstId,
    values: FxHashMap<Pair, ValueId>,
}

impl Pack<'_> {
    fn pair(&mut self, f: &mut Function, p: Pair, depth: u8) -> ValueId {
        if let Some(&v) = self.values.get(&p) {
            return v;
        }
        let v = if depth > 0
            && self.values.len() < 96
            && let Some((op, l, r)) = children(f, self.bb, p)
        {
            let x = self.pair(f, l, depth - 1);
            let y = self.pair(f, r, depth - 1);
            before(f, self.at, op, V, &[x.raw(), y.raw()], 0)
        } else {
            let where_ = self
                .pre
                .filter(|&bb| {
                    p.0 == p.1
                        && f.value_meta(p.0).is_some_and(|m| {
                            m.flags.contains(ValueFlags::IS_PARAM)
                                || self.dom.dominates(f.inst_links[m.def as usize].block, bb)
                        })
                })
                .map_or(self.at, |bb| f.blocks[bb.index()].last_inst);
            let lo = before(f, where_, Opcode::VecSplat, V, &[p.0.raw()], 0);
            if p.0 == p.1 {
                lo
            } else {
                before(
                    f,
                    self.at,
                    Opcode::VecInsertLane,
                    V,
                    &[lo.raw(), p.1.raw()],
                    1,
                )
            }
        };
        self.values.insert(p, v);
        v
    }
}

pub(super) fn transform(f: &mut Function, lp: &LoopInfo, dom: &crate::analysis::DomTree) -> bool {
    let bb = lp.header;
    if f.blocks[bb.index()].cold || f.blocks[bb.index()].region.is_valid() {
        return false;
    }
    let Some(start) = f
        .block_insts(bb)
        .find(|id| f.insts[id.index()].op == Opcode::Store)
    else {
        return false;
    };
    let ids: Vec<_> = f
        .block_insts(bb)
        .skip_while(|&id| id != start)
        .take(192)
        .collect();
    let Some((lanes, zero)) = group(f, &ids) else {
        return false;
    };
    if lanes.len() < 4 || !lanes.len().is_multiple_of(2) {
        return false;
    }
    let pairs = lanes.as_chunks::<2>().0;
    if pairs
        .iter()
        .any(|[a, b]| children(f, bb, (a.value, b.value)).is_none())
    {
        return false;
    }
    let at = lanes.last().unwrap().count;
    // A single-successor preheader enters this block unconditionally.
    // Reuse the broadcasts as long as their scalar source is loop-invariant.
    let pre = lp.preheader.filter(|&b| {
        let block = &f.blocks[b.index()];
        !block.region.is_valid() && f.insts[block.last_inst.index()].op == Opcode::Jump
    });
    let mut pack = Pack {
        dom,
        pre,
        bb,
        at,
        values: FxHashMap::default(),
    };
    let z = pack.pair(f, (zero, zero), 0);
    let mut masks = Vec::with_capacity(pairs.len());
    for [a, b] in pairs {
        let v = pack.pair(f, (a.value, b.value), 10);
        let (ops_start, ops_len) = f.push_operands(&[a.ptr.raw(), v.raw(), 8]);
        let st = f.insts[a.store.index()];
        f.insert_inst_before(
            at,
            Inst {
                ops_start,
                ops_len,
                ..st
            },
        );
        f.unlink_inst(a.store);
        f.unlink_inst(b.store);
        masks.push(before(
            f,
            at,
            Opcode::FCmp,
            M,
            &[v.raw(), z.raw()],
            FCmpPred::Olt as u16,
        ));
    }
    // A balanced tree cuts the serial chain of conditional increments.
    while masks.len() > 1 {
        let n = masks.len();
        for i in 0..n / 2 {
            masks[i] = before(
                f,
                at,
                Opcode::Add,
                M,
                &[masks[2 * i].raw(), masks[2 * i + 1].raw()],
                0,
            );
        }
        if n % 2 != 0 {
            masks[n / 2] = masks[n - 1];
        }
        masks.truncate(n.div_ceil(2));
    }
    let sum = before(
        f,
        at,
        Opcode::VecReduceAdd,
        TypeId::I64,
        &[masks[0].raw()],
        0,
    );
    let neg = before(f, at, Opcode::Neg, TypeId::I64, &[sum.raw()], 0);
    let (ops_start, ops_len) = f.push_operands(&[neg.raw()]);
    let count = &mut f.insts[at.index()];
    count.op = Opcode::Trunc;
    count.aux = 0;
    count.ops_start = ops_start;
    count.ops_len = ops_len;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn store_and_count_keeps_lane_order_and_memory_effects() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (len, gap, volatile, read) in [
            (4, false, false, false),
            (6, false, false, false),
            (8, false, false, false),
            (5, false, false, false),
            (6, true, false, false),
            (6, false, true, false),
            (6, false, false, true),
        ] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function(
                "classified",
                vec![F],
                vec![I, TypeId::I64],
                CallingConv::Rust,
            );
            let mut b = m.build_function(id);
            let x = b.param(0);
            let slot = b.create_slot(128, 8);
            let [pre, body, done] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let base = b.addr_of_slot(slot);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let n = b.const_int(I, 5);
            let z = b.const_float_bits(F, 0);
            let mut inputs = Vec::new();
            for i in 0..len {
                let pos = if gap && i >= 2 { i + 1 } else { i };
                let offset = b.const_int(TypeId::I64, pos * 8);
                let ptr = b.ptr_offset(base, offset);
                let bias = b.const_float_bits(F, (i as f64 - 2.5).to_bits() as u128);
                inputs.push((ptr, bias));
            }
            b.jump(body);
            b.switch_to_block(body);
            let (iv, idx) = b.phi(I, &[(pre, zero)]);
            let k = b.cast(Opcode::SIToFP, idx, F);
            let mut count = zero;
            for (i, &(p, bias)) in inputs.iter().enumerate() {
                let v = b.binop(Opcode::FMul, InstFlags::NONE, x, bias);
                let v = b.binop(Opcode::FSub, InstFlags::NONE, v, k);
                let flags = if volatile && i == 1 {
                    InstFlags::VOLATILE
                } else {
                    InstFlags::NONE
                };
                b.store_with_flags(p, v, 8, flags);
                let cmp = b.fcmp(FCmpPred::Olt, v, z);
                let inc = if i == 0 { one } else { b.add(count, one) };
                count = b.select(cmp, inc, count);
                if read && i == 1 {
                    b.load(p, F, 8);
                }
            }
            let next = b.add(idx, one);
            b.add_phi_incoming(iv, body, next);
            let again = b.icmp(ICmpPred::Ult, next, n);
            b.branch(again, body, done);
            b.switch_to_block(done);
            let mut hash = b.const_int(TypeId::I64, 0);
            let factor = b.const_int(TypeId::I64, 31);
            for (p, _) in inputs {
                let val = b.load(p, F, 8);
                let bits = b.cast(Opcode::Bitcast, val, TypeId::I64);
                let part = b.mul(hash, factor);
                hash = b.add(part, bits);
            }
            b.ret(&[count, hash]);
            b.finish();
            let m = m.finish();
            verify_module(&m).unwrap();
            for input in [-0.0, -2.0, 0.625, 3.0, f64::INFINITY, f64::NAN] {
                let after = diff_check_pass(
                    &m,
                    &FpLoops,
                    id,
                    &[InterpValue::f64(input)],
                    OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                    InterpConfig::default(),
                )
                .unwrap();
                let f = after.defined_func(id).unwrap();
                let wide = f
                    .block_insts(body)
                    .filter(|&id| {
                        let i = &f.insts[id.index()];
                        i.op == Opcode::Store
                            && f.value_type(ValueId::new(f.inst_raw_operands(i)[1])) == Some(V)
                    })
                    .count();
                assert_eq!(
                    wide,
                    if len % 2 == 0 && !(gap || volatile || read) {
                        len as usize / 2
                    } else {
                        0
                    }
                );
            }
        }
    }
}
