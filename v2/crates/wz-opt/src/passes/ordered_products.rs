//! Consecutive products can run in parallel even for a strictly ordered
//! reduction. Keep the scalar accumulator, including the order of operands.
//! A failed range proof, zero trip count or odd tail uses the original loop.
use super::*;
use crate::passes::util::unlink_inst_clean;

const I: TypeId = TypeId::I64;
const F: TypeId = TypeId::F64;
const V: TypeId = TypeId::V128_F64;

struct Input {
    base: ValueId,
    offset: ValueId,
    len: ValueId,
    load: ValueId,
    index: ValueId,
}
struct Plan {
    pre: BlockId,
    counter: InstId,
    accumulator: InstId,
    zero: ValueId,
    seed: ValueId,
    end: ValueId,
    streams: [Input; 2],
    combine: Opcode,
}

fn def(f: &Function, v: ValueId) -> Option<Inst> {
    let meta = f.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let i = f.insts[meta.def as usize];
    (i.flags == InstFlags::NONE).then_some(i)
}
fn binary(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let i = def(f, v)?;
    let &[x, y] = f.inst_raw_operands(&i) else {
        return None;
    };
    (i.op == op).then_some((ValueId::new(x), ValueId::new(y)))
}

fn analyze(f: &Function, cfg: &CfgInfo, lp: &LoopInfo) -> Option<Plan> {
    let h = lp.header;
    let pre = lp.preheader?;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    if cfg.preds(h).len() != 2
        || f.blocks[pre.index()].region.is_valid()
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Opcode::Jump
        || f.insts[f.blocks[back.index()].last_inst.index()].op != Opcode::Jump
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let invariant = |v| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    let branch = |bb: BlockId| {
        let term = f.insts[f.blocks[bb.index()].last_inst.index()];
        let &[c, t, e] = f.inst_raw_operands(&term) else {
            return None;
        };
        let yes = BlockId::new(t);
        if term.op != Opcode::Branch
            || !lp.blocks.contains(&yes)
            || cfg.preds(yes) != [bb]
            || lp.blocks.contains(&BlockId::new(e))
        {
            return None;
        }
        let c = ValueId::new(c);
        let (a, b) = binary(f, c, Opcode::ICmp)?;
        Some((a, b, ICmpPred::from_u16(def(f, c)?.aux)?, yes))
    };
    let (iv, end, pred, a) = branch(h)?;
    if !matches!(pred, ICmpPred::Ult | ICmpPred::Slt)
        || f.value_type(iv) != Some(I)
        || !invariant(end)
    {
        return None;
    }
    let mut head = f.block_insts(h);
    let (mut counter, mut accumulator) = (head.next()?, head.next()?);
    if f.insts[counter.index()].result != iv {
        std::mem::swap(&mut counter, &mut accumulator);
    }
    if f.insts[counter.index()].result != iv
        || f.insts[head.next()?.index()].op != Opcode::ICmp
        || head.count() != 1
    {
        return None;
    }
    let inputs = |id: InstId| {
        let p = f.insts[id.index()];
        if p.op != Opcode::Phi || p.ops_len != 4 {
            return None;
        }
        let inc = f.phi_incomings(&p);
        Some((
            inc.iter().find(|v| v.0 == pre)?.1,
            inc.iter().find(|v| v.0 == back)?.1,
        ))
    };
    let (zero, next) = inputs(counter)?;
    let (seed, total) = inputs(accumulator)?;
    if const_int_of(f, zero)?.0 != 0 || !is_step_one(f, next, iv) || f.value_type(total) != Some(F)
    {
        return None;
    }
    let combine = def(f, total)?.op;
    if !matches!(combine, Opcode::FAdd | Opcode::FSub) {
        return None;
    }
    let (sum, prod) = binary(f, total, combine)?;
    if sum != f.insts[accumulator.index()].result {
        return None;
    }
    let (lhs, rhs) = binary(f, prod, Opcode::FMul)?;
    let (left, n1, ICmpPred::Ult, b) = branch(a)? else {
        return None;
    };
    let (right, n2, ICmpPred::Ult, last) = branch(b)? else {
        return None;
    };
    if last != back || a == b || a == back || b == back {
        return None;
    }
    let input = |x: ValueId| {
        let load = def(f, x)?;
        let &[ptr, align] = f.inst_raw_operands(&load) else {
            return None;
        };
        if load.op != Opcode::Load || align != 8 || f.value_type(x) != Some(F) {
            return None;
        }
        let (base, bytes) = binary(f, ValueId::new(ptr), Opcode::PtrOffset)?;
        let (index, shift) = binary(f, bytes, Opcode::Shl)?;
        if const_int_of(f, shift)?.0 != 3 || !invariant(base) {
            return None;
        }
        let len = if index == left {
            n1
        } else if index == right {
            n2
        } else {
            return None;
        };
        let (x1, x2) = binary(f, index, Opcode::Add)?;
        let offset = if x1 == iv {
            x2
        } else if x2 == iv {
            x1
        } else {
            return None;
        };
        if !invariant(len) || !invariant(offset) {
            return None;
        }
        Some(Input {
            base,
            offset,
            len,
            load: x,
            index,
        })
    };
    let streams = [input(lhs)?, input(rhs)?];
    // Both distinct checks must be accounted for. No extra loads, side
    // effects, exceptions or loop-carried state may be skipped.
    if left == right || streams[0].index == streams[1].index {
        return None;
    }
    let mut reads = 0;
    for bb in [a, b, back] {
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.flags != InstFlags::NONE {
                return None;
            }
            match i.op {
                Opcode::Jump
                | Opcode::Branch
                | Opcode::ICmp
                | Opcode::Add
                | Opcode::PtrOffset
                | Opcode::Shl
                | Opcode::FMul
                | Opcode::FSub
                | Opcode::FAdd => {}
                Opcode::Load if streams.iter().any(|s| s.load == i.result) => {
                    reads += 1;
                }
                _ => return None,
            }
        }
    }
    if reads != 2 {
        return None;
    }
    Some(Plan {
        pre,
        counter,
        accumulator,
        zero,
        seed,
        end,
        streams,
        combine,
    })
}

pub(super) fn run(f: &mut Function, cfg: &CfgInfo, lp: &LoopInfo, tier: crate::Tier) -> Option<()> {
    if tier != crate::Tier::Hot || lp.blocks.len() != 4 || !lp.children.is_empty() {
        return None;
    }
    let p = analyze(f, cfg, lp)?;
    let head = lp.header;
    let pre = p.pre;
    let fast = f.create_block();
    unlink_inst_clean(f, f.blocks[pre.index()].last_inst);
    let bin = |f: &mut Function, bb, op, ty, x: ValueId, y: ValueId| {
        append_val(f, bb, op, ty, &[x.raw(), y.raw()], 0)
    };
    let le = |f: &mut Function, x: ValueId, y: ValueId| {
        append_val(
            f,
            pre,
            Opcode::ICmp,
            TypeId::I1,
            &[x.raw(), y.raw()],
            ICmpPred::Ule as u16,
        )
    };
    let two = append_const(f, pre, I, 2);
    let mask = append_const(f, pre, I, u128::from(u64::MAX - 1));
    let limit = bin(f, pre, Opcode::And, I, p.end, mask);
    let cap = append_const(f, pre, I, i64::MAX as u128 / 8);
    let mut valid = le(f, two, p.end);
    for (i, input) in p.streams.iter().enumerate() {
        // Require a nonnegative trip count and non-wrapping element and
        // byte offsets. If subtraction underflows the end check fails.
        let room = bin(f, pre, Opcode::Sub, I, input.len, p.end);
        let first_len = i == 0 || input.len != p.streams[0].len;
        let checks = [(input.len, cap), (p.end, input.len), (input.offset, room)];
        for &(x, y) in &checks[if first_len { 0 } else { 2 }..] {
            let proof = le(f, x, y);
            valid = bin(f, pre, Opcode::And, TypeId::I1, valid, proof);
        }
    }
    let shift = append_const(f, pre, I, 3);
    append_void(
        f,
        pre,
        Opcode::Branch,
        &[valid.raw(), fast.raw(), head.raw()],
    );
    let iv = insert_phi_at_top(f, fast, I, &[(pre, p.zero)]);
    let acc = insert_phi_at_top(f, fast, F, &[(pre, p.seed)]);
    let [a, b] = p.streams.map(|s| {
        let ix = bin(f, fast, Opcode::Add, I, s.offset, iv);
        let bytes = bin(f, fast, Opcode::Shl, I, ix, shift);
        let ptr = bin(f, fast, Opcode::PtrOffset, TypeId::PTR, s.base, bytes);
        append_val(f, fast, Opcode::Load, V, &[ptr.raw(), 8], 0)
    });
    let products = bin(f, fast, Opcode::FMul, V, a, b);
    let mut sum = acc;
    for lane in 0..2 {
        let term = append_val(f, fast, Opcode::VecExtractLane, F, &[products.raw()], lane);
        sum = bin(f, fast, p.combine, F, sum, term);
    }
    let next = bin(f, fast, Opcode::Add, I, iv, two);
    let more = append_val(
        f,
        fast,
        Opcode::ICmp,
        TypeId::I1,
        &[next.raw(), limit.raw()],
        ICmpPred::Ult as u16,
    );
    append_void(
        f,
        fast,
        Opcode::Branch,
        &[more.raw(), fast.raw(), head.raw()],
    );
    for (value, result, phi) in [(iv, next, p.counter), (acc, sum, p.accumulator)] {
        add_phi_incoming(f, InstId::new(f.values[value.index()].def), fast, result);
        add_phi_incoming(f, phi, fast, result);
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{DomTree, LoopForest};
    use crate::fuzz::diff_check_module;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module};

    #[test]
    fn ordered_products_match_scalar_rounding_tail_and_both_failures() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (operation, predicate, extra_write) in [
            (Opcode::FSub, ICmpPred::Slt, false),
            (Opcode::FAdd, ICmpPred::Ult, false),
            (Opcode::FSub, ICmpPred::Slt, true),
        ] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("products", vec![I, I, I], vec![I], CallingConv::C);
            let mut b = m.build_function(id);
            let [pre, h, a, b2, back, out, err1, err2] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let z = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let shift = b.const_int(I, 3);
            let len = b.const_int(I, 12);
            let init = b.const_f64(1.0);
            let slot = b.create_slot(96, 8);
            let ptr = b.addr_of_slot(slot);
            for (idx, x) in [
                1e16, -1e16, 1.0, -0.0, -1.25, 1.0, 1.0, 1.0, 2.0, 0.5, 1.125, 1e-30,
            ]
            .into_iter()
            .enumerate()
            {
                let off = b.const_int(I, (idx * 8) as u128);
                let dst = b.ptr_offset(ptr, off);
                let v = b.const_f64(x);
                b.store(dst, v, 8);
            }
            b.jump(h);
            b.switch_to_block(h);
            let (pi, i) = b.phi(I, &[(pre, z)]);
            let (ps, s) = b.phi(F, &[(pre, init)]);
            let cont = b.icmp(predicate, i, b.param(0));
            b.branch(cont, a, out);
            b.switch_to_block(a);
            let x = b.add(b.param(1), i);
            let ok = b.icmp(ICmpPred::Ult, x, len);
            b.branch(ok, b2, err1);
            b.switch_to_block(b2);
            let o = b.binop(Opcode::Shl, InstFlags::NONE, x, shift);
            let p = b.ptr_offset(ptr, o);
            let left = b.load(p, F, 8);
            if extra_write {
                b.store(p, left, 8);
            }
            let y = b.add(i, b.param(2));
            let ok = b.icmp(ICmpPred::Ult, y, len);
            b.branch(ok, back, err2);
            b.switch_to_block(back);
            let o = b.binop(Opcode::Shl, InstFlags::NONE, y, shift);
            let p = b.ptr_offset(ptr, o);
            let right = b.load(p, F, 8);
            let prod = b.binop(Opcode::FMul, InstFlags::NONE, left, right);
            let sum = b.binop(operation, InstFlags::NONE, s, prod);
            let next = b.add(i, one);
            b.add_phi_incoming(pi, back, next);
            b.add_phi_incoming(ps, back, sum);
            b.jump(h);
            b.switch_to_block(out);
            let bits = b.cast(Opcode::Bitcast, s, I);
            b.ret(&[bits]);
            for (bb, idx, code) in [(err1, x, 0x100), (err2, y, 0x200)] {
                b.switch_to_block(bb);
                let reason = b.const_int(I, code);
                let result = b.add(reason, idx);
                b.ret(&[result]);
            }
            b.finish();
            let before = m.finish();
            let mut after = before.clone();
            let f = after.defined_func_mut(id).unwrap();
            let cfg = CfgInfo::compute(f);
            let dom = DomTree::compute(f, &cfg);
            let loops = LoopForest::compute(f, &cfg, &dom);
            assert_eq!(
                run(f, &cfg, &loops.loops[0], crate::Tier::Hot).is_some(),
                !extra_write
            );
            f.recompute_cfg();
            verify_module(&after).unwrap();
            for n in [-1, 0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, i64::MAX] {
                for (a, b) in [
                    (0, 5),
                    (1, 1),
                    (0, 0),
                    (2, 8),
                    (10, 7),
                    (0, -1),
                    (-1, 0),
                    (i64::MAX, 0),
                ] {
                    let args = [n, a, b].map(InterpValue::i64);
                    diff_check_module(&before, &after, id, &args, InterpConfig::default()).unwrap();
                }
            }
        }
    }
}
