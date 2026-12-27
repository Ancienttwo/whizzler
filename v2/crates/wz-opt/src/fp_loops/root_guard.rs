//! A positive, bounded square root is often just a distance test. Reject
//! out-of-range inputs before the expensive operation. The comparison
//! with the rounded root remains authoritative near the upper boundary.
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{insert_const_int_before, value_use_counts};
use wz_ir::{ConstData, FCmpPred, ICmpPred};

fn number(f: &Function, raw: u32) -> Option<f64> {
    let v = ValueId::new(raw);
    if f.value_type(v) != Some(TypeId::F64) {
        return None;
    }
    let inst = def(f, v)?;
    match inst.op {
        Opcode::ConstZero => Some(0.0),
        Opcode::ConstFloat => match f.aux_consts.get(inst.ops_start as usize)? {
            ConstData::Float(bits) => Some(f64::from_bits(*bits as u64)),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn sink(
    f: &mut Function,
    g: &CfgInfo,
    lp: &LoopInfo,
    counts: &mut Option<Vec<u32>>,
) -> Option<()> {
    let head = lp.header;
    let first = f.insts[f.blocks[head.index()].last_inst.index()];
    if first.op != Opcode::Branch {
        return None;
    }
    let &[check, t, e] = f.inst_raw_operands(&first) else {
        return None;
    };
    let low = def(f, ValueId::new(check))?;
    if low.op != Opcode::FCmp || low.flags != InstFlags::NONE || low.aux != FCmpPred::Ogt as u16 {
        return None;
    }
    let &[r, z] = f.inst_raw_operands(&low) else {
        return None;
    };
    let root = ValueId::new(r);
    let sqrt = def(f, root)?;
    if sqrt.op != Opcode::FSqrt || sqrt.flags != InstFlags::NONE || number(f, z)? != 0.0 {
        return None;
    }
    let sqrt_id = InstId::new(f.value_meta(root)?.def);
    let low_id = InstId::new(f.value_meta(low.result)?.def);
    let guard = BlockId::new(t);
    let skip = BlockId::new(e);
    if f.inst_links[low_id.index()].block != head
        || f.inst_links[sqrt_id.index()].block != head
        || cfg_skip_phis(f, skip)
        || g.preds(guard) != [head]
        || !lp.blocks.contains(&guard)
        || guard == head
    {
        return None;
    }
    let mut body = f.block_insts(guard);
    let high_id = body.next()?;
    let high = f.insts[high_id.index()];
    let br = f.insts[body.next()?.index()];
    if body.next().is_some()
        || high.op != Opcode::FCmp
        || high.flags != InstFlags::NONE
        || high.aux != FCmpPred::Olt as u16
        || br.op != Opcode::Branch
    {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(&high) else {
        return None;
    };
    let &[cond, y, n] = f.inst_raw_operands(&br) else {
        return None;
    };
    let taken = BlockId::new(y);
    if cond != high.result.raw()
        || n != e
        || a != r
        || g.preds(taken) != [guard]
        || !lp.blocks.contains(&taken)
        || taken == head
        || taken == guard
    {
        return None;
    }
    let bound = number(f, b)?;
    let square = bound * bound;
    if bound <= 0.0 || !square.is_normal() {
        return None;
    }
    let uses = counts.get_or_insert_with(|| value_use_counts(f));
    let mut local = 2;
    for id in f.block_insts(taken) {
        for_each_inst_value_use(f, &f.insts[id.index()], |v| local += u32::from(v == root));
    }
    if uses[root.index()] != local
        || uses[low.result.index()] != 1
        || uses[high.result.index()] != 1
    {
        return None;
    }
    // Positive finite doubles are ordered by their unsigned encodings.
    // Subtracting one excludes both signed zeros, negative values and
    // NaNs. If x is above round(C*C), it exceeds the exact square too.
    let &[x] = f.inst_raw_operands(&sqrt) else {
        return None;
    };
    let i = TypeId::I64;
    let bits = before(f, low_id, Opcode::Bitcast, i, &[x], 0);
    let one = insert_const_int_before(f, low_id, i, 1);
    let max = insert_const_int_before(f, low_id, i, square.to_bits() as u128);
    let shifted = before(f, low_id, Opcode::Sub, i, &[bits.raw(), one.raw()], 0);
    let (ops_start, ops_len) = f.push_operands(&[shifted.raw(), max.raw()]);
    f.insts[low_id.index()] = Inst {
        op: Opcode::ICmp,
        aux: ICmpPred::Ult as u16,
        ops_start,
        ops_len,
        ..low
    };
    f.unlink_inst(sqrt_id);
    let moved = f.insert_inst_before(high_id, sqrt);
    f.values[root.index()].def = moved.raw();
    Some(())
}
fn cfg_skip_phis(f: &Function, bb: BlockId) -> bool {
    f.insts[f.blocks[bb.index()].first_inst.index()].op == Opcode::Phi
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{DomTree, LoopForest};
    use crate::fuzz::diff_check_module;
    use wz_ir::{
        CallingConv, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module,
    };

    #[test]
    fn filter_rechecks_the_rounded_root_and_preserves_other_uses() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (c, escape, accept) in [
            (0.35_f64, false, true),
            (4.0, false, true),
            (0.35, true, false),
            (f64::MAX, false, false),
            (0.0, false, false),
            (-2.0, false, false),
        ] {
            let mut m = ModuleBuilder::new(target);
            let i = TypeId::I64;
            let f = TypeId::F64;
            let id = m.declare_function("window", vec![f], vec![i], CallingConv::C);
            let mut b = m.build_function(id);
            let [pre, h, test, take, latch, out] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let x = b.param(0);
            let zero = b.const_float_bits(f, 0);
            let cap = b.const_float_bits(f, c.to_bits() as u128);
            let start = b.const_int(i, 0);
            let one = b.const_int(i, 1);
            let n = b.const_int(i, 3);
            let slot = b.create_slot(8, 8);
            let ptr = b.addr_of_slot(slot);
            b.store(ptr, start, 8);
            b.jump(h);
            b.switch_to_block(h);
            let (iv, k) = b.phi(i, &[(pre, start)]);
            let r = b.unop(Opcode::FSqrt, InstFlags::NONE, x);
            let positive = b.fcmp(FCmpPred::Ogt, r, zero);
            b.branch(positive, test, latch);
            b.switch_to_block(test);
            let inside = b.fcmp(FCmpPred::Olt, r, cap);
            b.branch(inside, take, latch);
            b.switch_to_block(take);
            let bits = b.cast(Opcode::Bitcast, r, i);
            b.store(ptr, bits, 8);
            b.jump(latch);
            b.switch_to_block(latch);
            if escape {
                b.store(ptr, r, 8);
            }
            let next = b.add(k, one);
            let go = b.icmp(ICmpPred::Ult, next, n);
            b.add_phi_incoming(iv, latch, next);
            b.branch(go, h, out);
            b.switch_to_block(out);
            let value = b.load(ptr, i, 8);
            b.ret(&[value]);
            b.finish();
            let before = m.finish();
            let mut after = before.clone();
            let fun = after.defined_func_mut(id).unwrap();
            let cfg = CfgInfo::compute(fun);
            let loops = LoopForest::compute(fun, &cfg, &DomTree::compute(fun, &cfg));
            assert_eq!(
                sink(fun, &cfg, &loops.loops[0], &mut None).is_some(),
                accept
            );
            verify_module(&after).unwrap();
            let square = c * c;
            for v in [
                0.,
                -0.,
                -2.,
                f64::MIN_POSITIVE,
                f64::from_bits(1),
                0.04,
                square.next_down(),
                square,
                square.next_up(),
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
            ] {
                diff_check_module(
                    &before,
                    &after,
                    id,
                    &[InterpValue::f64(v)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
