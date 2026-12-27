//! Vectorize independent products feeding a left-to-right sum. Fold the
//! lanes in source order, so rounding is independent of the vector width.
use super::*;
use crate::analysis::ColdTierMap;
use crate::passes::util::{
    batch_unlink_insts_clean, const_int_of, insert_const_int_before, value_use_counts,
};
const F: TypeId = TypeId::F64;
const I: TypeId = TypeId::I64;
const V: TypeId = TypeId::V128_F64;

fn args(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let i = def(f, v)?;
    let &[a, b] = f.inst_raw_operands(&i) else {
        return None;
    };
    (i.op == op && i.flags == InstFlags::NONE).then_some((ValueId::new(a), ValueId::new(b)))
}

// The index may include invariant offsets. The unique variable term
// must advance one element per iteration, with no narrowing casts.
fn consecutive(f: &Function, h: BlockId, iv: ValueId, ptr: ValueId) -> Option<()> {
    let invariant = |v| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM) || f.inst_links[m.def as usize].block != h
        })
    };
    let (base, off) = args(f, ptr, Opcode::PtrOffset)?;
    let (mut i, bits) = args(f, off, Opcode::Shl)?;
    if !invariant(base) || const_int_of(f, bits)?.0 != 3 || f.value_type(i)? != I {
        return None;
    }
    for _ in 0..4 {
        if i == iv {
            return Some(());
        }
        let (a, b) = args(f, i, Opcode::Add)?;
        i = if invariant(b) {
            a
        } else if invariant(a) {
            b
        } else {
            return None;
        };
    }
    None
}

pub(super) fn transform(
    f: &mut Function,
    lp: &LoopInfo,
    tiers: &ColdTierMap,
    counts: &mut Option<Vec<u32>>,
) -> Option<()> {
    use Opcode::*;
    let s = series::counted(f, lp, tiers)?;
    let h = s.head;
    let trips = s.end - s.begin;
    if trips < 16 || !trips.is_multiple_of(8) {
        return None;
    }
    let inst = |v| Some(InstId::new(f.value_meta(v)?.def));
    let next = incoming(f, def(f, s.iv)?, h)?;
    let step = inst(next)?;
    let term = f.blocks[h.index()].last_inst;
    let cmp = f.inst_links[term.index()].prev;
    let sum = f.inst_links[cmp.index()].prev;
    if !sum.is_valid() || f.insts[cmp.index()].op != ICmp || f.inst_links[step.index()].block != h {
        return None;
    }
    let total = f.insts[sum.index()].result;
    let (acc, product) = args(f, total, FAdd)?;
    let phi = def(f, acc)?;
    if phi.op != Phi
        || phi.ops_len != 4
        || incoming(f, phi, h)? != total
        || f.inst_links[inst(acc)?.index()].block != h
        || f.value_type(acc)? != F
        || def(f, product)?.op != FMul
    {
        return None;
    }
    let mut dead = Vec::new();
    let mut values = FxHashSet::default();
    for (n, id) in f.block_insts(h).enumerate() {
        if n > 24 {
            return None;
        }
        if id == sum {
            break;
        }
        let op = f.insts[id.index()];
        if op.flags != InstFlags::NONE {
            return None;
        }
        let v = op.result;
        match op.op {
            Phi if v == s.iv || v == acc => continue,
            Shl | PtrOffset | Add => continue,
            Load if f.value_type(v)? == F => {
                let &[ptr, 8] = f.inst_raw_operands(&op) else {
                    return None;
                };
                consecutive(f, h, s.iv, ValueId::new(ptr))?;
            }
            FSub | FAdd | FMul if f.value_type(v)? == F => {
                if !f
                    .inst_raw_operands(&op)
                    .iter()
                    .all(|&x| values.contains(&ValueId::new(x)))
                {
                    return None;
                }
            }
            _ => return None,
        }
        values.insert(v);
        dead.push(id);
    }
    if !values.contains(&product) || dead.len() > 6 {
        return None;
    }
    // Only the final sum may escape the loop. No cloned address or
    // intermediate is allowed to have an observable scalar live-out.
    let uses = counts.get_or_insert_with(|| value_use_counts(f));
    let mut local = FxHashMap::default();
    for id in f.block_insts(h) {
        for_each_inst_value_use(f, &f.insts[id.index()], |v| {
            *local.entry(v).or_insert(0u32) += 1
        });
    }
    if local.get(&next) != Some(&2)
        || f.block_insts(h).any(|id| {
            let v = f.insts[id.index()].result;
            v.is_valid() && v != total && uses[v.index()] != local.get(&v).copied().unwrap_or(0)
        })
    {
        return None;
    }
    let mut products = Vec::new();
    for pair in 0..4 {
        let mut wide = FxHashMap::default();
        let offset = insert_const_int_before(f, sum, I, 16 * pair);
        for &id in &dead {
            let op = f.insts[id.index()];
            let raw = f.inst_raw_operands(&op);
            let (x, y) = (raw[0], raw[1]);
            let v = if op.op == Load {
                let ptr = if pair == 0 {
                    ValueId::new(x)
                } else {
                    before(f, sum, PtrOffset, TypeId::PTR, &[x, offset.raw()], 0)
                };
                before(f, sum, Load, V, &[ptr.raw(), 8], 0)
            } else {
                before(f, sum, op.op, V, &[wide[&x], wide[&y]], 0)
            };
            wide.insert(op.result.raw(), v.raw());
        }
        products.push(wide[&product.raw()]);
    }
    let mut running = acc;
    for (n, v) in products.into_iter().enumerate() {
        for lane in 0..2 {
            let x = before(f, sum, VecExtractLane, F, &[v], lane);
            let args = [running.raw(), x.raw()];
            if n == 3 && lane == 1 {
                let ops = f.push_operands(&args);
                (f.insts[sum.index()].ops_start, f.insts[sum.index()].ops_len) = ops;
            } else {
                running = before(f, sum, FAdd, F, &args, 0);
            }
        }
    }
    latch_iv::move_inst_before(f, step, cmp);
    let width = insert_const_int_before(f, step, I, 8);
    let ops = f.push_operands(&[s.iv.raw(), width.raw()]);
    (
        f.insts[step.index()].ops_start,
        f.insts[step.index()].ops_len,
    ) = ops;
    batch_unlink_insts_clean(f, &dead);
    Some(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};
    #[test]
    fn ordered_products_preserve_rounding_and_refuse_partial_groups() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (count, escape, volatile) in [
            (24, false, false),
            (23, false, false),
            (16, true, false),
            (16, false, true),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function("products", vec![I], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(fid);
            let [entry, h, out] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let arg = b.param(0);
            let seed = b.cast(Opcode::Bitcast, arg, F);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let limit = b.const_int(I, count);
            let slot = b.create_slot(26 * 8, 8);
            let base = b.addr_of_slot(slot);
            for j in 0..26 {
                let off = b.const_int(I, j * 8);
                let ptr = b.ptr_offset(base, off);
                let c = b.const_f64(if j % 3 == 0 { 1.0e10 } else { 0.05 * j as f64 });
                b.store(ptr, c, 8);
            }
            b.jump(h);
            b.switch_to_block(h);
            let (ctr, i) = b.phi(I, &[(entry, zero)]);
            let (acc, s) = b.phi(F, &[(entry, seed)]);
            let next = b.add(i, one);
            let j = b.add(i, one);
            let [a, c] = [i, j].map(|idx| {
                let offset = b.binop(Opcode::Shl, InstFlags::NONE, idx, three);
                let ptr = b.ptr_offset(base, offset);
                b.load_with_flags(
                    ptr,
                    F,
                    8,
                    if volatile {
                        InstFlags::VOLATILE
                    } else {
                        InstFlags::NONE
                    },
                )
            });
            let delta = b.binop(Opcode::FSub, InstFlags::NONE, a, c);
            let prod = b.binop(Opcode::FMul, InstFlags::NONE, delta, delta);
            let total = b.binop(Opcode::FAdd, InstFlags::NONE, s, prod);
            b.add_phi_incoming(ctr, h, next);
            b.add_phi_incoming(acc, h, total);
            let more = b.icmp(ICmpPred::Slt, next, limit);
            b.branch(more, h, out);
            b.switch_to_block(out);
            let bits = b.cast(Opcode::Bitcast, if escape { prod } else { total }, I);
            b.ret(&[bits]);
            b.finish();
            let m = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let args = |x: f64| [InterpValue::i64(x.to_bits() as i64)];
            let after =
                diff_check_pass(&m, &FpLoops, fid, &args(5.0), cfg, InterpConfig::default())
                    .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(h)
                    .filter(|id| {
                        let i = f.insts[id.index()];
                        i.op == Opcode::FMul && f.value_type(i.result) == Some(V)
                    })
                    .count(),
                if count == 24 { 4 } else { 0 }
            );
            for x in [0., -0., -1.0e20, f64::MIN_POSITIVE, 1.0e30] {
                diff_check_module(&m, &after, fid, &args(x), InterpConfig::default()).unwrap();
            }
        }
    }
}
