//! Break a chain of rounded multiplies on a loop-carried dependence.
//! For binary64, rounding commutes with scaling by a power of two when
//! both rounded products are normal. Keep the original evaluation for
//! subnormals, zero and non-finite values, including NaN payloads.
use super::*;
use crate::passes::util::{insert_const_int_before, split_block_before};
use wz_ir::ConstData;

const F: TypeId = TypeId::F64;
const I: TypeId = TypeId::I64;

fn scaled(f: &Function, inst: Inst) -> Option<(ValueId, f64)> {
    if inst.op != Opcode::FMul || f.value_type(inst.result)? != F || inst.flags != InstFlags::NONE {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(&inst) else {
        return None;
    };
    for (v, k) in [(a, b), (b, a)] {
        if let Some(c) = def(f, ValueId::new(k))
            && c.op == Opcode::ConstFloat
            && let Some(ConstData::Float(bits)) = f.aux_consts.get(c.ops_start as usize)
        {
            return Some((ValueId::new(v), f64::from_bits(*bits as u64)));
        }
    }
    None
}

fn candidate(f: &Function, bb: BlockId, id: InstId) -> Option<(ValueId, f64)> {
    let (inner, power) = scaled(f, f.insts[id.index()])?;
    if !(0.0..1.0).contains(&power) || !power.is_normal() || power.to_bits().trailing_zeros() < 52 {
        return None;
    }
    let (x, c) = scaled(f, def(f, inner)?)?;
    // A contraction cannot overflow a finite input. Scaling the
    // coefficient itself must be exact, without entering the subnormal range.
    if c.abs() > 1. || !(c * power).is_normal() {
        return None;
    }
    let source = def(f, x)?;
    if source.op != Opcode::FMul
        || f.inst_links[f.value_meta(x)?.def as usize].block != bb
        || !f
            .inst_raw_operands(&source)
            .iter()
            .all(|&w| def(f, ValueId::new(w)).is_some_and(|i| i.op == Opcode::Phi))
    {
        return None;
    }
    Some((x, c * power))
}

fn term(f: &mut Function, bb: BlockId, op: Opcode, args: &[u32]) -> InstId {
    let (ops_start, ops_len) = f.push_operands(args);
    f.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    )
}

pub(super) fn transform(f: &mut Function, lp: &LoopInfo) -> bool {
    let [bb] = lp.latches[..] else { return false };
    let Some(pre) = lp.preheader else {
        return false;
    };
    if f.blocks[pre.index()].region.is_valid()
        || !matches!(
            f.insts[f.blocks[bb.index()].last_inst.index()].op,
            Opcode::Branch | Opcode::Jump
        )
    {
        return false;
    }
    let Some((id, x, c)) = f
        .block_insts(bb)
        .find_map(|id| candidate(f, bb, id).map(|(x, c)| (id, x, c)))
    else {
        return false;
    };
    let preterm = f.blocks[pre.index()].last_inst;
    let k = fraction::factor(f, preterm, c);
    let mask = insert_const_int_before(f, preterm, I, i64::MAX as u128);
    let min = insert_const_int_before(f, preterm, I, f64::MIN_POSITIVE.to_bits() as u128);
    let limit = insert_const_int_before(
        f,
        preterm,
        I,
        (f64::INFINITY.to_bits() - f64::MIN_POSITIVE.to_bits()) as u128,
    );
    let fast = before(f, id, Opcode::FMul, F, &[x.raw(), k.raw()], 0);
    let bits = before(f, id, Opcode::Bitcast, I, &[fast.raw()], 0);
    let abs = before(f, id, Opcode::And, I, &[bits.raw(), mask.raw()], 0);
    let offset = before(f, id, Opcode::Sub, I, &[abs.raw(), min.raw()], 0);
    let normal = before(
        f,
        id,
        Opcode::ICmp,
        TypeId::I1,
        &[offset.raw(), limit.raw()],
        ICmpPred::Ult as u16,
    );
    guarded(f, bb, id, fast, normal);
    true
}

fn guarded(f: &mut Function, bb: BlockId, id: InstId, fast: ValueId, normal: ValueId) {
    let cont = split_block_before(f, bb, id);
    let slow = f.create_block();
    let jump = term(f, slow, Opcode::Jump, &[cont.raw()]);
    let original = f.insts[id.index()];
    let operands = f.inst_raw_operands(&original).to_vec();
    let exact = before(f, jump, original.op, F, &operands, 0);
    let (ops_start, ops_len) = f.push_operands(&[bb.raw(), fast.raw(), slow.raw(), exact.raw()]);
    f.insts[id.index()] = Inst {
        op: Opcode::Phi,
        ops_start,
        ops_len,
        aux: 0,
        ..original
    };
    term(
        f,
        bb,
        Opcode::Branch,
        &[normal.raw(), cont.raw(), slow.raw()],
    );
    for (block, _, _) in &mut f.branch_weights {
        if *block == bb {
            *block = cont;
        }
    }
    f.branch_weights.push((bb, 128, 1));
}

// Split 1/d for d = (2^k - 1) * 2^j. The high part is 2^(-k-j).
// The remaining part is hi/(2^k - 1). Its error after multiplying by
// d must be at most 2^(-k-54), checked by a single, exact cancellation.
// For a normal quotient in binade e, a midpoint times d is an odd
// multiple of 2^(e-53+j). The numerator is an even multiple. Hence
// the result is at least 2^(e-53)/(2^k - 1) away from a midpoint.
// Our error is strictly smaller, even at the high end of the binade.
// Multiplication by hi must itself be exact. Use hardware division
// when the scaled value could underflow, or for an unordered input.
fn reciprocal(d: f64) -> Option<(f64, f64)> {
    let n = d as u64;
    if !(3..1u64 << 52).contains(&n) || d != n as f64 {
        return None;
    }
    let odd = n >> n.trailing_zeros();
    if odd == 1 || !(odd + 1).is_power_of_two() {
        return None;
    }
    let rem = 1. / (odd + 1) as f64;
    let hi = rem / (1u64 << n.trailing_zeros()) as f64;
    let lo = hi / odd as f64;
    (d.mul_add(lo, -rem).abs() <= rem * (f64::EPSILON * 0.25)).then_some((hi, lo))
}

fn divisor(f: &Function, i: Inst) -> Option<(ValueId, f64, f64)> {
    use Opcode::*;
    if i.op != FDiv || i.flags != InstFlags::NONE || f.value_type(i.result)? != F {
        return None;
    }
    let &[x, c] = f.inst_raw_operands(&i) else {
        return None;
    };
    let x = ValueId::new(x);
    let add = def(f, x)?;
    if !matches!(add.op, FAdd | FSub)
        || add.flags != InstFlags::NONE
        || !f
            .inst_raw_operands(&add)
            .iter()
            .any(|&v| def(f, ValueId::new(v)).is_some_and(|op| op.op == FMul))
    {
        return None;
    }
    let factor = def(f, ValueId::new(c))?;
    if factor.op != ConstFloat {
        return None;
    }
    let ConstData::Float(bits) = f.aux_consts.get(factor.ops_start as usize)? else {
        return None;
    };
    let (hi, lo) = reciprocal(f64::from_bits(*bits as u64))?;
    Some((x, hi, lo))
}

// Shorten loop-carried multiply/add/divide chains. Process the last
// division first so preceding instructions keep their original block.
pub(super) fn divide(f: &mut Function, lp: &LoopInfo) -> bool {
    use Opcode::*;
    if lp.blocks.len() > 32 {
        return false;
    }
    let src = &*f;
    let candidates = lp
        .blocks
        .iter()
        .copied()
        .filter(|b| {
            let block = &f.blocks[b.index()];
            !block.cold
                && !block.region.is_valid()
                && matches!(f.insts[block.last_inst.index()].op, Branch | Jump)
        })
        .flat_map(|bb| {
            f.block_insts(bb)
                .filter_map(move |id| Some((bb, id, divisor(src, src.insts[id.index()])?)))
        })
        .take(4)
        .collect::<Vec<_>>();
    for &(bb, id, (x, hi, lo)) in candidates.iter().rev() {
        let limit = fraction::factor(f, id, f64::MIN_POSITIVE / hi);
        let h = fraction::factor(f, id, hi);
        let l = fraction::factor(f, id, lo);
        let abs = before(f, id, FAbs, F, &[x.raw()], 0);
        let ok = before(
            f,
            id,
            FCmp,
            TypeId::I1,
            &[abs.raw(), limit.raw()],
            wz_ir::FCmpPred::Oge as u16,
        );
        let prod = before(f, id, FMul, F, &[x.raw(), h.raw()], 0);
        let fast = before(f, id, Fma, F, &[x.raw(), l.raw(), prod.raw()], 0);
        guarded(f, bb, id, fast, ok);
    }
    !candidates.is_empty()
}

// A strict arithmetic result has already quieted any signaling NaN.
// Multiplication by positive one then preserves all bits, including
// signed zero. Do not apply this to parameters, loads or negations.
pub(super) fn remove_unit_scales(f: &mut Function) -> bool {
    let mut map = FxHashMap::default();
    for (i, link) in f.insts.iter().zip(&f.inst_links) {
        if i.op != Opcode::FMul || !link.block.is_valid() {
            continue;
        }
        if let Some((v, 1.0)) = scaled(f, *i)
            && let Some(src) = def(f, v)
            && src.flags == InstFlags::NONE
            && matches!(
                src.op,
                Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv
            )
            && !scaled(f, src).is_some_and(|(_, factor)| factor == 1.0)
        {
            map.insert(i.result, v);
        }
    }
    if map.is_empty() {
        return false;
    }
    batch_replace_uses(f, &map);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};
    #[test]
    fn scale_guard_preserves_double_rounding_and_exceptional_values() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (c, power, ok) in [
            (0.1, 0.5, true),
            (-0.7, 0.25, true),
            (2.0, 0.5, false),
            (0.1, 0.3, false),
            (f64::MIN_POSITIVE, 0.5, false),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("scale", vec![F], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let [entry, head, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let seed = b.param(0);
            let one = b.const_f64(1.);
            let k = b.const_f64(c);
            let h = b.const_f64(power);
            let zero = b.const_int(I, 0);
            let step = b.const_int(I, 1);
            let n = b.const_int(I, 3);
            b.jump(head);
            b.switch_to_block(head);
            let (iv, i) = b.phi(I, &[(entry, zero)]);
            let (px, x) = b.phi(F, &[(entry, seed)]);
            let (py, y) = b.phi(F, &[(entry, one)]);
            let prod = b.binop(Opcode::FMul, InstFlags::NONE, x, y);
            let mid = b.binop(Opcode::FMul, InstFlags::NONE, prod, k);
            let value = b.binop(Opcode::FMul, InstFlags::NONE, mid, h);
            let bits = b.cast(Opcode::Bitcast, value, I);
            let next = b.add(i, step);
            let again = b.icmp(ICmpPred::Slt, next, n);
            b.branch(again, head, exit);
            b.add_phi_incoming(iv, head, next);
            b.add_phi_incoming(px, head, value);
            b.add_phi_incoming(py, head, one);
            b.switch_to_block(exit);
            b.ret(&[bits]);
            b.finish();
            let m = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &m,
                &FpLoops,
                id,
                &[InterpValue::f64(3.1)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            assert_eq!(after.defined_func(id).unwrap().blocks.len() > 3, ok);
            for val in [
                0.,
                -0.,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::from_bits(0x7ff8_0000_0000_1234),
                -1e-302,
                1e-304,
                f64::MAX,
                f64::MIN_POSITIVE,
                f64::from_bits(1),
            ] {
                diff_check_module(
                    &m,
                    &after,
                    id,
                    &[InterpValue::f64(val)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn unit_scale_requires_a_quiet_arithmetic_input() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (arithmetic, factor, expected) in
            [(true, 1., true), (false, 1., false), (true, -1., false)]
        {
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("unit", vec![F], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let entry = b.create_block();
            b.switch_to_block(entry);
            let x = b.param(0);
            let c = b.const_f64(factor);
            let v = if arithmetic {
                b.binop(Opcode::FAdd, InstFlags::NONE, x, x)
            } else {
                x
            };
            let y = b.binop(Opcode::FMul, InstFlags::NONE, c, v);
            let bits = b.cast(Opcode::Bitcast, y, I);
            b.ret(&[bits]);
            b.finish();
            let m = mb.finish();
            let mut new = m.clone();
            let f = new.defined_func_mut(id).unwrap();
            assert_eq!(remove_unit_scales(f), expected);
            assert_eq!(
                f.inst_raw_operands(&def(f, bits).unwrap()),
                [if expected { v } else { y }.raw()]
            );
            verify_module(&new).unwrap();
            for x in [
                -0.,
                f64::from_bits(1),
                -2.25,
                f64::INFINITY,
                f64::from_bits(0x7ff00000000000a5),
                f64::NAN,
            ] {
                diff_check_module(
                    &m,
                    &new,
                    id,
                    &[InterpValue::f64(x)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
    #[test]
    fn split_reciprocal_agrees_at_binade_and_underflow_boundaries() {
        let mut state = 11u64;
        assert!(reciprocal(7.).is_some());
        for d in [-7., 0., 0.5, 1., 2., 5., 8., f64::NAN, f64::INFINITY] {
            assert!(reciprocal(d).is_none());
        }
        for k in 2..=52 {
            for j in [0, (52 - k) / 2, 52 - k] {
                let d = (((1u64 << k) - 1) << j) as f64;
                let Some((h, l)) = reciprocal(d) else {
                    continue;
                };
                let check = |x: f64| {
                    if x.abs() >= f64::MIN_POSITIVE / h {
                        assert_eq!(
                            x.mul_add(l, x * h).to_bits(),
                            (x / d).to_bits(),
                            "{x} / {d}"
                        );
                    }
                };
                for bits in [
                    (f64::MIN_POSITIVE / h).to_bits(),
                    d.to_bits(),
                    f64::MAX.to_bits(),
                    1f64.to_bits(),
                ] {
                    for n in -32..=32 {
                        let x = f64::from_bits(bits.wrapping_add_signed(n));
                        check(x);
                        check(-x);
                    }
                }
                for _ in 0..4096 {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    check(f64::from_bits(state));
                }
            }
        }
    }

    #[test]
    fn guarded_divisions_preserve_both_chains_and_their_scalar_fallbacks() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (d, rewrite) in [(7., true), (28., true), (9., false)] {
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("series", vec![F, F], vec![I, I], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let [entry, head, out] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let [zero, one, end] = [0, 1, 17].map(|i| b.const_int(I, i));
            let k = b.const_f64(d - 1.);
            let divisor = b.const_f64(d);
            let first = b.param(0);
            let second = b.param(1);
            b.jump(head);
            b.switch_to_block(head);
            let (pos, i) = b.phi(I, &[(entry, zero)]);
            let (a, x) = b.phi(F, &[(entry, first)]);
            let (c, y) = b.phi(F, &[(entry, second)]);
            let [p, q] = [(x, second), (y, first)].map(|(old, step)| {
                let v = b.binop(Opcode::FMul, InstFlags::NONE, k, old);
                let sum = b.binop(Opcode::FAdd, InstFlags::NONE, v, step);
                b.binop(Opcode::FDiv, InstFlags::NONE, sum, divisor)
            });
            let next = b.add(i, one);
            b.add_phi_incoming(a, head, p);
            b.add_phi_incoming(c, head, q);
            b.add_phi_incoming(pos, head, next);
            let again = b.icmp(ICmpPred::Slt, next, end);
            b.branch(again, head, out);
            b.switch_to_block(out);
            let bits = [p, q].map(|v| b.cast(Opcode::Bitcast, v, I));
            b.ret(&bits);
            b.finish();
            let old = mb.finish();
            let args = |x, y| [InterpValue::f64(x), InterpValue::f64(y)];
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &old,
                &FpLoops,
                id,
                &args(8., 3.),
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            assert_eq!(
                after
                    .defined_func(id)
                    .unwrap()
                    .insts
                    .iter()
                    .filter(|i| i.op == Opcode::Fma)
                    .count(),
                if rewrite { 2 } else { 0 }
            );
            for x in [
                -0.,
                -1.,
                f64::MAX,
                f64::MIN_POSITIVE,
                f64::from_bits(1),
                f64::INFINITY,
                f64::NAN,
            ] {
                for y in [0., -0., -1e-306, 11.5] {
                    diff_check_module(&old, &after, id, &args(x, y), InterpConfig::default())
                        .unwrap();
                }
            }
        }
    }
}
