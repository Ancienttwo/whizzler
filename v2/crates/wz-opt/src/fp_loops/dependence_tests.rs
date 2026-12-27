use super::*;
use crate::fuzz::{diff_check_module, diff_check_pass};
use Opcode::*;
use wz_ir::{
    CallingConv, FunctionBuilder, InterpConfig, InterpValue, ModuleBuilder, verify_module,
};
use wz_target::{OptLevel, TargetSpec};

const I: TypeId = TypeId::I64;
const F: TypeId = TypeId::F64;
const STRICT: InstFlags = InstFlags::NONE;

fn buffer(b: &mut FunctionBuilder<'_>, len: u32) -> ValueId {
    let slot = b.create_slot(8 * len, 8);
    let base = b.addr_of_slot(slot);
    for k in 0..len {
        let off = b.const_int(I, 8 * k as u128);
        let ptr = b.ptr_offset(base, off);
        let v = b.const_f64((f64::from(k % 13) - 5.0) / 17.);
        b.store(ptr, v, 8);
    }
    base
}
fn digest(b: &mut FunctionBuilder<'_>, base: ValueId, len: u32) -> ValueId {
    let mut result = b.const_int(I, 0);
    let factor = b.const_int(I, 673);
    for k in 0..len {
        let off = b.const_int(I, 8 * k as u128);
        let ptr = b.ptr_offset(base, off);
        let v = b.load(ptr, I, 8);
        let mixed = b.mul(result, factor);
        result = b.binop(Xor, STRICT, mixed, v);
    }
    result
}
fn at(b: &mut FunctionBuilder<'_>, base: ValueId, index: ValueId, shift: ValueId) -> ValueId {
    let off = b.binop(Shl, STRICT, index, shift);
    b.ptr_offset(base, off)
}

#[test]
fn adjacent_streams_preserve_aliases_and_reverse_order() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (reverse, gap, volatile) in [
        (true, None, false),
        (false, Some(0), false),
        (false, Some(1), false),
        (false, Some(2), false),
        (true, Some(1), false),
        (true, Some(2), false),
        (false, Some(3), false),
        (true, Some(3), false),
        (false, Some(16), false),
        (true, None, true),
    ] {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("carry", vec![I], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [entry, h, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let base = buffer(&mut b, 32);
        let mut streams = vec![base];
        if let Some(gap) = gap {
            let off = b.const_int(I, 8 * gap);
            streams.push(b.ptr_offset(base, off));
            // Check both sides of the signed distance guard.
            if reverse {
                streams.reverse();
            }
        }
        let limit = b.param(0);
        let one = b.const_int(I, 1);
        let three = b.const_int(I, 3);
        let start = b.const_int(I, if reverse { 14 } else { 1 });
        let k = b.const_f64(0.375);
        b.jump(h);
        b.switch_to_block(h);
        let (iv, i) = b.phi(I, &[(entry, start)]);
        let prev = b.binop(if reverse { Add } else { Sub }, STRICT, i, one);
        let mut state = k;
        for stream in streams {
            let read = at(&mut b, stream, prev, three);
            let v = b.load_with_flags(
                read,
                F,
                8,
                if volatile {
                    InstFlags::VOLATILE
                } else {
                    STRICT
                },
            );
            state = b.binop(FSub, STRICT, state, v);
            let dst = at(&mut b, stream, i, three);
            b.store(dst, state, 8);
        }
        let next = b.binop(if reverse { Sub } else { Add }, STRICT, i, one);
        b.add_phi_incoming(iv, h, next);
        let more = b.icmp(
            if reverse {
                ICmpPred::Sgt
            } else {
                ICmpPred::Slt
            },
            next,
            limit,
        );
        b.branch(more, h, exit);
        b.switch_to_block(exit);
        let result = digest(&mut b, base, 32);
        b.ret(&[result]);
        b.finish();
        let before = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &before,
            &FpLoops,
            fid,
            &[InterpValue::i64(7)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        verify_module(&after).unwrap();
        let f = after.defined_func(fid).unwrap();
        let carries = f
            .block_insts(h)
            .filter(|id| {
                let ins = f.insts[id.index()];
                ins.op == Phi && f.value_type(ins.result) == Some(F)
            })
            .count();
        assert_eq!(
            carries,
            if volatile {
                0
            } else {
                1 + usize::from(gap.is_some())
            }
        );
        for stop in [0, 1, 14, 15] {
            diff_check_module(
                &before,
                &after,
                fid,
                &[InterpValue::i64(stop)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}

#[test]
fn masked_accumulation_needs_contiguous_low_bits_and_private_intermediates() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (mask, shared, expected) in [
        (255, false, true),
        (0xffff_ffff, false, true),
        (0xab, false, false),
        (255, true, false),
    ] {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("accumulate", vec![I], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [entry, h, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let seed = b.param(0);
        let one = b.const_int(I, 1);
        let k = b.const_int(I, 0x3141_5927);
        let m = b.const_int(I, mask);
        let end = b.const_int(I, 20);
        b.jump(h);
        b.switch_to_block(h);
        let (counter, i) = b.phi(I, &[(entry, one)]);
        let (carry, mut acc) = b.phi(I, &[(entry, seed)]);
        let mut extra = one;
        for j in 0..3 {
            let prod = b.mul(acc, k);
            let y = b.binop(And, STRICT, seed, m);
            let t = b.binop(Xor, STRICT, prod, y);
            let z = b.binop(Xor, STRICT, t, i);
            acc = b.binop(And, STRICT, z, m);
            if j == 0 && shared {
                extra = acc
            }
        }
        let prior = b.func().inst_raw_operands(&def(b.func(), acc).unwrap())[0];
        let next = b.add(i, one);
        b.add_phi_incoming(carry, h, acc);
        b.add_phi_incoming(counter, h, next);
        let more = b.icmp(ICmpPred::Slt, next, end);
        b.branch(more, h, exit);
        b.switch_to_block(exit);
        let result = b.add(acc, extra);
        b.ret(&[result]);
        b.finish();
        let before = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &before,
            &FpLoops,
            fid,
            &[InterpValue::i64(-1)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        verify_module(&after).unwrap();
        let f = after.defined_func(fid).unwrap();
        assert_eq!(
            f.inst_raw_operands(&def(f, acc).unwrap())[0] != prior,
            expected
        );
        for n in [i64::MIN, 0, 32, 0x123456789ab, i64::MAX] {
            diff_check_module(
                &before,
                &after,
                fid,
                &[InterpValue::i64(n)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}

#[test]
fn independent_columns_keep_strict_order_and_scalar_tail() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (pitch, alias, volatile) in [
        (13, false, false),
        (11, true, false),
        (10, false, false),
        (11, false, true),
    ] {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("project", vec![I, I], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [pre, head, dot, mid, update, tail, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let row = b.param(0);
        let col = b.param(1);
        let rows = b.const_int(I, 7);
        let cols = b.const_int(I, 11);
        let stride = b.const_int(I, pitch);
        let one = b.const_int(I, 1);
        let three = b.const_int(I, 3);
        let initial = b.const_f64(0.125);
        let factor = b.const_f64(0.375);
        let a = buffer(&mut b, 91);
        let x = if alias { a } else { buffer(&mut b, 7) };
        let active = b.icmp(ICmpPred::Slt, row, rows);
        b.jump(head);
        b.switch_to_block(head);
        let (k, c) = b.phi(I, &[(pre, col)]);
        let after = b.add(c, one);
        b.branch(active, dot, mid);
        b.switch_to_block(dot);
        let (ri, i) = b.phi(I, &[(head, row)]);
        let (acc, s) = b.phi(F, &[(head, initial)]);
        let ptr = at(&mut b, x, i, three);
        let weight = b.load_with_flags(
            ptr,
            F,
            8,
            if volatile {
                InstFlags::VOLATILE
            } else {
                STRICT
            },
        );
        let off = b.mul(i, stride);
        let idx = b.add(c, off);
        let ptr = at(&mut b, a, idx, three);
        let elem = b.load(ptr, F, 8);
        let product = b.binop(FMul, STRICT, weight, elem);
        let sum = b.binop(FAdd, STRICT, s, product);
        let next = b.add(i, one);
        b.add_phi_incoming(ri, dot, next);
        b.add_phi_incoming(acc, dot, sum);
        let more = b.icmp(ICmpPred::Slt, next, rows);
        b.branch(more, dot, mid);
        b.switch_to_block(mid);
        let (_, total) = b.phi(F, &[(head, initial), (dot, sum)]);
        let scale = b.binop(FMul, STRICT, factor, total);
        b.branch(active, update, tail);
        b.switch_to_block(update);
        let (rj, j) = b.phi(I, &[(mid, row)]);
        let ptr = at(&mut b, x, j, three);
        let weight = b.load(ptr, F, 8);
        let delta = b.binop(FMul, STRICT, scale, weight);
        let off = b.mul(j, stride);
        let idx = b.add(c, off);
        let ptr = at(&mut b, a, idx, three);
        let old = b.load(ptr, F, 8);
        let new = b.binop(FSub, STRICT, old, delta);
        b.store(ptr, new, 8);
        let next = b.add(j, one);
        b.add_phi_incoming(rj, update, next);
        let more = b.icmp(ICmpPred::Slt, next, rows);
        b.branch(more, update, tail);
        b.switch_to_block(tail);
        b.add_phi_incoming(k, tail, after);
        let more = b.icmp(ICmpPred::Slt, after, cols);
        b.branch(more, head, exit);
        b.switch_to_block(exit);
        let hash = digest(&mut b, a, 91);
        let last = b.cast(Bitcast, total, I);
        let result = b.add(hash, last);
        b.ret(&[result]);
        b.finish();
        let before = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let args = |r, c| [InterpValue::i64(r), InterpValue::i64(c)];
        let after = diff_check_pass(
            &before,
            &FpLoops,
            fid,
            &args(0, 0),
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        verify_module(&after).unwrap();
        let f = after.defined_func(fid).unwrap();
        assert_eq!(
            f.insts
                .iter()
                .any(|i| i.op == FAdd && f.value_type(i.result) == Some(TypeId::V128_F64)),
            pitch >= 11 && !volatile
        );
        for r in [0, 2, 6, 7] {
            for c in 1..=10 {
                diff_check_module(&before, &after, fid, &args(r, c), InterpConfig::default())
                    .unwrap();
            }
        }
    }
}

#[path = "dependence_tests/prefixes.rs"]
mod prefixes;
