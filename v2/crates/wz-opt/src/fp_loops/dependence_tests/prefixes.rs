//! Exercise the generated prefix and scalar replay with the same IR interpreter.
use super::*;
use wz_ir::FuncId;

fn check(mb: ModuleBuilder, fid: FuncId, params: &[i64], vector: Option<TypeId>) -> Module {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let before = mb.finish();
    verify_module(&before).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let args = |i: usize| {
        params
            .get(i)
            .map(|v| InterpValue::i64(*v))
            .into_iter()
            .collect::<Vec<_>>()
    };
    let after = diff_check_pass(
        &before,
        &FpLoops,
        fid,
        &args(0),
        cfg,
        InterpConfig::default(),
    )
    .unwrap();
    verify_module(&after).unwrap();
    let f = after.defined_func(fid).unwrap();
    let found = f.insts.iter().find_map(|i| {
        if i.op != Load {
            return None;
        }
        f.value_type(i.result)
            .filter(|t| matches!(*t, TypeId::V128_F64 | TypeId::V128_I64))
    });
    assert_eq!(found, vector);
    for i in 1..params.len() {
        diff_check_module(&before, &after, fid, &args(i), InterpConfig::default()).unwrap();
    }
    after
}

fn integers(b: &mut FunctionBuilder<'_>, len: u32) -> ValueId {
    let slot = b.create_slot(len * 8, 8);
    let p = b.addr_of_slot(slot);
    for i in 0..len {
        let o = b.const_int(I, u128::from(8 * i));
        let dst = b.ptr_offset(p, o);
        let v = b.const_int(
            I,
            u128::from(u64::from(i + 7).wrapping_mul(0x9e3779b97f4a7c15)),
        );
        b.store(dst, v, 8);
    }
    p
}

#[test]
fn descending_update_reads_higher_pairs_first_and_replays_bad_indices() {
    for alias in [false, true] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("descending", vec![I], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [pre, h, mid, back, fail, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let base = integers(&mut b, 37);
        let bias = if alias {
            let offset = b.const_int(I, 35 * 8);
            b.ptr_offset(base, offset)
        } else {
            integers(&mut b, 1)
        };
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let three = b.const_int(I, 3);
        let size = b.const_int(I, 37);
        let last = b.const_int(I, 36);
        let gap = b.param(0);
        let count = b.sub(size, gap);
        let enter = b.icmp(ICmpPred::Slt, zero, count);
        b.branch(enter, h, out);
        b.switch_to_block(h);
        let (phi, i) = b.phi(I, &[(pre, zero)]);
        let j = b.sub(last, i);
        let within = b.icmp(ICmpPred::Ult, j, size);
        b.branch(within, mid, fail);
        b.switch_to_block(mid);
        let k = b.sub(j, gap);
        let safe = b.icmp(ICmpPred::Ult, k, size);
        b.branch(safe, back, fail);
        b.switch_to_block(back);
        let dst = at(&mut b, base, j, three);
        let src = at(&mut b, base, k, three);
        let x = b.load(dst, I, 8);
        let offset = b.load(bias, I, 8);
        let y = b.load(src, I, 8);
        let candidate = b.add(offset, y);
        let larger = b.icmp(ICmpPred::Sgt, x, candidate);
        let win = b.select(larger, x, candidate);
        b.store(dst, win, 8);
        let next = b.add(i, one);
        b.add_phi_incoming(phi, back, next);
        let more = b.icmp(ICmpPred::Slt, next, count);
        b.branch(more, h, out);
        b.switch_to_block(fail);
        b.ret(&[one]);
        b.switch_to_block(out);
        let result = digest(&mut b, base, 37);
        b.ret(&[result]);
        b.finish();
        check(
            mb,
            fid,
            &[1, 0, 2, 3, 7, 8, 9, 21, 28, 29, 36, 37, 38, -1, i64::MIN],
            Some(TypeId::V128_I64),
        );
    }
}

#[test]
fn forward_update_checks_both_overlap_directions_and_mutable_scalar() {
    for (dst, src, pivot, flags) in [
        (0, 40, 76, STRICT),
        (0, 40, 17, STRICT),
        (0, 0, 2, STRICT),
        (1, 0, 76, STRICT),
        (0, 1, 76, STRICT),
        (0, 40, 76, InstFlags::VOLATILE),
    ] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("forward", vec![], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [pre, h, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let base = integers(&mut b, 80);
        let off = b.const_int(I, pivot * 8);
        let scalar = b.ptr_offset(base, off);
        let a = b.const_int(I, dst);
        let c = b.const_int(I, src);
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let shift = b.const_int(I, 3);
        let end = b.const_int(I, 35);
        b.jump(h);
        b.switch_to_block(h);
        let (phi, i) = b.phi(I, &[(pre, zero)]);
        let j = b.add(i, a);
        let k = b.add(i, c);
        let p = at(&mut b, base, j, shift);
        let q = at(&mut b, base, k, shift);
        let x = b.load(p, I, 8);
        let bias = b.load_with_flags(scalar, I, 8, flags);
        let y = b.load(q, I, 8);
        let alt = b.add(bias, y);
        let keep = b.icmp(ICmpPred::Ult, x, alt);
        let best = b.select(keep, x, alt);
        b.store(p, best, 8);
        let next = b.add(i, one);
        b.add_phi_incoming(phi, h, next);
        let again = b.icmp(ICmpPred::Slt, next, end);
        b.branch(again, h, out);
        b.switch_to_block(out);
        let result = digest(&mut b, base, 80);
        b.ret(&[result]);
        b.finish();
        check(mb, fid, &[], (flags == STRICT).then_some(TypeId::V128_I64));
    }
}

#[test]
fn opposing_reduction_keeps_wrapping_ramp_reversed_lanes_and_error_edge() {
    for pred in [ICmpPred::Sgt, ICmpPred::Ult] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("opposing", vec![I], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [pre, h, back, bad, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let base = integers(&mut b, 40);
        let end = b.param(0);
        let start = b.const_int(I, 1);
        let shift = b.const_int(I, 3);
        let bound = b.const_int(I, 40);
        let slope = b.const_int(I, 0x9e3779b97f4a7c15);
        let bias = b.const_int(I, 17);
        let init = b.const_int(
            I,
            if pred == ICmpPred::Sgt {
                1 << 63
            } else {
                u64::MAX.into()
            },
        );
        let enter = b.icmp(ICmpPred::Slt, start, end);
        b.branch(enter, h, out);
        b.switch_to_block(h);
        let (phi, i) = b.phi(I, &[(pre, start)]);
        let (carry, sum) = b.phi(I, &[(pre, init)]);
        let j = b.sub(end, i);
        let ok = b.icmp(ICmpPred::Ult, j, bound);
        b.branch(ok, back, bad);
        b.switch_to_block(back);
        let p = at(&mut b, base, i, shift);
        let q = at(&mut b, base, j, shift);
        let x = b.load(p, I, 8);
        let y = b.load(q, I, 8);
        let k = b.mul(i, slope);
        let a = b.add(x, k);
        let z = b.add(a, y);
        let v = b.sub(z, bias);
        let keep = b.icmp(pred, sum, v);
        let win = b.select(keep, sum, v);
        b.add_phi_incoming(carry, back, win);
        let next = b.add(i, start);
        b.add_phi_incoming(phi, back, next);
        let more = b.icmp(ICmpPred::Slt, next, end);
        b.branch(more, h, out);
        b.switch_to_block(bad);
        b.ret(&[bias]);
        b.switch_to_block(out);
        let (_, result) = b.phi(I, &[(pre, init), (back, win)]);
        b.ret(&[result]);
        b.finish();
        check(
            mb,
            fid,
            &[39, 1, 2, 8, 9, 10, 16, 17, 18, 40, 41, -1],
            Some(TypeId::V128_I64),
        );
    }
}

#[test]
fn sliding_dots_preserve_scalar_taps_prefix_remainder_and_overlaps() {
    for (n, taps, alias) in [
        (46, 6u32, 0),
        (47, 6, 0),
        (47, 6, 1),
        (47, 6, 2),
        (23, 6, 0),
        (53, 10, 0),
    ] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("dots", vec![], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [pre, h, col, body, tail, fail, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let source = buffer(&mut b, n);
        let weights = buffer(&mut b, n);
        let dest = match alias {
            1 => source,
            2 => weights,
            _ => buffer(&mut b, n),
        };
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let shift = b.const_int(I, 3);
        let seed = b.const_f64(-0.0);
        let size = b.const_int(I, n.into());
        let width = b.const_int(I, taps.into());
        b.jump(h);
        b.switch_to_block(h);
        let (phi, i) = b.phi(I, &[(pre, zero)]);
        let next = b.add(i, one);
        b.add_phi_incoming(phi, tail, next);
        let early = b.icmp(ICmpPred::Slt, next, width);
        let cap = b.select(early, next, width);
        let any = b.icmp(ICmpPred::Slt, zero, cap);
        b.branch(any, col, tail);
        b.switch_to_block(col);
        let (step, j) = b.phi(I, &[(h, zero)]);
        let (acc, prev) = b.phi(F, &[(h, seed)]);
        let index = b.sub(i, j);
        let ok = b.icmp(ICmpPred::Ult, index, size);
        b.branch(ok, body, fail);
        b.switch_to_block(body);
        let a = at(&mut b, weights, j, shift);
        let c = at(&mut b, source, index, shift);
        let w = b.load(a, F, 8);
        let x = b.load(c, F, 8);
        let product = b.binop(FMul, STRICT, w, x);
        let sum = b.binop(FAdd, STRICT, prev, product);
        b.add_phi_incoming(acc, body, sum);
        let count = b.add(j, one);
        b.add_phi_incoming(step, body, count);
        let more = b.icmp(ICmpPred::Slt, count, cap);
        b.branch(more, col, tail);
        b.switch_to_block(tail);
        let (_, v) = b.phi(F, &[(h, seed), (body, sum)]);
        let p = at(&mut b, dest, i, shift);
        b.store(p, v, 8);
        let again = b.icmp(ICmpPred::Slt, next, size);
        b.branch(again, h, out);
        b.switch_to_block(fail);
        b.ret(&[one]);
        b.switch_to_block(out);
        let result = digest(&mut b, dest, n);
        b.ret(&[result]);
        b.finish();
        check(mb, fid, &[], (n >= taps + 32).then_some(TypeId::V128_F64));
    }
}

#[test]
fn argmin_reuses_the_winning_key_only_for_read_only_loops() {
    for writes in [false, true] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("best", vec![], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [pre, h, back, fail, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let a = integers(&mut b, 43);
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let shift = b.const_int(I, 3);
        let n = b.const_int(I, 43);
        b.jump(h);
        b.switch_to_block(h);
        let (phi, i) = b.phi(I, &[(pre, one)]);
        let (arg, best) = b.phi(I, &[(pre, zero)]);
        let cur = at(&mut b, a, i, shift);
        let x = b.load(cur, I, 8);
        let ok = b.icmp(ICmpPred::Ult, best, n);
        b.branch(ok, back, fail);
        b.switch_to_block(back);
        let prev = at(&mut b, a, best, shift);
        let y = b.load(prev, I, 8);
        let smaller = b.icmp(ICmpPred::Slt, x, y);
        let win = b.select(smaller, i, best);
        if writes {
            b.store(prev, zero, 8);
        }
        b.add_phi_incoming(arg, back, win);
        let next = b.add(i, one);
        b.add_phi_incoming(phi, back, next);
        let more = b.icmp(ICmpPred::Slt, next, n);
        b.branch(more, h, out);
        b.switch_to_block(fail);
        b.ret(&[n]);
        b.switch_to_block(out);
        b.ret(&[win]);
        b.finish();
        let after = check(mb, fid, &[], None);
        let f = after.defined_func(fid).unwrap();
        assert_eq!(
            f.block_insts(h)
                .filter(|id| f.insts[id.index()].op == Phi)
                .count(),
            if writes { 2 } else { 3 }
        );
    }
}

#[test]
fn enumerate_selected_bits_observes_order_effects_and_final_counter() {
    for (ty, clear, live) in [
        (TypeId::I32, true, false),
        (I, false, false),
        (I, true, true),
    ] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("selected", vec![I], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [pre, h, body, skip, tail, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let slot = b.create_slot(8, 8);
        let p = b.addr_of_slot(slot);
        let zero = b.const_int(ty, 0);
        let start = b.const_int(I, 2);
        b.store(p, start, 8);
        let step = b.const_int(I, 1);
        let width = ty.int_bits().unwrap() as u128;
        let end = b.const_int(I, width);
        let low = b.const_int(I, width - 1);
        let factor = b.const_int(I, 47);
        let one = b.const_int(ty, 1);
        let param = b.param(0);
        let mask = if ty == I {
            param
        } else {
            b.cast(Trunc, param, ty)
        };
        b.jump(h);
        b.switch_to_block(h);
        let (phi, i) = b.phi(I, &[(pre, start)]);
        let trunc = b.binop(And, STRICT, i, low);
        let index = if ty == I {
            trunc
        } else {
            b.cast(Trunc, trunc, ty)
        };
        let bit = b.binop(Shl, STRICT, one, index);
        let set = b.binop(And, STRICT, mask, bit);
        let empty = b.icmp(ICmpPred::Eq, set, zero);
        if clear {
            b.branch(empty, body, skip);
        } else {
            b.branch(empty, skip, body);
        }
        b.switch_to_block(body);
        let prev = b.load(p, I, 8);
        let mix = b.mul(prev, factor);
        let v = b.add(mix, i);
        b.store(p, v, 8);
        b.jump(tail);
        b.switch_to_block(skip);
        b.jump(tail);
        b.switch_to_block(tail);
        let next = b.add(i, step);
        b.add_phi_incoming(phi, tail, next);
        let again = b.icmp(ICmpPred::Slt, next, end);
        b.branch(again, h, exit);
        b.switch_to_block(exit);
        let v = b.load(p, I, 8);
        let result = if live { b.add(v, next) } else { v };
        b.ret(&[result]);
        b.finish();
        let after = check(
            mb,
            fid,
            &[0, -1, 1, 64, 0b1010_0101, i64::MIN, i32::MAX as i64, !32],
            None,
        );
        let f = after.defined_func(fid).unwrap();
        assert_eq!(f.insts.iter().any(|ins| ins.op == Ctz), !live);
    }
}

#[test]
fn ring_stencil_keeps_wrapped_endpoints_and_sequential_overlap() {
    for (op, gap) in [(And, 0), (And, 1), (And, 64), (SRem, 64)] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("stencil", vec![], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [pre, h, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let base = integers(&mut b, 128);
        let bytes = b.const_int(I, 8 * gap);
        let dest = b.ptr_offset(base, bytes);
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let three = b.const_int(I, 3);
        let n = b.const_int(I, 64);
        let mask = b.const_int(I, if op == And { 63 } else { 64 });
        b.jump(h);
        b.switch_to_block(h);
        let (idx, i) = b.phi(I, &[(pre, zero)]);
        let (fold, total) = b.phi(I, &[(pre, three)]);
        let next = b.add(i, one);
        let past = b.add(i, n);
        let prev = b.sub(past, one);
        let l = b.binop(op, STRICT, prev, mask);
        let r = b.binop(op, STRICT, next, mask);
        let [x, y, z] = [l, i, r].map(|j| {
            let p = at(&mut b, base, j, three);
            b.load(p, I, 8)
        });
        let prod = b.mul(x, z);
        let sum = b.add(prod, y);
        let p = at(&mut b, dest, i, three);
        b.store(p, sum, 8);
        let mixed = b.binop(Xor, STRICT, total, prod);
        b.add_phi_incoming(fold, h, mixed);
        b.add_phi_incoming(idx, h, next);
        let more = b.icmp(ICmpPred::Slt, next, n);
        b.branch(more, h, out);
        b.switch_to_block(out);
        let v = digest(&mut b, dest, 64);
        let result = b.add(mixed, v);
        b.ret(&[result]);
        b.finish();
        let after = check(mb, fid, &[], None);
        assert!(after.defined_func(fid).unwrap().blocks.len() > 3);
    }
}

#[test]
fn shared_high_bits_reuse_only_complete_aligned_groups() {
    for (start, end, group) in [(0, 68, true), (1, 68, false), (0, 67, false)] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("groups", vec![I], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [pre, h, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let init = b.param(0);
        let first = b.const_int(I, start);
        let limit = b.const_int(I, end);
        let one = b.const_int(I, 1);
        let mask = b.const_int(I, 63);
        let shift = b.const_int(I, 2);
        let magic = b.const_int(I, 101);
        let factor = b.const_int(I, 137);
        b.jump(h);
        b.switch_to_block(h);
        let (index, i) = b.phi(I, &[(pre, first)]);
        let (sum, carry) = b.phi(I, &[(pre, init)]);
        let wrapped = b.binop(And, STRICT, i, mask);
        let key = b.binop(LShr, STRICT, wrapped, shift);
        let mut x = b.add(key, init);
        for _ in 0..5 {
            let m = b.mul(x, factor);
            x = b.binop(SRem, STRICT, m, magic);
        }
        let bit = b.binop(LShr, STRICT, i, one);
        let low = b.add(i, bit);
        let weight = b.mul(carry, factor);
        let mixed = b.add(weight, x);
        let result = b.sub(mixed, low);
        let next = b.add(i, one);
        b.add_phi_incoming(sum, h, result);
        b.add_phi_incoming(index, h, next);
        let more = b.icmp(ICmpPred::Slt, next, limit);
        b.branch(more, h, out);
        b.switch_to_block(out);
        let hash = b.binop(Xor, STRICT, result, i);
        b.ret(&[hash]);
        b.finish();
        let after = check(mb, fid, &[0, 1, -1, i64::MIN, i64::MAX], None);
        let f = after.defined_func(fid).unwrap();
        let count = |op| {
            f.block_insts(h)
                .filter(|id| f.insts[id.index()].op == op)
                .count()
        };
        assert_eq!(count(SRem), 5);
        assert_eq!(count(Sub), if group { 4 } else { 1 });
    }
}

#[test]
fn strided_filter_reloads_aliases_after_every_hit_and_keeps_tail() {
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let fid = mb.declare_function("filter", vec![I], vec![I], CallingConv::Rust);
    let mut b = mb.build_function(fid);
    let [pre, h, hit, miss, back, out] = std::array::from_fn(|_| b.create_block());
    b.switch_to_block(pre);
    let data = integers(&mut b, 3 * 131);
    let zero = b.const_int(I, 0);
    let one = b.const_int(I, 1);
    let scale = b.const_int(I, 3);
    let steps = b.const_int(I, 131);
    let off = b.const_int(I, 128);
    let key = b.ptr_offset(data, off);
    b.store(key, b.param(0), 8);
    b.jump(h);
    b.switch_to_block(h);
    let (idx, i) = b.phi(I, &[(pre, zero)]);
    let x = b.mul(i, scale);
    let p = at(&mut b, data, x, scale);
    let a = b.load(p, I, 8);
    let origin = b.load(data, I, 8);
    let y = b.add(x, one);
    let q = at(&mut b, data, y, scale);
    let c = b.load(q, I, 8);
    let d = b.sub(a, origin);
    let square = b.mul(d, d);
    let score = b.add(square, c);
    let limit = b.load(key, I, 8);
    let cmp = b.icmp(ICmpPred::Slt, score, limit);
    b.branch(cmp, hit, miss);
    b.switch_to_block(hit);
    b.store(key, score, 8);
    b.store(data, c, 8);
    b.jump(back);
    b.switch_to_block(miss);
    b.jump(back);
    b.switch_to_block(back);
    let next = b.add(i, one);
    b.add_phi_incoming(idx, back, next);
    let more = b.icmp(ICmpPred::Slt, next, steps);
    b.branch(more, h, out);
    b.switch_to_block(out);
    let value = b.load(key, I, 8);
    let hash = b.binop(Xor, STRICT, value, score);
    b.ret(&[hash]);
    b.finish();
    let after = check(mb, fid, &[0, 99, i64::MIN, i64::MAX, -1], None);
    assert!(after.defined_func(fid).unwrap().blocks.len() > 6);
}

#[test]
fn range_probe_restarts_after_writing_a_future_element() {
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let fid = mb.declare_function("ranged", vec![I], vec![I], CallingConv::Rust);
    let mut b = mb.build_function(fid);
    let [pre, h, upper, miss, large, hit, back, out] = std::array::from_fn(|_| b.create_block());
    b.switch_to_block(pre);
    let slot = b.create_slot(8 * 79, 8);
    let p = b.addr_of_slot(slot);
    let zero = b.const_int(I, 0);
    let one = b.const_int(I, 1);
    let low = b.const_int(I, u64::MAX.into());
    let high = b.const_int(I, 2);
    let step = b.const_int(I, 3);
    let n = b.const_int(I, 78);
    for k in 0..79 {
        let off = b.const_int(I, k * 8);
        let addr = b.ptr_offset(p, off);
        b.store(addr, if k == 11 { b.param(0) } else { low }, 8);
    }
    b.jump(h);
    b.switch_to_block(h);
    let (index, i) = b.phi(I, &[(pre, zero)]);
    let (number, count) = b.phi(I, &[(pre, zero)]);
    let addr = at(&mut b, p, i, step);
    let v = b.load(addr, I, 8);
    let more = b.icmp(ICmpPred::Sgt, v, low);
    b.branch(more, upper, miss);
    b.switch_to_block(upper);
    let test = b.icmp(ICmpPred::Sle, v, high);
    b.branch(test, hit, large);
    for label in [miss, large] {
        b.switch_to_block(label);
        b.jump(back);
    }
    b.switch_to_block(hit);
    let updated = b.add(count, one);
    let off = b.const_int(I, 8);
    let target = b.ptr_offset(addr, off);
    b.store(target, one, 8);
    b.jump(back);
    b.switch_to_block(back);
    let (_, sum) = b.phi(I, &[(hit, updated), (miss, count), (large, count)]);
    let next = b.add(i, one);
    b.add_phi_incoming(number, back, sum);
    b.add_phi_incoming(index, back, next);
    let again = b.icmp(ICmpPred::Slt, next, n);
    b.branch(again, h, out);
    b.switch_to_block(out);
    b.ret(&[sum]);
    b.finish();
    let after = check(mb, fid, &[-2, -1, 0, 1, 2, 3, i64::MAX], None);
    assert!(after.defined_func(fid).unwrap().blocks.len() > 8);
}

#[test]
fn checked_scan_distinguishes_negative_indices_from_normal_end() {
    for (bound, size, reusable, should_fold) in [
        (19i64, 19i64, false, true),
        (19, 18, false, false),
        (19, 19, true, false),
        (-1, -1, false, false),
    ] {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = ModuleBuilder::new(target);
        let id = m.declare_function("scan", vec![I], vec![I], CallingConv::Rust);
        let mut b = m.build_function(id);
        let [entry, head, guard, body, end, fail] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let start = b.param(0);
        let one = b.const_int(I, 1);
        let n = b.const_int(I, bound as u64 as u128);
        let len = if bound == size {
            n
        } else {
            b.const_int(I, size as u64 as u128)
        };
        b.jump(head);

        b.switch_to_block(head);
        let (iv, x) = b.phi(I, &[(entry, start)]);
        let active = b.icmp(ICmpPred::Slt, x, n);
        b.branch(active, guard, end);
        b.switch_to_block(guard);
        let checked = b.icmp(ICmpPred::Ult, x, len);
        b.branch(checked, body, fail);
        b.switch_to_block(body);
        let next = b.add(x, one);
        b.add_phi_incoming(iv, body, next);
        b.jump(head);
        b.switch_to_block(end);
        b.ret(&[x]);
        b.switch_to_block(fail);
        b.set_block_cold(fail, true);
        let error = if reusable {
            b.select(checked, x, one)
        } else {
            one
        };
        b.ret(&[error]);
        b.finish();
        let after = check(m, id, &[-2, -1, 0, 17, 18, 19, 20, i64::MAX], None);
        let f = after.defined_func(id).unwrap();
        assert_eq!(
            super::super::sparse_store::branch(f, head, ICmpPred::Ult).is_some(),
            should_fold
        );
    }
}

#[test]
fn guarded_neighbors_preserve_signed_remainders_borders_and_overlap() {
    for (src, dst, divisor, period, vector) in [
        (0, 83, 4, 11, true),
        (83, 0, 64, 12, true),
        (0, 1, 8, 11, true),
        (1, 0, 8, 11, true),
        (0, 0, 2, 11, true),
        (0, 83, 3, 11, false),
        (0, 83, 4, 5, false),
    ] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("neighbors", vec![I], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [pre, h, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let base = integers(&mut b, 167);
        let [source, dest] = [src, dst].map(|offset| {
            let bytes = b.const_int(I, offset * 8);
            b.ptr_offset(base, bytes)
        });
        let [zero, one, three, n, m, w, upper, last] =
            [0, 1, 3, 83, divisor, period, 83 - period, period - 1].map(|k| b.const_int(I, k));
        let offset = b.const_int(I, (period + 1) * 8);
        let corner = b.ptr_offset(dest, offset);
        b.store(corner, b.param(0), 8);
        b.jump(h);
        b.switch_to_block(h);
        let (idx, i) = b.phi(I, &[(pre, zero)]);
        let p = at(&mut b, dest, i, three);
        let x = b.load(p, I, 8);
        let mut sum = b.binop(SRem, STRICT, x, m);
        let col = b.binop(SRem, STRICT, i, w);
        let mut bb = h;
        for (x, pred, bound, op, delta) in [
            (i, ICmpPred::Sge, w, Sub, w),
            (i, ICmpPred::Slt, upper, Add, w),
            (col, ICmpPred::Sgt, zero, Sub, one),
            (col, ICmpPred::Slt, last, Add, one),
        ] {
            let arm = b.create_block();
            let join = b.create_block();
            let take = b.icmp(pred, x, bound);
            b.branch(take, arm, join);
            b.switch_to_block(arm);
            let j = b.binop(op, STRICT, i, delta);
            let addr = at(&mut b, source, j, three);
            let y = b.load(addr, I, 8);
            let plus = b.add(sum, y);
            b.jump(join);
            b.switch_to_block(join);
            sum = b.phi(I, &[(bb, sum), (arm, plus)]).1;
            bb = join;
        }
        b.store(p, sum, 8);
        let next = b.add(i, one);
        b.add_phi_incoming(idx, bb, next);
        let more = b.icmp(ICmpPred::Slt, next, n);
        b.branch(more, h, out);
        b.switch_to_block(out);
        let result = digest(&mut b, dest, 83);
        b.ret(&[result]);
        b.finish();
        check(
            mb,
            fid,
            &[i64::MIN, -5, 0, i64::MAX],
            vector.then_some(TypeId::V128_I64),
        );
    }
}

#[test]
fn scaled_rows_preserve_order_live_outs_and_possible_aliases() {
    for (rows, cols, alias) in [(16, 16, 0), (19, 8, 0), (17, 16, 1), (20, 8, 2)] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("scaled_rows", vec![], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [pre, h, inner, back, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let matrix = buffer(&mut b, rows * cols);
        let weights = buffer(&mut b, rows + 8);
        let base = match alias {
            0 => buffer(&mut b, cols + 8),
            1 => matrix,
            _ => weights,
        };
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let shift = b.const_int(I, 3);
        let len = b.const_int(I, cols.into());
        let end = b.const_int(I, rows.into());
        let dst = b.ptr_offset(base, zero);
        b.jump(h);
        b.switch_to_block(h);
        let (kp, k) = b.phi(I, &[(pre, zero)]);
        let idx = b.add(k, one);
        let addr = at(&mut b, weights, idx, shift);
        let index = b.mul(k, len);
        b.jump(inner);
        b.switch_to_block(inner);
        let (jp, j) = b.phi(I, &[(h, zero)]);
        let w = b.load(addr, F, 8);
        let cell = b.add(j, index);
        let q = at(&mut b, matrix, cell, shift);
        let x = b.load(q, F, 8);
        let prod = b.binop(FMul, STRICT, w, x);
        let col = b.add(j, one);
        let p = at(&mut b, dst, col, shift);
        let acc = b.load(p, F, 8);
        let sum = b.binop(FAdd, STRICT, acc, prod);
        b.store(p, sum, 8);
        let next = b.add(j, one);
        b.add_phi_incoming(jp, inner, next);
        let more = b.icmp(ICmpPred::Slt, next, len);
        b.branch(more, inner, back);
        b.switch_to_block(back);
        let step = b.add(k, one);
        b.add_phi_incoming(kp, back, step);
        let again = b.icmp(ICmpPred::Slt, step, end);
        b.branch(again, h, out);
        b.switch_to_block(out);
        let hash = digest(&mut b, dst, cols + 1);
        let last = b.cast(Bitcast, sum, I);
        let result = b.add(hash, last);
        b.ret(&[result]);
        b.finish();
        check(mb, fid, &[], Some(TypeId::V128_F64));
    }
}

#[test]
fn shared_weight_keeps_row_order_and_scalar_tail() {
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let fid = mb.declare_function("weights", vec![], vec![I], CallingConv::Rust);
    let mut b = mb.build_function(fid);
    let [pre, h, inner, test, short, alt, back, tail, out] =
        std::array::from_fn(|_| b.create_block());
    b.switch_to_block(pre);
    let base = buffer(&mut b, 19);
    let z = b.const_int(I, 0);
    let one = b.const_int(I, 1);
    let shift = b.const_int(I, 3);
    let end = b.const_int(I, 19);
    let len = b.const_int(I, 37);
    let last = b.const_int(I, 36);
    let init = b.const_f64(-0.);
    let edge = b.const_f64(0.75);
    let even = b.const_f64(0.37);
    let odd = b.const_f64(-1.4);
    b.jump(h);
    b.switch_to_block(h);
    let (rp, r) = b.phi(I, &[(pre, z)]);
    let (hp, hash) = b.phi(I, &[(pre, one)]);
    let next = b.add(r, one);
    let ptr = at(&mut b, base, r, shift);
    let input = b.load(ptr, F, 8);
    b.jump(inner);
    b.switch_to_block(inner);
    let (cp, c) = b.phi(I, &[(h, z)]);
    let (ap, acc) = b.phi(F, &[(h, init)]);
    let col = b.add(c, one);
    let x = b.cast(SIToFP, c, F);
    let start = b.icmp(ICmpPred::Eq, c, z);
    b.branch(start, short, test);
    b.switch_to_block(test);
    let final_col = b.icmp(ICmpPred::Eq, c, last);
    b.branch(final_col, short, alt);
    b.switch_to_block(short);
    b.jump(back);
    b.switch_to_block(alt);
    let bit = b.binop(And, STRICT, c, one);
    let use_odd = b.icmp(ICmpPred::Eq, bit, one);
    let w = b.select(use_odd, odd, even);
    b.jump(back);
    b.switch_to_block(back);
    let weight = b.phi(F, &[(short, edge), (alt, w)]).1;
    let offset = b.binop(FSub, STRICT, x, input);
    let piece = b.binop(FMul, STRICT, offset, weight);
    let sum = b.binop(FAdd, STRICT, acc, piece);
    b.add_phi_incoming(cp, back, col);
    b.add_phi_incoming(ap, back, sum);
    let more = b.icmp(ICmpPred::Slt, col, len);
    b.branch(more, inner, tail);
    b.switch_to_block(tail);
    let bits = b.cast(Bitcast, sum, I);
    let mixed = b.mul(hash, len);
    let new = b.add(mixed, bits);
    b.add_phi_incoming(rp, tail, next);
    b.add_phi_incoming(hp, tail, new);
    let again = b.icmp(ICmpPred::Slt, next, end);
    b.branch(again, h, out);
    b.switch_to_block(out);
    b.ret(&[new]);
    b.finish();
    check(mb, fid, &[], Some(TypeId::V128_F64));
}

#[test]
fn wrapping_minimum_and_forced_maximum_preserve_extremes() {
    for forced in [false, true] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("carry_extremes", vec![I], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [pre, h, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let p = integers(&mut b, 5);
        let z = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let shift = b.const_int(I, 3);
        let end = b.const_int(I, 5);
        let max = b.const_int(I, i64::MAX as u128);
        b.store(p, max, 8);
        let seed = b.load(p, I, 8);
        b.jump(h);
        b.switch_to_block(h);
        let (ip, i) = b.phi(I, &[(pre, z)]);
        let (cp, carry) = b.phi(I, &[(pre, seed)]);
        let (dp, diag) = b.phi(I, &[(pre, seed)]);
        let ptr = at(&mut b, p, i, shift);
        let a = b.load(ptr, I, 8);
        let pred = if forced { ICmpPred::Sgt } else { ICmpPred::Slt };
        let cmp = b.icmp(pred, a, carry);
        let local = b.select(cmp, a, carry);
        let x = b.param(0);
        let value = if forced {
            let y = b.add(diag, one);
            let set = b.icmp(ICmpPred::Eq, x, i);
            b.select(set, y, local)
        } else {
            let inc = b.add(local, one);
            let less = b.icmp(pred, x, inc);
            b.select(less, x, inc)
        };
        b.store(ptr, value, 8);
        let next = b.add(i, one);
        b.add_phi_incoming(ip, h, next);
        b.add_phi_incoming(cp, h, value);
        b.add_phi_incoming(dp, h, a);
        let more = b.icmp(ICmpPred::Slt, next, end);
        b.branch(more, h, out);
        b.switch_to_block(out);
        let hash = digest(&mut b, p, 5);
        b.ret(&[hash]);
        b.finish();
        let after = check(mb, fid, &[i64::MIN, -1, 0, 1, 2, 3, 4, i64::MAX], None);
        assert!(
            after
                .defined_func(fid)
                .unwrap()
                .insts
                .iter()
                .filter(|i| i.op == Select)
                .count()
                >= 4
        );
    }
}

#[test]
fn rolling_sum_keeps_scalar_live_outs() {
    for len in [65, 72, 75] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("sum", vec![I], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [pre, h, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let base = integers(&mut b, len);
        let first = b.const_int(I, 1);
        let end = b.const_int(I, len as u128);
        let shift = b.const_int(I, 3);
        b.jump(h);
        b.switch_to_block(h);
        let (ip, i) = b.phi(I, &[(pre, first)]);
        let (ap, acc) = b.phi(I, &[(pre, b.param(0))]);
        let ptr = at(&mut b, base, i, shift);
        let x = b.load(ptr, I, 8);
        let sum = b.add(x, acc);
        b.store(ptr, sum, 8);
        let next = b.add(i, first);
        b.add_phi_incoming(ip, h, next);
        b.add_phi_incoming(ap, h, sum);
        let more = b.icmp(ICmpPred::Slt, next, end);
        b.branch(more, h, out);
        b.switch_to_block(out);
        let hash = digest(&mut b, base, len);
        let result = b.add(hash, acc);
        b.ret(&[result]);
        b.finish();
        let after = check(mb, fid, &[0, -1, i64::MAX], None);
        assert!(after.defined_func(fid).unwrap().blocks.len() > 3);
    }
}

#[test]
fn checked_scan_keeps_empty_hits_errors_and_intervening_stores() {
    for write in [false, true] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("checked", vec![I], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [
            pre,
            h,
            bounds,
            probe,
            back,
            hit,
            exit,
            join,
            empty,
            recheck,
            read,
            bad,
            fail,
        ] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let base = integers(&mut b, 13);
        let z = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let shift = b.const_int(I, 3);
        let end = b.const_int(I, 10);
        let size = b.const_int(I, 13);
        for k in [1, 2, 9, 10] {
            let off = b.const_int(I, k * 8);
            let p = b.ptr_offset(base, off);
            b.store(p, z, 8);
        }
        b.jump(h);
        b.switch_to_block(h);
        let (ip, i) = b.phi(I, &[(pre, b.param(0))]);
        let more = b.icmp(ICmpPred::Slt, i, end);
        b.branch(more, bounds, exit);
        b.switch_to_block(bounds);
        let idx = b.add(one, i);
        let ok = b.icmp(ICmpPred::Ult, idx, size);
        b.branch(ok, probe, bad);
        b.switch_to_block(probe);
        let ptr = at(&mut b, base, idx, shift);
        let val = b.load(ptr, I, 8);
        if write {
            b.store(ptr, one, 8);
        }
        let miss = b.icmp(ICmpPred::Eq, val, z);
        b.branch(miss, back, hit);
        b.switch_to_block(back);
        let next = b.add(i, one);
        b.add_phi_incoming(ip, back, next);
        b.jump(h);
        for bb in [hit, exit] {
            b.switch_to_block(bb);
            b.jump(join);
        }
        b.switch_to_block(join);
        let finished = b.icmp(ICmpPred::Eq, i, end);
        b.branch(finished, empty, recheck);
        b.switch_to_block(recheck);
        let other = b.add(one, i);
        let ok = b.icmp(ICmpPred::Ult, other, size);
        b.branch(ok, read, fail);
        b.switch_to_block(read);
        let ptr = at(&mut b, base, other, shift);
        let result = b.load(ptr, I, 8);
        let mixed = b.add(result, i);
        b.store(ptr, mixed, 8);
        b.ret(&[mixed]);
        for (bb, v) in [(empty, z), (bad, idx), (fail, other)] {
            b.switch_to_block(bb);
            b.ret(&[v]);
        }
        b.finish();
        let after = check(mb, fid, &[0, 2, 8, 10, 11, 13, -2, i64::MAX], None);
        assert_eq!(
            after.defined_func(fid).unwrap().blocks.len(),
            13 + usize::from(!write)
        );
    }
}

#[test]
fn recursive_child_inlining_keeps_early_returns_and_no_inline() {
    for disabled in [true, false] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("branching", vec![I], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        b.func_mut().meta.linkage = wz_ir::Linkage::Internal;
        b.func_mut().meta.no_inline = disabled;
        let [pre, h, leaf, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let n = b.param(0);
        let one = b.const_int(I, 1);
        let three = b.const_int(I, 3);
        let done = b.icmp(ICmpPred::Slt, n, three);
        b.branch(done, leaf, h);
        b.switch_to_block(leaf);
        b.ret(&[n]);
        b.switch_to_block(h);
        let (ip, i) = b.phi(I, &[(pre, n)]);
        let (ap, a) = b.phi(I, &[(pre, one)]);
        let arg = b.sub(i, one);
        let child = b.call(fid, &[arg], I, None, None).unwrap();
        let value = b.add(child, a);
        let next = b.sub(i, three);
        b.add_phi_incoming(ip, h, next);
        b.add_phi_incoming(ap, h, value);
        let more = b.icmp(ICmpPred::Sge, next, three);
        b.branch(more, h, out);
        b.switch_to_block(out);
        b.ret(&[value]);
        b.finish();
        let after = check(mb, fid, &[0, -2, 3, 4, 6, 11], None);
        assert_eq!(after.defined_func(fid).unwrap().blocks.len() > 4, !disabled);
    }
}

#[test]
fn conditional_store_forwarding_handles_coincident_arrays() {
    for alias in [true, false] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("fields", vec![I], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [pre, h, take, skip, join, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let table = integers(&mut b, 16);
        let second = if alias { table } else { integers(&mut b, 16) };
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let shift = b.const_int(I, 3);
        let end = b.const_int(I, 16);
        b.jump(h);
        b.switch_to_block(h);
        let (ip, i) = b.phi(I, &[(pre, zero)]);
        let (hp, hash) = b.phi(I, &[(pre, zero)]);
        let off = b.binop(Shl, STRICT, i, shift);
        let p = b.ptr_offset(table, off);
        let value = b.load(p, I, 8);
        let replace = b.icmp(ICmpPred::Slt, value, b.param(0));
        b.branch(replace, take, skip);
        b.switch_to_block(take);
        b.store(p, b.param(0), 8);
        let q = b.ptr_offset(second, off);
        b.store(q, i, 8);
        b.jump(join);
        b.switch_to_block(skip);
        b.jump(join);
        b.switch_to_block(join);
        let reload = b.load(p, I, 8);
        let sum = b.add(hash, reload);
        let next = b.add(i, one);
        b.add_phi_incoming(ip, join, next);
        b.add_phi_incoming(hp, join, sum);
        let more = b.icmp(ICmpPred::Slt, next, end);
        b.branch(more, h, out);
        b.switch_to_block(out);
        b.ret(&[sum]);
        b.finish();
        let after = check(mb, fid, &[0, i64::MIN, i64::MAX], None);
        let f = after.defined_func(fid).unwrap();
        assert_eq!(def(f, reload).unwrap().op, Phi);
    }
}

#[test]
fn sign_crossings_exclude_zero_and_keep_signed_extremes() {
    for y in [0_i64, i64::MIN, i64::MAX] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("cross", vec![I], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [pre, h, l, r, t, hit, miss, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let v = b.const_int(I, y as u64 as u128);
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let pos = b.icmp(ICmpPred::Sgt, v, zero);
        let neg = b.icmp(ICmpPred::Slt, v, zero);
        b.jump(h);
        b.switch_to_block(h);
        let (ip, i) = b.phi(I, &[(pre, zero)]);
        let x = b.add(b.param(0), i);
        let lt = b.icmp(ICmpPred::Slt, x, zero);
        b.branch(lt, l, r);
        b.switch_to_block(l);
        b.branch(pos, hit, r);
        b.switch_to_block(r);
        let gt = b.icmp(ICmpPred::Sgt, x, zero);
        b.branch(gt, t, miss);
        b.switch_to_block(t);
        b.branch(neg, hit, miss);
        b.switch_to_block(hit);
        b.ret(&[one]);
        b.switch_to_block(miss);
        let next = b.add(i, one);
        b.add_phi_incoming(ip, miss, next);
        let again = b.icmp(ICmpPred::Slt, next, one);
        b.branch(again, h, out);
        b.switch_to_block(out);
        b.ret(&[zero]);
        b.finish();
        let after = check(mb, fid, &[0, -1, 1, i64::MIN, i64::MAX], None);
        let f = after.defined_func(fid).unwrap();
        assert!(f.block_insts(h).any(|id| f.insts[id.index()].op == Xor));
    }
}
