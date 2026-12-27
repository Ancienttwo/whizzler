use super::*;
use crate::fuzz::{diff_check_module, diff_check_pass};
use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
use wz_target::{OptLevel, TargetSpec};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Shape {
    Plain,
    LiveOut,
    Volatile,
    OffCenter,
    DifferentBound,
    InterveningStore,
}

fn exercise(len: u128, shape: Shape) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("stencil_update", vec![I, I], vec![I], CallingConv::Rust);
    let mut b = mb.build_function(fid);
    let x = b.param(0);
    let y = b.param(1);
    let entry = b.create_block();
    let first = b.create_block();
    let bridge = b.create_block();
    let second = b.create_block();
    let end = b.create_block();
    let buf = b.create_slot(144 * 8, 8);
    b.switch_to_block(entry);
    let base = b.addr_of_slot(buf);
    let mut cells = Vec::new();
    for j in 0..144 {
        let index = b.const_int(I, 8 * j);
        let ptr = b.ptr_offset(base, index);
        let init = b.const_float_bits(F, ((j as f64 - 55.) / 13.).to_bits() as u128);
        b.store(ptr, init, 8);
        cells.push(ptr);
    }
    let src = b.ptr_offset(base, x);
    let dst = b.ptr_offset(base, y);
    let one = b.const_int(I, 1);
    let start = b.const_int(I, 3);
    let finish = b.const_int(I, len + 3);
    let limit = b.const_int(I, len + 3 + u128::from(shape == Shape::DifferentBound));
    let scale = b.const_float_bits(F, 1.0000000000000002f64.to_bits() as u128);
    b.jump(first);
    b.switch_to_block(first);
    let (phi, i) = b.phi(I, &[(entry, start)]);
    let n = b.add(i, one);
    let prev = b.sub(i, one);
    let [left, center, right] = [prev, i, n].map(|j| {
        let bytes = b.binop(Opcode::Shl, InstFlags::NONE, j, start);
        let ptr = b.ptr_offset(src, bytes);
        b.load(ptr, F, 8)
    });
    let delta = b.binop(Opcode::FSub, InstFlags::NONE, left, right);
    let v = b.binop(Opcode::FMul, InstFlags::NONE, center, scale);
    let product = b.binop(Opcode::FAdd, InstFlags::NONE, v, delta);
    let bytes = b.binop(Opcode::Shl, InstFlags::NONE, i, start);
    let out = b.ptr_offset(dst, bytes);
    b.store(out, product, 8);
    let more = b.icmp(ICmpPred::Slt, n, finish);
    b.add_phi_incoming(phi, first, n);
    b.branch(more, first, bridge);
    b.switch_to_block(bridge);
    if shape == Shape::InterveningStore {
        b.store(cells[5], scale, 8);
    }
    b.jump(second);
    b.switch_to_block(second);
    let (phi, j) = b.phi(I, &[(bridge, start)]);
    let n = b.add(j, one);
    let bytes = b.binop(Opcode::Shl, InstFlags::NONE, j, start);
    let ptr = b.ptr_offset(src, bytes);
    let current = b.load(ptr, F, 8);
    let idx = if shape == Shape::OffCenter { n } else { j };
    let offset = b.binop(Opcode::Shl, InstFlags::NONE, idx, start);
    let d = b.ptr_offset(dst, offset);
    let value = b.load_with_flags(
        d,
        F,
        8,
        if shape == Shape::Volatile {
            InstFlags::VOLATILE
        } else {
            InstFlags::NONE
        },
    );
    let updated = b.binop(Opcode::FSub, InstFlags::NONE, current, value);
    b.store(ptr, updated, 8);
    b.add_phi_incoming(phi, second, n);
    let more = b.icmp(ICmpPred::Slt, n, limit);
    b.branch(more, second, end);
    b.switch_to_block(end);
    let mut sum = if shape == Shape::LiveOut {
        b.cast(Opcode::Bitcast, product, I)
    } else {
        b.const_int(I, 0)
    };
    let factor = b.const_int(I, 37);
    for ptr in cells {
        let value = b.load(ptr, F, 8);
        let bits = b.cast(Opcode::Bitcast, value, I);
        let product = b.mul(sum, factor);
        sum = b.add(product, bits);
    }
    b.ret(&[sum]);
    b.finish();
    let m = mb.finish();
    verify_module(&m).unwrap();
    let args = [0, 72 * 8].map(InterpValue::i64);
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let after = diff_check_pass(&m, &FpLoops, fid, &args, cfg, InterpConfig::default()).unwrap();
    verify_module(&after).unwrap();
    let f = after.defined_func(fid).unwrap();
    let carry = f
        .insts
        .iter()
        .any(|inst| inst.op == Opcode::Phi && f.value_type(inst.result) == Some(V));
    assert_eq!(
        carry,
        shape == Shape::Plain && len.is_multiple_of(2),
        "{shape:?}, length {len}"
    );
    // disjoint in both orders, identical, partial overlap in either
    // direction, and overlap confined to one element of the halo.
    for (a, b) in [
        (72, 0),
        (0, 0),
        (1, 0),
        (0, 2),
        (0, len),
        (len, 0),
        (0, len + 1),
        (len + 1, 0),
    ] {
        let args = [a as i64 * 8, b as i64 * 8].map(InterpValue::i64);
        diff_check_module(&m, &after, fid, &args, InterpConfig::default()).unwrap();
    }
}

#[test]
fn forwards_results_and_old_neighbors_for_each_unroll_factor() {
    for len in [34, 40, 42] {
        exercise(len, Shape::Plain)
    }
}

#[test]
fn rejects_live_out_mismatched_ranges_effects_and_unpaired_tails() {
    exercise(41, Shape::Plain);
    for shape in [
        Shape::LiveOut,
        Shape::Volatile,
        Shape::OffCenter,
        Shape::DifferentBound,
        Shape::InterveningStore,
    ] {
        exercise(42, shape);
    }
}
