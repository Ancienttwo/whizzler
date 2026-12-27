use super::*;
use crate::fuzz::diff_check_module;
use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    Pair,
    OtherScale,
    Reverse,
    OtherAddress,
    ExtraRead,
}

fn check(shape: Shape) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = ModuleBuilder::new(target);
    let i = TypeId::I64;
    let id = m.declare_function("pair", vec![i; 3], vec![i], CallingConv::C);
    let mut b = m.build_function(id);
    let [entry, second, optional, join, early] = std::array::from_fn(|_| b.create_block());
    b.switch_to_block(entry);
    let data = b.create_slot(64, 8);
    let base = b.addr_of_slot(data);
    let mut locations = Vec::new();
    for (j, value) in [
        0.0,
        -0.0,
        0.5,
        1.25,
        -3.25,
        0.0625,
        f64::MIN_POSITIVE,
        -2e-130,
    ]
    .into_iter()
    .enumerate()
    {
        let off = b.const_int(i, (8 * j) as u128);
        let ptr = b.ptr_offset(base, off);
        let val = b.const_f64(value);
        b.store(ptr, val, 8);
        locations.push(ptr);
    }
    let one = b.const_int(i, 1);
    let three = b.const_int(i, 3);
    let half = b.const_f64(0.5);
    let include = b.icmp(ICmpPred::Eq, b.param(2), one);
    let valid = b.icmp(ICmpPred::Slt, b.param(2), three);
    let idx = [0, 1].map(|k| b.binop(Opcode::Shl, InstFlags::NONE, b.param(k), one));
    let mut values = Vec::new();
    let mut delta = Vec::new();
    for k in 0..2 {
        if k == 1 {
            b.branch(valid, second, early);
            b.switch_to_block(early);
            b.ret(&[one]);
            b.switch_to_block(second);
        }
        let lane = idx.map(|index| {
            let n = if k == 0 { index } else { b.add(index, one) };
            let off = b.binop(Opcode::Shl, InstFlags::NONE, n, three);
            let ptr = b.ptr_offset(base, off);
            (ptr, b.load(ptr, TypeId::F64, 8))
        });
        let diff = b.binop(Opcode::FSub, InstFlags::NONE, lane[0].1, lane[1].1);
        values.push(lane);
        delta.push(diff);
    }
    let [x, y] = [0, 1].map(|k| b.binop(Opcode::FMul, InstFlags::NONE, delta[k], delta[k]));
    let norm = b.binop(Opcode::FAdd, InstFlags::NONE, x, y);
    let scale = b.binop(Opcode::FMul, InstFlags::NONE, norm, half);
    b.branch(include, optional, join);
    for (block, op, j) in [(optional, Opcode::FAdd, 1), (join, Opcode::FSub, 0)] {
        b.switch_to_block(block);
        for k in 0..2 {
            let (ptr, v) = values[k][j];
            let w = if shape == Shape::OtherScale && k == 1 {
                half
            } else {
                scale
            };
            let product = b.binop(Opcode::FMul, InstFlags::NONE, delta[k], w);
            let next = if shape == Shape::Reverse && j == 0 {
                b.binop(op, InstFlags::NONE, product, v)
            } else {
                b.binop(op, InstFlags::NONE, v, product)
            };
            let dst = if shape == Shape::OtherAddress && k == 1 {
                values[0][j].0
            } else {
                ptr
            };
            b.store(dst, next, 8);
            if shape == Shape::ExtraRead {
                b.load(dst, TypeId::F64, 8);
            }
        }
        if block == optional {
            b.jump(join);
        }
    }
    let mut hash = one;
    for addr in locations {
        let bits = b.load(addr, i, 8);
        let h = b.mul(hash, three);
        hash = b.add(h, bits);
    }
    b.ret(&[hash]);
    b.finish();
    let before = m.finish();
    verify_module(&before).unwrap();
    let mut after = before.clone();
    let f = after.defined_func_mut(id).unwrap();
    let cfg = CfgInfo::compute(f);
    assert_eq!(
        pack(f, &cfg, &[entry, second, optional, join], &mut None),
        shape == Shape::Pair,
        "{shape:?}"
    );
    verify_module(&after).unwrap();
    for a in 0..4 {
        for b in 0..4 {
            for flag in [0, 1, 3] {
                let args = [a, b, flag].map(InterpValue::i64);
                diff_check_module(&before, &after, id, &args, InterpConfig::default()).unwrap();
            }
        }
    }
}
#[test]
fn paired_updates_preserve_optional_writes_aliases_and_early_exits() {
    check(Shape::Pair)
}
#[test]
fn reject_mismatched_scale_address_order_or_interleaved_access() {
    for shape in [
        Shape::OtherScale,
        Shape::OtherAddress,
        Shape::Reverse,
        Shape::ExtraRead,
    ] {
        check(shape)
    }
}
