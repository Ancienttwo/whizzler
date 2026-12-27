use super::*;
use crate::analysis::LoopForest;
use crate::fuzz::diff_check_module;
use wz_ir::{
    CallingConv, FCmpPred, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Normal,
    Direct,
    Invert,
    OptionalArgument,
    Poison,
    Undef,
    DivByZero,
    ModByZero,
    ChangedOnMiss,
    Volatile,
}

fn exercise(shape: Shape) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = ModuleBuilder::new(target);
    let id = m.declare_function("conditional_state", vec![I, I], vec![I], CallingConv::C);
    let mut b = m.build_function(id);
    let [pre, h, take, back, exit] = std::array::from_fn(|_| b.create_block());
    let skip = if shape == Shape::Direct {
        h
    } else {
        b.create_block()
    };
    b.switch_to_block(pre);
    let v = b.param(0);
    let cutoff = b.param(1);
    let slot = b.create_slot(8, 8);
    let addr = b.addr_of_slot(slot);
    let threshold = b.cast(Opcode::SIToFP, cutoff, F);
    let zero = b.const_int(I, 0);
    let one = b.const_int(I, 1);
    let factor = b.const_int(I, 57);
    let modulus = b.const_int(I, if shape == Shape::ModByZero { 0 } else { 503 });
    let end = b.const_int(I, 15);
    let x = b.const_float_bits(F, 0.5f64.to_bits().into());
    let q = b.const_float_bits(
        F,
        if shape == Shape::DivByZero {
            0
        } else {
            105.0f64.to_bits().into()
        },
    );
    let bias = b.const_float_bits(F, 1.25f64.to_bits().into());
    let seed = match shape {
        Shape::Poison => b.const_poison(I),
        Shape::Undef => b.const_undef(I),
        _ => v,
    };
    let salt = if shape == Shape::OptionalArgument {
        zero
    } else {
        b.srem(v, factor)
    };
    b.jump(h);
    b.switch_to_block(h);
    let (index, i) = b.phi(I, &[(pre, zero)]);
    let (state, old) = b.phi(I, &[(pre, seed)]);
    let (sum, current) = b.phi(F, &[(pre, x)]);
    let step = b.add(i, one);
    let ix = b.cast(Opcode::SIToFP, i, F);
    let cmp = b.fcmp(FCmpPred::Olt, ix, threshold);
    if shape == Shape::Invert {
        b.branch(cmp, skip, take);
    } else {
        b.branch(cmp, take, if skip == h { back } else { skip });
    }
    if skip != h {
        b.switch_to_block(skip);
        b.jump(back);
    }
    b.switch_to_block(take);
    let product = b.mul(old, factor);
    let next = b.srem(product, modulus);
    let cast = b.cast(Opcode::SIToFP, next, F);
    let r = b.binop(Opcode::FDiv, InstFlags::NONE, cast, q);
    let diff = b.binop(Opcode::FSub, InstFlags::NONE, r, x);
    let scaled = b.binop(Opcode::FMul, InstFlags::NONE, bias, diff);
    let value = b.binop(Opcode::FAdd, InstFlags::NONE, current, scaled);
    if shape == Shape::Volatile {
        b.store_with_flags(addr, value, 8, InstFlags::VOLATILE);
    }
    b.jump(back);
    b.switch_to_block(back);
    let miss = if shape == Shape::ChangedOnMiss {
        step
    } else {
        old
    };
    let (_, s) = b.phi(I, &[(skip, miss), (take, next)]);
    let (_, a) = b.phi(F, &[(skip, current), (take, value)]);
    b.add_phi_incoming(index, back, step);
    b.add_phi_incoming(state, back, s);
    b.add_phi_incoming(sum, back, a);
    let again = b.icmp(ICmpPred::Slt, step, end);
    b.branch(again, h, exit);
    b.switch_to_block(exit);
    let bits = b.cast(Opcode::Bitcast, a, I);
    let result = if matches!(shape, Shape::Poison | Shape::Undef) {
        bits
    } else {
        b.add(bits, s)
    };
    let salted = b.add(result, salt);
    b.ret(&[salted]);
    b.finish();
    let before = m.finish();
    let mut after = before.clone();
    let f = after.defined_func_mut(id).unwrap();
    let graph = CfgInfo::compute(f);
    let dom = DomTree::compute(f, &graph);
    let loops = LoopForest::compute(f, &graph, &dom);
    let changed = run(f, &graph, &dom, &loops.loops[0]);
    assert_eq!(
        changed,
        matches!(shape, Shape::Normal | Shape::Direct | Shape::Invert),
        "{shape:?}"
    );
    f.recompute_cfg();
    verify_module(&before).unwrap();
    verify_module(&after).unwrap();
    if !changed {
        return;
    }
    for k in [0, 1, 3, 10, 14, 15, 16] {
        for s in [0, 1, 7, -1, -20003, i64::MIN, i64::MAX] {
            diff_check_module(
                &before,
                &after,
                id,
                &[s, k].map(InterpValue::i64),
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
#[test]
fn commits_only_on_the_taken_edge_and_returns_the_current_state() {
    for shape in [Shape::Normal, Shape::Direct, Shape::Invert] {
        exercise(shape)
    }
}
#[test]
fn refuses_unobserved_inputs_unsafe_arithmetic_and_nonidentity_misses() {
    for shape in [
        Shape::OptionalArgument,
        Shape::Poison,
        Shape::Undef,
        Shape::DivByZero,
        Shape::ModByZero,
        Shape::ChangedOnMiss,
        Shape::Volatile,
    ] {
        exercise(shape)
    }
}
