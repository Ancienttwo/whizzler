use super::*;
use crate::fuzz::diff_check_module;
use wz_ir::{InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module};

fn example() -> (Module, FuncId, FuncId, FuncId) {
    use TypeId as T;
    let mut m = ModuleBuilder::new(TargetSpec::host());
    let mix = m.declare_function("mix", vec![T::PTR, T::PTR], vec![T::I64], CallingConv::Rust);
    let get = m.declare_function(
        "lookup",
        vec![T::PTR, T::PTR],
        vec![T::PTR],
        CallingConv::Rust,
    );
    let update = m.declare_function(
        "update",
        vec![T::PTR, T::I64],
        vec![T::I64],
        CallingConv::Rust,
    );
    let main = m.declare_function("entry", vec![T::I64; 4], vec![T::I64], CallingConv::Rust);
    let mut b = m.build_function(mix);
    let entry = b.create_block();
    b.switch_to_block(entry);
    let p = b.param(0);
    let q = b.param(1);
    b.add_value_flags(p, ValueFlags::READ_ONLY);
    b.add_value_flags(q, ValueFlags::READ_ONLY);
    let eight = b.const_int(T::I64, 8);
    let next = b.ptr_offset(p, eight);
    let a = b.load(p, T::I64, 8);
    let c = b.load(next, T::I64, 8);
    let x = b.load(q, T::I64, 8);
    let mut r = b.binop(Opcode::Add, InstFlags::NONE, a, c);
    let shift = b.const_int(T::I64, 7);
    for _ in 0..24 {
        r = b.binop(Opcode::Rotl, InstFlags::NONE, r, shift);
        r = b.binop(Opcode::Xor, InstFlags::NONE, r, x);
    }
    b.ret(&[r]);
    b.finish();

    let mut b = m.build_function(get);
    let entry = b.create_block();
    let skip = b.create_block();
    let compute = b.create_block();
    let found = b.create_block();
    let absent = b.create_block();
    b.switch_to_block(entry);
    let obj = b.param(0);
    let key = b.param(1);
    b.add_value_flags(obj, ValueFlags::READ_ONLY);
    b.add_value_flags(key, ValueFlags::READ_ONLY);
    let zero = b.const_int(T::I64, 0);
    let null = b.const_zero(T::PTR);
    let a = b.load(obj, T::I64, 8);
    let empty = b.icmp(ICmpPred::Eq, a, zero);
    b.branch(empty, skip, compute);
    b.switch_to_block(skip);
    b.ret(&[null]);
    b.switch_to_block(compute);
    let base = b.ptr_offset(obj, zero);
    let hash = b.call(mix, &[base, key], T::I64, None, None).unwrap();
    let is_hit = b.icmp(ICmpPred::Eq, hash, zero);
    b.branch(is_hit, found, absent);
    b.switch_to_block(absent);
    b.ret(&[null]);
    b.switch_to_block(found);
    b.ret(&[obj]);
    b.finish();

    let mut b = m.build_function(update);
    let entry = b.create_block();
    let slot = b.create_slot(8, 8);
    b.switch_to_block(entry);
    let obj = b.param(0);
    let key = b.param(1);
    let ptr = b.addr_of_slot(slot);
    b.store(ptr, key, 8);
    let result = b.call(mix, &[obj, ptr], T::I64, None, None).unwrap();
    b.ret(&[result]);
    b.finish();

    let mut b = m.build_function(main);
    let entry = b.create_block();
    let miss = b.create_block();
    let hit = b.create_block();
    let retry = b.create_block();
    let modify = b.create_block();
    let table = b.create_slot(16, 8);
    let slot = b.create_slot(8, 8);
    let copy = b.create_slot(8, 8);
    b.switch_to_block(entry);
    let table = b.addr_of_slot(table);
    let eight = b.const_int(T::I64, 8);
    let second = b.ptr_offset(table, eight);
    let key = b.addr_of_slot(slot);
    let original = b.param(0);
    let new_a = b.param(1);
    let new_b = b.param(2);
    let new_key = b.param(3);
    let two = b.const_int(T::I64, 2);
    let three = b.const_int(T::I64, 3);
    let null = b.const_zero(T::PTR);
    b.store(table, original, 8);
    b.store(second, two, 8);
    b.store(key, three, 8);
    let result = b.call(get, &[table, key], T::PTR, None, None).unwrap();
    let empty = b.icmp(ICmpPred::Eq, result, null);
    b.branch(empty, miss, hit);
    b.switch_to_block(miss);
    b.jump(retry);
    b.switch_to_block(hit);
    b.store(key, new_key, 8);
    b.jump(retry);
    b.switch_to_block(retry);
    let key_copy = b.addr_of_slot(copy);
    let x = b.load(key, T::I64, 8);
    b.store(key_copy, x, 8);
    b.call(get, &[table, key_copy], T::PTR, None, None);
    b.jump(modify);
    b.switch_to_block(modify);
    b.store(table, new_a, 8);
    b.store(second, new_b, 8);
    b.store(key_copy, new_key, 8);
    let x = b.load(key_copy, T::I64, 8);
    let result = b.call(update, &[table, x], T::I64, None, None).unwrap();
    b.ret(&[result]);
    b.finish();
    let mut m = m.finish();
    for id in [get, mix, update] {
        m.defined_func_mut(id).unwrap().meta.linkage = Linkage::Internal;
    }
    (m, main, mix, update)
}

#[test]
fn reuse_requires_matching_inputs_and_an_executed_producer() {
    let (mut m, main, _, _) = example();
    verify_module(&m).unwrap();
    let before = m.clone();
    assert!(prepare(&mut m));
    assert_eq!(m.functions.len(), before.functions.len() + 2);
    verify_module(&m).unwrap();
    for args in [
        [1, 1, 2, 3],
        [1, 7, 2, 3],
        [1, 1, 7, 3],
        [1, 1, 2, 7],
        [0, 1, 2, 3],
        [0, 0, 2, 3],
    ] {
        diff_check_module(
            &before,
            &m,
            main,
            &args.map(InterpValue::i64),
            InterpConfig::default(),
        )
        .unwrap();
    }
}

#[test]
fn rejects_volatile_inputs_and_unspecializable_callees() {
    let (mut m, _, mix, update) = example();
    m.defined_func_mut(update).unwrap().meta.no_inline = true;
    assert!(!prepare(&mut m));
    m.defined_func_mut(update).unwrap().meta.no_inline = false;
    let f = m.defined_func_mut(mix).unwrap();
    let load = f.insts.iter_mut().find(|i| i.op == Opcode::Load).unwrap();
    load.flags = InstFlags::VOLATILE;
    assert!(!prepare(&mut m));
}
