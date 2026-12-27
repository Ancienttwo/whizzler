use super::*;
use crate::fuzz::{diff_check_module, diff_check_pass};
use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
use wz_target::TargetSpec;

#[test]
fn signed_remainder_tests_preserve_negative_dividends_and_halfway_values() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let ty = TypeId::I64;
    for (pred, k) in [
        (ICmpPred::Eq, 0),
        (ICmpPred::Ne, 0),
        (ICmpPred::Slt, 4),
        (ICmpPred::Sge, 4),
    ] {
        let mut m = ModuleBuilder::new(target);
        let id = m.declare_function("filter", vec![ty], vec![TypeId::I1], CallingConv::Rust);
        let mut f = m.build_function(id);
        let entry = f.create_block();
        f.switch_to_block(entry);
        let x = f.param(0);
        let m24 = f.const_int(ty, 24);
        let m8 = f.const_int(ty, 8);
        let limit = f.const_int(ty, k);
        let r = f.binop(Opcode::SRem, InstFlags::NONE, x, m24);
        let r = f.binop(Opcode::SRem, InstFlags::NONE, r, m8);
        let c = f.icmp(pred, r, limit);
        f.ret(&[c]);
        f.finish();
        let m = m.finish();
        let mut after = m.clone();
        let f = after.defined_func_mut(id).unwrap();
        let test = InstId::new(f.value_meta(c).unwrap().def);
        assert_eq!(fold_remainder_test(f, test), Some(()));
        verify_module(&after).unwrap();
        for n in (-49..50).chain([i64::MIN, i64::MAX]) {
            diff_check_module(
                &m,
                &after,
                id,
                &[InterpValue::i64(n)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}

#[test]
fn triangular_scan_proves_the_interior_only() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let ty = TypeId::I64;
    let mut m = ModuleBuilder::new(target);
    let id = m.declare_function("triangle", vec![], vec![TypeId::I1], CallingConv::Rust);
    let mut f = m.build_function(id);
    let [entry, outer, row, inner, body, next_row, exit] =
        std::array::from_fn(|_| f.create_block());
    f.switch_to_block(entry);
    let zero = f.const_int(ty, 0);
    let one = f.const_int(ty, 1);
    let n = f.const_int(ty, 16);
    f.jump(outer);
    f.switch_to_block(outer);
    let (d_phi, d) = f.phi(ty, &[(entry, one)]);
    let more = f.icmp(ICmpPred::Slt, d, n);
    f.branch(more, row, exit);
    f.switch_to_block(row);
    let bound = f.sub(n, d);
    f.jump(inner);
    f.switch_to_block(inner);
    let (i_phi, i) = f.phi(ty, &[(row, zero)]);
    let cont = f.icmp(ICmpPred::Slt, i, bound);
    f.branch(cont, body, next_row);
    f.switch_to_block(body);
    let j = f.add(i, d);
    let inside = f.icmp(ICmpPred::Ult, j, n);
    let step = f.add(i, one);
    f.add_phi_incoming(i_phi, body, step);
    f.jump(inner);
    f.switch_to_block(next_row);
    let j = f.add(i, d);
    let outside = f.icmp(ICmpPred::Ult, j, n);
    let d1 = f.add(d, one);
    f.add_phi_incoming(d_phi, next_row, d1);
    f.jump(outer);
    f.switch_to_block(exit);
    let check = f.icmp(ICmpPred::Eq, d, n);
    f.ret(&[check]);
    f.finish();
    let m = m.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let after = diff_check_pass(
        &m,
        &RangeInclusiveOptPass,
        id,
        &[],
        cfg,
        InterpConfig::default(),
    )
    .unwrap();
    let f = after.defined_func(id).unwrap();
    assert_eq!(const_int_of(f, inside), Some((1, 1)));
    assert_eq!(const_int_of(f, outside), None);
}
