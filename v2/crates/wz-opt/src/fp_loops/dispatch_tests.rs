use super::*;
use crate::fuzz::{diff_check_module, diff_check_pass};
use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
use wz_target::OptLevel;
use wz_target::TargetSpec;

#[test]
fn repeated_dispatch_keeps_store_order_and_size_limit() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let t = TypeId::I64;
    for n in [19, 33] {
        let mut m = ModuleBuilder::new(target);
        let fid = m.declare_function("dispatch", vec![t], vec![t], CallingConv::Rust);
        let mut b = m.build_function(fid);
        let [
            entry,
            outer,
            h,
            first,
            alt,
            second,
            third,
            tail,
            advance,
            out,
        ] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let seed = b.param(0);
        let zero = b.const_int(t, 0);
        let one = b.const_int(t, 1);
        let three = b.const_int(t, 3);
        let end = b.const_int(t, n);
        let slot = b.create_slot(8, 8);
        let p = b.addr_of_slot(slot);
        b.store(p, seed, 8);
        b.jump(outer);
        b.switch_to_block(outer);
        let (j_id, j) = b.phi(t, &[(entry, zero)]);
        b.jump(h);
        b.switch_to_block(h);
        let (iv, i) = b.phi(t, &[(outer, zero)]);
        let x = b.load(p, t, 8);
        let cond = b.icmp(ICmpPred::Slt, x, i);
        b.branch(cond, first, alt);
        b.switch_to_block(first);
        let more = b.add(x, i);
        b.store(p, more, 8);
        b.jump(tail);
        b.switch_to_block(alt);
        let same = b.icmp(ICmpPred::Eq, x, j);
        b.branch(same, second, third);
        b.switch_to_block(second);
        b.store(p, i, 8);
        b.jump(tail);
        b.switch_to_block(third);
        let less = b.sub(x, j);
        b.store(p, less, 8);
        b.jump(tail);
        b.switch_to_block(tail);
        let next = b.add(i, one);
        b.add_phi_incoming(iv, tail, next);
        let inner = b.icmp(ICmpPred::Slt, next, end);
        b.branch(inner, h, advance);
        b.switch_to_block(advance);
        let k = b.add(j, one);
        b.add_phi_incoming(j_id, advance, k);
        let again = b.icmp(ICmpPred::Slt, k, three);
        b.branch(again, outer, out);
        b.switch_to_block(out);
        let total = b.load(p, t, 8);
        b.ret(&[total]);
        b.finish();
        let orig = m.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &orig,
            &FpLoops,
            fid,
            &[InterpValue::i64(17)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        verify_module(&after).unwrap();
        assert_eq!(after.defined_func(fid).unwrap().blocks.len() > 10, n <= 32);
        for seed in [0, -1, 1, -2, i64::MIN, i64::MAX, 7, 30] {
            diff_check_module(
                &orig,
                &after,
                fid,
                &[InterpValue::i64(seed)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
