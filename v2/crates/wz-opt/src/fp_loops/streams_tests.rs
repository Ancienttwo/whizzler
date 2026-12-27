use super::*;
use crate::fuzz::{diff_check_module, diff_check_pass};
use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
use wz_target::{OptLevel, TargetSpec};

#[test]
fn guarded_updates_preserve_overlap_bounds_and_scalar_tails() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (volatile, wrong_index, extra_store, proven) in [
        (false, false, false, true),
        (false, false, false, false),
        (true, false, false, false),
        (false, true, false, false),
        (false, false, true, false),
    ] {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "scaled_update",
            vec![I, I, I, I],
            vec![I],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(fid);
        let (src, dst, begin, len) = (b.param(0), b.param(1), b.param(2), b.param(3));
        let entry = b.create_block();
        let head = b.create_block();
        let mid = if proven { head } else { b.create_block() };
        let latch = if proven { head } else { b.create_block() };
        let fail = (!proven).then(|| b.create_block());
        let exit = b.create_block();
        let slot = b.create_slot(80 * 8, 8);
        b.switch_to_block(entry);
        let one = b.const_int(I, 1);
        let three = b.const_int(I, 3);
        let end = b.const_int(I, 35);
        let scale = b.const_float_bits(F, 1.0000000000000002f64.to_bits() as u128);
        let base = b.addr_of_slot(slot);
        let mut addresses = vec![];
        for j in 0..80 {
            let index = b.const_int(I, 8 * j);
            let ptr = b.ptr_offset(base, index);
            let value = b.const_float_bits(F, ((j as f64 - 3.8) / 5.).to_bits() as u128);
            b.store(ptr, value, 8);
            addresses.push(ptr);
        }
        b.jump(head);
        b.switch_to_block(head);
        let (phi, iv) = b.phi(I, &[]);
        let next = b.add(iv, one);
        let x = b.add(src, iv);
        if let Some(fail) = fail {
            let ok = b.icmp(ICmpPred::Ult, x, len);
            b.branch(ok, mid, fail);
            b.switch_to_block(mid);
        }
        let off = b.binop(Opcode::Shl, InstFlags::NONE, x, three);
        let ptr = b.ptr_offset(base, off);
        let a = b.load_with_flags(
            ptr,
            F,
            8,
            if volatile {
                InstFlags::VOLATILE
            } else {
                InstFlags::NONE
            },
        );
        let y = b.add(iv, dst);
        if let Some(fail) = fail {
            let ok = b.icmp(ICmpPred::Ult, if wrong_index { iv } else { y }, len);
            b.branch(ok, latch, fail);
            b.switch_to_block(latch);
        }
        let off = b.binop(Opcode::Shl, InstFlags::NONE, y, three);
        let ptr = b.ptr_offset(base, off);
        let old = b.load(ptr, F, 8);
        let product = b.binop(Opcode::FMul, InstFlags::NONE, a, scale);
        let updated = b.binop(Opcode::FSub, InstFlags::NONE, old, product);
        b.store(ptr, updated, 8);
        if extra_store {
            b.store(ptr, old, 8);
        }
        let again = b.icmp(ICmpPred::Slt, next, end);
        b.branch(again, head, exit);
        b.add_phi_incoming(phi, entry, begin);
        b.add_phi_incoming(phi, latch, next);
        if let Some(fail) = fail {
            b.switch_to_block(fail);
            b.set_block_cold(fail, true);
            b.jump(exit);
        }
        b.switch_to_block(exit);
        // Consume every stored bit, even when a bounds check exits early.
        let mut result = b.const_int(I, 0);
        let factor = b.const_int(I, 103);
        for ptr in addresses {
            let v = b.load(ptr, F, 8);
            let bits = b.cast(Opcode::Bitcast, v, I);
            let sum = b.mul(result, factor);
            result = b.add(sum, bits);
        }
        b.ret(&[result]);
        b.finish();
        let m = mb.finish();
        verify_module(&m).unwrap();
        let args = [0, 40, 0, 80].map(InterpValue::i64);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after =
            diff_check_pass(&m, &FpLoops, fid, &args, cfg, InterpConfig::default()).unwrap();
        verify_module(&after).unwrap();
        let f = after.defined_func(fid).unwrap();
        let packed = f
            .insts
            .iter()
            .any(|op| op.op == Opcode::FMul && f.value_type(op.result) == Some(V));
        assert_eq!(packed, !volatile && !wrong_index && !extra_store);
        if !packed {
            continue;
        }
        for (a, b) in [(40, 0), (0, 40), (0, 1), (1, 0), (0, 0), (0, 3)] {
            for (start, n) in [
                (0, 80),
                (1, 80),
                (2, 80),
                (3, 80),
                (20, 80),
                (34, 80),
                (-1, 80),
                (0, 54),
                (0, 3),
                (0, 0),
            ] {
                let args = [a, b, start, n].map(InterpValue::i64);
                diff_check_module(&m, &after, fid, &args, InterpConfig::default()).unwrap();
            }
        }
    }
}
