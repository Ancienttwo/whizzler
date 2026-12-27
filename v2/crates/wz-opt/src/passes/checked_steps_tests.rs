use super::*;
use crate::fuzz::diff_check_pass;
use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
use wz_target::TargetSpec;

#[test]
fn signed_increment_requires_a_strict_signed_guard() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (pred, exit_on_true, should_fold) in [
        (ICmpPred::Slt, false, true),
        (ICmpPred::Sge, true, true),
        (ICmpPred::Sle, false, false),
        (ICmpPred::Ult, false, false),
    ] {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "checked_step",
            vec![TypeId::I64; 2],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let start = fb.param(0);
        let limit = fb.param(1);
        let entry = fb.create_block();
        let header = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        let overflow = fb.create_block();
        fb.switch_to_block(entry);
        let one = fb.const_int(TypeId::I64, 1);
        fb.jump(header);
        fb.switch_to_block(header);
        let (id, iv) = fb.phi(TypeId::I64, &[]);
        let cond = fb.icmp(pred, iv, limit);
        if exit_on_true {
            fb.branch(cond, exit, body);
        } else {
            fb.branch(cond, body, exit);
        }
        fb.switch_to_block(body);
        let pair = fb.int_overflow(Opcode::AddOverflow, true, one, iv);
        let next = fb.extract_result(pair, 0);
        let flag = fb.extract_result(pair, 1);
        fb.branch(flag, overflow, header);
        fb.add_phi_incoming(id, entry, start);
        fb.add_phi_incoming(id, body, next);
        fb.switch_to_block(overflow);
        fb.ret(&[one]);
        fb.switch_to_block(exit);
        fb.ret(&[iv]);
        fb.finish();
        let m = mb.finish();
        verify_module(&m).unwrap();
        let hi = i64::MAX;
        for (a, b) in [
            (hi - 1, hi),
            (hi, hi),
            (-2, 1),
            (hi, -1),
            (i64::MIN, i64::MIN + 1),
        ] {
            let after = diff_check_pass(
                &m,
                &RangeInclusiveOptPass,
                fid,
                &[InterpValue::i64(a), InterpValue::i64(b)],
                OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(fid).unwrap();
            let has_extract = f
                .block_insts(body)
                .any(|i| f.insts[i.index()].op == Opcode::ExtractResult);
            assert_eq!(has_extract, !should_fold, "{pred:?}");
        }
    }
}

#[test]
fn shifted_indices_need_nonnegative_nonwrapping_arithmetic() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (start, stride, bias, divisor, should_fold) in [
        (0, 3, 1, 8, true),
        (1, 1, 9, 4, true),
        (-2, 3, 1, 8, false),
        (0, i64::MAX, 1, 4, false),
        (0, 2, -1, 8, false),
        (0, 1, 0, 7, false),
        (0, 2, 1, -4, false),
    ] {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("wrap", vec![], vec![TypeId::I64], CallingConv::Rust);
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let header = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(entry);
        let [zero, one, init, end, scale, offset, k] = [0, 1, start, 19, stride, bias, divisor]
            .map(|n| fb.const_int(TypeId::I64, n as u64 as u128));
        fb.jump(header);
        fb.switch_to_block(header);
        let (id, iv) = fb.phi(TypeId::I64, &[]);
        let (sum_id, sum) = fb.phi(TypeId::I64, &[]);
        let cond = fb.icmp(ICmpPred::Slt, iv, end);
        fb.branch(cond, body, exit);
        fb.switch_to_block(body);
        let row = fb.mul(iv, scale);
        let x = fb.add(row, offset);
        let r = fb.binop(Opcode::SRem, InstFlags::NONE, x, k);
        let q = fb.binop(Opcode::SDiv, InstFlags::NONE, x, k);
        let v = fb.add(r, q);
        let total = fb.add(sum, v);
        let next = fb.add(iv, one);
        fb.jump(header);
        fb.add_phi_incoming(id, entry, init);
        fb.add_phi_incoming(id, body, next);
        fb.add_phi_incoming(sum_id, entry, zero);
        fb.add_phi_incoming(sum_id, body, total);
        fb.switch_to_block(exit);
        fb.ret(&[sum]);
        fb.finish();
        let m = mb.finish();
        verify_module(&m).unwrap();
        let after = diff_check_pass(
            &m,
            &RangeInclusiveOptPass,
            fid,
            &[],
            OptPipelineConfig::for_level(OptLevel::Aggressive, target),
            InterpConfig::default(),
        )
        .unwrap();
        let f = after.defined_func(fid).unwrap();
        let ops: Vec<_> = f
            .block_insts(body)
            .map(|id| f.insts[id.index()].op)
            .collect();
        assert_eq!(ops.contains(&Opcode::LShr), should_fold);
        assert_eq!(ops.contains(&Opcode::And), should_fold);
        let power_of_two = divisor > 1 && (divisor as u64).is_power_of_two();
        assert_eq!(ops.contains(&Opcode::SRem), !power_of_two);
        assert_eq!(
            ops.iter().filter(|&&op| op == Opcode::SDiv).count(),
            usize::from(!should_fold)
        );
        assert_eq!(ops.contains(&Opcode::SDiv), !should_fold);
    }
}

#[test]
fn signed_remainder_bounds_hold_for_unknown_offsets() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (pad, nonnegative) in [(65, true), (64, false)] {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "offset",
            vec![TypeId::I64; 2],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(fid);
        let (pos, dir) = (b.param(0), b.param(1));
        let entry = b.create_block();
        b.switch_to_block(entry);
        let [three, size, shift] = [3, 64, pad].map(|c| b.const_int(TypeId::I64, c));
        let col = b.binop(Opcode::SRem, InstFlags::NONE, pos, size);
        let q = b.binop(Opcode::SDiv, InstFlags::NONE, dir, three);
        let base = b.mul(q, three);
        let delta = b.binop(Opcode::Sub, InstFlags::NONE, dir, base);
        let center = b.add(shift, col);
        let x = b.binop(Opcode::Sub, InstFlags::NONE, center, delta);
        let result = b.binop(Opcode::SRem, InstFlags::NONE, x, size);
        b.ret(&[result]);
        b.finish();
        let m = mb.finish();
        let mut after = m.clone();
        let f = after.defined_func_mut(fid).unwrap();
        let cfg = CfgInfo::compute(f);
        let dom = DomTree::compute(f, &cfg);
        let loops = LoopForest::compute(f, &cfg, &dom);
        assert_eq!(index_ranges::simplify(f, &cfg, &dom, &loops), nonnegative);
        verify_module(&after).unwrap();
        for (a, d) in [
            (-63, 2),
            (-1, -1),
            (127, -2),
            (i64::MIN, i64::MAX),
            (i64::MAX, i64::MIN),
        ] {
            crate::fuzz::diff_check_module(
                &m,
                &after,
                fid,
                &[a, d].map(InterpValue::i64),
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}

#[test]
fn dynamic_stride_uses_a_checked_fallback_for_wrap_and_bad_indices() {
    use wz_ir::TrapCode;
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "strided_store",
        vec![TypeId::I64; 4],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let mut b = mb.build_function(fid);
    let (start, end, step, len) = (b.param(0), b.param(1), b.param(2), b.param(3));
    let [pre, hdr, check, store, fail, exit] = std::array::from_fn(|_| b.create_block());
    let slot = b.create_slot(128, 8);
    b.switch_to_block(pre);
    let base = b.addr_of_slot(slot);
    let shift = b.const_int(TypeId::I64, 3);
    let zero = b.const_int(TypeId::I64, 0);
    let mut slots = vec![];
    for i in 0..16 {
        let off = b.const_int(TypeId::I64, i * 8);
        let ptr = b.ptr_offset(base, off);
        b.store(ptr, zero, 8);
        slots.push(ptr);
    }
    b.jump(hdr);
    b.switch_to_block(hdr);
    let (id, iv) = b.phi(TypeId::I64, &[(pre, start)]);
    let active = b.icmp(ICmpPred::Slt, iv, end);
    b.branch(active, check, exit);
    b.switch_to_block(check);
    let valid = b.icmp(ICmpPred::Ult, iv, len);
    b.branch(valid, store, fail);
    b.switch_to_block(fail);
    b.set_block_cold(fail, true);
    // The original checked path still owns this diagnostic.
    b.store(base, iv, 8);
    b.trap(TrapCode::BoundsCheck);
    b.switch_to_block(store);
    let off = b.binop(Opcode::Shl, InstFlags::NONE, iv, shift);
    let p = b.ptr_offset(base, off);
    b.store(p, iv, 8);
    let next = b.add(step, iv);
    b.jump(hdr);
    b.add_phi_incoming(id, store, next);
    b.switch_to_block(exit);
    let mut sum = zero;
    for p in slots {
        let value = b.load(p, TypeId::I64, 8);
        sum = b.add(sum, value);
    }
    b.ret(&[sum]);
    b.finish();
    let m = mb.finish();
    verify_module(&m).unwrap();
    let args = [1, 16, 3, 16].map(InterpValue::i64);
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let after = diff_check_pass(
        &m,
        &LoopBceVersionPass,
        fid,
        &args,
        cfg,
        InterpConfig::default(),
    )
    .unwrap();
    let f = after.defined_func(fid).unwrap();
    assert!(f.blocks.len() > m.defined_func(fid).unwrap().blocks.len());
    for args in [
        [0, 15, 4, 16],
        [15, 16, 6, 16],
        [5, 5, 0, 0],
        [5, 1, 2, 0],
        [-1, 3, 1, 16],
        [0, 14, 3, 7],
        [2, 15, -1, 16],
        [1, 15, i64::MAX, 16],
        [0, 2, 0, 0],
    ] {
        crate::fuzz::diff_check_module(
            &m,
            &after,
            fid,
            &args.map(InterpValue::i64),
            InterpConfig::default(),
        )
        .unwrap();
    }
}

#[test]
fn dynamic_stride_cannot_bypass_a_cold_live_out() {
    use wz_ir::TrapCode;
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "cold_exit",
        vec![TypeId::I64; 4],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let mut b = mb.build_function(fid);
    let (start, end, step, len) = (b.param(0), b.param(1), b.param(2), b.param(3));
    let [pre, hdr, check, store, fail, exit, cold, ret] = std::array::from_fn(|_| b.create_block());
    let slot = b.create_slot(8, 8);
    b.switch_to_block(pre);
    let base = b.addr_of_slot(slot);
    b.jump(hdr);
    b.switch_to_block(hdr);
    let (id, iv) = b.phi(TypeId::I64, &[(pre, start)]);
    let active = b.icmp(ICmpPred::Slt, iv, end);
    b.branch(active, check, exit);
    b.switch_to_block(check);
    let valid = b.icmp(ICmpPred::Ult, iv, len);
    b.branch(valid, store, fail);
    b.switch_to_block(fail);
    b.set_block_cold(fail, true);
    b.trap(TrapCode::BoundsCheck);
    b.switch_to_block(store);
    b.store(base, iv, 8);
    let next = b.add(step, iv);
    b.jump(hdr);
    b.add_phi_incoming(id, store, next);
    b.switch_to_block(exit);
    let report = b.icmp(ICmpPred::Eq, end, len);
    b.branch(report, cold, ret);
    b.switch_to_block(cold);
    b.set_block_cold(cold, true);
    // This diagnostic is reachable after a normal or an empty loop.
    // Only the bounds failure inside the loop belongs to the slow path.
    b.store(base, iv, 8);
    b.trap(TrapCode::BoundsCheck);
    b.switch_to_block(ret);
    b.ret(&[len]);
    b.finish();
    let m = mb.finish();
    verify_module(&m).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let after = diff_check_pass(
        &m,
        &LoopBceVersionPass,
        fid,
        &[4, 4, 1, 4].map(InterpValue::i64),
        cfg,
        InterpConfig::default(),
    )
    .unwrap();
    assert_eq!(
        after.defined_func(fid).unwrap().blocks.len(),
        m.defined_func(fid).unwrap().blocks.len()
    );
}
