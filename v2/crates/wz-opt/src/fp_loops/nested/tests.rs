use wz_ir::FCmpPred;

use super::*;
use crate::fuzz::{diff_check_module, diff_check_pass, diff_check_pipeline};
use crate::passes::{CfgSimplifyPass, DseAdcePass, GvnPass, LoopRotatePass};
use crate::pipeline::OptPipeline;
use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
use wz_target::{OptLevel, TargetSpec};

fn test_pipe(target: TargetSpec) -> OptPipeline {
    let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_function_pass(FpLoops);
    pipe.add_function_pass(LoopRotatePass);
    pipe.add_function_pass(CfgSimplifyPass);
    pipe.add_function_pass(GvnPass);
    pipe.add_function_pass(DseAdcePass);
    pipe
}

fn has_op(f: &Function, op: Opcode, ty: TypeId) -> bool {
    f.insts
        .iter()
        .zip(&f.inst_links)
        .any(|(i, l)| l.block.is_valid() && i.op == op && f.value_type(i.result) == Some(ty))
}

fn has_add_const(f: &Function, c: u128) -> bool {
    f.insts.iter().zip(&f.inst_links).any(|(i, l)| {
        l.block.is_valid()
            && i.op == Opcode::Add
            && f.inst_raw_operands(i)
                .iter()
                .any(|&w| const_int_of(f, ValueId::new(w)) == Some((c, 64)))
    })
}

#[test]
fn nested_series_four_lanes_preserves_order_aliasing_tails_and_idempotency() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "nested_series",
        vec![I, I, I, F],
        vec![I],
        CallingConv::Rust,
    );
    let mut b = mb.build_function(fid);
    let (n, in_lim, dst_off, freq) = (b.param(0), b.param(1), b.param(2), b.param(3));
    let slot = b.create_slot(40 * 8, 8);
    let [entry, outer_hdr, inner_bb, outer_latch, exit] = std::array::from_fn(|_| b.create_block());
    b.switch_to_block(entry);
    let base = b.addr_of_slot(slot);
    let zero = b.const_int(I, 0);
    let one = b.const_int(I, 1);
    let three = b.const_int(I, 3);
    let cf =
        |b: &mut wz_ir::FunctionBuilder<'_>, x: f64| b.const_float_bits(F, x.to_bits() as u128);
    let half = cf(&mut b, 0.5);
    let step = cf(&mut b, std::f64::consts::PI / 256.0);
    let half_pi = cf(&mut b, std::f64::consts::FRAC_PI_2);
    let neg_half_pi = cf(&mut b, -std::f64::consts::FRAC_PI_2);
    let two_pi = cf(&mut b, std::f64::consts::TAU);
    let two = cf(&mut b, 2.0);
    let pi = cf(&mut b, std::f64::consts::PI);
    let neg_pi = cf(&mut b, -std::f64::consts::PI);
    for j in 0..20u128 {
        let off = b.const_int(I, j * 8);
        let p = b.ptr_offset(base, off);
        let val = ((j as f64) - 6.3) * 0.371 + if j.is_multiple_of(3) { 1e-9 } else { -1e-7 };
        let v = cf(&mut b, val);
        b.store(p, v, 8);
    }
    let init_off = b.const_int(I, 32 * 8);
    let init_ptr = b.ptr_offset(base, init_off);
    let init_acc = cf(&mut b, 0.125);
    b.store(init_ptr, init_acc, 8);
    let dst_ptr = b.ptr_offset(base, dst_off);
    b.jump(outer_hdr);

    b.switch_to_block(outer_hdr);
    let (j_phi, j) = b.phi(I, &[(entry, zero)]);
    let j_next = b.add(j, one);
    let off = b.binop(Opcode::Shl, InstFlags::NONE, j, three);
    let x_ptr = b.ptr_offset(base, off);
    let xj = b.load(x_ptr, F, 8);
    let jf = b.cast(Opcode::SIToFP, j, F);
    let t0 = b.binop(Opcode::FAdd, InstFlags::NONE, jf, half);
    let t1 = b.binop(Opcode::FMul, InstFlags::NONE, step, t0);
    let t2 = b.binop(Opcode::FMul, InstFlags::NONE, t1, freq);
    let ang = b.binop(Opcode::FAdd, InstFlags::NONE, t2, half_pi);
    let q = b.binop(Opcode::FDiv, InstFlags::NONE, ang, two_pi);
    let qi = b.cast(Opcode::FPToSISat, q, I);
    let qf = b.cast(Opcode::SIToFP, qi, F);
    let m1 = b.binop(Opcode::FMul, InstFlags::NONE, qf, two);
    let m2 = b.binop(Opcode::FMul, InstFlags::NONE, m1, pi);
    let r0 = b.binop(Opcode::FSub, InstFlags::NONE, ang, m2);
    let c1 = b.fcmp(FCmpPred::Ogt, r0, pi);
    let delta = b.binop(Opcode::FSub, InstFlags::NONE, r0, two_pi);
    let r1 = b.select(c1, delta, r0);
    let c2 = b.fcmp(FCmpPred::Olt, r1, neg_pi);
    let delta = b.binop(Opcode::FAdd, InstFlags::NONE, r1, two_pi);
    let r2 = b.select(c2, delta, r1);
    let c3 = b.fcmp(FCmpPred::Ogt, r2, half_pi);
    let delta = b.binop(Opcode::FSub, InstFlags::NONE, pi, r2);
    let r3 = b.select(c3, delta, r2);
    let c4 = b.fcmp(FCmpPred::Olt, r3, neg_half_pi);
    let delta = b.binop(Opcode::FSub, InstFlags::NONE, neg_pi, r3);
    let r4 = b.select(c4, delta, r3);
    let neg = b.unop(Opcode::FNeg, InstFlags::NONE, r4);
    let neg_sq = b.binop(Opcode::FMul, InstFlags::NONE, neg, r4);
    b.jump(inner_bb);

    b.switch_to_block(inner_bb);
    let (ti, t) = b.phi(I, &[(outer_hdr, one)]);
    let (termi, term) = b.phi(F, &[(outer_hdr, r4)]);
    let (sumi, sum) = b.phi(F, &[(outer_hdr, r4)]);
    let t_next = b.add(t, one);
    let two_t = b.binop(Opcode::Shl, InstFlags::NONE, t, one);
    let two_t_p1 = b.add(two_t, one);
    let denom_i = b.mul(two_t, two_t_p1);
    let denom = b.cast(Opcode::SIToFP, denom_i, F);
    let ratio = b.binop(Opcode::FDiv, InstFlags::NONE, neg_sq, denom);
    let next_term = b.binop(Opcode::FMul, InstFlags::NONE, term, ratio);
    let next_sum = b.binop(Opcode::FAdd, InstFlags::NONE, sum, next_term);
    b.add_phi_incoming(ti, inner_bb, t_next);
    b.add_phi_incoming(termi, inner_bb, next_term);
    b.add_phi_incoming(sumi, inner_bb, next_sum);
    let in_more = b.icmp(ICmpPred::Slt, t_next, in_lim);
    b.branch(in_more, inner_bb, outer_latch);

    b.switch_to_block(outer_latch);
    let prod = b.binop(Opcode::FMul, InstFlags::NONE, xj, next_sum);
    let old = b.load(dst_ptr, F, 8);
    let acc = b.binop(Opcode::FAdd, InstFlags::NONE, old, prod);
    b.store(dst_ptr, acc, 8);
    b.add_phi_incoming(j_phi, outer_latch, j_next);
    let out_more = b.icmp(ICmpPred::Slt, j_next, n);
    b.branch(out_more, outer_hdr, exit);

    b.switch_to_block(exit);
    let out_v = b.load(dst_ptr, F, 8);
    let bits = b.cast(Opcode::Bitcast, out_v, I);
    b.ret(&[bits]);
    b.finish();

    let before = mb.finish();
    verify_module(&before).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let args = [
        InterpValue::i64(16),
        InterpValue::i64(11),
        InterpValue::i64(256),
        InterpValue::f64(3.0),
    ];
    let after = diff_check_pass(
        &before,
        &FpLoops,
        fid,
        &args,
        cfg.clone(),
        InterpConfig::default(),
    )
    .unwrap();
    let f = after.defined_func(fid).unwrap();
    assert!(has_op(f, Opcode::FDiv, V));
    assert!(has_op(f, Opcode::VecSelect, V));
    assert!(has_op(f, Opcode::FCmp, MASK));
    assert!(has_add_const(f, 4));
    let mut again = f.clone();
    let mut cache = FunctionAnalysisCache::new();
    assert_eq!(
        FpLoops
            .run(&mut again, Some(&after), &cfg, &mut cache)
            .unwrap(),
        PreservedAnalyses::ALL
    );

    for (nv, il, doff, fr) in [
        (-1, 11, 256, 3.0),
        (0, 11, 256, 3.0),
        (1, 11, 256, 3.0),
        (2, 11, 256, 3.0),
        (3, 11, 256, 3.0),
        (4, 11, 256, 3.0),
        (5, 11, 256, 3.0),
        (7, 11, 256, 3.0),
        (13, 11, 256, -2.5),
        (16, 11, 256, 0.0),
        (16, 11, 256, -0.0),
        (16, 11, 256, 1e12),
        (8, 11, 256, f64::INFINITY),
        (8, 11, 256, f64::NAN),
        (8, -1, 256, 3.0),
        (8, 1, 256, 3.0),
        (8, 2, 256, 3.0),
        (8, 6, 256, 3.0),
        (8, 11, 0, 3.0),
        (8, 11, 8, 3.0),
        (8, 11, 24, 3.0),
        (5, 11, 32, 3.0),
        (8, 11, 32, 3.0),
    ] {
        let a = [
            InterpValue::i64(nv),
            InterpValue::i64(il),
            InterpValue::i64(doff),
            InterpValue::f64(fr),
        ];
        diff_check_module(&before, &after, fid, &a, InterpConfig::default()).unwrap();
    }
    let piped = diff_check_pipeline(
        &before,
        &test_pipe(target),
        fid,
        &[
            InterpValue::i64(13),
            InterpValue::i64(11),
            InterpValue::i64(256),
            InterpValue::f64(3.0),
        ],
        InterpConfig::default(),
    )
    .unwrap();
    assert!(has_op(piped.defined_func(fid).unwrap(), Opcode::FDiv, V));
}

#[test]
fn nested_2lane_step_no_guard_and_proof_gap_fallbacks() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    // mode: 0 = 2-lane even no-tail FSub, 1 = 2-lane odd tail FAdd(!acc_first),
    //       2 = bad uniform phi backedge (j_iv), 3 = volatile load, 4 = FM_REASSOC
    // 5..=7 = unused arm with poison/undef, 8 = input load on a recurrence backedge.
    // 9 = a caller-supplied operand only read on an untaken select arm.
    // 10 = an invariant stream address reconstructed from its integer representation.
    for mode in 0..=10u8 {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("nested_mode", vec![F], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let seed = b.param(0);
        let slot = b.create_slot(8, 8);
        let [entry, outer_hdr, inner_bb, outer_latch, exit] =
            std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let dst = b.addr_of_slot(slot);
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let out_lim = b.const_int(I, if mode == 1 { 7 } else { 6 });
        let in_lim = b.const_int(I, 6);
        let fzero = b.const_float_bits(F, 0.0f64.to_bits() as u128);
        let fone = b.const_float_bits(F, 1.0f64.to_bits() as u128);
        b.store(dst, if mode == 9 { fzero } else { seed }, 8);
        let unused = match mode {
            5 => Some(b.const_poison(F)),
            6 => Some(b.const_undef(F)),
            9 => Some(seed),
            _ => None,
        };
        let width = b.const_int(I, 64);
        let input = if matches!(mode, 8 | 10) {
            let data = b.create_slot(64, 8);
            let base = b.addr_of_slot(data);
            for k in 0..6 {
                let off = b.const_int(I, k * 8);
                let ptr = b.ptr_offset(base, off);
                b.store(ptr, seed, 8);
            }
            Some(if mode == 10 {
                let raw = b.cast(Opcode::PtrToInt, base, I);
                b.cast(Opcode::IntToPtr, raw, TypeId::PTR)
            } else {
                base
            })
        } else {
            None
        };
        b.jump(outer_hdr);

        b.switch_to_block(outer_hdr);
        let (j_phi, j) = b.phi(I, &[(entry, zero)]);
        let j_next = b.add(j, one);
        let jf = b.cast(Opcode::SIToFP, j, F);
        let x0 = b.binop(Opcode::FAdd, InstFlags::NONE, jf, fone);
        let stream = input.map(|base| {
            let scale = b.const_int(I, 3);
            let idx = b.binop(Opcode::Shl, InstFlags::NONE, j, scale);
            let addr = b.ptr_offset(base, idx);
            b.load(addr, F, 8)
        });
        b.jump(inner_bb);

        b.switch_to_block(inner_bb);
        let (ki, k) = b.phi(I, &[(outer_hdr, one)]);
        if mode == 2 {
            let (bi, _) = b.phi(I, &[(outer_hdr, zero)]);
            b.add_phi_incoming(bi, inner_bb, j);
        }
        let (ai, a) = b.phi(F, &[(outer_hdr, x0)]);
        let (bi, bv) = b.phi(F, &[(outer_hdr, fone)]);
        let (ci, cv) = b.phi(F, &[(outer_hdr, fzero)]);
        let k_next = b.add(k, one);
        let kf = b.cast(Opcode::SIToFP, k, F);
        let bad = if mode == 7 {
            // k << 64 produces poison, but the scalar never selects it.
            let shifted = b.binop(Opcode::Shl, InstFlags::NONE, k, width);
            let cmp = b.icmp(ICmpPred::Eq, shifted, zero);
            Some(b.select(cmp, fzero, fone))
        } else {
            unused
        };
        let numerator = if let Some(other) = bad {
            let cond = b.fcmp(FCmpPred::Olt, a, a);
            b.select(cond, other, a)
        } else {
            a
        };
        let a1 = b.binop(Opcode::FDiv, InstFlags::NONE, numerator, kf);
        let b1 = b.binop(Opcode::FMul, InstFlags::NONE, bv, a1);
        let add_flags = if mode == 4 {
            InstFlags::FM_REASSOC
        } else {
            InstFlags::NONE
        };
        let c1 = b.binop(Opcode::FAdd, add_flags, cv, b1);
        b.add_phi_incoming(ki, inner_bb, k_next);
        b.add_phi_incoming(ai, inner_bb, stream.unwrap_or(a1));
        b.add_phi_incoming(bi, inner_bb, b1);
        b.add_phi_incoming(ci, inner_bb, c1);
        let in_more = b.icmp(ICmpPred::Slt, k_next, in_lim);
        b.branch(in_more, inner_bb, outer_latch);

        b.switch_to_block(outer_latch);
        let lflags = if mode == 3 {
            InstFlags::VOLATILE
        } else {
            InstFlags::NONE
        };
        let old = b.load_with_flags(dst, F, 8, lflags);
        let acc = if mode == 1 {
            b.binop(Opcode::FAdd, InstFlags::NONE, c1, old)
        } else {
            b.binop(Opcode::FSub, InstFlags::NONE, old, c1)
        };
        b.store(dst, acc, 8);
        b.add_phi_incoming(j_phi, outer_latch, j_next);
        let out_more = b.icmp(ICmpPred::Slt, j_next, out_lim);
        b.branch(out_more, outer_hdr, exit);

        b.switch_to_block(exit);
        let res = b.load(dst, F, 8);
        let bits = b.cast(Opcode::Bitcast, res, I);
        b.ret(&[bits]);
        b.finish();

        let before = mb.finish();
        verify_module(&before).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &before,
            &FpLoops,
            fid,
            &[InterpValue::f64(0.5)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        let f = after.defined_func(fid).unwrap();
        assert_eq!(
            has_op(f, Opcode::FDiv, V),
            mode < 2 || matches!(mode, 8 | 10),
            "mode {mode}"
        );
        if mode == 9 {
            for arg in [InterpValue::Poison(F), InterpValue::Undef(F)] {
                diff_check_module(&before, &after, fid, &[arg], InterpConfig::default()).unwrap();
            }
        }
        if mode < 2 {
            assert!(has_add_const(f, 2));
            for s in [-0.0, 1.75, f64::NAN] {
                diff_check_module(
                    &before,
                    &after,
                    fid,
                    &[InterpValue::f64(s)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
            diff_check_pipeline(
                &before,
                &test_pipe(target),
                fid,
                &[InterpValue::f64(0.5)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}

#[test]
fn stream_output_preserves_shifted_aliases_and_partial_vectors() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("stream_recurrence", vec![I, I], vec![I], CallingConv::Rust);
    let mut b = mb.build_function(fid);
    let (n, dst_off) = (b.param(0), b.param(1));
    let slot = b.create_slot(48 * 8, 8);
    let [entry, header, inner, latch, exit] = std::array::from_fn(|_| b.create_block());
    b.switch_to_block(entry);
    let base = b.addr_of_slot(slot);
    let zero = b.const_int(I, 0);
    let one = b.const_int(I, 1);
    let three = b.const_int(I, 3);
    let start = b.const_int(TypeId::I32, 0);
    let step = b.const_int(TypeId::I32, 1);
    let limit = b.const_int(TypeId::I32, 7);
    let half = b.const_float_bits(F, 0.5f64.to_bits() as u128);
    for i in 0..48 {
        let off = b.const_int(I, i * 8);
        let ptr = b.ptr_offset(base, off);
        let value = b.const_float_bits(F, (0.31 * i as f64 - 4.2).to_bits() as u128);
        b.store(ptr, value, 8);
    }
    let offset = b.const_int(I, 64);
    let input = b.ptr_offset(base, offset);
    let output = b.ptr_offset(base, dst_off);
    b.jump(header);

    b.switch_to_block(header);
    let (j_phi, j) = b.phi(I, &[(entry, zero)]);
    let next = b.add(j, one);
    let bytes = b.binop(Opcode::Shl, InstFlags::NONE, j, three);
    let src = b.ptr_offset(input, bytes);
    let x = b.load(src, F, 8);
    b.jump(inner);
    b.switch_to_block(inner);
    let (k_phi, k) = b.phi(TypeId::I32, &[(header, start)]);
    let (val_phi, val) = b.phi(F, &[(header, x)]);
    let inc = b.add(k, step);
    let scaled = b.binop(Opcode::FMul, InstFlags::NONE, val, half);
    let updated = b.binop(Opcode::FAdd, InstFlags::NONE, scaled, x);
    b.add_phi_incoming(k_phi, inner, inc);
    b.add_phi_incoming(val_phi, inner, updated);
    let again = b.icmp(ICmpPred::Slt, inc, limit);
    b.branch(again, inner, latch);
    b.switch_to_block(latch);
    let dst = b.ptr_offset(output, bytes);
    b.store(dst, updated, 8);
    b.add_phi_incoming(j_phi, latch, next);
    let more = b.icmp(ICmpPred::Slt, next, n);
    b.branch(more, header, exit);
    b.switch_to_block(exit);
    let mut sum = zero;
    for i in 0..48 {
        let offset = b.const_int(I, i * 8);
        let ptr = b.ptr_offset(base, offset);
        let value = b.load(ptr, F, 8);
        let bits = b.cast(Opcode::Bitcast, value, I);
        sum = b.mul(sum, three);
        sum = b.add(sum, bits);
    }
    b.ret(&[sum]);
    b.finish();
    let before = mb.finish();
    verify_module(&before).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let args = |n, off| [InterpValue::i64(n), InterpValue::i64(off)];
    let after = diff_check_pass(
        &before,
        &FpLoops,
        fid,
        &args(16, 208),
        cfg,
        InterpConfig::default(),
    )
    .unwrap();
    let f = after.defined_func(fid).unwrap();
    assert!(has_op(f, Opcode::FMul, V));
    assert!(has_add_const(f, 8));
    for n in [1, 7, 8, 9, 15, 16, 17] {
        for off in [0, 56, 64, 72, 120, 208] {
            diff_check_module(&before, &after, fid, &args(n, off), InterpConfig::default())
                .unwrap();
        }
    }
}
