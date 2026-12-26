use wz_ir::{
    CallingConv, DataSection, ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder,
    Opcode, TargetSpec, TypeId,
};
use wz_target::OptLevel;

use super::*;
use crate::fuzz::diff_check_pass;

fn build_count_byte_eq_module(
    target: TargetSpec,
    buf: Vec<u8>,
    needle: u8,
) -> (Module, wz_ir::FuncId) {
    let mut mb = ModuleBuilder::new(target);
    let data_id = mb.add_data("haystack", 1, DataSection::Rodata, buf);

    let kernel = mb.declare_function(
        "count_eq",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(kernel);
        let ptr = fb.param(0);
        let len = fb.param(1);

        let ph = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit_bb = fb.create_block();

        fb.switch_to_block(ph);
        let zero = fb.const_zero(TypeId::I64);
        let one = fb.const_int(TypeId::I64, 1);
        let needle_c = fb.const_int(TypeId::I8, u128::from(needle));
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
        let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
        let cond = fb.icmp(ICmpPred::Ult, i_phi, len);
        fb.branch(cond, body, exit_bb);

        fb.switch_to_block(body);
        let p = fb.ptr_offset(ptr, i_phi);
        let b = fb.load(p, TypeId::I8, 1);
        let eq = fb.icmp(ICmpPred::Eq, b, needle_c);
        let inc = fb.cast(Opcode::ZExt, eq, TypeId::I64);
        let acc_next = fb.add(acc_phi, inc);
        let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i_phi, one);
        fb.add_phi_incoming(i_phi_id, body, i_next);
        fb.add_phi_incoming(acc_phi_id, body, acc_next);
        fb.jump(hdr);

        fb.switch_to_block(exit_bb);
        fb.ret(&[acc_phi]);
        fb.finish();
    }

    // Driver accepts `(offset, len)` so we can also test unaligned starts & varied lengths.
    let driver = mb.declare_function(
        "driver",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(driver);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let off = fb.param(0);
        let len = fb.param(1);
        let base = fb.addr_of_data(data_id);
        let p = fb.ptr_offset(base, off);
        let res = fb.call(kernel, &[p, len], TypeId::I64, None, None).unwrap();
        fb.ret(&[res]);
        fb.finish();
    }

    (mb.finish(), driver)
}

fn build_popcnt_module(target: TargetSpec, buf: Vec<u8>) -> (Module, wz_ir::FuncId) {
    let mut mb = ModuleBuilder::new(target);
    let data_id = mb.add_data("bits_buf", 1, DataSection::Rodata, buf);

    let kernel = mb.declare_function(
        "count_bits",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(kernel);
        let ptr = fb.param(0);
        let len = fb.param(1);

        let ph = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit_bb = fb.create_block();

        fb.switch_to_block(ph);
        let zero = fb.const_zero(TypeId::I64);
        let one = fb.const_int(TypeId::I64, 1);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
        let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
        let cond = fb.icmp(ICmpPred::Ult, i_phi, len);
        fb.branch(cond, body, exit_bb);

        fb.switch_to_block(body);
        let p = fb.ptr_offset(ptr, i_phi);
        let b = fb.load(p, TypeId::I8, 1);
        let pc = fb.unop(Opcode::Popcnt, InstFlags::NONE, b);
        let inc = fb.cast(Opcode::ZExt, pc, TypeId::I64);
        let acc_next = fb.add(acc_phi, inc);
        let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i_phi, one);
        fb.add_phi_incoming(i_phi_id, body, i_next);
        fb.add_phi_incoming(acc_phi_id, body, acc_next);
        fb.jump(hdr);

        fb.switch_to_block(exit_bb);
        fb.ret(&[acc_phi]);
        fb.finish();
    }

    let driver = mb.declare_function(
        "driver_popcnt",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(driver);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let off = fb.param(0);
        let len = fb.param(1);
        let base = fb.addr_of_data(data_id);
        let p = fb.ptr_offset(base, off);
        let res = fb.call(kernel, &[p, len], TypeId::I64, None, None).unwrap();
        fb.ret(&[res]);
        fb.finish();
    }

    (mb.finish(), driver)
}

fn has_vec_udot(func: &Function) -> bool {
    (0..func.blocks.len()).any(|bi| {
        func.block_insts(BlockId::from_usize(bi)).any(|iid| {
            matches!(
                func.insts[iid.index()].op,
                Opcode::VecUDot | Opcode::VecSadZero
            )
        })
    })
}

#[test]
fn byte_predicate_count_multi_chunk_over_20000_bytes() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    // 20,500 identical bytes (320 chunks of 64B > K_max=255): exercises multi-chunk drain!
    let buf = vec![b'A'; 20_500];
    let (module, driver) = build_count_byte_eq_module(target, buf, b'A');
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let interp_cfg = InterpConfig {
        step_fuel: 2_000_000,
        max_call_depth: 64,
    };

    let after = diff_check_pass(
        &module,
        &ByteReductionsPass,
        driver,
        &[InterpValue::i64(0), InterpValue::i64(20_500)],
        cfg,
        interp_cfg,
    )
    .unwrap();
    let kfn = after.functions.iter().find(|f| f.name == "count_eq").unwrap();
    assert!(has_vec_udot(kfn), "expected VecUDot drain in vectorized count_eq");
}

#[test]
fn byte_popcnt_multi_chunk_over_2500_bytes() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    // 2,600 bytes of 0xFF (40 chunks of 64B > K_max=31): exercises multi-chunk popcnt drain!
    let buf = vec![0xFFu8; 2_600];
    let (module, driver) = build_popcnt_module(target, buf);
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let interp_cfg = InterpConfig {
        step_fuel: 2_000_000,
        max_call_depth: 64,
    };

    let after = diff_check_pass(
        &module,
        &ByteReductionsPass,
        driver,
        &[InterpValue::i64(0), InterpValue::i64(2_600)],
        cfg,
        interp_cfg,
    )
    .unwrap();
    let kfn = after
        .functions
        .iter()
        .find(|f| f.name == "count_bits")
        .unwrap();
    assert!(
        has_vec_udot(kfn),
        "expected VecUDot drain in vectorized count_bits"
    );
}

#[test]
fn byte_reductions_short_and_unaligned_tails() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let buf: Vec<u8> = (0usize..128)
        .map(|i| if i.is_multiple_of(3) { b',' } else { (i & 0x7F) as u8 })
        .collect();
    let (module, driver) = build_count_byte_eq_module(target, buf, b',');
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

    for off in [0i64, 1, 3] {
        for len in [0i64, 1, 15, 16, 63, 64, 65, 100] {
            diff_check_pass(
                &module,
                &ByteReductionsPass,
                driver,
                &[InterpValue::i64(off), InterpValue::i64(len)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}

#[test]
fn byte_reductions_suppressed_under_os() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let buf = vec![b'x'; 256];
    let (module, driver) = build_count_byte_eq_module(target, buf, b'x');
    let cfg = OptPipelineConfig::for_level(OptLevel::Size, target);

    let after = diff_check_pass(
        &module,
        &ByteReductionsPass,
        driver,
        &[InterpValue::i64(0), InterpValue::i64(256)],
        cfg,
        InterpConfig::default(),
    )
    .unwrap();
    let kfn = after.functions.iter().find(|f| f.name == "count_eq").unwrap();
    assert!(
        !has_vec_udot(kfn),
        "ByteReductionsPass must be suppressed under -Os"
    );
}

#[test]
fn byte_reductions_rejects_wrapping_zext_sext_and_i32_ptr_offset() {
    // A2 regression: wrapping `ZExt64(Add(iv_i32, 80))`, `SExt64(Add(iv_i32, 80))`, and
    // wrapping `I32` `PtrOffset` must be rejected (zero OOB trap under `diff_check_pass`).
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

    for mode in 0u8..3 {
        let buf: Vec<u8> = (0usize..80)
            .map(|i| if i.is_multiple_of(3) { b'Z' } else { b'a' })
            .collect();
        let mut mb = ModuleBuilder::new(target);
        let data_id = mb.add_data("wrap_buf", 1, DataSection::Rodata, buf);

        let kernel = mb.declare_function(
            "count_wrap_idx",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let ptr = fb.param(0);

            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit_bb = fb.create_block();

            fb.switch_to_block(ph);
            let zero64 = fb.const_zero(TypeId::I64);
            let one32 = fb.const_int(TypeId::I32, 1);
            let c80 = fb.const_int(TypeId::I32, 80);
            let needle = fb.const_int(TypeId::I8, u128::from(b'Z'));
            let (i_start, i_end, pred, base_ptr) = match mode {
                0 => {
                    let s = fb.const_int(TypeId::I32, u128::from(0xFFFF_FFB0u32));
                    let e = fb.const_int(TypeId::I32, u128::from(0xFFFF_FFFFu32));
                    (s, e, ICmpPred::Ult, ptr)
                }
                _ => {
                    let s = fb.const_int(TypeId::I32, u128::from(0x7FFF_FFB0u32));
                    let e = fb.const_int(TypeId::I32, u128::from(0x7FFF_FFFFu32));
                    let shift = fb.const_int(TypeId::I64, 0x8000_0000u128);
                    let shifted = fb.ptr_offset(ptr, shift);
                    (s, e, ICmpPred::Slt, shifted)
                }
            };
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I32, &[(ph, i_start)]);
            let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[(ph, zero64)]);
            let cond = fb.icmp(pred, i_phi, i_end);
            fb.branch(cond, body, exit_bb);

            fb.switch_to_block(body);
            let p = match mode {
                0 => {
                    let wrapped = fb.add(i_phi, c80); // no NUW!
                    let idx64 = fb.cast(Opcode::ZExt, wrapped, TypeId::I64);
                    fb.ptr_offset(base_ptr, idx64)
                }
                1 => {
                    let wrapped = fb.add(i_phi, c80); // no NSW!
                    let idx64 = fb.cast(Opcode::SExt, wrapped, TypeId::I64);
                    fb.ptr_offset(base_ptr, idx64)
                }
                _ => {
                    let wrapped = fb.add(i_phi, c80); // no NSW!
                    fb.ptr_offset(base_ptr, wrapped)
                }
            };
            let b = fb.load(p, TypeId::I8, 1);
            let eq = fb.icmp(ICmpPred::Eq, b, needle);
            let inc = fb.cast(Opcode::ZExt, eq, TypeId::I64);
            let acc_next = fb.add(acc_phi, inc);
            let i_next = fb.add(i_phi, one32);
            fb.add_phi_incoming(i_phi_id, body, i_next);
            fb.add_phi_incoming(acc_phi_id, body, acc_next);
            fb.jump(hdr);

            fb.switch_to_block(exit_bb);
            fb.ret(&[acc_phi]);
            fb.finish();
        }

        let driver =
            mb.declare_function("driver_a2", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(driver);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let base = fb.addr_of_data(data_id);
            let res = fb.call(kernel, &[base], TypeId::I64, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }

        let module = mb.finish();
        let after = diff_check_pass(
            &module,
            &ByteReductionsPass,
            driver,
            &[],
            cfg.clone(),
            InterpConfig::default(),
        )
        .unwrap();
        let kfn = after
            .functions
            .iter()
            .find(|f| f.name == "count_wrap_idx")
            .unwrap();
        assert!(
            !has_vec_udot(kfn),
            "ByteReductionsPass mode {mode} must reject wrapping i32 index arithmetic"
        );
    }
}

#[test]
fn byte_reductions_two_sequential_single_block_loops_verify_cleanly() {
    // A3 regression: two sequential SingleBlock byte-reduction loops where loop 2 uses
    // loop 1's exit accumulator value must recompute analyses between transforms.
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let buf: Vec<u8> = (0usize..140)
        .map(|i| match i % 5 {
            0 => b'a',
            1 => b'b',
            _ => b'.',
        })
        .collect();
    let mut mb = ModuleBuilder::new(target);
    let data_id = mb.add_data("seq_buf", 1, DataSection::Rodata, buf);

    let kernel = mb.declare_function(
        "two_sb_byte_counts",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(kernel);
        let ptr = fb.param(0);
        let len = fb.param(1);

        let ph1 = fb.create_block();
        let hdr1 = fb.create_block();
        let ph2 = fb.create_block();
        let hdr2 = fb.create_block();
        let exit2 = fb.create_block();

        fb.switch_to_block(ph1);
        let zero = fb.const_zero(TypeId::I64);
        let one = fb.const_int(TypeId::I64, 1);
        let ca = fb.const_int(TypeId::I8, u128::from(b'a'));
        let cb = fb.const_int(TypeId::I8, u128::from(b'b'));
        fb.jump(hdr1);

        // Loop 1 (SingleBlock): count 'a'.
        fb.switch_to_block(hdr1);
        let (i1_id, i1) = fb.phi(TypeId::I64, &[(ph1, zero)]);
        let (a1_id, a1) = fb.phi(TypeId::I64, &[(ph1, zero)]);
        let p1 = fb.ptr_offset(ptr, i1);
        let b1 = fb.load(p1, TypeId::I8, 1);
        let eq1 = fb.icmp(ICmpPred::Eq, b1, ca);
        let inc1 = fb.cast(Opcode::ZExt, eq1, TypeId::I64);
        let a1_next = fb.add(a1, inc1);
        let i1_next = fb.binop(Opcode::Add, InstFlags::NUW, i1, one);
        let c1 = fb.icmp(ICmpPred::Ult, i1_next, len);
        fb.add_phi_incoming(i1_id, hdr1, i1_next);
        fb.add_phi_incoming(a1_id, hdr1, a1_next);
        fb.branch(c1, hdr1, ph2);

        // Dedicated exit of Loop 1 / Preheader of Loop 2.
        fb.switch_to_block(ph2);
        fb.jump(hdr2);

        // Loop 2 (SingleBlock): count 'b', seeded with `a1_next` from Loop 1!
        fb.switch_to_block(hdr2);
        let (i2_id, i2) = fb.phi(TypeId::I64, &[(ph2, zero)]);
        let (a2_id, a2) = fb.phi(TypeId::I64, &[(ph2, a1_next)]);
        let p2 = fb.ptr_offset(ptr, i2);
        let b2 = fb.load(p2, TypeId::I8, 1);
        let eq2 = fb.icmp(ICmpPred::Eq, b2, cb);
        let inc2 = fb.cast(Opcode::ZExt, eq2, TypeId::I64);
        let a2_next = fb.add(a2, inc2);
        let i2_next = fb.binop(Opcode::Add, InstFlags::NUW, i2, one);
        let c2 = fb.icmp(ICmpPred::Ult, i2_next, len);
        fb.add_phi_incoming(i2_id, hdr2, i2_next);
        fb.add_phi_incoming(a2_id, hdr2, a2_next);
        fb.branch(c2, hdr2, exit2);

        fb.switch_to_block(exit2);
        fb.ret(&[a2_next]);
        fb.finish();
    }

    let driver = mb.declare_function(
        "driver_seq_sb",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(driver);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let len = fb.param(0);
        let base = fb.addr_of_data(data_id);
        let res = fb.call(kernel, &[base, len], TypeId::I64, None, None).unwrap();
        fb.ret(&[res]);
        fb.finish();
    }

    let module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let mut last_after = None;
    for len in [1i64, 16, 64, 65, 130] {
        let after = diff_check_pass(
            &module,
            &ByteReductionsPass,
            driver,
            &[InterpValue::i64(len)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .unwrap();
        wz_ir::verify_function(&after, kernel).expect("post-pass kernel must verify");
        last_after = Some(after);
    }
    let after = last_after.unwrap();
    let kfn = after.defined_func(kernel).unwrap();
    let udot_count: usize = (0..kfn.blocks.len())
        .map(|bi| {
            kfn.block_insts(BlockId::from_usize(bi))
                .filter(|&iid| {
                    matches!(
                        kfn.insts[iid.index()].op,
                        Opcode::VecUDot | Opcode::VecSadZero
                    )
                })
                .count()
        })
        .sum();
    assert!(
        udot_count >= 10,
        "expected both sequential SingleBlock loops to vectorize, got {udot_count} VecUDot/VecSadZero ops"
    );
}

#[test]
fn byte_reductions_single_block_exit_with_unreachable_pred_and_direct_use() {
    // A4 regression: SingleBlock exit with an unreachable predecessor + direct non-Phi use.
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let buf: Vec<u8> = (0usize..128)
        .map(|i| if i.is_multiple_of(4) { b'x' } else { b'y' })
        .collect();
    let mut mb = ModuleBuilder::new(target);
    let data_id = mb.add_data("sb_dead_buf", 1, DataSection::Rodata, buf);

    let kernel = mb.declare_function(
        "sb_dead_pred",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(kernel);
        let ptr = fb.param(0);
        let len = fb.param(1);

        let ph = fb.create_block();
        let hdr = fb.create_block();
        let exit_bb = fb.create_block();
        let dead_bb = fb.create_block();

        fb.switch_to_block(ph);
        let zero = fb.const_zero(TypeId::I64);
        let one = fb.const_int(TypeId::I64, 1);
        let cx = fb.const_int(TypeId::I8, u128::from(b'x'));
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (i_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
        let (a_id, a_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
        let p = fb.ptr_offset(ptr, i_phi);
        let b = fb.load(p, TypeId::I8, 1);
        let eq = fb.icmp(ICmpPred::Eq, b, cx);
        let inc = fb.cast(Opcode::ZExt, eq, TypeId::I64);
        let a_next = fb.add(a_phi, inc);
        let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i_phi, one);
        let cond = fb.icmp(ICmpPred::Ult, i_next, len);
        fb.add_phi_incoming(i_id, hdr, i_next);
        fb.add_phi_incoming(a_id, hdr, a_next);
        fb.branch(cond, hdr, exit_bb);

        fb.switch_to_block(dead_bb);
        fb.jump(exit_bb);

        fb.switch_to_block(exit_bb);
        fb.ret(&[a_next]);
        fb.finish();
    }

    let driver = mb.declare_function(
        "driver_a4",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(driver);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let len = fb.param(0);
        let base = fb.addr_of_data(data_id);
        let res = fb.call(kernel, &[base, len], TypeId::I64, None, None).unwrap();
        fb.ret(&[res]);
        fb.finish();
    }

    let module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let after = diff_check_pass(
        &module,
        &ByteReductionsPass,
        driver,
        &[InterpValue::i64(100)],
        cfg,
        InterpConfig::default(),
    )
    .unwrap();
    wz_ir::verify_function(&after, kernel).expect("post-pass kernel must verify");
    let kfn = after.defined_func(kernel).unwrap();
    assert!(
        !has_vec_udot(kfn),
        "SingleBlock exit with unreachable pred + direct use must not vectorize into broken merge"
    );
}

#[test]
fn u8_const_range_fold_matches_all_256_bytes() {
    let eval_signed = |bias_add: u8, cmp_bound: u8, b: u8| -> bool {
        let shifted = b.wrapping_add(bias_add) as i8;
        shifted < (cmp_bound as i8)
    };
    let cases: &[(&str, BytePred, u8, u8)] = &[
        (
            "digits",
            BytePred::BinOp {
                op: Opcode::And,
                lhs: Box::new(BytePred::Cmp {
                    pred: ICmpPred::Uge,
                    lhs: ByteExpr::LoadedByte,
                    rhs: ByteExpr::ConstByte(b'0'),
                }),
                rhs: Box::new(BytePred::Cmp {
                    pred: ICmpPred::Ule,
                    lhs: ByteExpr::LoadedByte,
                    rhs: ByteExpr::ConstByte(b'9'),
                }),
            },
            b'0',
            b'9',
        ),
        (
            "reversed_exclusive",
            BytePred::BinOp {
                op: Opcode::And,
                lhs: Box::new(BytePred::Cmp {
                    pred: ICmpPred::Ugt,
                    lhs: ByteExpr::ConstByte(0x80),
                    rhs: ByteExpr::LoadedByte,
                }),
                rhs: Box::new(BytePred::Cmp {
                    pred: ICmpPred::Ult,
                    lhs: ByteExpr::ConstByte(0x0F),
                    rhs: ByteExpr::LoadedByte,
                }),
            },
            0x10,
            0x7F,
        ),
        (
            "span_254",
            BytePred::BinOp {
                op: Opcode::And,
                lhs: Box::new(BytePred::Cmp {
                    pred: ICmpPred::Uge,
                    lhs: ByteExpr::LoadedByte,
                    rhs: ByteExpr::ConstByte(0),
                }),
                rhs: Box::new(BytePred::Cmp {
                    pred: ICmpPred::Ule,
                    lhs: ByteExpr::LoadedByte,
                    rhs: ByteExpr::ConstByte(254),
                }),
            },
            0,
            254,
        ),
        (
            "single_ult",
            BytePred::Cmp {
                pred: ICmpPred::Ult,
                lhs: ByteExpr::LoadedByte,
                rhs: ByteExpr::ConstByte(10),
            },
            0,
            9,
        ),
        (
            "single_ugt",
            BytePred::Cmp {
                pred: ICmpPred::Ugt,
                lhs: ByteExpr::LoadedByte,
                rhs: ByteExpr::ConstByte(200),
            },
            201,
            255,
        ),
    ];
    for (name, pred, lo, hi) in cases {
        let (bias, bound) = match_u8_const_range(pred)
            .unwrap_or_else(|| panic!("{name} should fold"));
        for b in 0..=255u8 {
            let got = eval_signed(bias, bound, b);
            let exp = b >= *lo && b <= *hi;
            assert_eq!(got, exp, "{name}: mismatch at b={b} (bias={bias:#x}, bound={bound:#x})");
        }
    }
    let full_span = BytePred::BinOp {
        op: Opcode::And,
        lhs: Box::new(BytePred::Cmp {
            pred: ICmpPred::Uge,
            lhs: ByteExpr::LoadedByte,
            rhs: ByteExpr::ConstByte(0),
        }),
        rhs: Box::new(BytePred::Cmp {
            pred: ICmpPred::Ule,
            lhs: ByteExpr::LoadedByte,
            rhs: ByteExpr::ConstByte(255),
        }),
    };
    assert_eq!(match_u8_const_range(&full_span), None);
}

fn build_ptr_step_switch_diamond_to_header_module(
    target: TargetSpec,
    buf: Vec<u8>,
    cases: &[(u8, bool)], // (byte, to_third_bb)
    inc_step: u128,
    ptr_step: u128,
    cmp_pred: ICmpPred,
    exit_on_true: bool,
) -> (Module, wz_ir::FuncId) {
    let mut mb = ModuleBuilder::new(target);
    let data_id = mb.add_data("delim_buf", 1, DataSection::Rodata, buf);
    let kernel = mb.declare_function(
        "wz_delimiters_ir",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(kernel);
        let ptr_start = fb.param(0);
        let len = fb.param(1);

        let ph = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let inc_bb = fb.create_block();
        let exit_bb = fb.create_block();
        let has_third = cases.iter().any(|&(_, third)| third);
        let third_bb = has_third.then(|| fb.create_block());

        fb.switch_to_block(ph);
        let zero = fb.const_zero(TypeId::I64);
        let step_p = fb.const_int(TypeId::I64, ptr_step);
        let step_a = fb.const_int(TypeId::I64, inc_step);
        let step_a2 = has_third.then(|| fb.const_int(TypeId::I64, 2));
        let ptr_end = fb.ptr_offset(ptr_start, len);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (ptr_phi_id, ptr_phi) = fb.phi(TypeId::PTR, &[(ph, ptr_start)]);
        let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
        let cond = fb.icmp(cmp_pred, ptr_phi, ptr_end);
        if exit_on_true {
            fb.branch(cond, exit_bb, body);
        } else {
            fb.branch(cond, body, exit_bb);
        }

        fb.switch_to_block(body);
        let ptr_next = fb.ptr_offset(ptr_phi, step_p);
        let b = fb.load(ptr_phi, TypeId::I8, 1);
        let sw_cases = cases
            .iter()
            .map(|&(ch, third)| {
                let dest = if third {
                    third_bb.unwrap()
                } else {
                    inc_bb
                };
                (u128::from(ch), dest)
            })
            .collect();
        fb.switch(b, hdr, sw_cases);
        fb.add_phi_incoming(ptr_phi_id, body, ptr_next);
        fb.add_phi_incoming(acc_phi_id, body, acc_phi);

        fb.switch_to_block(inc_bb);
        let acc_inc = fb.add(acc_phi, step_a);
        fb.add_phi_incoming(ptr_phi_id, inc_bb, ptr_next);
        fb.add_phi_incoming(acc_phi_id, inc_bb, acc_inc);
        fb.jump(hdr);

        if let Some(tbb) = third_bb {
            fb.switch_to_block(tbb);
            let acc_t = fb.add(acc_phi, step_a2.unwrap());
            fb.add_phi_incoming(ptr_phi_id, tbb, ptr_next);
            fb.add_phi_incoming(acc_phi_id, tbb, acc_t);
            fb.jump(hdr);
        }

        fb.switch_to_block(exit_bb);
        fb.ret(&[acc_phi]);
        fb.finish();
    }

    let driver = mb.declare_function(
        "driver_delims",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(driver);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let len = fb.param(0);
        let base = fb.addr_of_data(data_id);
        let res = fb.call(kernel, &[base, len], TypeId::I64, None, None).unwrap();
        fb.ret(&[res]);
        fb.finish();
    }

    (mb.finish(), driver)
}

fn has_vec_i8_op(func: &Function, op: Opcode) -> bool {
    (0..func.blocks.len()).any(|bi| {
        func.block_insts(BlockId::from_usize(bi)).any(|iid| {
            let inst = func.insts[iid.index()];
            inst.op == op && func.value_type(inst.result) == Some(TypeId::V128_I8)
        })
    })
}

#[test]
fn byte_reductions_ptr_step_delimiter_switch_diamond_to_header() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let buf: Vec<u8> = (0usize..1024)
        .map(|i| match i % 7 {
            0 => b',',
            2 => b':',
            5 => b'\n',
            _ => b'a' + (i % 26) as u8,
        })
        .collect();
    let (module, driver) = build_ptr_step_switch_diamond_to_header_module(
        target,
        buf,
        &[(b',', false), (b':', false), (b'\n', false)],
        1,
        1,
        ICmpPred::Eq,
        true,
    );
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let interp_cfg = InterpConfig {
        step_fuel: 500_000,
        max_call_depth: 64,
    };

    let mut last_after = None;
    for len in [0i64, 1, 15, 16, 63, 64, 65, 255, 256, 300, 1024] {
        let after = diff_check_pass(
            &module,
            &ByteReductionsPass,
            driver,
            &[InterpValue::i64(len)],
            cfg.clone(),
            interp_cfg,
        )
        .unwrap();
        wz_ir::verify_module(&after).unwrap();
        last_after = Some(after);
    }
    let after = last_after.unwrap();
    let kfn = after
        .functions
        .iter()
        .find(|f| f.name == "wz_delimiters_ir")
        .unwrap();
    assert!(has_vec_udot(kfn), "expected VecUDot drain in wz_delimiters_ir");
    assert!(
        has_vec_i8_op(kfn, Opcode::Sub),
        "predicate accumulation must use V128_I8 Sub(acc, mask)"
    );
    assert!(
        !has_vec_i8_op(kfn, Opcode::And),
        "predicate accumulation must not emit V128_I8 And(mask, ones_vec)"
    );
}

#[test]
fn byte_reductions_vec_sub_multi_chunk_exact_on_aarch64() {
    // Exercises > 255 iterations (20,500 matching bytes) on ARM64 NEON `Sub(acc, mask)` + `VecUDot`.
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let buf = vec![b','; 20_500];
    let (module, driver) = build_ptr_step_switch_diamond_to_header_module(
        target,
        buf,
        &[(b',', false), (b':', false), (b'\n', false)],
        1,
        1,
        ICmpPred::Ne,
        false,
    );
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let interp_cfg = InterpConfig {
        step_fuel: 2_000_000,
        max_call_depth: 64,
    };
    let after = diff_check_pass(
        &module,
        &ByteReductionsPass,
        driver,
        &[InterpValue::i64(20_500)],
        cfg,
        interp_cfg,
    )
    .unwrap();
    wz_ir::verify_module(&after).unwrap();
    let kfn = after
        .functions
        .iter()
        .find(|f| f.name == "wz_delimiters_ir")
        .unwrap();
    assert!(has_vec_udot(kfn));
    assert!(has_vec_i8_op(kfn, Opcode::Sub));
    assert!(!has_vec_i8_op(kfn, Opcode::And));
}

#[test]
fn byte_reductions_ptr_step_diamond_with_latch_and_single_block() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let buf: Vec<u8> = (0usize..150)
        .map(|i| match i % 5 {
            0 => b',',
            3 => b':',
            _ => b'x',
        })
        .collect();

    // 1. 4-block `DiamondWithLatch` with `PtrStep` + `ICmp::Ult` + `Branch(Or-chain)`.
    {
        let mut mb = ModuleBuilder::new(target);
        let data_id = mb.add_data("d4_buf", 1, DataSection::Rodata, buf.clone());
        let kernel = mb.declare_function(
            "d4_ptr_step",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let ptr_start = fb.param(0);
            let len = fb.param(1);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let inc_bb = fb.create_block();
            let latch = fb.create_block();
            let exit_bb = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let c_comma = fb.const_int(TypeId::I8, u128::from(b','));
            let c_colon = fb.const_int(TypeId::I8, u128::from(b':'));
            let ptr_end = fb.ptr_offset(ptr_start, len);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (p_id, p_phi) = fb.phi(TypeId::PTR, &[(ph, ptr_start)]);
            let (a_id, a_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let cont = fb.icmp(ICmpPred::Ult, p_phi, ptr_end);
            fb.branch(cont, body, exit_bb);

            fb.switch_to_block(body);
            let b = fb.load(p_phi, TypeId::I8, 1);
            let e1 = fb.icmp(ICmpPred::Eq, b, c_comma);
            let e2 = fb.icmp(ICmpPred::Eq, b, c_colon);
            let hit = fb.binop(Opcode::Or, InstFlags::NONE, e1, e2);
            fb.branch(hit, inc_bb, latch);

            fb.switch_to_block(inc_bb);
            let a_inc = fb.add(a_phi, one);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let (_, a_next) = fb.phi(TypeId::I64, &[(body, a_phi), (inc_bb, a_inc)]);
            let p_next = fb.ptr_offset(p_phi, one);
            fb.add_phi_incoming(p_id, latch, p_next);
            fb.add_phi_incoming(a_id, latch, a_next);
            fb.jump(hdr);

            fb.switch_to_block(exit_bb);
            fb.ret(&[a_phi]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver_d4",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let len = fb.param(0);
            let base = fb.addr_of_data(data_id);
            let res = fb.call(kernel, &[base, len], TypeId::I64, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        let mut last = None;
        for len in [0i64, 1, 15, 16, 63, 64, 65, 150] {
            let after = diff_check_pass(
                &module,
                &ByteReductionsPass,
                driver,
                &[InterpValue::i64(len)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            wz_ir::verify_module(&after).unwrap();
            last = Some(after);
        }
        let last_after = last.unwrap();
        let kfn = last_after.defined_func(kernel).unwrap();
        assert!(has_vec_udot(kfn), "DiamondWithLatch PtrStep must vectorize");
    }

    // 2. `SingleBlock` with `PtrStep` testing `ptr_next` via inverted `Uge` exit.
    {
        let mut mb = ModuleBuilder::new(target);
        let data_id = mb.add_data("sb_ptr_buf", 1, DataSection::Rodata, buf);
        let kernel = mb.declare_function(
            "sb_ptr_step",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let ptr_start = fb.param(0);
            let len = fb.param(1);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let exit_bb = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let c_comma = fb.const_int(TypeId::I8, u128::from(b','));
            let ptr_end = fb.ptr_offset(ptr_start, len);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (p_id, p_phi) = fb.phi(TypeId::PTR, &[(ph, ptr_start)]);
            let (a_id, a_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let b = fb.load(p_phi, TypeId::I8, 1);
            let eq = fb.icmp(ICmpPred::Eq, b, c_comma);
            let inc = fb.cast(Opcode::ZExt, eq, TypeId::I64);
            let a_next = fb.add(a_phi, inc);
            let p_next = fb.ptr_offset(p_phi, one);
            let done = fb.icmp(ICmpPred::Uge, p_next, ptr_end);
            fb.add_phi_incoming(p_id, hdr, p_next);
            fb.add_phi_incoming(a_id, hdr, a_next);
            fb.branch(done, exit_bb, hdr);

            fb.switch_to_block(exit_bb);
            fb.ret(&[a_next]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver_sb_ptr",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let len = fb.param(0);
            let base = fb.addr_of_data(data_id);
            let res = fb.call(kernel, &[base, len], TypeId::I64, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        let mut last = None;
        for len in [1i64, 15, 16, 63, 64, 65, 150] {
            let after = diff_check_pass(
                &module,
                &ByteReductionsPass,
                driver,
                &[InterpValue::i64(len)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            wz_ir::verify_module(&after).unwrap();
            last = Some(after);
        }
        let last_after = last.unwrap();
        let kfn = last_after.defined_func(kernel).unwrap();
        assert!(has_vec_udot(kfn), "SingleBlock PtrStep must vectorize");
    }
}

#[test]
fn byte_reductions_rejects_invalid_switches_and_ptr_steps() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let buf: Vec<u8> = (0usize..128).map(|i| (i & 0x7F) as u8).collect();

    // 1. > 6 distinct byte cases in Switch.
    // 2. 3-outcome Switch.
    // 3. acc incremented by 2 instead of 1.
    // 4. ptr stepped by 2 instead of 1.
    // 5. signed pointer compare (Slt).
    type RejectCase<'a> = (&'a str, &'a [(u8, bool)], u128, u128, ICmpPred, bool);
    let rejects: &[RejectCase<'_>] = &[
        (
            "seven_cases",
            &[
                (1, false),
                (2, false),
                (3, false),
                (4, false),
                (5, false),
                (6, false),
                (7, false),
            ],
            1,
            1,
            ICmpPred::Ne,
            false,
        ),
        (
            "three_targets",
            &[(b',', false), (b':', true)],
            1,
            1,
            ICmpPred::Ne,
            false,
        ),
        (
            "inc_by_two",
            &[(b',', false), (b':', false)],
            2,
            1,
            ICmpPred::Ne,
            false,
        ),
        (
            "ptr_step_two",
            &[(b',', false), (b':', false)],
            1,
            2,
            ICmpPred::Ult,
            false,
        ),
        (
            "signed_ptr_cmp",
            &[(b',', false), (b':', false)],
            1,
            1,
            ICmpPred::Slt,
            false,
        ),
    ];

    for &(label, cases, inc_step, ptr_step, pred, exit_on_true) in rejects {
        let (module, driver) = build_ptr_step_switch_diamond_to_header_module(
            target,
            buf.clone(),
            cases,
            inc_step,
            ptr_step,
            pred,
            exit_on_true,
        );
        let after = diff_check_pass(
            &module,
            &ByteReductionsPass,
            driver,
            &[InterpValue::i64(128)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .unwrap();
        wz_ir::verify_module(&after).unwrap();
        let kfn = after
            .functions
            .iter()
            .find(|f| f.name == "wz_delimiters_ir")
            .unwrap();
        assert!(!has_vec_udot(kfn), "{label} must NOT vectorize");
    }
}

#[test]
fn byte_reductions_vectorizes_prelowered_bitset_predicate_like_wz_delimiters() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut buf = vec![b'a'; 300];
    for idx in [0usize, 1, 15, 16, 63, 64, 65, 128, 255, 256, 299] {
        buf[idx] = match idx % 3 {
            0 => b'\n',
            1 => b',',
            _ => b':',
        };
    }
    // Boundary bytes to confirm zero false positives around `span = 59` and high bytes.
    buf[5] = 0;
    buf[6] = 59;
    buf[7] = 64;
    buf[8] = 255;

    let mut mb = ModuleBuilder::new(target);
    let data_id = mb.add_data("delim_buf", 1, DataSection::Rodata, buf);
    let fid = mb.declare_function(
        "wz_delimiters_bitset",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        let ptr = fb.param(0);
        let len = fb.param(1);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let span = fb.const_int(TypeId::I64, 59);
        let mask = fb.const_int(
            TypeId::I64,
            u128::from((1u64 << 10) | (1u64 << 44) | (1u64 << 58)),
        );
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let more = fb.icmp(ICmpPred::Ult, i_phi, len);
        fb.branch(more, body, exit);

        fb.switch_to_block(body);
        let p = fb.ptr_offset(ptr, i_phi);
        let b = fb.load(p, TypeId::I8, 1);
        let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
        let in_rng = fb.icmp(ICmpPred::Ult, b64, span);
        let safe_sh = fb.select(in_rng, b64, zero);
        let shr = fb.binop(Opcode::LShr, InstFlags::NONE, mask, safe_sh);
        let bit = fb.binop(Opcode::And, InstFlags::NONE, shr, one);
        let bit_set = fb.icmp(ICmpPred::Ne, bit, zero);
        let cond = fb.binop(Opcode::And, InstFlags::NONE, in_rng, bit_set);
        let cond_u64 = fb.cast(Opcode::ZExt, cond, TypeId::I64);
        let acc_next = fb.add(acc_phi, cond_u64);
        let i_next = fb.add(i_phi, one);
        fb.add_phi_incoming(i_phi_id, body, i_next);
        fb.add_phi_incoming(acc_phi_id, body, acc_next);
        fb.jump(hdr);

        fb.switch_to_block(exit);
        fb.ret(&[acc_phi]);
        fb.finish();
    }
    let driver = mb.declare_function("driver", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
    {
        let mut fb = mb.build_function(driver);
        let n = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.addr_of_data(data_id);
        let res = fb.call(fid, &[p, n], TypeId::I64, None, None).unwrap();
        fb.ret(&[res]);
        fb.finish();
    }

    let module = mb.finish();
    wz_ir::verify_module(&module).expect("input bitset loop must verify");

    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    for &n in &[0i64, 1, 15, 16, 63, 64, 65, 255, 256, 300] {
        let after = diff_check_pass(
            &module,
            &ByteReductionsPass,
            driver,
            &[InterpValue::i64(n)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .unwrap();
        wz_ir::verify_module(&after).unwrap();
        let kfn = after.defined_func(fid).unwrap();
        assert!(
            has_vec_udot(kfn),
            "prelowered bitset delimiter loop must vectorize to NEON VecUDot"
        );
    }
}

#[test]
fn byte_sad_unsigned_and_signed_vectorize_and_match_interpreter() {
    for signed in [false, true] {
        for triple in ["aarch64-apple-darwin", "x86_64-unknown-linux-gnu"] {
            let target = TargetSpec::parse(triple).unwrap();
            let mut mb = ModuleBuilder::new(target);
            let data_a: Vec<u8> = (0..300u32).map(|i| ((i * 37 + 11) & 0xff) as u8).collect();
            let data_b: Vec<u8> = (0..300u32).map(|i| ((i * 53 + 193) & 0xff) as u8).collect();
            let id_a = mb.add_data("buf_a", 16, DataSection::Rodata, data_a);
            let id_b = mb.add_data("buf_b", 16, DataSection::Rodata, data_b);

            let fid = mb.declare_function(
                "sad",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::C,
            );
            {
                let mut fb = mb.build_function(fid);
                let pa = fb.param(0);
                let pb = fb.param(1);
                let n = fb.param(2);
                let entry = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(entry);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (iv_phi_id, iv_phi) = fb.phi(TypeId::I64, &[(entry, c0)]);
                let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[(entry, c0)]);
                let cond = fb.icmp(ICmpPred::Ult, iv_phi, n);
                fb.branch(cond, body, exit);

                fb.switch_to_block(body);
                let la = fb.ptr_offset(pa, iv_phi);
                let lb = fb.ptr_offset(pb, iv_phi);
                let ba = fb.load(la, TypeId::I8, 1);
                let bb = fb.load(lb, TypeId::I8, 1);
                let diff = if !signed {
                    let gt = fb.icmp(ICmpPred::Ugt, ba, bb);
                    let d1 = fb.binop(Opcode::Sub, InstFlags::NONE, ba, bb);
                    let d2 = fb.binop(Opcode::Sub, InstFlags::NONE, bb, ba);
                    let ad = fb.select(gt, d1, d2);
                    fb.cast(Opcode::ZExt, ad, TypeId::I64)
                } else {
                    let sa = fb.cast(Opcode::SExt, ba, TypeId::I32);
                    let sb = fb.cast(Opcode::SExt, bb, TypeId::I32);
                    let d = fb.binop(Opcode::Sub, InstFlags::NONE, sa, sb);
                    let z32 = fb.const_int(TypeId::I32, 0);
                    let lt = fb.icmp(ICmpPred::Slt, d, z32);
                    let nd = fb.unop(Opcode::Neg, InstFlags::NONE, d);
                    let ad = fb.select(lt, nd, d);
                    fb.cast(Opcode::ZExt, ad, TypeId::I64)
                };
                let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc_phi, diff);
                let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv_phi, c1);
                fb.add_phi_incoming(iv_phi_id, body, iv_next);
                fb.add_phi_incoming(acc_phi_id, body, acc_next);
                fb.jump(hdr);

                fb.switch_to_block(exit);
                fb.ret(&[acc_phi]);
                fb.finish();
            }

            let driver = mb.declare_function("driver", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
            {
                let mut fb = mb.build_function(driver);
                let n = fb.param(0);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let pa = fb.addr_of_data(id_a);
                let pb = fb.addr_of_data(id_b);
                let res = fb.call(fid, &[pa, pb, n], TypeId::I64, None, None).unwrap();
                fb.ret(&[res]);
                fb.finish();
            }

            let module = mb.finish();
            wz_ir::verify_module(&module).unwrap();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            for &n in &[0i64, 1, 15, 16, 63, 64, 65, 130, 299] {
                let after = diff_check_pass(
                    &module,
                    &ByteReductionsPass,
                    driver,
                    &[InterpValue::i64(n)],
                    cfg.clone(),
                    InterpConfig::default(),
                )
                .unwrap();
                wz_ir::verify_module(&after).unwrap();
                let kfn = after.defined_func(fid).unwrap();
                assert!(
                    has_vec_udot(kfn),
                    "expected VecUDot/VecSadZero for signed={signed} ByteSad on {triple}"
                );
            }
        }
    }
}
