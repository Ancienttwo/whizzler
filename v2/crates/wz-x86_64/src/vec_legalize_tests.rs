use super::*;
use wz_ir::{CallingConv, FunctionMeta, ModuleBuilder, Signature, verify_module};
use wz_target::{CpuFeatures, TargetSpec};

#[test]
fn legalizes_v256_i8_movemask_and_v512_i32_on_baseline_sse2_and_verifies() {
    let mut target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    target.features = CpuFeatures::X86_64(X86_64Features::baseline());
    let mut mb = ModuleBuilder::new(target);

    let f_v256 = mb.declare_function_with_meta(
        "mask32_valid",
        Signature::new(vec![TypeId::PTR], vec![TypeId::I32], CallingConv::C),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(f_v256);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.param(0);
        let v = fb.load(p, TypeId::V256_I8, 32);
        let zero = fb.const_zero(TypeId::V256_I8);
        let eq = fb.icmp(ICmpPred::Eq, v, zero);
        let mm = fb.vec_movemask(eq, TypeId::I32);
        fb.ret(&[mm]);
        fb.finish();
    }

    let f_v512 = mb.declare_function_with_meta(
        "add_v512_i32",
        Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::C,
        ),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(f_v512);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let pa = fb.param(0);
        let pb = fb.param(1);
        let po = fb.param(2);
        let a = fb.load(pa, TypeId::V512_I32, 64);
        let b = fb.load(pb, TypeId::V512_I32, 64);
        let s = fb.add(a, b);
        fb.store(po, s, 64);
        fb.ret(&[]);
        fb.finish();
    }

    let mut module = mb.finish();
    verify_module(&module).expect("original IR must verify");

    for func in &mut module.functions {
        assert!(needs_legalization(func, X86_64Features::baseline()));
        legalize_wide_vectors(func, X86_64Features::baseline()).unwrap();
        assert!(!needs_legalization(func, X86_64Features::baseline()));
    }
    verify_module(&module).expect("legalized IR must pass wz_ir::verify_module");
}

#[test]
fn legalizes_v256_complex_ops_and_matches_interpreter() {
    use wz_ir::{InterpConfig, InterpStatus, InterpValue, Interpreter};

    let mut target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    target.features = CpuFeatures::X86_64(X86_64Features::baseline());
    let mut mb = ModuleBuilder::new(target);

    let f_complex = mb.declare_function_with_meta(
        "v256_complex",
        Signature::new(vec![TypeId::I32], vec![TypeId::I32], CallingConv::C),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(f_complex);
        let entry = fb.create_block();
        let loop_bb = fb.create_block();
        let exit_bb = fb.create_block();

        fb.switch_to_block(entry);
        let n = fb.param(0);
        let mut bytes_a = [0u8; 32];
        let mut bytes_b = [0u8; 32];
        for i in 0..8u32 {
            bytes_a[i as usize * 4..(i as usize + 1) * 4]
                .copy_from_slice(&(i + 1).to_le_bytes());
            bytes_b[i as usize * 4..(i as usize + 1) * 4]
                .copy_from_slice(&((i + 1) * 10).to_le_bytes());
        }
        let va = fb.const_vec(TypeId::V256_I32, &bytes_a);
        let vb = fb.const_vec(TypeId::V256_I32, &bytes_b);
        let splat1 = fb.vec_splat(n, TypeId::V256_I32);
        let zero_i32 = fb.const_int(TypeId::I32, 0);
        fb.jump(loop_bb);

        fb.switch_to_block(loop_bb);
        let (acc_phi_id, acc_phi) = fb.phi(TypeId::V256_I32, &[]);
        let (i_phi_id, i_phi) = fb.phi(TypeId::I32, &[]);
        // 4-source shuffle (pulls from a_lo, a_hi, b_lo, b_hi in one half!)
        let shuf = fb.vec_shuffle(acc_phi, vb, &[0, 5, 9, 14, 1, 6, 10, 15]);
        let added = fb.add(shuf, splat1);
        let ins = fb.vec_insert_lane(added, 6, i_phi);
        let cmp = fb.icmp(ICmpPred::Sgt, ins, vb);
        let blended = fb.vec_select(cmp, ins, acc_phi, false);
        let c1 = fb.const_int(TypeId::I32, 1);
        let i_next = fb.add(i_phi, c1);
        let c3 = fb.const_int(TypeId::I32, 3);
        let cond = fb.icmp(ICmpPred::Slt, i_next, c3);
        fb.add_phi_incoming(acc_phi_id, entry, va);
        fb.add_phi_incoming(acc_phi_id, loop_bb, blended);
        fb.add_phi_incoming(i_phi_id, entry, zero_i32);
        fb.add_phi_incoming(i_phi_id, loop_bb, i_next);
        fb.branch(cond, loop_bb, exit_bb);

        fb.switch_to_block(exit_bb);
        let lane5 = fb.vec_extract_lane(blended, 5);
        let red = fb.vec_reduce(Opcode::VecReduceAdd, blended);
        let as_f32 = fb.cast(Opcode::Bitcast, blended, TypeId::V256_F32);
        let back_i32 = fb.cast(Opcode::Bitcast, as_f32, TypeId::V256_I32);
        let lane2 = fb.vec_extract_lane(back_i32, 2);
        let s1 = fb.add(lane5, red);
        let s2 = fb.add(s1, lane2);
        fb.ret(&[s2]);
        fb.finish();
    }

    let mut module = mb.finish();
    verify_module(&module).expect("original IR must verify");

    let run_interp = |m: &wz_ir::Module| -> u32 {
        let mut interp = Interpreter::new(m, InterpConfig::default());
        let out = interp.run(f_complex, &[InterpValue::i32(7)]).unwrap();
        match out.status {
            InterpStatus::Returned(vals) => match vals.first() {
                Some(InterpValue::Int { bits, .. }) => *bits as u32,
                other => panic!("expected Int return, got {other:?}"),
            },
            other => panic!("interpreter did not return: {other:?}"),
        }
    };

    let expected = run_interp(&module);
    for func in &mut module.functions {
        assert!(needs_legalization(func, X86_64Features::baseline()));
        legalize_wide_vectors(func, X86_64Features::baseline()).unwrap();
        assert!(!needs_legalization(func, X86_64Features::baseline()));
    }
    verify_module(&module).expect("legalized IR must verify");
    let actual = run_interp(&module);
    assert_eq!(actual, expected, "legalized IR must match original semantics");
}

#[test]
fn avx1_without_avx2_does_not_legalize_v256_load_store_call_ret_bitwise_fp() {
    let avx1_only = X86_64Features {
        avx: true,
        xsave_xgetbv: true,
        ..X86_64Features::x86_64_v2()
    };
    assert!(avx1_only.supports_avx());
    assert!(!avx1_only.supports_avx2());

    let mut target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    target.features = CpuFeatures::X86_64(avx1_only);
    let mut mb = ModuleBuilder::new(target);

    // `httparse` `_mm256_lddqu_si256` pattern: load `v32i8` and return it directly.
    let f_lddqu = mb.declare_function_with_meta(
        "lddqu_si256",
        Signature::new(vec![TypeId::PTR], vec![TypeId::V256_I8], CallingConv::C),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(f_lddqu);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.param(0);
        let v = fb.load(p, TypeId::V256_I8, 1);
        fb.ret(&[v]);
        fb.finish();
    }

    // Caller calling `lddqu_si256`, doing bitwise/select/bitcast/store on `V256_I8`.
    let f_caller = mb.declare_function_with_meta(
        "avx1_bitwise_call",
        Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::I1],
            vec![TypeId::V256_I8],
            CallingConv::C,
        ),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(f_caller);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let pa = fb.param(0);
        let pb = fb.param(1);
        let cond = fb.param(2);
        let a = fb.call(f_lddqu, &[pa], TypeId::V256_I8, None, None).unwrap();
        let z = fb.const_zero(TypeId::V256_I8);
        let x = fb.binop(Opcode::Xor, InstFlags::NONE, a, z);
        let sel = fb.select(cond, x, z);
        fb.store(pb, sel, 1);
        fb.ret(&[sel]);
        fb.finish();
    }

    // AVX2-only integer arithmetic on `V256_I8` MUST still trigger legalization on AVX1.
    let f_avx2_int = mb.declare_function_with_meta(
        "avx2_only_add",
        Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::C),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(f_avx2_int);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let pa = fb.param(0);
        let pb = fb.param(1);
        let a = fb.load(pa, TypeId::V256_I8, 1);
        let s = fb.add(a, a);
        fb.store(pb, s, 1);
        fb.ret(&[]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("IR must verify");

    assert!(
        !needs_legalization(&module.functions[f_lddqu.index()], avx1_only),
        "AVX1 V256 Load+Return must not trigger vec_legalize"
    );
    assert!(
        !needs_legalization(&module.functions[f_caller.index()], avx1_only),
        "AVX1 V256 Call+Bitwise+Select+Store+Return must not trigger vec_legalize"
    );
    assert!(
        needs_legalization(&module.functions[f_avx2_int.index()], avx1_only),
        "AVX1 V256 integer Add must still trigger vec_legalize"
    );
    // On baseline SSE2 (no AVX), all three must still need legalization.
    assert!(needs_legalization(
        &module.functions[f_lddqu.index()],
        X86_64Features::baseline()
    ));
}
