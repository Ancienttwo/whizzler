//! Comprehensive verification, WZIR v3 binary codec, textual print/parse round-trip,
//! and negative-case tests for WZIR v3 foundation additions.

use wz_ir::{
    Arm64Features, AsmData, AsmOperandKind, AsmOptions, BlockId, CallingConv, CodecError,
    CpuFeatures, FunctionMeta, InterpConfig, InterpError, Interpreter, ModuleBuilder, Opcode,
    PRED_DONTCARE, PRED_MERGING, PRED_NONE, PRED_ZEROING, Signature, SveData, TargetSpec, TypeId,
    VerifyErrorKind, WZIR_HEADER_PREFIX, WZIR_VERSION_MAJOR, WZIR_VERSION_MINOR, WasmFeatures,
    WasmSimdOp, decode_module, encode_module, parse_module, print_module, verify_module,
};

fn roundtrip_and_verify(module: &wz_ir::Module) {
    verify_module(module).unwrap_or_else(|errs| {
        panic!(
            "module failed verification:\n{}\nIR:\n{}",
            errs.iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("\n"),
            print_module(module)
        )
    });

    // Text round-trip
    let text = print_module(module);
    let parsed = parse_module(&text).unwrap_or_else(|err| {
        panic!("printed IR failed to parse: {err}\nIR:\n{text}");
    });
    assert_eq!(parsed, *module, "text print/parse mismatch\nIR:\n{text}");
    assert_eq!(print_module(&parsed), text, "canonical text unstable");
    verify_module(&parsed).expect("parsed module must verify");

    // WZIR v3 binary round-trip + determinism
    let bin1 = encode_module(module);
    let bin2 = encode_module(module);
    assert_eq!(bin1, bin2, "WZIR v3 encoding must be deterministic");
    assert_eq!(&bin1[0..8], &WZIR_HEADER_PREFIX);
    assert_eq!(WZIR_VERSION_MAJOR, 3);
    assert_eq!(WZIR_VERSION_MINOR, 0);
    let decoded = decode_module(&bin1).expect("WZIR v3 decode failed");
    assert_eq!(decoded, *module, "binary encode/decode mismatch");
    verify_module(&decoded).expect("decoded module must verify");
}

#[test]
fn all_17_scalable_types_properties_and_roundtrip() {
    let all_scalable: [(TypeId, TypeId, u16, bool, &str); 17] = [
        (TypeId::NXV16_I8, TypeId::I8, 16, false, "nxv16i8"),
        (TypeId::NXV8_I16, TypeId::I16, 8, false, "nxv8i16"),
        (TypeId::NXV4_I32, TypeId::I32, 4, false, "nxv4i32"),
        (TypeId::NXV2_I64, TypeId::I64, 2, false, "nxv2i64"),
        (TypeId::NXV8_F16, TypeId::F16, 8, false, "nxv8f16"),
        (TypeId::NXV4_F32, TypeId::F32, 4, false, "nxv4f32"),
        (TypeId::NXV2_F64, TypeId::F64, 2, false, "nxv2f64"),
        (TypeId::NXV16_I1, TypeId::I1, 16, true, "nxv16i1"),
        (TypeId::NXV8_I1, TypeId::I1, 8, true, "nxv8i1"),
        (TypeId::NXV4_I1, TypeId::I1, 4, true, "nxv4i1"),
        (TypeId::NXV2_I1, TypeId::I1, 2, true, "nxv2i1"),
        (TypeId::NXV2_I8, TypeId::I8, 2, false, "nxv2i8"),
        (TypeId::NXV4_I8, TypeId::I8, 4, false, "nxv4i8"),
        (TypeId::NXV8_I8, TypeId::I8, 8, false, "nxv8i8"),
        (TypeId::NXV2_I16, TypeId::I16, 2, false, "nxv2i16"),
        (TypeId::NXV4_I16, TypeId::I16, 4, false, "nxv4i16"),
        (TypeId::NXV2_I32, TypeId::I32, 2, false, "nxv2i32"),
    ];

    for (idx, &(ty, elem, min_lanes, is_pred, text_name)) in all_scalable.iter().enumerate() {
        assert_eq!(ty.raw(), 39 + idx as u16);
        assert!(ty.is_valid());
        assert!(!ty.is_vec(), "{ty} must never report is_vec() == true");
        assert!(ty.is_scalable());
        assert_eq!(ty.is_pred(), is_pred);
        assert_eq!(ty.is_scalable_vec(), !is_pred);
        assert_eq!(ty.scalable_info(), Some((elem, min_lanes)));
        assert_eq!(ty.bit_width(64), None);
        assert_eq!(ty.byte_size(8), None);
        assert_eq!(ty.to_string(), text_name);
        assert_eq!(TypeId::from_raw(ty.raw()), Some(ty));
    }

    // Build a function using all 17 scalable types in params, scalable slots, loads, stores,
    // phi, select, bitcast, and SveOp (all 4 pred_modes + negative imm + void SveOp).
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu")
        .unwrap()
        .with_features(CpuFeatures::AArch64(Arm64Features {
            neon: true,
            sve: true,
            sve2: true,
            f32mm: true,
            f64mm: true,
            i8mm: true,
            sve2_aes: true,
            sve2_sm4: true,
            sve2_sha3: true,
            sve2_bitperm: true,
            ..Arm64Features::baseline()
        }))
        .unwrap();

    let mut mb = ModuleBuilder::new(target);
    let mut params: Vec<TypeId> = all_scalable.iter().map(|t| t.0).collect();
    params.push(TypeId::I1);
    let fid = mb.declare_function("sve_kitchen", params, vec![TypeId::NXV4_F32], CallingConv::C);
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        let bb1 = fb.create_block();
        let bb2 = fb.create_block();
        let bb_join = fb.create_block();

        let s_vec = fb.create_scalable_slot(16, 16);
        let s_pred = fb.create_scalable_slot(2, 2);

        fb.switch_to_block(bb0);
        let v_i32 = fb.param(2); // nxv4i32
        let v_f32 = fb.param(5); // nxv4f32
        let p_4 = fb.param(9); // nxv4i1
        let cond = fb.param(17); // i1

        let ptr_v = fb.addr_of_slot(s_vec);
        let ptr_p = fb.addr_of_slot(s_pred);
        fb.store(ptr_v, v_i32, 16);
        let reloaded = fb.load(ptr_v, TypeId::NXV4_I32, 16);
        fb.store(ptr_p, p_4, 2);
        let p_reloaded = fb.load(ptr_p, TypeId::NXV4_I1, 2);

        // Equal min-width scalable bitcast: nxv4i32 -> nxv4f32
        let as_f32 = fb.cast(Opcode::Bitcast, reloaded, TypeId::NXV4_F32);
        let selected = fb.select(cond, as_f32, v_f32);

        // Exercise all 4 predication modes and signed immediates
        let r0 = fb
            .sve_op(
                SveData::new(10, PRED_NONE, 0, 0),
                &[selected, v_f32],
                TypeId::NXV4_F32,
            )
            .unwrap();
        let r1 = fb
            .sve_op(
                SveData::new(11, PRED_MERGING, 0x03, -16),
                &[p_reloaded, r0, v_f32],
                TypeId::NXV4_F32,
            )
            .unwrap();
        let r2 = fb
            .sve_op(
                SveData::new(12, PRED_ZEROING, 0x80, 127),
                &[p_reloaded, r1],
                TypeId::NXV4_F32,
            )
            .unwrap();
        let r3 = fb
            .sve_op(
                SveData::new(13, PRED_DONTCARE, 1, -1),
                &[p_reloaded, r2],
                TypeId::NXV4_F32,
            )
            .unwrap();
        // Void SVE op (e.g. predicated store)
        assert!(
            fb.sve_op(
                SveData::new(20, PRED_NONE, 0, 4),
                &[p_reloaded, ptr_v, r3],
                TypeId::VOID,
            )
            .is_none()
        );

        fb.branch(cond, bb1, bb2);

        fb.switch_to_block(bb1);
        fb.jump(bb_join);

        fb.switch_to_block(bb2);
        let z = fb.const_zero(TypeId::NXV4_F32);
        fb.jump(bb_join);

        fb.switch_to_block(bb_join);
        let (_, merged) = fb.phi(TypeId::NXV4_F32, &[(bb1, r3), (bb2, z)]);
        fb.ret(&[merged]);
        fb.finish();
    }

    let mut module = mb.finish();
    // Verify aux_sve compaction preserves live entries
    module.defined_func_mut(fid).unwrap().compact_aux_tables();
    roundtrip_and_verify(&module);
}

#[test]
fn wasm_features_ops_simd_and_extern_import_module_roundtrip() {
    let target = TargetSpec::parse("wasm32-wasip1")
        .unwrap()
        .with_features(CpuFeatures::Wasm32(WasmFeatures {
            simd128: true,
            relaxed_simd: true,
            atomics: true,
            exception_handling: true,
            ..WasmFeatures::baseline()
        }))
        .unwrap();

    let mut mb = ModuleBuilder::new(target);
    let wasi_write = mb.declare_extern_in_module(
        "wasi_snapshot_preview1",
        "fd_write",
        Signature::new(
            vec![TypeId::I32, TypeId::PTR, TypeId::I32, TypeId::PTR],
            vec![TypeId::I32],
            CallingConv::Wasm,
        ),
    );
    let plain_ext = mb.declare_extern(
        "plain_helper",
        Signature::new(vec![TypeId::I32], vec![TypeId::I32], CallingConv::Wasm),
    );

    let fid = mb.declare_function(
        "wasm_v3_ops",
        vec![
            TypeId::PTR,
            TypeId::I32,
            TypeId::I64,
            TypeId::V128_I8,
            TypeId::V128_I8,
            TypeId::V128_F32,
            TypeId::V128_F32,
            TypeId::V128_F32,
        ],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let ptr = fb.param(0);
        let n = fb.param(1);
        let timeout = fb.param(2);
        let va = fb.param(3);
        let vb = fb.param(4);
        let fa = fb.param(5);
        let fb_v = fb.param(6);
        let fc = fb.param(7);

        let sz = fb.mem_size(0);
        let prev = fb.mem_grow(n, 0);
        let waited = fb.atomic_wait(ptr, prev, timeout, 4);
        let woken = fb.atomic_notify(ptr, sz, 4);
        let sum0 = fb.add(waited, woken);

        // Exercise every WasmSimdOp variant 0..=21
        for raw in 0..=21u16 {
            let op = WasmSimdOp::from_u16(raw).expect("valid WasmSimdOp");
            assert_eq!(WasmSimdOp::from_str(op.as_str()), Some(op));
        }
        let s0 = fb.wasm_simd(WasmSimdOp::Swizzle, &[va, vb], TypeId::V128_I8);
        let any = fb.wasm_simd(WasmSimdOp::AnyTrue, &[s0], TypeId::I32);
        let all = fb.wasm_simd(WasmSimdOp::AllTrue, &[s0], TypeId::I1);
        let _all_i32 = fb.cast(Opcode::ZExt, all, TypeId::I32);
        let bm = fb.wasm_simd(WasmSimdOp::Bitmask, &[s0], TypeId::I32);
        let _ep_s = fb.wasm_simd(WasmSimdOp::ExtAddPairwiseS, &[va], TypeId::V128_I16);
        let _ep_u = fb.wasm_simd(WasmSimdOp::ExtAddPairwiseU, &[va], TypeId::V128_I16);
        let _dot = fb.wasm_simd(WasmSimdOp::DotI32I16, &[va, vb], TypeId::V128_I32);
        let _q15 = fb.wasm_simd(WasmSimdOp::Q15MulrSatS, &[va, vb], TypeId::V128_I16);
        let _emls = fb.wasm_simd(WasmSimdOp::ExtMulLowS, &[va, vb], TypeId::V128_I16);
        let _emhs = fb.wasm_simd(WasmSimdOp::ExtMulHighS, &[va, vb], TypeId::V128_I16);
        let _emlu = fb.wasm_simd(WasmSimdOp::ExtMulLowU, &[va, vb], TypeId::V128_I16);
        let _emhu = fb.wasm_simd(WasmSimdOp::ExtMulHighU, &[va, vb], TypeId::V128_I16);
        let _rsw = fb.wasm_simd(WasmSimdOp::RelaxedSwizzle, &[va, vb], TypeId::V128_I8);
        let _rts = fb.wasm_simd(WasmSimdOp::RelaxedTruncS, &[fa], TypeId::V128_I32);
        let _rtu = fb.wasm_simd(WasmSimdOp::RelaxedTruncU, &[fa], TypeId::V128_I32);
        let _rmad = fb.wasm_simd(WasmSimdOp::RelaxedMadd, &[fa, fb_v, fc], TypeId::V128_F32);
        let _rnmad = fb.wasm_simd(WasmSimdOp::RelaxedNmadd, &[fa, fb_v, fc], TypeId::V128_F32);
        let _rls = fb.wasm_simd(
            WasmSimdOp::RelaxedLaneselect,
            &[fa, fb_v, fc],
            TypeId::V128_F32,
        );
        let _rmin = fb.wasm_simd(WasmSimdOp::RelaxedMin, &[fa, fb_v], TypeId::V128_F32);
        let _rmax = fb.wasm_simd(WasmSimdOp::RelaxedMax, &[fa, fb_v], TypeId::V128_F32);
        let _rq15 = fb.wasm_simd(WasmSimdOp::RelaxedQ15MulrS, &[va, vb], TypeId::V128_I16);
        let _rdot2 = fb.wasm_simd(WasmSimdOp::RelaxedDot, &[va, vb], TypeId::V128_I16);
        let _rdot3 = fb.wasm_simd(WasmSimdOp::RelaxedDot, &[va, vb, fc], TypeId::V128_I32);

        let sum1 = fb.add(sum0, any);
        let sum2 = fb.add(sum1, bm);
        let c0 = fb.call(wasi_write, &[sum2, ptr, n, ptr], TypeId::I32, None, None).unwrap();
        let c1 = fb.call(plain_ext, &[c0], TypeId::I32, None, None).unwrap();
        fb.ret(&[c1]);
        fb.finish();
    }

    let module = mb.finish();
    assert_eq!(
        module.extern_func(wasi_write).unwrap().import_module.as_deref(),
        Some("wasi_snapshot_preview1")
    );
    assert_eq!(module.extern_func(plain_ext).unwrap().import_module, None);
    let text = print_module(&module);
    assert!(text.contains(r#"import "wasi_snapshot_preview1""#), "{text}");
    roundtrip_and_verify(&module);
}

#[test]
fn inline_asm_br_and_va_start_roundtrip_and_interp() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);

    // Variadic function using va_start
    let mut var_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
    var_sig.variadic = true;
    let va_fid = mb.declare_function_sig("use_va_start", var_sig);
    {
        let mut fb = mb.build_function(va_fid);
        let bb0 = fb.create_block();
        let slot = fb.create_slot(24, 8);
        fb.switch_to_block(bb0);
        let ap = fb.addr_of_slot(slot);
        fb.va_start(ap);
        let x = fb.param(0);
        fb.ret(&[x]);
        fb.finish();
    }

    // Function with InlineAsmBr (fallthrough + 2 labels + multi-output token)
    let br_fid = mb.declare_function(
        "use_asm_br",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(br_fid);
        let bb0 = fb.create_block();
        let bb_ft = fb.create_block();
        let bb_l0 = fb.create_block();
        let bb_l1 = fb.create_block();

        fb.switch_to_block(bb0);
        let x = fb.param(0);
        let asm = AsmData {
            template: "test $0, $0; jz ${3:l}; js ${4:l}".to_owned(),
            operands: vec![
                AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: x,
                },
                AsmOperandKind::Out {
                    constraint: "reg".to_owned(),
                    ty: TypeId::I64,
                },
                AsmOperandKind::LateOut {
                    constraint: "reg".to_owned(),
                    ty: TypeId::I64,
                },
                AsmOperandKind::Label(0),
                AsmOperandKind::Label(1),
            ],
            clobbers: vec!["cc".to_owned()],
            options: AsmOptions::default(),
        };
        let (_, tok) = fb.inline_asm_br(asm, TypeId::TOKEN, Some(bb_ft), &[bb_l0, bb_l1]);
        let tok = tok.unwrap();

        fb.switch_to_block(bb_ft);
        let o0 = fb.extract_result(tok, 0);
        let o1 = fb.extract_result(tok, 1);
        let sum = fb.add(o0, o1);
        fb.ret(&[sum]);

        fb.switch_to_block(bb_l0);
        let c1 = fb.const_int(TypeId::I64, 1);
        fb.ret(&[c1]);

        fb.switch_to_block(bb_l1);
        let c2 = fb.const_int(TypeId::I64, 2);
        fb.ret(&[c2]);
        fb.finish();
    }

    // Function with noreturn InlineAsmBr (no fallthrough, jumps to label 0)
    let nr_fid = mb.declare_function(
        "use_asm_br_noreturn",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(nr_fid);
        let bb0 = fb.create_block();
        let bb_target = fb.create_block();
        fb.switch_to_block(bb0);
        let x = fb.param(0);
        let asm = AsmData {
            template: "jmp ${0:l}".to_owned(),
            operands: vec![AsmOperandKind::Label(0)],
            clobbers: Vec::new(),
            options: AsmOptions {
                noreturn: true,
                ..AsmOptions::default()
            },
        };
        fb.inline_asm_br(asm, TypeId::VOID, None, &[bb_target]);
        fb.switch_to_block(bb_target);
        fb.ret(&[x]);
        fb.finish();
    }

    let module = mb.finish();
    roundtrip_and_verify(&module);

    // Interpreter must return clean errors (never panic) on InlineAsmBr and VaStart
    let mut interp = Interpreter::new(&module, InterpConfig::default());
    let err_br = interp.run(br_fid, &[wz_ir::InterpValue::i64(7)]).unwrap_err();
    assert_eq!(err_br, InterpError::UnsupportedInlineAsm);
    let err_va = interp.run(va_fid, &[wz_ir::InterpValue::i64(7)]).unwrap_err();
    assert!(matches!(err_va, InterpError::InvalidRuntimeState(_)));
}

#[test]
fn codec_rejects_v2_and_malformed_v3_records() {
    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let fid = mb.declare_function("trivial", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.ret(&[]);
        fb.finish();
    }
    let m = mb.finish();
    let mut bytes = encode_module(&m);
    bytes[4] = 2; // legacy WZIR v2 major version
    assert_eq!(
        decode_module(&bytes).unwrap_err(),
        CodecError::UnsupportedVersion { major: 2, minor: 0 }
    );
}

#[test]
fn verifier_and_codec_reject_malformed_v3_ir() {
    // 1. AsmOperandKind::Label on non-InlineAsmBr InlineAsm
    {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("bad_asm_label", vec![], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let asm = AsmData {
                template: "nop".to_owned(),
                operands: vec![AsmOperandKind::Label(0)],
                clobbers: Vec::new(),
                options: AsmOptions::default(),
            };
            fb.inline_asm(asm, TypeId::VOID);
            fb.ret(&[]);
            fb.finish();
        }
        let m = mb.finish();
        assert!(verify_module(&m).is_err());
        assert!(matches!(
            decode_module(&encode_module(&m)),
            Err(CodecError::InvalidRecord(_))
        ));
    }

    // 2. Out-of-range AsmOperandKind::Label(idx) on InlineAsmBr
    {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("bad_br_label", vec![], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            fb.switch_to_block(bb0);
            let asm = AsmData {
                template: "jmp ${0:l}".to_owned(),
                operands: vec![AsmOperandKind::Label(1)], // only 1 label (index 0)
                clobbers: Vec::new(),
                options: AsmOptions::default(),
            };
            fb.inline_asm_br(asm, TypeId::VOID, Some(bb1), &[bb1]);
            fb.switch_to_block(bb1);
            fb.ret(&[]);
            fb.finish();
        }
        let m = mb.finish();
        let errs = verify_module(&m).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::OutOfBounds));
        assert!(matches!(
            decode_module(&encode_module(&m)),
            Err(CodecError::InvalidRecord(_))
        ));
    }

    // 3. Invalid WasmSimdOp tag in aux
    {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("wasm32-wasip1").unwrap());
        let fid = mb.declare_function(
            "bad_wasm_simd",
            vec![TypeId::V128_I8],
            vec![TypeId::I32],
            CallingConv::Wasm,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let v = fb.param(0);
            let r = fb.wasm_simd(WasmSimdOp::AnyTrue, &[v], TypeId::I32);
            fb.ret(&[r]);
            fb.finish();
        }
        let mut m = mb.finish();
        m.functions[0].insts[0].aux = 999; // invalid WasmSimdOp
        assert!(verify_module(&m).is_err());
        assert!(matches!(
            decode_module(&encode_module(&m)),
            Err(CodecError::InvalidTag {
                what: "WasmSimdOp",
                raw: 999
            })
        ));
    }

    // 4. Missing aux_sve for SveOp
    {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap());
        let fid = mb.declare_function(
            "bad_sve_aux",
            vec![TypeId::NXV4_I32],
            vec![TypeId::NXV4_I32],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let v = fb.param(0);
            let r = fb
                .sve_op(SveData::new(1, PRED_NONE, 0, 0), &[v], TypeId::NXV4_I32)
                .unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let mut m = mb.finish();
        m.functions[0].aux_sve.clear();
        let errs = verify_module(&m).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::OutOfBounds));
        assert!(matches!(
            decode_module(&encode_module(&m)),
            Err(CodecError::InvalidRecord(_))
        ));
    }

    // 5. Scalable type rejected in fixed-SIMD arithmetic (Add)
    {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap());
        let fid = mb.declare_function(
            "bad_scalable_add",
            vec![TypeId::NXV4_I32, TypeId::NXV4_I32],
            vec![TypeId::NXV4_I32],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let a = fb.param(0);
            let b = fb.param(1);
            let s = fb.add(a, b);
            fb.ret(&[s]);
            fb.finish();
        }
        let m = mb.finish();
        let errs = verify_module(&m).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::TypeMismatch));
    }

    // 6. InlineAsmBr noreturn with valid fallthrough rejected
    {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let meta = FunctionMeta::new(TargetSpec::host().features);
        let fid = mb.declare_function_with_meta(
            "bad_nr_asm_br",
            Signature::new(vec![], vec![], CallingConv::Rust),
            meta,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            fb.switch_to_block(bb0);
            let asm = AsmData {
                template: "jmp ${0:l}".to_owned(),
                operands: vec![AsmOperandKind::Label(0)],
                clobbers: Vec::new(),
                options: AsmOptions {
                    noreturn: true,
                    ..AsmOptions::default()
                },
            };
            fb.inline_asm_br(asm, TypeId::VOID, Some(bb1), &[bb1]);
            fb.switch_to_block(bb1);
            fb.ret(&[]);
            fb.finish();
        }
        let m = mb.finish();
        let errs = verify_module(&m).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::TerminatorRule));
        // Also ensure unused BlockId import isn't flagged
        let _ = BlockId::INVALID;
    }
}
