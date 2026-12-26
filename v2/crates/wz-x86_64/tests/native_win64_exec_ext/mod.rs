use super::*;

#[test]
fn win64_f16_simd_conversions_and_single_round_f64_live() {
    let mut mb = ModuleBuilder::new(win64_target(TestTier::V3Avx2));

    let fn_f16_to_f32_lane = declare_local(
        &mut mb,
        "f16_v128_lane_to_f32_bits",
        vec![TypeId::PTR, TypeId::I32],
        vec![TypeId::I32],
    );
    {
        let mut fb = mb.build_function(fn_f16_to_f32_lane);
        open_entry(&mut fb);
        let p = fb.param(0);
        let lane_idx = fb.param(1);
        let v = fb.load(p, TypeId::V128_F16, 16);
        let v_bits = fb.cast(Opcode::Bitcast, v, TypeId::V128_I16);
        let v_back = fb.cast(Opcode::Bitcast, v_bits, TypeId::V128_F16);
        let mut acc = fb.const_int(TypeId::I32, 0);
        for i in 0..8u8 {
            let h = fb.vec_extract_lane(v_back, i);
            let f = fb.cast(Opcode::FPExt, h, TypeId::F32);
            let b = fb.cast(Opcode::Bitcast, f, TypeId::I32);
            let ci = fb.const_int(TypeId::I32, u128::from(i));
            let hit = fb.icmp(ICmpPred::Eq, lane_idx, ci);
            acc = fb.select(hit, b, acc);
        }
        fb.ret(&[acc]);
        fb.finish();
    }

    let fn_f16_const_to_f64_bits = declare_local(
        &mut mb,
        "f16_const_to_f64_bits",
        vec![],
        vec![TypeId::I64],
    );
    {
        let mut fb = mb.build_function(fn_f16_const_to_f64_bits);
        open_entry(&mut fb);
        let h = fb.const_float_bits(TypeId::F16, 0x3C00);
        let d = fb.cast(Opcode::FPExt, h, TypeId::F64);
        let b = fb.cast(Opcode::Bitcast, d, TypeId::I64);
        fb.ret(&[b]);
        fb.finish();
    }

    let fn_f32_to_f16_bits = declare_local(
        &mut mb,
        "f32_to_f16_bits",
        vec![TypeId::I32],
        vec![TypeId::I32],
    );
    {
        let mut fb = mb.build_function(fn_f32_to_f16_bits);
        open_entry(&mut fb);
        let b = fb.param(0);
        let f = fb.cast(Opcode::Bitcast, b, TypeId::F32);
        let h = fb.cast(Opcode::FPTrunc, f, TypeId::F16);
        let v0 = fb.const_zero(TypeId::V128_F16);
        let v1 = fb.vec_insert_lane(v0, 3, h);
        let v_i16 = fb.cast(Opcode::Bitcast, v1, TypeId::V128_I16);
        let lane = fb.vec_extract_lane(v_i16, 3);
        let z = fb.cast(Opcode::ZExt, lane, TypeId::I32);
        fb.ret(&[z]);
        fb.finish();
    }

    let fn_f64_to_f16_bits = declare_local(
        &mut mb,
        "f64_to_f16_bits",
        vec![TypeId::I64],
        vec![TypeId::I32],
    );
    {
        let mut fb = mb.build_function(fn_f64_to_f16_bits);
        open_entry(&mut fb);
        let b = fb.param(0);
        let d = fb.cast(Opcode::Bitcast, b, TypeId::F64);
        let h = fb.cast(Opcode::FPTrunc, d, TypeId::F16);
        let h_bits = fb.cast(Opcode::Bitcast, h, TypeId::I16);
        let z = fb.cast(Opcode::ZExt, h_bits, TypeId::I32);
        fb.ret(&[z]);
        fb.finish();
    }

    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(main_id);
        open_entry(&mut fb);
        let mut checks = Vec::new();

        let slot = fb.create_slot(16, 16);
        let ptr = fb.addr_of_slot(slot);
        let in_lanes: [u16; 8] = [
            0x0000, 0x8000, 0x3C00, 0xC000, 0x0001, 0x03FF, 0x7C00, 0x7E01,
        ];
        let mut bytes = [0u8; 16];
        for (i, h) in in_lanes.iter().enumerate() {
            bytes[i * 2..i * 2 + 2].copy_from_slice(&h.to_le_bytes());
        }
        let vc = fb.const_vec(TypeId::V128_I16, &bytes);
        fb.store(ptr, vc, 16);

        let exp_f32: [u32; 8] = [
            0x0000_0000,
            0x8000_0000,
            0x3F80_0000,
            0xC000_0000,
            0x3380_0000,
            0x387F_C000,
            0x7F80_0000,
            0x7FC0_2000,
        ];
        for (i, &exp) in exp_f32.iter().enumerate() {
            let ci = fb.const_int(TypeId::I32, i as u128);
            let got = fb
                .call(fn_f16_to_f32_lane, &[ptr, ci], TypeId::I32, None, None)
                .unwrap();
            let ev = fb.const_int(TypeId::I32, u128::from(exp));
            checks.push(fb.icmp(ICmpPred::Eq, got, ev));
        }

        let got_d = fb
            .call(fn_f16_const_to_f64_bits, &[], TypeId::I64, None, None)
            .unwrap();
        let exp_d = fb.const_int(TypeId::I64, 1.0f64.to_bits() as u128);
        checks.push(fb.icmp(ICmpPred::Eq, got_d, exp_d));

        let f32_in: [f32; 8] = [
            0.0,
            -0.0,
            1.0,
            f32::from_bits(0x3300_0000),
            f32::from_bits(0x3300_0001),
            f32::from_bits(0x0080_0000),
            65520.0,
            f32::INFINITY,
        ];
        let f32_exp: [u16; 8] = [0x0000, 0x8000, 0x3C00, 0x0000, 0x0001, 0x0000, 0x7C00, 0x7C00];
        for (val, exp_h) in f32_in.into_iter().zip(f32_exp) {
            let arg = fb.const_int(TypeId::I32, u128::from(val.to_bits()));
            let got = fb
                .call(fn_f32_to_f16_bits, &[arg], TypeId::I32, None, None)
                .unwrap();
            let ev = fb.const_int(TypeId::I32, u128::from(exp_h));
            checks.push(fb.icmp(ICmpPred::Eq, got, ev));
        }

        // Includes `1.0 + 2^-10 + 2^-11 - 2^-35 -> 0x3C01` (fails with double rounding).
        let f64_in: [f64; 5] = [
            1.0 + f64::from_bits(0x3F50_0000_0000_0000) + f64::from_bits(0x3F40_0000_0000_0000)
                - f64::from_bits(0x3DC0_0000_0000_0000),
            1.0 + f64::from_bits(0x3F50_0000_0000_0000) + f64::from_bits(0x3F40_0000_0000_0000),
            f64::from_bits((998u64 << 52) | (1u64 << 27)),
            1.0e-100,
            -(1.0 + f64::from_bits(0x3F50_0000_0000_0000) + f64::from_bits(0x3F40_0000_0000_0000)
                - f64::from_bits(0x3DC0_0000_0000_0000)),
        ];
        let f64_exp: [u16; 5] = [0x3C01, 0x3C02, 0x0001, 0x0000, 0xBC01];
        for (val, exp_h) in f64_in.into_iter().zip(f64_exp) {
            let arg = fb.const_int(TypeId::I64, u128::from(val.to_bits()));
            let got = fb
                .call(fn_f64_to_f16_bits, &[arg], TypeId::I32, None, None)
                .unwrap();
            let ev = fb.const_int(TypeId::I32, u128::from(exp_h));
            checks.push(fb.icmp(ICmpPred::Eq, got, ev));
        }

        emit_check_chain(&mut fb, &checks);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("pre-legalization f16 IR must verify");
    let (_compiled, coff) = compile_to_coff_obj(&module);
    let exit = link_and_run_win64("f16_simd_and_single_round_f64", &coff);
    assert_eq!(exit, 0, "f16 Win64 execution failed at check {exit}");
}
