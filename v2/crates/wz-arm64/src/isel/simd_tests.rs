use wz_ir::{CallingConv, FunctionBuilder, FunctionMeta, InstFlags, Module, Opcode, Signature, TypeId};
use wz_target::{OptLevel, TargetSpec};

use crate::ModuleCtx;
use crate::enc::{A64Inst, FpSize, FpUnaryOp, SymRef, VArr, VReg as PhysVReg, VecShiftOp, encode};

fn compile_words(m: &Module) -> Vec<u32> {
    let ctx = ModuleCtx {
        func_syms: &[SymRef(0)],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let compiled =
        crate::compile_module_with_opt(m, &ctx, OptLevel::Default).expect("compile simd test");
    compiled.functions[0]
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

#[test]
fn low64_packed_shift_emits_ushr_2s_and_insert_lane0_uses_fmov_d() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

    // 1. `lshr(a, bitcast(vec_insert(zero, 0x0000_0009_0000_0009, 0), v4i32))`
    //    with `wrap_v128_low64` consumer emits `ushr.2s #9` (no GPR mov / fmov / neg / ushl).
    let mut m1 = Module::new(target);
    let fid1 = m1.define_function(
        "low64_ushr_2s",
        Signature::new(vec![TypeId::V128_I32], vec![TypeId::I64], CallingConv::Aapcs64),
        Some(FunctionMeta::new(target.features)),
    );
    {
        let f = m1.defined_func_mut(fid1).unwrap();
        let b0 = f.create_block();
        let a = f.params[0];
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(b0);
        let z = fb.const_vec(TypeId::V128_I64, &[0u8; 16]);
        let sh = fb.const_int(TypeId::I64, 0x0000_0009_0000_0009);
        let packed = fb.vec_insert_lane(z, 0, sh);
        let sh_vec = fb.cast(Opcode::Bitcast, packed, TypeId::V128_I32);
        let shifted = fb.binop(Opcode::LShr, InstFlags::NONE, a, sh_vec);
        let as_i64 = fb.cast(Opcode::Bitcast, shifted, TypeId::V128_I64);
        let out = fb.vec_extract_lane(as_i64, 0);
        fb.ret(&[out]);
    }
    let ws1 = compile_words(&m1);
    let ushr_2s_9_mask = encode(&A64Inst::VecShiftImm {
        op: VecShiftOp::Ushr,
        arr: VArr::S2,
        rd: PhysVReg::new(0),
        rn: PhysVReg::new(0),
        shift: 9,
    }) & 0xFFFF_FC00;
    assert!(
        ws1.iter().any(|&w| (w & 0xFFFF_FC00) == ushr_2s_9_mask),
        "expected ushr.2s #9 for packed low-64 shift: {ws1:#x?}"
    );

    // 2. Negative guard: full 128-bit return value with non-zero-proven upper 64 bits
    //    must NOT emit `ushr.2s` or `ushr.4s`.
    let mut m2 = Module::new(target);
    let fid2 = m2.define_function(
        "low64_ushr_full_used",
        Signature::new(vec![TypeId::V128_I32], vec![TypeId::V128_I32], CallingConv::Aapcs64),
        Some(FunctionMeta::new(target.features)),
    );
    {
        let f = m2.defined_func_mut(fid2).unwrap();
        let b0 = f.create_block();
        let a = f.params[0];
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(b0);
        let z = fb.const_vec(TypeId::V128_I64, &[0u8; 16]);
        let sh = fb.const_int(TypeId::I64, 0x0000_0009_0000_0009);
        let packed = fb.vec_insert_lane(z, 0, sh);
        let sh_vec = fb.cast(Opcode::Bitcast, packed, TypeId::V128_I32);
        let shifted = fb.binop(Opcode::LShr, InstFlags::NONE, a, sh_vec);
        fb.ret(&[shifted]);
    }
    let ws2 = compile_words(&m2);
    let ushr_4s_9_mask = encode(&A64Inst::VecShiftImm {
        op: VecShiftOp::Ushr,
        arr: VArr::S4,
        rd: PhysVReg::new(0),
        rn: PhysVReg::new(0),
        shift: 9,
    }) & 0xFFFF_FC00;
    assert!(
        !ws2.iter().any(|&w| (w & 0xFFFF_FC00) == ushr_2s_9_mask
            || (w & 0xFFFF_FC00) == ushr_4s_9_mask),
        "full 128-bit return must not fold high-64-zero shift to ushr.2s/4s: {ws2:#x?}"
    );

    // 3. `vec_insert(zero, vec_extract(bitcast(v, v2i64), 0), 0)` emits single FP-to-FP
    //    `fmov d, d` (no cross-bank `fmov x, d` / `fmov d, x`).
    let mut m3 = Module::new(target);
    let fid3 = m3.define_function(
        "insert_lane0_fmov_d",
        Signature::new(vec![TypeId::V128_I32], vec![TypeId::V128_I64], CallingConv::Aapcs64),
        Some(FunctionMeta::new(target.features)),
    );
    {
        let f = m3.defined_func_mut(fid3).unwrap();
        let b0 = f.create_block();
        let v = f.params[0];
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(b0);
        let z = fb.const_vec(TypeId::V128_I64, &[0u8; 16]);
        let v64 = fb.cast(Opcode::Bitcast, v, TypeId::V128_I64);
        let lo = fb.vec_extract_lane(v64, 0);
        let out = fb.vec_insert_lane(z, 0, lo);
        fb.ret(&[out]);
    }
    let ws3 = compile_words(&m3);
    let fmov_d_mask = encode(&A64Inst::FpUnary {
        op: FpUnaryOp::Fmov,
        size: FpSize::D,
        rd: PhysVReg::new(0),
        rn: PhysVReg::new(0),
    }) & 0xFFFF_FC00;
    let fmov_x_d_mask = encode(&A64Inst::FmovToGpr {
        size: FpSize::D,
        int_size: crate::enc::Size::X,
        rd: crate::enc::Gpr::new(0),
        rn: PhysVReg::new(0),
    }) & 0xFFFF_FC00;
    assert!(
        ws3.iter().any(|&w| (w & 0xFFFF_FC00) == fmov_d_mask),
        "expected FP-to-FP fmov d, d: {ws3:#x?}"
    );
    assert!(
        !ws3.iter().any(|&w| (w & 0xFFFF_FC00) == fmov_x_d_mask),
        "must not emit cross-bank fmov x, d: {ws3:#x?}"
    );

    // 4. Regression guard: `Bitcast(VecSplat(i64 0x0000_0002_0000_0001, v2i64), v4i32)`
    //    has non-uniform i32 lanes `[1, 2, 1, 2]` and must NOT fold to immediate `ushr.4s #1`.
    let mut m4 = Module::new(target);
    let fid4 = m4.define_function(
        "nonuniform_bitcast_splat_shift",
        Signature::new(vec![TypeId::V128_I32], vec![TypeId::V128_I32], CallingConv::Aapcs64),
        Some(FunctionMeta::new(target.features)),
    );
    {
        let f = m4.defined_func_mut(fid4).unwrap();
        let b0 = f.create_block();
        let a = f.params[0];
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(b0);
        let k = fb.const_int(TypeId::I64, 0x0000_0002_0000_0001);
        let sp = fb.vec_splat(k, TypeId::V128_I64);
        let sh_vec = fb.cast(Opcode::Bitcast, sp, TypeId::V128_I32);
        let shifted = fb.binop(Opcode::LShr, InstFlags::NONE, a, sh_vec);
        fb.ret(&[shifted]);
    }
    let ws4 = compile_words(&m4);
    let ushr_4s_1_mask = encode(&A64Inst::VecShiftImm {
        op: VecShiftOp::Ushr,
        arr: VArr::S4,
        rd: PhysVReg::new(0),
        rn: PhysVReg::new(0),
        shift: 1,
    }) & 0xFFFF_FC00;
    assert!(
        !ws4.iter().any(|&w| (w & 0xFFFF_FC00) == ushr_4s_1_mask),
        "non-uniform Bitcast(VecSplat) must not fold to ushr.4s #1: {ws4:#x?}"
    );

    // 5. Positive case: uniform `Bitcast(VecSplat(i64 0x0000_0009_0000_0009, v2i64), v4i32)`
    //    has uniform i32 lanes `[9, 9, 9, 9]` and folds to immediate `ushr.4s #9`.
    let mut m5 = Module::new(target);
    let fid5 = m5.define_function(
        "uniform_bitcast_splat_shift",
        Signature::new(vec![TypeId::V128_I32], vec![TypeId::V128_I32], CallingConv::Aapcs64),
        Some(FunctionMeta::new(target.features)),
    );
    {
        let f = m5.defined_func_mut(fid5).unwrap();
        let b0 = f.create_block();
        let a = f.params[0];
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(b0);
        let k = fb.const_int(TypeId::I64, 0x0000_0009_0000_0009);
        let sp = fb.vec_splat(k, TypeId::V128_I64);
        let sh_vec = fb.cast(Opcode::Bitcast, sp, TypeId::V128_I32);
        let shifted = fb.binop(Opcode::LShr, InstFlags::NONE, a, sh_vec);
        fb.ret(&[shifted]);
    }
    let ws5 = compile_words(&m5);
    assert!(
        ws5.iter().any(|&w| (w & 0xFFFF_FC00) == ushr_4s_9_mask),
        "uniform Bitcast(VecSplat) should fold to ushr.4s #9: {ws5:#x?}"
    );
}

#[test]
fn golden_new_neon_and_ldpsw_encodings_match_clang() {
    use crate::enc::{
        Gpr, PairMode, PairOp, PostInc, VecBinOp, VecUnOp,
    };

    let cases: &[(A64Inst, u32)] = &[
        (
            A64Inst::vec(VecBinOp::Umlsl, VArr::B8, PhysVReg::new(0), PhysVReg::new(1), PhysVReg::new(2)),
            0x2e22_a020,
        ),
        (
            A64Inst::vec(VecBinOp::Umlsl2, VArr::B16, PhysVReg::new(0), PhysVReg::new(1), PhysVReg::new(2)),
            0x6e22_a020,
        ),
        (
            A64Inst::vec(VecBinOp::Smull, VArr::B8, PhysVReg::new(0), PhysVReg::new(1), PhysVReg::new(2)),
            0x0e22_c020,
        ),
        (
            A64Inst::vec(VecBinOp::Smull2, VArr::B16, PhysVReg::new(0), PhysVReg::new(1), PhysVReg::new(2)),
            0x4e22_c020,
        ),
        (
            A64Inst::vec(VecBinOp::Umull, VArr::H4, PhysVReg::new(3), PhysVReg::new(4), PhysVReg::new(5)),
            0x2e65_c083,
        ),
        (
            A64Inst::vec(VecBinOp::Umull2, VArr::H8, PhysVReg::new(3), PhysVReg::new(4), PhysVReg::new(5)),
            0x6e65_c083,
        ),
        (
            A64Inst::vec(VecBinOp::Urhadd, VArr::B16, PhysVReg::new(5), PhysVReg::new(13), PhysVReg::new(29)),
            0x6e3d_15a5,
        ),
        (
            A64Inst::vec(VecBinOp::Uabd, VArr::B16, PhysVReg::new(5), PhysVReg::new(13), PhysVReg::new(29)),
            0x6e3d_75a5,
        ),
        (
            A64Inst::vec(VecBinOp::Sabd, VArr::S4, PhysVReg::new(5), PhysVReg::new(13), PhysVReg::new(29)),
            0x4ebd_75a5,
        ),
        (
            A64Inst::VecShiftImm { op: VecShiftOp::Usra, arr: VArr::S4, rd: PhysVReg::new(0), rn: PhysVReg::new(1), shift: 5 },
            0x6f3b_1420,
        ),
        (
            A64Inst::VecShiftImm { op: VecShiftOp::Ssra, arr: VArr::H8, rd: PhysVReg::new(0), rn: PhysVReg::new(1), shift: 3 },
            0x4f1d_1420,
        ),
        (
            A64Inst::VecShiftImm { op: VecShiftOp::Sri, arr: VArr::S4, rd: PhysVReg::new(0), rn: PhysVReg::new(1), shift: 24 },
            0x6f28_4420,
        ),
        (
            A64Inst::vec_un(VecUnOp::Rbit, VArr::B16, PhysVReg::new(0), PhysVReg::new(1)),
            0x6e60_5820,
        ),
        (
            A64Inst::vec_un(VecUnOp::Rbit, VArr::B8, PhysVReg::new(2), PhysVReg::new(3)),
            0x2e60_5862,
        ),
        (
            A64Inst::vec_un(VecUnOp::FcmeqZero, VArr::S4, PhysVReg::new(0), PhysVReg::new(1)),
            0x4ea0_d820,
        ),
        (
            A64Inst::vec_un(VecUnOp::FcmgtZero, VArr::S4, PhysVReg::new(0), PhysVReg::new(1)),
            0x4ea0_c820,
        ),
        (
            A64Inst::vec_un(VecUnOp::FcmgeZero, VArr::S4, PhysVReg::new(0), PhysVReg::new(1)),
            0x6ea0_c820,
        ),
        (
            A64Inst::vec_un(VecUnOp::FcmltZero, VArr::S4, PhysVReg::new(0), PhysVReg::new(1)),
            0x4ea0_e820,
        ),
        (
            A64Inst::vec_un(VecUnOp::FcmleZero, VArr::S4, PhysVReg::new(0), PhysVReg::new(1)),
            0x6ea0_d820,
        ),
        (
            A64Inst::vec_un(VecUnOp::FcmeqZero, VArr::D2, PhysVReg::new(0), PhysVReg::new(1)),
            0x4ee0_d820,
        ),
        (
            A64Inst::VecOrrImm { arr: VArr::H8, rd: PhysVReg::new(0), imm8: 0xab, shift: 8 },
            0x4f05_b560,
        ),
        (
            A64Inst::VecOrrImm { arr: VArr::S4, rd: PhysVReg::new(0), imm8: 0xcd, shift: 16 },
            0x4f06_55a0,
        ),
        (
            A64Inst::VecBicImm { arr: VArr::H8, rd: PhysVReg::new(0), imm8: 0xab, shift: 0 },
            0x6f05_9560,
        ),
        (
            A64Inst::VecBicImm { arr: VArr::S4, rd: PhysVReg::new(0), imm8: 0xcd, shift: 24 },
            0x6f06_75a0,
        ),
        (
            A64Inst::VecLd1r { arr: VArr::B16, rt: PhysVReg::new(5), rn: Gpr::new(13), post: None },
            0x4d40_c1a5,
        ),
        (
            A64Inst::VecLd1r { arr: VArr::S4, rt: PhysVReg::new(5), rn: Gpr::new(13), post: Some(PostInc::Imm) },
            0x4ddf_c9a5,
        ),
        (
            A64Inst::VecLdStStruct { load: true, arr: VArr::S4, rt: PhysVReg::new(5), n: 3, rn: Gpr::new(13), post: None },
            0x4c40_49a5,
        ),
        (
            A64Inst::VecLdStStruct { load: true, arr: VArr::S4, rt: PhysVReg::new(5), n: 4, rn: Gpr::new(13), post: None },
            0x4c40_09a5,
        ),
        (
            A64Inst::VecLdStStruct { load: false, arr: VArr::S4, rt: PhysVReg::new(5), n: 3, rn: Gpr::new(13), post: None },
            0x4c00_49a5,
        ),
        (
            A64Inst::VecLdStStruct { load: false, arr: VArr::S4, rt: PhysVReg::new(5), n: 4, rn: Gpr::new(13), post: None },
            0x4c00_09a5,
        ),
        (
            A64Inst::LoadStorePair { op: PairOp::Ldpsw, rt: Gpr::new(0), rt2: Gpr::new(1), rn: Gpr::new(2), mode: PairMode::Offset, offset: 8 },
            0x6941_0440,
        ),
    ];
    for (inst, want) in cases {
        assert_eq!(encode(inst), *want, "encoding mismatch for {inst:?}");
    }
}

#[test]
fn neon_isel_unlocks_emit_expected_instructions() {
    use wz_ir::{FCmpPred, ICmpPred};
    use crate::enc::{Gpr, VecBinOp, VecIndexedOp, VecUnOp};

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let compile = |params: Vec<TypeId>, rets: Vec<TypeId>, build: &dyn Fn(&mut FunctionBuilder<'_>, &[wz_ir::ValueId])| -> Vec<u32> {
        let mut m = Module::new(target);
        let fid = m.define_function(
            "t",
            Signature::new(params, rets, CallingConv::Aapcs64),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let b0 = f.create_block();
            let ps = f.params.clone();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(b0);
            build(&mut fb, &ps);
        }
        wz_ir::verify_module(&m).expect("IR must verify");
        compile_words(&m)
    };

    // 1. `VecIndexed` fmul.4s + H8 mul (verifies v0..=v15 constraint passes encoding!)
    let ws_fmul = compile(vec![TypeId::V128_F32, TypeId::F32], vec![TypeId::V128_F32], &|fb, ps| {
        let sp = fb.vec_splat(ps[1], TypeId::V128_F32);
        let r = fb.binop(Opcode::FMul, InstFlags::NONE, ps[0], sp);
        fb.ret(&[r]);
    });
    let fmul_idx_mask = encode(&A64Inst::VecIndexed {
        op: VecIndexedOp::Fmul,
        arr: VArr::S4,
        rd: PhysVReg::new(0),
        rn: PhysVReg::new(0),
        rm: PhysVReg::new(0),
        index: 0,
    }) & 0xFFE0_F800;
    assert!(ws_fmul.iter().any(|&w| (w & 0xFFE0_F800) == fmul_idx_mask), "expected indexed fmul: {ws_fmul:#x?}");

    let ws_hmul = compile(vec![TypeId::V128_I16, TypeId::V128_I16], vec![TypeId::V128_I16], &|fb, ps| {
        let sh = fb.vec_shuffle(ps[1], ps[1], &[3u8; 8]);
        let r = fb.binop(Opcode::Mul, InstFlags::NONE, ps[0], sh);
        fb.ret(&[r]);
    });
    let hmul_idx_mask = encode(&A64Inst::VecIndexed {
        op: VecIndexedOp::Mul,
        arr: VArr::H8,
        rd: PhysVReg::new(0),
        rn: PhysVReg::new(0),
        rm: PhysVReg::new(0),
        index: 3,
    }) & 0xFFE0_F800;
    assert!(ws_hmul.iter().any(|&w| (w & 0xFFE0_F800) == hmul_idx_mask), "expected H8 indexed mul: {ws_hmul:#x?}");

    // 2. `Cmtst`, `Abs`, `Clz`, `Bswap` (`rev32.16b`), `BitRev` (`rbit.16b` + `rev32.16b`), `FcmgtZero`, `VecOrrImm`, `Urhadd`, `Uabd`, `Usra`, `Rotl 16` (`rev32.8h`), `Ld1r`, `Umlsl`, `Umull`, `Ld3`.
    let ws_cmtst = compile(vec![TypeId::V128_I32, TypeId::V128_I32], vec![TypeId::V128_I32], &|fb, ps| {
        let a = fb.binop(Opcode::And, InstFlags::NONE, ps[0], ps[1]);
        let z = fb.const_zero(TypeId::V128_I32);
        let r = fb.icmp(ICmpPred::Ne, a, z);
        fb.ret(&[r]);
    });
    let cmtst_mask = encode(&A64Inst::vec(VecBinOp::Cmtst, VArr::S4, PhysVReg::new(0), PhysVReg::new(0), PhysVReg::new(0))) & 0xFFE0_FC00;
    assert!(ws_cmtst.iter().any(|&w| (w & 0xFFE0_FC00) == cmtst_mask), "expected cmtst.4s: {ws_cmtst:#x?}");

    let ws_abs = compile(vec![TypeId::V128_I32], vec![TypeId::V128_I32], &|fb, ps| {
        let z = fb.const_zero(TypeId::V128_I32);
        let m = fb.icmp(ICmpPred::Slt, ps[0], z);
        let n = fb.unop(Opcode::Neg, InstFlags::NONE, ps[0]);
        let r = fb.vec_select(m, n, ps[0], false);
        fb.ret(&[r]);
    });
    let abs_mask = encode(&A64Inst::vec_un(VecUnOp::Abs, VArr::S4, PhysVReg::new(0), PhysVReg::new(0))) & 0xFFFF_FC00;
    assert!(ws_abs.iter().any(|&w| (w & 0xFFFF_FC00) == abs_mask), "expected abs.4s: {ws_abs:#x?}");

    let ws_bitops = compile(vec![TypeId::V128_I32], vec![TypeId::V128_I32], &|fb, ps| {
        let a = fb.unop(Opcode::Clz, InstFlags::NONE, ps[0]);
        let b = fb.unop(Opcode::Bswap, InstFlags::NONE, a);
        let c = fb.unop(Opcode::BitRev, InstFlags::NONE, b);
        let k16 = fb.const_int(TypeId::I32, 16);
        let sp16 = fb.vec_splat(k16, TypeId::V128_I32);
        let d = fb.binop(Opcode::Rotl, InstFlags::NONE, c, sp16);
        fb.ret(&[d]);
    });
    let clz_mask = encode(&A64Inst::vec_un(VecUnOp::Clz, VArr::S4, PhysVReg::new(0), PhysVReg::new(0))) & 0xFFFF_FC00;
    let rev32_b16_mask = encode(&A64Inst::vec_un(VecUnOp::Rev32, VArr::B16, PhysVReg::new(0), PhysVReg::new(0))) & 0xFFFF_FC00;
    let rbit_mask = encode(&A64Inst::vec_un(VecUnOp::Rbit, VArr::B16, PhysVReg::new(0), PhysVReg::new(0))) & 0xFFFF_FC00;
    let rev32_h8_mask = encode(&A64Inst::vec_un(VecUnOp::Rev32, VArr::H8, PhysVReg::new(0), PhysVReg::new(0))) & 0xFFFF_FC00;
    assert!(ws_bitops.iter().any(|&w| (w & 0xFFFF_FC00) == clz_mask), "expected clz.4s");
    assert!(ws_bitops.iter().any(|&w| (w & 0xFFFF_FC00) == rev32_b16_mask), "expected rev32.16b");
    assert!(ws_bitops.iter().any(|&w| (w & 0xFFFF_FC00) == rbit_mask), "expected rbit.16b");
    assert!(ws_bitops.iter().any(|&w| (w & 0xFFFF_FC00) == rev32_h8_mask), "expected rev32.8h");

    let ws_fcm0 = compile(vec![TypeId::V128_F32], vec![TypeId::V128_I32], &|fb, ps| {
        let z = fb.const_zero(TypeId::V128_F32);
        let r = fb.fcmp(FCmpPred::Ogt, ps[0], z);
        fb.ret(&[r]);
    });
    let fcmgt0_mask = encode(&A64Inst::vec_un(VecUnOp::FcmgtZero, VArr::S4, PhysVReg::new(0), PhysVReg::new(0))) & 0xFFFF_FC00;
    assert!(ws_fcm0.iter().any(|&w| (w & 0xFFFF_FC00) == fcmgt0_mask), "expected fcmgt.4s #0.0");

    let ws_orr_imm = compile(vec![TypeId::V128_I32], vec![TypeId::V128_I32], &|fb, ps| {
        let k = fb.const_int(TypeId::I32, 0x00ab_0000);
        let sp = fb.vec_splat(k, TypeId::V128_I32);
        let r = fb.binop(Opcode::Or, InstFlags::NONE, ps[0], sp);
        fb.ret(&[r]);
    });
    let orr_imm_mask = encode(&A64Inst::VecOrrImm { arr: VArr::S4, rd: PhysVReg::new(0), imm8: 0xab, shift: 16 }) & 0xFFFF_FFE0;
    assert!(ws_orr_imm.iter().any(|&w| (w & 0xFFFF_FFE0) == orr_imm_mask), "expected orr.4s #0xab, lsl #16");

    let ws_uabd = compile(vec![TypeId::V128_I8, TypeId::V128_I8], vec![TypeId::V128_I8], &|fb, ps| {
        let d1 = fb.binop(Opcode::VecSubSatU, InstFlags::NONE, ps[0], ps[1]);
        let d2 = fb.binop(Opcode::VecSubSatU, InstFlags::NONE, ps[1], ps[0]);
        let r = fb.binop(Opcode::Or, InstFlags::NONE, d1, d2);
        fb.ret(&[r]);
    });
    let uabd_mask = encode(&A64Inst::vec(VecBinOp::Uabd, VArr::B16, PhysVReg::new(0), PhysVReg::new(0), PhysVReg::new(0))) & 0xFFE0_FC00;
    assert!(ws_uabd.iter().any(|&w| (w & 0xFFE0_FC00) == uabd_mask), "expected uabd.16b");

    let ws_urhadd = compile(vec![TypeId::V128_I8, TypeId::V128_I8], vec![TypeId::V128_I8], &|fb, ps| {
        let o = fb.binop(Opcode::Or, InstFlags::NONE, ps[0], ps[1]);
        let x = fb.binop(Opcode::Xor, InstFlags::NONE, ps[0], ps[1]);
        let k1 = fb.const_int(TypeId::I8, 1);
        let sp1 = fb.vec_splat(k1, TypeId::V128_I8);
        let s = fb.binop(Opcode::LShr, InstFlags::NONE, x, sp1);
        let r = fb.binop(Opcode::Sub, InstFlags::NONE, o, s);
        fb.ret(&[r]);
    });
    let urhadd_mask = encode(&A64Inst::vec(VecBinOp::Urhadd, VArr::B16, PhysVReg::new(0), PhysVReg::new(0), PhysVReg::new(0))) & 0xFFE0_FC00;
    assert!(ws_urhadd.iter().any(|&w| (w & 0xFFE0_FC00) == urhadd_mask), "expected urhadd.16b");

    let ws_usra = compile(vec![TypeId::V128_I32, TypeId::V128_I32], vec![TypeId::V128_I32], &|fb, ps| {
        let k5 = fb.const_int(TypeId::I32, 5);
        let sp5 = fb.vec_splat(k5, TypeId::V128_I32);
        let s = fb.binop(Opcode::LShr, InstFlags::NONE, ps[1], sp5);
        let r = fb.binop(Opcode::Add, InstFlags::NONE, ps[0], s);
        fb.ret(&[r]);
    });
    let usra_mask = encode(&A64Inst::VecShiftImm { op: VecShiftOp::Usra, arr: VArr::S4, rd: PhysVReg::new(0), rn: PhysVReg::new(0), shift: 5 }) & 0xFFFF_FC00;
    assert!(ws_usra.iter().any(|&w| (w & 0xFFFF_FC00) == usra_mask), "expected usra.4s #5");

    let ws_ld1r = compile(vec![TypeId::PTR], vec![TypeId::V128_I32], &|fb, ps| {
        let v = fb.load(ps[0], TypeId::I32, 4);
        let r = fb.vec_splat(v, TypeId::V128_I32);
        fb.ret(&[r]);
    });
    let ld1r_mask = encode(&A64Inst::VecLd1r { arr: VArr::S4, rt: PhysVReg::new(0), rn: Gpr::new(0), post: None }) & 0xFFFF_FC00;
    assert!(ws_ld1r.iter().any(|&w| (w & 0xFFFF_FC00) == ld1r_mask), "expected ld1r.4s");

    let ws_umlsl = compile(vec![TypeId::V256_I16, TypeId::V128_I8, TypeId::V128_I8], vec![TypeId::V256_I16], &|fb, ps| {
        let e1 = fb.cast(Opcode::ZExt, ps[1], TypeId::V256_I16);
        let e2 = fb.cast(Opcode::ZExt, ps[2], TypeId::V256_I16);
        let m = fb.binop(Opcode::Mul, InstFlags::NONE, e1, e2);
        let r = fb.binop(Opcode::Sub, InstFlags::NONE, ps[0], m);
        fb.ret(&[r]);
    });
    let umlsl_mask = encode(&A64Inst::vec(VecBinOp::Umlsl, VArr::B8, PhysVReg::new(0), PhysVReg::new(0), PhysVReg::new(0))) & 0xFFE0_FC00;
    let umlsl2_mask = encode(&A64Inst::vec(VecBinOp::Umlsl2, VArr::B16, PhysVReg::new(0), PhysVReg::new(0), PhysVReg::new(0))) & 0xFFE0_FC00;
    assert!(ws_umlsl.iter().any(|&w| (w & 0xFFE0_FC00) == umlsl_mask), "expected umlsl.8h");
    assert!(ws_umlsl.iter().any(|&w| (w & 0xFFE0_FC00) == umlsl2_mask), "expected umlsl2.8h");

    // 3. `Ld3` from 3 contiguous V128_I32 loads + stride-3 deinterleave shuffles!
    let ws_ld3 = compile(vec![TypeId::PTR], vec![TypeId::V128_I32], &|fb, ps| {
        let c16 = fb.const_int(TypeId::I64, 16);
        let c32 = fb.const_int(TypeId::I64, 32);
        let p1 = fb.ptr_offset(ps[0], c16);
        let p2 = fb.ptr_offset(ps[0], c32);
        let r0 = fb.load(ps[0], TypeId::V128_I32, 4);
        let r1 = fb.load(p1, TypeId::V128_I32, 4);
        let r2 = fb.load(p2, TypeId::V128_I32, 4);
        // Field 0 = [m0, m3, m6, m9], Field 1 = [m1, m4, m7, m10]
        let t01 = fb.vec_shuffle(r0, r1, &[0, 3, 6, 4]);
        let f0 = fb.vec_shuffle(t01, r2, &[0, 1, 2, 5]);
        let u01 = fb.vec_shuffle(r0, r1, &[1, 4, 7, 5]);
        let f1 = fb.vec_shuffle(u01, r2, &[0, 1, 2, 6]);
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, f0, f1);
        fb.ret(&[sum]);
    });
    let ld3_mask = encode(&A64Inst::VecLdStStruct { load: true, arr: VArr::S4, rt: PhysVReg::new(0), n: 3, rn: Gpr::new(0), post: None }) & 0xFFFF_FC00;
    assert!(ws_ld3.iter().any(|&w| (w & 0xFFFF_FC00) == ld3_mask), "expected ld3.4s: {ws_ld3:#x?}");
}

#[test]
fn scalar_overhaul_mneg_shifted_bic_sbfx_ldpsw_and_minsize_hooks() {
    use crate::enc::{AddSubOp, BitfieldOp, DataProc2Op, DataProc3Op, Gpr, LogicOp, PairMode, PairOp, Shift, Size};

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let compile_opt = |opt: OptLevel, params: Vec<TypeId>, rets: Vec<TypeId>, build: &dyn Fn(&mut FunctionBuilder<'_>, &[wz_ir::ValueId])| -> Vec<u32> {
        let mut m = Module::new(target);
        let fid = m.define_function(
            "s",
            Signature::new(params, rets, CallingConv::Aapcs64),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let b0 = f.create_block();
            let ps = f.params.clone();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(b0);
            build(&mut fb, &ps);
        }
        wz_ir::verify_module(&m).expect("IR must verify");
        let ctx = ModuleCtx {
            func_syms: &[SymRef(0)],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = crate::compile_module_with_opt(&m, &ctx, opt).expect("compile");
        compiled.functions[0].bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
    };

    // 1. `Neg(Mul(a, b))` and `Sub(0, Mul(a, b))` -> `mneg` (`msub rd, rn, rm, xzr`)
    let mneg_mask = encode(&A64Inst::mneg(Size::X, Gpr::new(0), Gpr::new(0), Gpr::new(0))) & 0xFFE0_FC00;
    let ws_mneg1 = compile_opt(OptLevel::Default, vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], &|fb, ps| {
        let m = fb.binop(Opcode::Mul, InstFlags::NONE, ps[0], ps[1]);
        let r = fb.unop(Opcode::Neg, InstFlags::NONE, m);
        fb.ret(&[r]);
    });
    assert!(ws_mneg1.iter().any(|&w| (w & 0xFFE0_FC00) == mneg_mask), "expected mneg for Neg(Mul): {ws_mneg1:#x?}");

    let ws_mneg2 = compile_opt(OptLevel::Default, vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], &|fb, ps| {
        let z = fb.const_int(TypeId::I64, 0);
        let m = fb.binop(Opcode::Mul, InstFlags::NONE, ps[0], ps[1]);
        let r = fb.binop(Opcode::Sub, InstFlags::NONE, z, m);
        fb.ret(&[r]);
    });
    assert!(ws_mneg2.iter().any(|&w| (w & 0xFFE0_FC00) == mneg_mask), "expected mneg for Sub(0, Mul): {ws_mneg2:#x?}");

    // 2. `Neg(Shl(x, 3))` -> `sub xD, xzr, x0, lsl #3`
    let neg_sh_mask = encode(&A64Inst::AddSubShifted {
        op: AddSubOp::Sub,
        size: Size::X,
        rd: Gpr::new(0),
        rn: Gpr::ZR,
        rm: Gpr::new(0),
        shift: Shift::Lsl,
        amount: 3,
    }) & 0xFFE0_FFE0;
    let ws_negsh = compile_opt(OptLevel::Default, vec![TypeId::I64], vec![TypeId::I64], &|fb, ps| {
        let k3 = fb.const_int(TypeId::I64, 3);
        let sh = fb.binop(Opcode::Shl, InstFlags::NONE, ps[0], k3);
        let r = fb.unop(Opcode::Neg, InstFlags::NONE, sh);
        fb.ret(&[r]);
    });
    assert!(ws_negsh.iter().any(|&w| (w & 0xFFE0_FFE0) == neg_sh_mask), "expected sub zr, rm, lsl #3");

    // 3. Shifted `bic`: `And(x, Not(Shl(y, 5)))` fuses, while `And(x, Shl(Not(y), 5))` must NOT fuse to shifted bic.
    let bic_sh_mask = encode(&A64Inst::LogicalShifted {
        op: LogicOp::Bic,
        size: Size::X,
        rd: Gpr::new(0),
        rn: Gpr::new(0),
        rm: Gpr::new(0),
        shift: Shift::Lsl,
        amount: 5,
    }) & 0xFFE0_FC00;
    let ws_bic = compile_opt(OptLevel::Default, vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], &|fb, ps| {
        let k5 = fb.const_int(TypeId::I64, 5);
        let sh = fb.binop(Opcode::Shl, InstFlags::NONE, ps[1], k5);
        let nt = fb.unop(Opcode::Not, InstFlags::NONE, sh);
        let r = fb.binop(Opcode::And, InstFlags::NONE, ps[0], nt);
        fb.ret(&[r]);
    });
    assert!(ws_bic.iter().any(|&w| (w & 0xFFE0_FC00) == bic_sh_mask), "expected bic x, x, lsl #5");

    let ws_no_bic = compile_opt(OptLevel::Default, vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], &|fb, ps| {
        let k5 = fb.const_int(TypeId::I64, 5);
        let nt = fb.unop(Opcode::Not, InstFlags::NONE, ps[1]);
        let sh = fb.binop(Opcode::Shl, InstFlags::NONE, nt, k5);
        let r = fb.binop(Opcode::And, InstFlags::NONE, ps[0], sh);
        fb.ret(&[r]);
    });
    assert!(!ws_no_bic.iter().any(|&w| (w & 0xFFE0_FC00) == bic_sh_mask), "Shift(Not(y), 5) must NOT fuse to bic lsl #5");

    // 4. Narrow `SExt(AShr(x: i16, 4)) -> i64` -> `sbfx xD, x0, #4, #12`
    let sbfx_mask = encode(&A64Inst::Bitfield {
        op: BitfieldOp::Sbfm,
        size: Size::X,
        rd: Gpr::new(0),
        rn: Gpr::new(0),
        immr: 4,
        imms: 15,
    }) & 0xFFFF_FC00;
    let ws_sbfx = compile_opt(OptLevel::Default, vec![TypeId::I16], vec![TypeId::I64], &|fb, ps| {
        let k4 = fb.const_int(TypeId::I16, 4);
        let sh = fb.binop(Opcode::AShr, InstFlags::NONE, ps[0], k4);
        let r = fb.cast(Opcode::SExt, sh, TypeId::I64);
        fb.ret(&[r]);
    });
    assert!(ws_sbfx.iter().any(|&w| (w & 0xFFFF_FC00) == sbfx_mask), "expected sbfx x, x, #4, #12: {ws_sbfx:#x?}");

    // 5. Post-emit `ldrsw` + `ldrsw` -> `ldpsw` pairing via Assembler peephole!
    {
        use crate::enc::{AddrMode, Assembler, LdStOp};
        let mut a = Assembler::new();
        a.emit(A64Inst::ldst(LdStOp::Ldrsw, Gpr::new(0), Gpr::new(2), AddrMode::Scaled(0)));
        a.emit(A64Inst::ldst(LdStOp::Ldrsw, Gpr::new(1), Gpr::new(2), AddrMode::Scaled(4)));
        a.emit(A64Inst::ret());
        a.peephole_zext_and_pair_ldst(0);
        let out = a.finish().expect("asm finish");
        let ws_ldpsw: Vec<u32> = out.code.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let want_ldpsw = encode(&A64Inst::LoadStorePair {
            op: PairOp::Ldpsw,
            rt: Gpr::new(0),
            rt2: Gpr::new(1),
            rn: Gpr::new(2),
            mode: PairMode::Offset,
            offset: 0,
        });
        assert_eq!(ws_ldpsw[0], want_ldpsw, "expected ldrsw+ldrsw to pair into ldpsw: {ws_ldpsw:#x?}");
        // Also verify `ldpsw` followed by `mov w0, w0` is NOT elided (`writes_zero_ext_32` stays false!).
        let mut a2 = Assembler::new();
        a2.emit(A64Inst::ldst(LdStOp::Ldrsw, Gpr::new(0), Gpr::new(2), AddrMode::Scaled(0)));
        a2.emit(A64Inst::ldst(LdStOp::Ldrsw, Gpr::new(1), Gpr::new(2), AddrMode::Scaled(4)));
        a2.emit(A64Inst::mov(Size::W, Gpr::new(0), Gpr::new(0)));
        a2.emit(A64Inst::ret());
        a2.peephole_zext_and_pair_ldst(0);
        let out2 = a2.finish().expect("asm finish");
        let ws2: Vec<u32> = out2.code.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        assert_eq!(
            ws2[1],
            encode(&A64Inst::mov(Size::W, Gpr::new(0), Gpr::new(0))),
            "ldpsw sign-extends so trailing mov w0, w0 must NOT be elided"
        );
    }

    // 6. `-Oz` (`MinSize`) skips magic udiv expansion (emits `udiv` instead of `umull`).
    let udiv_mask = encode(&A64Inst::DataProc2 {
        op: DataProc2Op::Udiv,
        size: Size::W,
        rd: Gpr::new(0),
        rn: Gpr::new(0),
        rm: Gpr::new(0),
    }) & 0xFFE0_FC00;
    let umull_mask = encode(&A64Inst::DataProc3 {
        op: DataProc3Op::Umaddl,
        size: Size::X,
        rd: Gpr::new(0),
        rn: Gpr::new(0),
        rm: Gpr::new(0),
        ra: Gpr::ZR,
    }) & 0xFFE0_FC00;
    let ws_oz = compile_opt(OptLevel::MinSize, vec![TypeId::I32], vec![TypeId::I32], &|fb, ps| {
        let k7 = fb.const_int(TypeId::I32, 7);
        let r = fb.binop(Opcode::UDiv, InstFlags::NONE, ps[0], k7);
        fb.ret(&[r]);
    });
    assert!(ws_oz.iter().any(|&w| (w & 0xFFE0_FC00) == udiv_mask), "expected udiv under -Oz");
    assert!(!ws_oz.iter().any(|&w| (w & 0xFFE0_FC00) == umull_mask), "must skip magic umull under -Oz");
}

#[test]
fn ld1r_and_ld3_over_const_ptr_offset_keep_base_materialized() {
    use wz_ir::{CallingConv, FunctionBuilder, InstFlags, Module, Opcode, Signature, TypeId};
    use wz_target::{OptLevel, TargetSpec};
    use crate::enc::{A64Inst, Gpr, SymRef, VArr, VReg as PhysVReg, encode};
    use crate::{ModuleCtx, compile_module};

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let sig = Signature::new(
        vec![TypeId::PTR, TypeId::PTR, TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Aapcs64,
    );
    let fid = m.define_function("ld1r_const_ptr_offset", sig, None);
    {
        let f = m.defined_func_mut(fid).unwrap();
        f.meta.opt_level = wz_ir::OptLevel::Aggressive;
        let b0 = f.create_block();
        let b1 = f.create_block();
        let b2 = f.create_block();
        let (p_in, p_out, cond) = (f.params[0], f.params[1], f.params[2]);
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(b0);
        // Constant-offset `PtrOffset` used by both a scalar load in `b0` and a
        // `VecSplat(Load(ptr))` in `b1`: `fuse_folded_addr_ops` must keep `p72`
        // materialized so `ld1r [rn]` never drops back to an undefined vreg.
        let c72 = fb.const_int(TypeId::I64, 72);
        let p72 = fb.ptr_offset(p_in, c72);
        let x0 = fb.load(p72, TypeId::I64, 8);
        fb.branch(cond, b1, b2);

        fb.switch_to_block(b1);
        let x1 = fb.load(p72, TypeId::I64, 8);
        let v = fb.vec_splat(x1, TypeId::V128_I64);
        fb.store(p_out, v, 8);
        fb.ret(&[x0]);

        fb.switch_to_block(b2);
        fb.ret(&[x0]);
    }

    let sig3 = Signature::new(vec![TypeId::PTR], vec![TypeId::V128_I32], CallingConv::Aapcs64);
    let fid3 = m.define_function("ld3_const_ptr_offset", sig3, None);
    {
        let f = m.defined_func_mut(fid3).unwrap();
        f.meta.opt_level = wz_ir::OptLevel::Aggressive;
        let bb = f.create_block();
        let p0 = f.params[0];
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(bb);
        let c64 = fb.const_int(TypeId::I64, 64);
        let base = fb.ptr_offset(p0, c64);
        let c16 = fb.const_int(TypeId::I64, 16);
        let c32 = fb.const_int(TypeId::I64, 32);
        let p1 = fb.ptr_offset(base, c16);
        let p2 = fb.ptr_offset(base, c32);
        let l0 = fb.load(base, TypeId::V128_I32, 16);
        let l1 = fb.load(p1, TypeId::V128_I32, 16);
        let l2 = fb.load(p2, TypeId::V128_I32, 16);
        let ab = fb.vec_shuffle(l0, l1, &[0, 3, 6, 7]);
        let r0 = fb.vec_shuffle(ab, l2, &[0, 1, 2, 5]);
        let cd = fb.vec_shuffle(l0, l1, &[1, 4, 7, 6]);
        let r1 = fb.vec_shuffle(cd, l2, &[0, 1, 2, 6]);
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, r0, r1);
        fb.ret(&[sum]);
    }

    let syms = [SymRef(0), SymRef(1)];
    let ctx = ModuleCtx {
        func_syms: &syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 2,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let compiled = compile_module(&m, &ctx).expect("ld1r/ld3 over const PtrOffset must pass regalloc verification");
    let ws0: Vec<u32> = compiled.functions[0]
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let ld1r_mask = encode(&A64Inst::VecLd1r {
        arr: VArr::D2,
        rt: PhysVReg::new(0),
        rn: Gpr::new(0),
        post: None,
    }) & 0xFFFF_FC00;
    assert!(
        ws0.iter().any(|&w| (w & 0xFFFF_FC00) == ld1r_mask),
        "expected ld1r.2d in ld1r_const_ptr_offset (opt={:?})",
        OptLevel::Aggressive
    );
}

#[test]
fn pairwise_f64_add_requires_matching_shuffle_inputs() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let v = TypeId::V128_F64;
    for swapped in [false, true] {
        let mut m = Module::new(target);
        let fid = m.define_function(
            "sum_pairs",
            Signature::new(vec![v, v], vec![v], CallingConv::Aapcs64),
            Some(FunctionMeta::new(target.features)),
        );
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (a, b) = (f.params[0], f.params[1]);
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(bb);
        let left = fb.vec_shuffle(a, b, &[0, 2]);
        let right = if swapped {
            fb.vec_shuffle(b, a, &[1, 3])
        } else {
            fb.vec_shuffle(a, b, &[1, 3])
        };
        let sum = fb.binop(Opcode::FAdd, InstFlags::NONE, left, right);
        fb.ret(&[sum]);
        let words = compile_words(&m);
        assert_eq!(
            words
                .iter()
                .filter(|&&w| w & 0xffe0_fc00 == 0x6e60_d400)
                .count(),
            usize::from(!swapped),
            "{words:x?}"
        );
    }
}

#[test]
fn repeated_float_selects_share_the_comparison_flags() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let v = TypeId::F64;
    let mut m = Module::new(target);
    let fid = m.define_function(
        "pair_select",
        Signature::new(vec![v, v], vec![v], CallingConv::Aapcs64),
        Some(FunctionMeta::new(target.features)),
    );
    let f = m.defined_func_mut(fid).unwrap();
    let bb = f.create_block();
    let (a, b) = (f.params[0], f.params[1]);
    let mut fb = FunctionBuilder::new(f);
    fb.switch_to_block(bb);
    let cmp = fb.fcmp(wz_ir::FCmpPred::Olt, a, b);
    let lo = fb.select(cmp, a, b);
    let hi = fb.select(cmp, b, a);
    let diff = fb.binop(Opcode::FSub, InstFlags::NONE, hi, lo);
    fb.ret(&[diff]);
    let words = compile_words(&m);
    // Two FCSELs, no TST of a materialized boolean between FCMP and FCSEL.
    assert_eq!(
        words
            .iter()
            .filter(|&&w| w & 0xffe0_0c00 == 0x1e60_0c00)
            .count(),
        2,
        "{words:x?}"
    );
    assert!(
        !words.iter().any(|&w| w & 0xffff_fc1f == 0x7200_001f),
        "{words:x?}"
    );
}

#[test]
fn extracting_the_low_float_lane_needs_no_simd_copy() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let fid = m.define_function(
        "sum_lanes",
        Signature::new(
            vec![TypeId::V128_F64],
            vec![TypeId::F64],
            CallingConv::Aapcs64,
        ),
        Some(FunctionMeta::new(target.features)),
    );
    let f = m.defined_func_mut(fid).unwrap();
    let bb = f.create_block();
    let v = f.params[0];
    let mut fb = FunctionBuilder::new(f);
    fb.switch_to_block(bb);
    let lo = fb.vec_extract_lane(v, 0);
    let hi = fb.vec_extract_lane(v, 1);
    let sum = fb.binop(Opcode::FAdd, InstFlags::NONE, lo, hi);
    fb.ret(&[sum]);
    let words = compile_words(&m);
    // The scalar add must read the low half of the incoming vector.
    assert!(
        words.iter().any(|&w| w & 0xffe0_ffe0 == 0x1e60_2800),
        "{words:x?}"
    );
    assert!(
        !words.iter().any(|&w| w & 0xffe0_ffe0 == 0x4ea0_1c00),
        "{words:x?}"
    );
}

#[test]
fn paired_saturated_casts_keep_both_conversions_and_lane_order() {
    use crate::enc::VecUnOp;
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let v = TypeId::V128_F64;
    for signed in [true, false] {
        let (to_int, to_fp, fp_op, int_op) = if signed {
            (
                Opcode::FPToSISat,
                Opcode::SIToFP,
                VecUnOp::Fcvtzs,
                VecUnOp::Scvtf,
            )
        } else {
            (
                Opcode::FPToUISat,
                Opcode::UIToFP,
                VecUnOp::Fcvtzu,
                VecUnOp::Ucvtf,
            )
        };
        for ordered in [true, false] {
            let mut m = Module::new(target);
            let id = m.define_function(
                "cast_pair",
                Signature::new(vec![v], vec![v], CallingConv::Aapcs64),
                Some(FunctionMeta::new(target.features)),
            );
            let f = m.defined_func_mut(id).unwrap();
            let bb = f.create_block();
            let arg = f.params[0];
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(bb);
            let [lo, hi] = [0, 1].map(|lane| {
                let d = b.vec_extract_lane(arg, lane);
                let i = b.cast(to_int, d, TypeId::I64);
                b.cast(to_fp, i, TypeId::F64)
            });
            let (a, c) = if ordered { (lo, hi) } else { (hi, lo) };
            let dup = b.vec_splat(a, v);
            let out = b.vec_insert_lane(dup, 1, c);
            b.ret(&[out]);
            let words = compile_words(&m);
            for op in [fp_op, int_op] {
                let want = encode(&A64Inst::vec_un(
                    op,
                    VArr::D2,
                    PhysVReg::new(0),
                    PhysVReg::new(0),
                ));
                assert_eq!(
                    words.iter().filter(|&&x| x & !1023 == want).count(),
                    usize::from(ordered)
                );
            }
        }
    }
}
