use super::*;

#[test]
fn g1_legacy_rex_and_byte_register_rule() {
    // mov dil, sil -> 40 88 F7
    let mut e = Encoder::new();
    e.mov_rr(GprSize::B8, Gpr::Rdi, Gpr::Rsi).unwrap();
    assert_eq!(e.bytes(), &[0x40, 0x88, 0xF7]);

    // mov spl, bpl -> 40 88 EC
    let mut e = Encoder::new();
    e.mov_rr(GprSize::B8, Gpr::Rsp, Gpr::Rbp).unwrap();
    assert_eq!(e.bytes(), &[0x40, 0x88, 0xEC]);

    // mov al, cl -> 88 C8 (no REX needed!)
    let mut e = Encoder::new();
    e.mov_rr(GprSize::B8, Gpr::Rax, Gpr::Rcx).unwrap();
    assert_eq!(e.bytes(), &[0x88, 0xC8]);

    // mov ah, bh -> 88 FC (ZERO REX!)
    let mut e = Encoder::new();
    e.mov_high_rr(HighByteGpr::Ah, HighByteGpr::Bh);
    assert_eq!(e.bytes(), &[0x88, 0xFC]);

    // mov ah, r8b -> rejected!
    let mut e = Encoder::new();
    assert_eq!(
        e.mov_high_from_low(HighByteGpr::Ah, Gpr::R8),
        Err(EncodeError::InvalidHighByteWithRex)
    );
    // mov ah, sil -> rejected!
    assert_eq!(
        e.mov_high_from_low(HighByteGpr::Ah, Gpr::Rsi),
        Err(EncodeError::InvalidHighByteWithRex)
    );
    // mov ah, al -> 88 C4 (allowed, no REX)
    e.mov_high_from_low(HighByteGpr::Ah, Gpr::Rax).unwrap();
    assert_eq!(e.bytes(), &[0x88, 0xC4]);

    // setcc dil -> 40 0F 94 C7
    let mut e = Encoder::new();
    e.setcc(Cc::E, GprRm::Reg(Gpr::Rdi)).unwrap();
    assert_eq!(e.bytes(), &[0x40, 0x0F, 0x94, 0xC7]);
}

#[test]
fn g1_modrm_sib_and_canonical_rbp_r13_swap() {
    // [rbp + rax*1] -> swapped to [rax + rbp*1] with ZERO disp bytes: 48 8B 04 28
    let mut e = Encoder::new();
    e.mov_rm(
        GprSize::B64,
        Gpr::Rax,
        Mem::base_index(Gpr::Rbp, Gpr::Rax, Scale::S1, 0),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0x48, 0x8B, 0x04, 0x28]);

    // [r13 + r8*1] -> swapped to [r8 + r13*1]: 4B 8B 04 28
    let mut e = Encoder::new();
    e.mov_rm(
        GprSize::B64,
        Gpr::Rax,
        Mem::base_index(Gpr::R13, Gpr::R8, Scale::S1, 0),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0x4B, 0x8B, 0x04, 0x28]);

    // [rbp + rax*2] -> NOT swapped (scale != S1): 48 8B 44 45 00
    let mut e = Encoder::new();
    e.mov_rm(
        GprSize::B64,
        Gpr::Rax,
        Mem::base_index(Gpr::Rbp, Gpr::Rax, Scale::S2, 0),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0x48, 0x8B, 0x44, 0x45, 0x00]);

    // [rbp + rax*1 + 4] -> NOT swapped (disp != 0): 48 8B 44 05 04
    let mut e = Encoder::new();
    e.mov_rm(
        GprSize::B64,
        Gpr::Rax,
        Mem::base_index(Gpr::Rbp, Gpr::Rax, Scale::S1, 4),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0x48, 0x8B, 0x44, 0x05, 0x04]);

    // [rbp + rbp*1] -> NOT swapped (index == Rbp): 48 8B 44 2D 00
    let mut e = Encoder::new();
    e.mov_rm(
        GprSize::B64,
        Gpr::Rax,
        Mem::base_index(Gpr::Rbp, Gpr::Rbp, Scale::S1, 0),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0x48, 0x8B, 0x44, 0x2D, 0x00]);

    // [rbp + rsp*1] -> strictly rejected!
    let mut e = Encoder::new();
    assert_eq!(
        e.mov_rm(
            GprSize::B64,
            Gpr::Rax,
            Mem::base_index(Gpr::Rbp, Gpr::Rsp, Scale::S1, 0),
        ),
        Err(EncodeError::InvalidSibIndexRsp)
    );

    // [rsp + 8] -> 48 8B 44 24 08
    let mut e = Encoder::new();
    e.mov_rm(GprSize::B64, Gpr::Rax, Mem::base(Gpr::Rsp, 8))
        .unwrap();
    assert_eq!(e.bytes(), &[0x48, 0x8B, 0x44, 0x24, 0x08]);

    // [r12] -> 49 8B 04 24
    let mut e = Encoder::new();
    e.mov_rm(GprSize::B64, Gpr::Rax, Mem::base(Gpr::R12, 0))
        .unwrap();
    assert_eq!(e.bytes(), &[0x49, 0x8B, 0x04, 0x24]);

    // [rbx + r12*4] -> R12 IS allowed as SIB index via REX.X=1: 4A 8B 04 A3
    let mut e = Encoder::new();
    e.mov_rm(
        GprSize::B64,
        Gpr::Rax,
        Mem::base_index(Gpr::Rbx, Gpr::R12, Scale::S4, 0),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0x4A, 0x8B, 0x04, 0xA3]);
}

#[test]
fn g1_vex2_vex3_bmi2_and_vzeroupper() {
    // vaddps ymm0, ymm1, ymm2 -> 2-byte VEX2: C5 F4 58 C2
    let mut e = Encoder::new();
    e.vaddps(
        VecWidth::V256,
        VecReg::XMM0,
        VecReg::XMM1,
        VecRm::Reg(VecReg::XMM2),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xF4, 0x58, 0xC2]);

    // vaddps ymm8, ymm1, ymm9 -> 3-byte VEX3: C4 41 74 58 C1
    let mut e = Encoder::new();
    e.vaddps(
        VecWidth::V256,
        VecReg::XMM8,
        VecReg::XMM1,
        VecRm::Reg(VecReg::XMM9),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0x41, 0x74, 0x58, 0xC1]);

    // vpshufb ymm0, ymm1, ymm2 -> C4 E2 75 00 C2
    let mut e = Encoder::new();
    e.vpshufb(
        VecWidth::V256,
        VecReg::XMM0,
        VecReg::XMM1,
        VecRm::Reg(VecReg::XMM2),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x75, 0x00, 0xC2]);

    // vzeroupper -> C5 F8 77
    let mut e = Encoder::new();
    e.vzeroupper();
    assert_eq!(e.bytes(), &[0xC5, 0xF8, 0x77]);

    // BMI2 mulx rax, rbx, rcx -> C4 E2 E3 F6 C1
    let mut e = Encoder::new();
    e.mulx(GprSize::B64, Gpr::Rax, Gpr::Rbx, GprRm::Reg(Gpr::Rcx))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE2, 0xE3, 0xF6, 0xC1]);

    // BMI2 shlx r8, r9, r10 -> C4 42 A9 F7 C1
    let mut e = Encoder::new();
    e.shlx(GprSize::B64, Gpr::R8, GprRm::Reg(Gpr::R9), Gpr::R10)
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0x42, 0xA9, 0xF7, 0xC1]);

    // BMI2 pdep rax, rdx, rsi -> C4 E2 EB F5 C6
    let mut e = Encoder::new();
    e.pdep(GprSize::B64, Gpr::Rax, Gpr::Rdx, GprRm::Reg(Gpr::Rsi))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE2, 0xEB, 0xF5, 0xC6]);
}

#[test]
fn g1_evex_avx512_and_compressed_disp8() {
    // vaddps zmm16 {k1}{z}, zmm17, zmm18 {rn-sae} -> 62 A1 74 91 58 C2
    let mut e = Encoder::new();
    let cfg = EvexConfig::new(VecWidth::V512)
        .with_mask(EvexMask::zero(KReg::K1))
        .with_rounding(EvexRounding::RnSae);
    e.evex_vaddps(cfg, VecReg::new(16), VecReg::new(17), VecRm::Reg(VecReg::new(18)))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xA1, 0x74, 0x91, 0x58, 0xC2]);

    // vpaddd zmm0 {k2}, zmm1, dword ptr [rax + 4]{1to16} -> 62 F1 75 5A FE 40 01
    let mut e = Encoder::new();
    let cfg = EvexConfig::new(VecWidth::V512)
        .with_mask(EvexMask::merge(KReg::K2))
        .with_broadcast();
    e.evex_vpaddd(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Mem(Mem::base(Gpr::Rax, 4)))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0x75, 0x5A, 0xFE, 0x40, 0x01]);

    // vmovdqu32 zmm0, [rax + 64] -> compressed disp8*64: 62 F1 7E 48 6F 40 01
    let mut e = Encoder::new();
    e.evex_vmovdqu32_rm(
        EvexConfig::new(VecWidth::V512),
        VecReg::XMM0,
        VecRm::Mem(Mem::base(Gpr::Rax, 64)),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0x7E, 0x48, 0x6F, 0x40, 0x01]);

    // vmovdqu32 zmm0, [rax + 68] -> uncompressed disp32: 62 F1 7E 48 6F 80 44 00 00 00
    let mut e = Encoder::new();
    e.evex_vmovdqu32_rm(
        EvexConfig::new(VecWidth::V512),
        VecReg::XMM0,
        VecRm::Mem(Mem::base(Gpr::Rax, 68)),
    )
    .unwrap();
    assert_eq!(
        e.bytes(),
        &[0x62, 0xF1, 0x7E, 0x48, 0x6F, 0x80, 0x44, 0x00, 0x00, 0x00]
    );

    // vpopcntb zmm2, zmm3 -> 62 F2 7D 48 54 D3
    let mut e = Encoder::new();
    e.evex_vpopcntb(
        EvexConfig::new(VecWidth::V512),
        VecReg::XMM2,
        VecRm::Reg(VecReg::XMM3),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF2, 0x7D, 0x48, 0x54, 0xD3]);

    // vpermi2d zmm16 {k3}{z}, zmm17, zmm18 -> 62 A2 75 C3 76 C2
    let mut e = Encoder::new();
    let cfg = EvexConfig::new(VecWidth::V512).with_mask(EvexMask::zero(KReg::K3));
    e.evex_vpermi2d(
        cfg,
        VecReg::new(16),
        VecReg::new(17),
        VecRm::Reg(VecReg::new(18)),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xA2, 0x75, 0xC3, 0x76, 0xC2]);

    // Reject {z} with k0!
    let mut e = Encoder::new();
    let bad = EvexConfig::new(VecWidth::V512).with_mask(EvexMask::zero(KReg::K0));
    assert_eq!(
        e.evex_vpaddd(bad, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2)),
        Err(EncodeError::EvexZeroingWithoutMask)
    );

    // Reject {z} on memory store!
    let bad_store = EvexConfig::new(VecWidth::V512).with_mask(EvexMask::zero(KReg::K1));
    assert_eq!(
        e.evex_vmovdqu32_mr(bad_store, Mem::base(Gpr::Rax, 0), VecReg::XMM0),
        Err(EncodeError::EvexZeroingOnStore)
    );
}

#[test]
fn g1_opmask_and_canonical_nops() {
    // kandw k1, k2, k3 -> VEX.L1.0F.W0 41 /r -> C5 EC 41 CB
    let mut e = Encoder::new();
    e.kandw(KReg::K1, KReg::K2, KReg::K3);
    assert_eq!(e.bytes(), &[0xC5, 0xEC, 0x41, 0xCB]);

    // kmovq k1, rax -> VEX.L0.F2.0F.W1 92 /r -> C4 E1 FB 92 C8
    let mut e = Encoder::new();
    e.kmovq_kr(KReg::K1, Gpr::Rax);
    assert_eq!(e.bytes(), &[0xC4, 0xE1, 0xFB, 0x92, 0xC8]);

    // Canonical 6-byte NOP: 66 0F 1F 44 00 00
    let mut e = Encoder::new();
    e.nop_len(6);
    assert_eq!(e.bytes(), &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00]);

    // Multi-chunk 14-byte NOP (9 + 5)
    let mut e = Encoder::new();
    e.nop_len(14);
    assert_eq!(e.len(), 14);
}

#[test]
fn wave3_cmpxchg16b_double_shift_int_and_extract_insert_encodings() {
    // lock cmpxchg16b [rdi] -> F0 48 0F C7 0F (reg = /1, rm = rdi = 7 -> ModRM = 0x0F)
    let mut e = Encoder::new();
    e.cmpxchg16b(Mem::base(Gpr::Rdi, 0), true).unwrap();
    assert_eq!(e.bytes(), &[0xF0, 0x48, 0x0F, 0xC7, 0x0F]);

    // lock cmpxchg16b [r8 + 16] -> F0 49 0F C7 48 10
    let mut e = Encoder::new();
    e.cmpxchg16b(Mem::base(Gpr::R8, 16), true).unwrap();
    assert_eq!(e.bytes(), &[0xF0, 0x49, 0x0F, 0xC7, 0x48, 0x10]);

    // shld rax, rdx, cl -> 48 0F A5 D0
    let mut e = Encoder::new();
    e.shld_cl(GprSize::B64, GprRm::Reg(Gpr::Rax), Gpr::Rdx)
        .unwrap();
    assert_eq!(e.bytes(), &[0x48, 0x0F, 0xA5, 0xD0]);

    // shrd rax, rdx, cl -> 48 0F AD D0
    let mut e = Encoder::new();
    e.shrd_cl(GprSize::B64, GprRm::Reg(Gpr::Rax), Gpr::Rdx)
        .unwrap();
    assert_eq!(e.bytes(), &[0x48, 0x0F, 0xAD, 0xD0]);

    // int 0x29 (Windows __fastfail) -> CD 29
    let mut e = Encoder::new();
    e.int_imm(0x29);
    assert_eq!(e.bytes(), &[0xCD, 0x29]);

    // vextractf128 xmm0, ymm1, 1 -> C4 E3 7D 19 C8 01
    let mut e = Encoder::new();
    e.vextractf128(VecRm::Reg(VecReg::XMM0), VecReg::XMM1, 1)
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE3, 0x7D, 0x19, 0xC8, 0x01]);

    // vinsertf128 ymm0, ymm1, xmm2, 1 -> C4 E3 75 18 C2 01
    let mut e = Encoder::new();
    e.vinsertf128(VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2), 1)
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE3, 0x75, 0x18, 0xC2, 0x01]);

    // vextracti32x4 xmm0, zmm1, 2 -> 62 F3 7D 48 39 C8 02
    let mut e = Encoder::new();
    e.evex_vextracti32x4(
        EvexConfig::new(VecWidth::V512),
        VecRm::Reg(VecReg::XMM0),
        VecReg::XMM1,
        2,
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF3, 0x7D, 0x48, 0x39, 0xC8, 0x02]);

    // vinserti32x4 zmm0, zmm1, xmm2, 3 -> 62 F3 75 48 38 C2 03
    let mut e = Encoder::new();
    e.evex_vinserti32x4(
        EvexConfig::new(VecWidth::V512),
        VecReg::XMM0,
        VecReg::XMM1,
        VecRm::Reg(VecReg::XMM2),
        3,
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF3, 0x75, 0x48, 0x38, 0xC2, 0x03]);
}

#[test]
fn wave3_vex_saturating_shifts_muludq_and_minmax_encodings() {
    // vpaddsb ymm0, ymm1, ymm2 -> C5 F5 EC C2
    let mut e = Encoder::new();
    e.vpaddsb(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xF5, 0xEC, 0xC2]);

    // vpsubusw ymm0, ymm1, ymm2 -> C5 F5 D9 C2
    let mut e = Encoder::new();
    e.vpsubusw(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xF5, 0xD9, 0xC2]);

    // vpsllvd ymm0, ymm1, ymm2 -> C4 E2 75 47 C2
    let mut e = Encoder::new();
    e.vpsllvd(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x75, 0x47, 0xC2]);

    // vpsrlvq ymm0, ymm1, ymm2 -> C4 E2 F5 45 C2
    let mut e = Encoder::new();
    e.vpsrlvq(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE2, 0xF5, 0x45, 0xC2]);

    // vpsravd ymm0, ymm1, ymm2 -> C4 E2 75 46 C2
    let mut e = Encoder::new();
    e.vpsravd(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x75, 0x46, 0xC2]);

    // vpslld ymm0, ymm1, 4 -> C5 FD 72 F1 04
    let mut e = Encoder::new();
    e.vpslld_imm(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, 4)
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xFD, 0x72, 0xF1, 0x04]);

    // vpslld ymm8, ymm9, 4 -> C4 C1 3D 72 F1 04
    let mut e = Encoder::new();
    e.vpslld_imm(VecWidth::V256, VecReg::XMM8, VecReg::XMM9, 4)
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xC1, 0x3D, 0x72, 0xF1, 0x04]);

    // vpsrlw ymm2, ymm3, 1 -> C5 ED 71 D3 01
    let mut e = Encoder::new();
    e.vpsrlw_imm(VecWidth::V256, VecReg::XMM2, VecReg::XMM3, 1)
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xED, 0x71, 0xD3, 0x01]);

    // vpsrad ymm2, ymm3, 3 -> C5 ED 72 E3 03
    let mut e = Encoder::new();
    e.vpsrad_imm(VecWidth::V256, VecReg::XMM2, VecReg::XMM3, 3)
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xED, 0x72, 0xE3, 0x03]);

    // pmuludq xmm0, xmm1 -> 66 0F F4 C1
    let mut e = Encoder::new();
    e.pmuludq(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
    assert_eq!(e.bytes(), &[0x66, 0x0F, 0xF4, 0xC1]);

    // vpmuludq ymm0, ymm1, ymm2 -> C5 F5 F4 C2
    let mut e = Encoder::new();
    e.vpmuludq(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xF5, 0xF4, 0xC2]);

    // vpminsd ymm0, ymm1, ymm2 -> C4 E2 75 39 C2
    let mut e = Encoder::new();
    e.vpminsd(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x75, 0x39, 0xC2]);

    // vpmaxub ymm0, ymm1, ymm2 -> C5 F5 DE C2
    let mut e = Encoder::new();
    e.vpmaxub(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xF5, 0xDE, 0xC2]);
}

#[test]
fn wave3_vex_shuffles_and_fma3_encodings() {
    // vpunpcklbw ymm0, ymm1, ymm2 -> C5 F5 60 C2
    let mut e = Encoder::new();
    e.vpunpcklbw(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xF5, 0x60, 0xC2]);

    // vpunpckhbw ymm0, ymm1, ymm2 -> C5 F5 68 C2
    let mut e = Encoder::new();
    e.vpunpckhbw(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xF5, 0x68, 0xC2]);

    // vpunpckhqdq ymm3, ymm4, ymm5 -> C5 DD 6D DD
    let mut e = Encoder::new();
    e.vpunpckhqdq(VecWidth::V256, VecReg::XMM3, VecReg::XMM4, VecRm::Reg(VecReg::XMM5))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xDD, 0x6D, 0xDD]);

    // vshufpd ymm0, ymm1, ymm2, 0x05 -> C5 F5 C6 C2 05
    let mut e = Encoder::new();
    e.vshufpd(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2), 0x05)
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xF5, 0xC6, 0xC2, 0x05]);

    // vshufps ymm0, ymm1, ymm2, 0x4E -> C5 F4 C6 C2 4E
    let mut e = Encoder::new();
    e.vshufps(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2), 0x4E)
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xF4, 0xC6, 0xC2, 0x4E]);

    // vpshuflw ymm0, ymm1, 0x1B -> C5 FF 70 C1 1B
    let mut e = Encoder::new();
    e.vpshuflw(VecWidth::V256, VecReg::XMM0, VecRm::Reg(VecReg::XMM1), 0x1B)
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xFF, 0x70, 0xC1, 0x1B]);

    // vpshufhw ymm0, ymm1, 0x1B -> C5 FE 70 C1 1B
    let mut e = Encoder::new();
    e.vpshufhw(VecWidth::V256, VecReg::XMM0, VecRm::Reg(VecReg::XMM1), 0x1B)
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xFE, 0x70, 0xC1, 0x1B]);

    // vmovddup ymm0, ymm1 -> C5 FF 12 C1
    let mut e = Encoder::new();
    e.vmovddup(VecWidth::V256, VecReg::XMM0, VecRm::Reg(VecReg::XMM1))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xFF, 0x12, 0xC1]);

    // vmovsldup ymm0, ymm1 -> C5 FE 12 C1
    let mut e = Encoder::new();
    e.vmovsldup(VecWidth::V256, VecReg::XMM0, VecRm::Reg(VecReg::XMM1))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xFE, 0x12, 0xC1]);

    // vmovshdup ymm0, ymm1 -> C5 FE 16 C1
    let mut e = Encoder::new();
    e.vmovshdup(VecWidth::V256, VecReg::XMM0, VecRm::Reg(VecReg::XMM1))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xFE, 0x16, 0xC1]);

    // vpblendw ymm0, ymm1, ymm2, 0xAA -> C4 E3 75 0E C2 AA
    let mut e = Encoder::new();
    e.vpblendw(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2), 0xAA)
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE3, 0x75, 0x0E, 0xC2, 0xAA]);

    // vfmadd213sd xmm0, xmm1, xmm2 -> C4 E2 F1 A9 C2
    let mut e = Encoder::new();
    e.vfmadd213sd(VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE2, 0xF1, 0xA9, 0xC2]);

    // vfmadd132ss xmm0, xmm1, xmm2 -> C4 E2 71 99 C2
    let mut e = Encoder::new();
    e.vfmadd132ss(VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x71, 0x99, 0xC2]);

    // vfmadd231sd xmm8, xmm9, xmm10 -> C4 42 B1 B9 C2
    let mut e = Encoder::new();
    e.vfmadd231sd(VecReg::XMM8, VecReg::XMM9, VecRm::Reg(VecReg::XMM10))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0x42, 0xB1, 0xB9, 0xC2]);

    // vfmsub213pd ymm0, ymm1, ymm2 -> C4 E2 F5 AA C2
    let mut e = Encoder::new();
    e.vfmsub213pd(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE2, 0xF5, 0xAA, 0xC2]);

    // vfnmadd213sd xmm0, xmm1, xmm2 -> C4 E2 F1 AD C2
    let mut e = Encoder::new();
    e.vfnmadd213sd(VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE2, 0xF1, 0xAD, 0xC2]);

    // vfnmsub231ss xmm0, xmm1, xmm2 -> C4 E2 71 BF C2
    let mut e = Encoder::new();
    e.vfnmsub231ss(VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x71, 0xBF, 0xC2]);
}

#[test]
fn pmulhuw_sha256_and_evex_v512_encodings_match_sdm() {
    // pmulhuw xmm0, xmm1 -> 66 0F E4 C1
    let mut e = Encoder::new();
    e.pmulhuw(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
    assert_eq!(e.bytes(), &[0x66, 0x0F, 0xE4, 0xC1]);

    // pmulhw xmm0, xmm1 -> 66 0F E5 C1
    let mut e = Encoder::new();
    e.pmulhw(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
    assert_eq!(e.bytes(), &[0x66, 0x0F, 0xE5, 0xC1]);

    // vpmulhuw ymm0, ymm1, ymm2 -> C5 F5 E4 C2
    let mut e = Encoder::new();
    e.vpmulhuw(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xF5, 0xE4, 0xC2]);

    // vpmulhw ymm0, ymm1, ymm2 -> C5 F5 E5 C2
    let mut e = Encoder::new();
    e.vpmulhw(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xF5, 0xE5, 0xC2]);

    // sha256msg1 xmm0, xmm1 -> 0F 38 CC C1
    let mut e = Encoder::new();
    e.sha256msg1(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
    assert_eq!(e.bytes(), &[0x0F, 0x38, 0xCC, 0xC1]);

    // sha256msg2 xmm0, xmm1 -> 0F 38 CD C1
    let mut e = Encoder::new();
    e.sha256msg2(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
    assert_eq!(e.bytes(), &[0x0F, 0x38, 0xCD, 0xC1]);

    // sha256rnds2 xmm1, xmm2, <xmm0> -> 0F 38 CB CA
    let mut e = Encoder::new();
    e.sha256rnds2(VecReg::XMM1, VecRm::Reg(VecReg::XMM2)).unwrap();
    assert_eq!(e.bytes(), &[0x0F, 0x38, 0xCB, 0xCA]);

    let cfg = EvexConfig::new(VecWidth::V512);

    // vpxord zmm0, zmm1, zmm2 -> 62 F1 75 48 EF C2
    let mut e = Encoder::new();
    e.evex_vpxord(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0x75, 0x48, 0xEF, 0xC2]);

    // vpxorq zmm16, zmm17, zmm18 -> 62 A1 F5 40 EF C2
    let mut e = Encoder::new();
    e.evex_vpxorq(cfg, VecReg::new(16), VecReg::new(17), VecRm::Reg(VecReg::new(18)))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xA1, 0xF5, 0x40, 0xEF, 0xC2]);

    // vpandd zmm0, zmm1, zmm2 -> 62 F1 75 48 DB C2
    let mut e = Encoder::new();
    e.evex_vpandd(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0x75, 0x48, 0xDB, 0xC2]);

    // vpord zmm0, zmm1, zmm2 -> 62 F1 75 48 EB C2
    let mut e = Encoder::new();
    e.evex_vpord(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0x75, 0x48, 0xEB, 0xC2]);

    // vpandnd zmm0, zmm1, zmm2 -> 62 F1 75 48 DF C2
    let mut e = Encoder::new();
    e.evex_vpandnd(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0x75, 0x48, 0xDF, 0xC2]);

    // vpsubd zmm0, zmm1, zmm2 -> 62 F1 75 48 FA C2
    let mut e = Encoder::new();
    e.evex_vpsubd(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0x75, 0x48, 0xFA, 0xC2]);

    // vpsubq zmm0, zmm1, zmm2 -> 62 F1 F5 48 FB C2
    let mut e = Encoder::new();
    e.evex_vpsubq(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0xF5, 0x48, 0xFB, 0xC2]);

    // vpmulld / vpmullq / vpmuludq
    let mut e = Encoder::new();
    e.evex_vpmulld(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF2, 0x75, 0x48, 0x40, 0xC2]);
    let mut e = Encoder::new();
    e.evex_vpmullq(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF2, 0xF5, 0x48, 0x40, 0xC2]);
    let mut e = Encoder::new();
    e.evex_vpmuludq(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0xF5, 0x48, 0xF4, 0xC2]);

    // vpsllvd / vpsrlvq / vpsravq / vpsraq imm / vpsllq zmm16, zmm17, 5
    let mut e = Encoder::new();
    e.evex_vpsllvd(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF2, 0x75, 0x48, 0x47, 0xC2]);
    let mut e = Encoder::new();
    e.evex_vpsrlvq(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF2, 0xF5, 0x48, 0x45, 0xC2]);
    let mut e = Encoder::new();
    e.evex_vpsravq(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF2, 0xF5, 0x48, 0x46, 0xC2]);
    let mut e = Encoder::new();
    e.evex_vpsraq_imm(cfg, VecReg::XMM0, VecRm::Reg(VecReg::XMM1), 3)
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0xFD, 0x48, 0x72, 0xE1, 0x03]);
    let mut e = Encoder::new();
    e.evex_vpsllq_imm(cfg, VecReg::new(16), VecRm::Reg(VecReg::new(17)), 5)
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xB1, 0xFD, 0x40, 0x73, 0xF1, 0x05]);

    // vsubps / vmulpd / vdivps / vsqrtpd / vfmadd213ps / vfmadd213pd
    let mut e = Encoder::new();
    e.evex_vsubps(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0x74, 0x48, 0x5C, 0xC2]);
    let mut e = Encoder::new();
    e.evex_vmulpd(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0xF5, 0x48, 0x59, 0xC2]);
    let mut e = Encoder::new();
    e.evex_vdivps(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0x74, 0x48, 0x5E, 0xC2]);
    let mut e = Encoder::new();
    e.evex_vsqrtpd(cfg, VecReg::XMM0, VecRm::Reg(VecReg::XMM1))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0xFD, 0x48, 0x51, 0xC1]);
    let mut e = Encoder::new();
    e.evex_vfmadd213ps(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF2, 0x75, 0x48, 0xA8, 0xC2]);
    let mut e = Encoder::new();
    e.evex_vfmadd213pd(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF2, 0xF5, 0x48, 0xA8, 0xC2]);

    // broadcasts & ternlogq & compares
    let mut e = Encoder::new();
    e.evex_vpbroadcastq(cfg, VecReg::XMM0, VecRm::Reg(VecReg::XMM1))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF2, 0xFD, 0x48, 0x59, 0xC1]);
    let mut e = Encoder::new();
    e.evex_vpbroadcastq_gpr(cfg, VecReg::XMM0, Gpr::Rax).unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF2, 0xFD, 0x48, 0x7C, 0xC0]);
    let mut e = Encoder::new();
    e.evex_vpbroadcastb_gpr(cfg, VecReg::XMM0, Gpr::Rax).unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF2, 0x7D, 0x48, 0x7A, 0xC0]);
    let mut e = Encoder::new();
    e.evex_vpbroadcastw_gpr(cfg, VecReg::XMM0, Gpr::Rax).unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF2, 0x7D, 0x48, 0x7B, 0xC0]);
    let mut e = Encoder::new();
    e.evex_vpternlogq(
        cfg.with_mask(EvexMask::zero(KReg::K1)),
        VecReg::XMM0,
        VecReg::XMM0,
        VecRm::Reg(VecReg::XMM0),
        0xFF,
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF3, 0xFD, 0xC9, 0x25, 0xC0, 0xFF]);
    let mut e = Encoder::new();
    e.evex_vpcmpd(cfg, KReg::K1, VecReg::XMM1, VecRm::Reg(VecReg::XMM2), 0)
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF3, 0x75, 0x48, 0x1F, 0xCA, 0x00]);
    let mut e = Encoder::new();
    e.evex_vpcmpuq(cfg, KReg::K1, VecReg::XMM1, VecRm::Reg(VecReg::XMM2), 1)
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF3, 0xF5, 0x48, 0x1E, 0xCA, 0x01]);
    let mut e = Encoder::new();
    e.evex_vcmpps(cfg, KReg::K1, VecReg::XMM1, VecRm::Reg(VecReg::XMM2), 0)
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0x74, 0x48, 0xC2, 0xCA, 0x00]);
    let mut e = Encoder::new();
    e.evex_vcmppd(cfg, KReg::K1, VecReg::XMM1, VecRm::Reg(VecReg::XMM2), 1)
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0xF5, 0x48, 0xC2, 0xCA, 0x01]);

    // SHA-1 (SHA-NI), PCLMULQDQ / VPCLMULQDQ (128/256/512), SSSE3/AVX2 pack & madd
    let mut e = Encoder::new();
    e.sha1nexte(VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::Rdx, 0))).unwrap();
    assert_eq!(e.bytes(), &[0x0F, 0x38, 0xC8, 0x02]);
    let mut e = Encoder::new();
    e.sha1msg1(VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::Rdx, 0))).unwrap();
    assert_eq!(e.bytes(), &[0x0F, 0x38, 0xC9, 0x02]);
    let mut e = Encoder::new();
    e.sha1msg2(VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::Rdx, 0))).unwrap();
    assert_eq!(e.bytes(), &[0x0F, 0x38, 0xCA, 0x02]);
    let mut e = Encoder::new();
    e.sha1rnds4(VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::Rdx, 0)), 2).unwrap();
    assert_eq!(e.bytes(), &[0x0F, 0x3A, 0xCC, 0x02, 0x02]);
    let mut e = Encoder::new();
    e.pclmulqdq(VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::Rdx, 0)), 0x11).unwrap();
    assert_eq!(e.bytes(), &[0x66, 0x0F, 0x3A, 0x44, 0x02, 0x11]);
    let mut e = Encoder::new();
    e.vpclmulqdq(VecWidth::V256, VecReg::XMM0, VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::R8, 0)), 0x10)
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xC3, 0x7D, 0x44, 0x00, 0x10]);
    let mut e = Encoder::new();
    e.vpclmulqdq(VecWidth::V512, VecReg::XMM0, VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::R8, 0)), 0x01)
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xD3, 0x7D, 0x48, 0x44, 0x00, 0x01]);
    let mut e = Encoder::new();
    e.pmaddubsw(VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::Rdx, 0))).unwrap();
    assert_eq!(e.bytes(), &[0x66, 0x0F, 0x38, 0x04, 0x02]);
    let mut e = Encoder::new();
    e.packuswb(VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::Rdx, 0))).unwrap();
    assert_eq!(e.bytes(), &[0x66, 0x0F, 0x67, 0x02]);
    let mut e = Encoder::new();
    e.vpmaddwd(VecWidth::V256, VecReg::XMM0, VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::R8, 0)))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xC1, 0x7D, 0xF5, 0x00]);
    let mut e = Encoder::new();
    e.vpackuswb(VecWidth::V256, VecReg::XMM0, VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::R8, 0)))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xC1, 0x7D, 0x67, 0x00]);
}

#[test]
fn hle_lock_prefix_cmpxchg_xadd_unary_bitops_fma4_and_vpmovm2_encodings() {
    // xacquire lock cmpxchg [rdi], rsi -> F2 F0 48 0F B1 37
    let mut e = Encoder::new();
    e.cmpxchg_prefixed(
        GprSize::B64,
        GprRm::Mem(Mem::base(Gpr::Rdi, 0)),
        Gpr::Rsi,
        true,
        Some(0xF2),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0xF2, 0xF0, 0x48, 0x0F, 0xB1, 0x37]);

    // xacquire lock cmpxchg [r8], r9 -> F2 F0 4D 0F B1 08
    let mut e = Encoder::new();
    e.cmpxchg_prefixed(
        GprSize::B64,
        GprRm::Mem(Mem::base(Gpr::R8, 0)),
        Gpr::R9,
        true,
        Some(0xF2),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0xF2, 0xF0, 0x4D, 0x0F, 0xB1, 0x08]);

    // xacquire lock cmpxchg byte ptr [rax], sil -> F2 F0 40 0F B0 30
    let mut e = Encoder::new();
    e.cmpxchg_prefixed(
        GprSize::B8,
        GprRm::Mem(Mem::base(Gpr::Rax, 0)),
        Gpr::Rsi,
        true,
        Some(0xF2),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0xF2, 0xF0, 0x40, 0x0F, 0xB0, 0x30]);

    // xacquire lock cmpxchg word ptr [rax], cx -> F2 F0 66 0F B1 08
    let mut e = Encoder::new();
    e.cmpxchg_prefixed(
        GprSize::B16,
        GprRm::Mem(Mem::base(Gpr::Rax, 0)),
        Gpr::Rcx,
        true,
        Some(0xF2),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0xF2, 0xF0, 0x66, 0x0F, 0xB1, 0x08]);

    // xrelease lock xadd [rdi], rsi -> F3 F0 48 0F C1 37
    let mut e = Encoder::new();
    e.xadd_prefixed(
        GprSize::B64,
        GprRm::Mem(Mem::base(Gpr::Rdi, 0)),
        Gpr::Rsi,
        true,
        Some(0xF3),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0xF3, 0xF0, 0x48, 0x0F, 0xC1, 0x37]);

    // xrelease lock xadd byte ptr [r8], r9b -> F3 F0 45 0F C0 08
    let mut e = Encoder::new();
    e.xadd_prefixed(
        GprSize::B8,
        GprRm::Mem(Mem::base(Gpr::R8, 0)),
        Gpr::R9,
        true,
        Some(0xF3),
    )
    .unwrap();
    assert_eq!(e.bytes(), &[0xF3, 0xF0, 0x45, 0x0F, 0xC0, 0x08]);

    // lock not qword ptr [rax] -> F0 48 F7 10
    let mut e = Encoder::new();
    e.not_prefixed(GprSize::B64, GprRm::Mem(Mem::base(Gpr::Rax, 0)), true, None)
        .unwrap();
    assert_eq!(e.bytes(), &[0xF0, 0x48, 0xF7, 0x10]);

    // lock not word ptr [r8] -> F0 66 41 F7 10
    let mut e = Encoder::new();
    e.not_prefixed(GprSize::B16, GprRm::Mem(Mem::base(Gpr::R8, 0)), true, None)
        .unwrap();
    assert_eq!(e.bytes(), &[0xF0, 0x66, 0x41, 0xF7, 0x10]);

    // lock not byte ptr [rax] -> F0 F6 10
    let mut e = Encoder::new();
    e.not_prefixed(GprSize::B8, GprRm::Mem(Mem::base(Gpr::Rax, 0)), true, None)
        .unwrap();
    assert_eq!(e.bytes(), &[0xF0, 0xF6, 0x10]);

    // lock neg dword ptr [rax] -> F0 F7 18
    let mut e = Encoder::new();
    e.neg_prefixed(GprSize::B32, GprRm::Mem(Mem::base(Gpr::Rax, 0)), true, None)
        .unwrap();
    assert_eq!(e.bytes(), &[0xF0, 0xF7, 0x18]);

    // lock inc byte ptr [rax] -> F0 FE 00
    let mut e = Encoder::new();
    e.inc_rm_prefixed(GprSize::B8, GprRm::Mem(Mem::base(Gpr::Rax, 0)), true, None)
        .unwrap();
    assert_eq!(e.bytes(), &[0xF0, 0xFE, 0x00]);

    // lock dec qword ptr [rax] -> F0 48 FF 08
    let mut e = Encoder::new();
    e.dec_rm_prefixed(GprSize::B64, GprRm::Mem(Mem::base(Gpr::Rax, 0)), true, None)
        .unwrap();
    assert_eq!(e.bytes(), &[0xF0, 0x48, 0xFF, 0x08]);

    // lock add qword ptr [rax], rcx -> F0 48 01 08
    let mut e = Encoder::new();
    e.alu_mr_prefixed(AluOp::Add, GprSize::B64, Mem::base(Gpr::Rax, 0), Gpr::Rcx, true, None)
        .unwrap();
    assert_eq!(e.bytes(), &[0xF0, 0x48, 0x01, 0x08]);

    // lock xor dword ptr [rax], 1 -> F0 83 30 01
    let mut e = Encoder::new();
    e.alu_ri_prefixed(AluOp::Xor, GprSize::B32, GprRm::Mem(Mem::base(Gpr::Rax, 0)), 1, true, None)
        .unwrap();
    assert_eq!(e.bytes(), &[0xF0, 0x83, 0x30, 0x01]);

    // lock bts/btr/btc qword ptr [rax], imm8
    let mut e = Encoder::new();
    e.bts_ri_prefixed(GprSize::B64, GprRm::Mem(Mem::base(Gpr::Rax, 0)), 3, true, None)
        .unwrap();
    assert_eq!(e.bytes(), &[0xF0, 0x48, 0x0F, 0xBA, 0x28, 0x03]);
    let mut e = Encoder::new();
    e.btr_ri_prefixed(GprSize::B64, GprRm::Mem(Mem::base(Gpr::Rax, 0)), 4, true, None)
        .unwrap();
    assert_eq!(e.bytes(), &[0xF0, 0x48, 0x0F, 0xBA, 0x30, 0x04]);
    let mut e = Encoder::new();
    e.btc_ri_prefixed(GprSize::B64, GprRm::Mem(Mem::base(Gpr::Rax, 0)), 5, true, None)
        .unwrap();
    assert_eq!(e.bytes(), &[0xF0, 0x48, 0x0F, 0xBA, 0x38, 0x05]);
    let mut e = Encoder::new();
    e.btc_rr_prefixed(GprSize::B64, GprRm::Mem(Mem::base(Gpr::Rax, 0)), Gpr::Rcx, true, None)
        .unwrap();
    assert_eq!(e.bytes(), &[0xF0, 0x48, 0x0F, 0xBB, 0x08]);

    // lock / HLE prefix on register operand must fail closed.
    let mut e = Encoder::new();
    assert_eq!(
        e.not_prefixed(GprSize::B64, GprRm::Reg(Gpr::Rax), true, None),
        Err(EncodeError::LockRequiresMemory)
    );
    assert_eq!(
        e.xchg_rm_prefixed(GprSize::B64, Gpr::Rax, GprRm::Reg(Gpr::Rcx), false, Some(0xF3)),
        Err(EncodeError::LockRequiresMemory)
    );

    // sqrtss xmm0, xmm1 -> F3 0F 51 C1; sqrtsd xmm8, xmm9 -> F2 45 0F 51 C1
    let mut e = Encoder::new();
    e.sqrtss(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
    assert_eq!(e.bytes(), &[0xF3, 0x0F, 0x51, 0xC1]);
    let mut e = Encoder::new();
    e.sqrtsd(VecReg::XMM8, VecRm::Reg(VecReg::XMM9)).unwrap();
    assert_eq!(e.bytes(), &[0xF2, 0x45, 0x0F, 0x51, 0xC1]);

    // vfmadd213ss xmm0, xmm1, xmm2 -> C4 E2 71 A9 C2
    let mut e = Encoder::new();
    e.vfmadd213ss(VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x71, 0xA9, 0xC2]);
    // vfmadd213sd xmm0, xmm1, xmm2 -> C4 E2 F1 A9 C2
    let mut e = Encoder::new();
    e.vfmadd213sd(VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE2, 0xF1, 0xA9, 0xC2]);

    // FMA4: vfmaddss xmm0, xmm0, xmm1, xmm2 -> C4 E3 79 6A C1 20
    let mut e = Encoder::new();
    e.vex_fma4_reg(VecWidth::V128, 0x6A, VecReg::XMM0, VecReg::XMM0, VecReg::XMM1, VecReg::XMM2)
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE3, 0x79, 0x6A, 0xC1, 0x20]);
    // FMA4 high regs: vfmaddsd xmm8, xmm9, xmm10, xmm11 -> C4 43 31 6B C2 B0
    // (~R=0, ~X=1, ~B=0, map=3 -> 0x43; W=0, ~vvvv=0110, L=0, pp=1 -> 0x31; is4=0xB0)
    let mut e = Encoder::new();
    e.vex_fma4_reg(VecWidth::V128, 0x6B, VecReg::XMM8, VecReg::XMM9, VecReg::XMM10, VecReg::XMM11)
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0x43, 0x31, 0x6B, 0xC2, 0xB0]);

    // vpmovm2b zmm1, k7 -> 62 F2 7E 48 28 CF
    let cfg = EvexConfig::new(VecWidth::V512);
    let mut e = Encoder::new();
    e.evex_vpmovm2b(cfg, VecReg::new(1), KReg::K7).unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF2, 0x7E, 0x48, 0x28, 0xCF]);
    // vpmovm2w zmm25, k7 -> 62 62 FE 48 28 CF
    // zmm25: bit4=1 (~R'=0), bit3=1 (~R=0), low3=1 -> P0 = 0x62; W=1 -> P1 = 0xFE; L'L=10 -> P2 = 0x48
    let mut e = Encoder::new();
    e.evex_vpmovm2w(cfg, VecReg::new(25), KReg::K7).unwrap();
    assert_eq!(e.bytes(), &[0x62, 0x62, 0xFE, 0x48, 0x28, 0xCF]);
    // vpmovb2m k1, zmm2 -> 62 F2 7E 48 29 CA
    let mut e = Encoder::new();
    e.evex_vpmovb2m(cfg, KReg::K1, VecReg::new(2)).unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF2, 0x7E, 0x48, 0x29, 0xCA]);
    // vpmovw2m k1, zmm25 -> 62 92 FE 48 29 C9
    let mut e = Encoder::new();
    e.evex_vpmovw2m(cfg, KReg::K1, VecReg::new(25)).unwrap();
    assert_eq!(e.bytes(), &[0x62, 0x92, 0xFE, 0x48, 0x29, 0xC9]);
    // vmovdqu8 zmm1 {k7}, [rdi] -> 62 F1 7F 4F 6F 0F
    let mcfg = cfg.with_mask(EvexMask::merge(KReg::K7));
    let mut e = Encoder::new();
    e.evex_vmovdqu8_rm(mcfg, VecReg::new(1), VecRm::Mem(Mem::base(Gpr::Rdi, 0)))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0x7F, 0x4F, 0x6F, 0x0F]);
    // vmovdqu16 [rdi] {k7}, zmm2 -> 62 F1 FF 4F 7F 17
    let mut e = Encoder::new();
    e.evex_vmovdqu16_mr(mcfg, Mem::base(Gpr::Rdi, 0), VecReg::new(2))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF1, 0xFF, 0x4F, 0x7F, 0x17]);

    // vminps/vmaxps/cvtps2dq/vcvtps2dq/pmulhrsw/vpmulhrsw/cmpps
    let mut e = Encoder::new();
    e.vminps(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xF4, 0x5D, 0xC2]);
    let mut e = Encoder::new();
    e.vmaxps(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xF4, 0x5F, 0xC2]);
    let mut e = Encoder::new();
    e.cvtps2dq(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
    assert_eq!(e.bytes(), &[0x66, 0x0F, 0x5B, 0xC1]);
    let mut e = Encoder::new();
    e.vcvtps2dq(VecWidth::V256, VecReg::XMM0, VecRm::Reg(VecReg::XMM1))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC5, 0xFD, 0x5B, 0xC1]);
    let mut e = Encoder::new();
    e.pmulhrsw(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
    assert_eq!(e.bytes(), &[0x66, 0x0F, 0x38, 0x0B, 0xC1]);
    let mut e = Encoder::new();
    e.vpmulhrsw(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
        .unwrap();
    assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x75, 0x0B, 0xC2]);
    let mut e = Encoder::new();
    e.cmpps(VecReg::XMM0, VecRm::Reg(VecReg::XMM1), 4).unwrap();
    assert_eq!(e.bytes(), &[0x0F, 0xC2, 0xC1, 0x04]);
    // phminposuw xmm0, xmm1 -> 66 0F 38 41 C1
    let mut e = Encoder::new();
    e.phminposuw(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
    assert_eq!(e.bytes(), &[0x66, 0x0F, 0x38, 0x41, 0xC1]);
    // vpermi2b zmm1, zmm2, zmm3 -> 62 F2 6D 48 75 CB
    let mut e = Encoder::new();
    e.evex_vpermi2b(cfg, VecReg::new(1), VecReg::new(2), VecRm::Reg(VecReg::new(3)))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF2, 0x6D, 0x48, 0x75, 0xCB]);
    // vpermi2w zmm1, zmm2, zmm3 -> 62 F2 ED 48 75 CB
    let mut e = Encoder::new();
    e.evex_vpermi2w(cfg, VecReg::new(1), VecReg::new(2), VecRm::Reg(VecReg::new(3)))
        .unwrap();
    assert_eq!(e.bytes(), &[0x62, 0xF2, 0xED, 0x48, 0x75, 0xCB]);
}
