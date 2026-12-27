use super::*;
use crate::enc::inst::{A64Inst, AddrMode, LdStOp, PairMode, PairOp};
use crate::enc::regs::Gpr;

#[test]
fn pairs_adjacent_ldr_and_str_64_and_32() {
    let mut a = Assembler::new();
    a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(0), Gpr::SP, AddrMode::Scaled(16)));
    a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(1), Gpr::SP, AddrMode::Scaled(24)));
    a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::ZR, Gpr::new(2), AddrMode::Scaled(8)));
    a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::ZR, Gpr::new(2), AddrMode::Scaled(0)));
    a.emit(A64Inst::ldst(LdStOp::LdrW, Gpr::new(3), Gpr::new(4), AddrMode::Scaled(4)));
    a.emit(A64Inst::ldst(LdStOp::LdrW, Gpr::new(5), Gpr::new(4), AddrMode::Scaled(8)));
    a.peephole_pair_ldst(0);
    let out = a.finish().expect("assemble");
    assert_eq!(out.code.len(), 12, "6 ldsts must fuse into 3 pairs (12 bytes)");
    let w0 = u32::from_le_bytes(out.code[0..4].try_into().unwrap());
    let w1 = u32::from_le_bytes(out.code[4..8].try_into().unwrap());
    let w2 = u32::from_le_bytes(out.code[8..12].try_into().unwrap());
    assert_eq!(
        w0,
        encode(&A64Inst::LoadStorePair {
            op: PairOp::LdpX,
            rt: Gpr::new(0),
            rt2: Gpr::new(1),
            rn: Gpr::SP,
            mode: PairMode::Offset,
            offset: 16,
        })
    );
    assert_eq!(
        w1,
        encode(&A64Inst::LoadStorePair {
            op: PairOp::StpX,
            rt: Gpr::ZR,
            rt2: Gpr::ZR,
            rn: Gpr::new(2),
            mode: PairMode::Offset,
            offset: 0,
        })
    );
    assert_eq!(
        w2,
        encode(&A64Inst::LoadStorePair {
            op: PairOp::LdpW,
            rt: Gpr::new(3),
            rt2: Gpr::new(5),
            rn: Gpr::new(4),
            mode: PairMode::Offset,
            offset: 4,
        })
    );
}

#[test]
fn rejects_ldp_base_clobber_same_dst_and_label_hazards() {
    let mut a = Assembler::new();
    // Hazard 1: dst1 == base (x0 overwritten before [x0, #8])
    a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(0), Gpr::new(0), AddrMode::Scaled(0)));
    a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(1), Gpr::new(0), AddrMode::Scaled(8)));
    // Hazard 2: dst1 == dst2 (unpredictable on AArch64)
    a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(2), Gpr::SP, AddrMode::Scaled(0)));
    a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(2), Gpr::SP, AddrMode::Scaled(8)));
    // Hazard 3: intervening label
    let lbl = a.new_label();
    a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(3), Gpr::SP, AddrMode::Scaled(16)));
    a.bind(lbl);
    a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(4), Gpr::SP, AddrMode::Scaled(24)));
    // Hazard 4: offset out of 7-bit scaled range (> 504)
    a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(3), Gpr::SP, AddrMode::Scaled(512)));
    a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(4), Gpr::SP, AddrMode::Scaled(520)));
    a.peephole_pair_ldst(0);
    let out = a.finish().expect("assemble");
    assert_eq!(out.code.len(), 32, "none of the 8 hazardous ldsts may be fused");
}

#[test]
fn does_not_fuse_pinned_volatile_or_inline_asm_ldst_pairs() {
    let mut a = Assembler::new();
    // Volatile / pinned pair via `set_pin_emits(true)`:
    a.set_pin_emits(true);
    a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(0), Gpr::new(2), AddrMode::Scaled(0)));
    a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(1), Gpr::new(2), AddrMode::Scaled(8)));
    a.set_pin_emits(false);
    // InlineAsm RawWord pair via `emit_pinned`:
    a.emit_pinned(A64Inst::ldst(LdStOp::StrX, Gpr::new(0), Gpr::new(3), AddrMode::Scaled(0)));
    a.emit_pinned(A64Inst::ldst(LdStOp::StrX, Gpr::new(1), Gpr::new(3), AddrMode::Scaled(8)));
    a.peephole_pair_ldst(0);
    let out = a.finish().expect("assemble");
    assert_eq!(
        out.code.len(),
        16,
        "pinned volatile / inline-asm ldst pairs must never be fused into ldp/stp"
    );
}

#[test]
fn pairs_adjacent_fp_simd_s_d_q_ldst_and_rejects_same_dst() {
    let mut a = Assembler::new();
    // D pair (8B)
    a.emit(A64Inst::LoadStoreFp {
        load: true,
        size: FpMemSize::D,
        rt: VReg::new(0),
        rn: Gpr::SP,
        mode: AddrMode::Scaled(16),
    });
    a.emit(A64Inst::LoadStoreFp {
        load: true,
        size: FpMemSize::D,
        rt: VReg::new(1),
        rn: Gpr::SP,
        mode: AddrMode::Scaled(24),
    });
    // Q pair (16B) reversed store
    a.emit(A64Inst::LoadStoreFp {
        load: false,
        size: FpMemSize::Q,
        rt: VReg::new(2),
        rn: Gpr::new(0),
        mode: AddrMode::Scaled(16),
    });
    a.emit(A64Inst::LoadStoreFp {
        load: false,
        size: FpMemSize::Q,
        rt: VReg::new(3),
        rn: Gpr::new(0),
        mode: AddrMode::Scaled(0),
    });
    // S pair (4B) unscaled negative offset
    a.emit(A64Inst::LoadStoreFp {
        load: true,
        size: FpMemSize::S,
        rt: VReg::new(4),
        rn: Gpr::FP,
        mode: AddrMode::Unscaled(-16),
    });
    a.emit(A64Inst::LoadStoreFp {
        load: true,
        size: FpMemSize::S,
        rt: VReg::new(5),
        rn: Gpr::FP,
        mode: AddrMode::Unscaled(-12),
    });
    // Hazard: same destination VReg on load -> must NOT fuse
    a.emit(A64Inst::LoadStoreFp {
        load: true,
        size: FpMemSize::Q,
        rt: VReg::new(6),
        rn: Gpr::SP,
        mode: AddrMode::Scaled(0),
    });
    a.emit(A64Inst::LoadStoreFp {
        load: true,
        size: FpMemSize::Q,
        rt: VReg::new(6),
        rn: Gpr::SP,
        mode: AddrMode::Scaled(16),
    });
    a.peephole_pair_ldst(0);
    let out = a.finish().expect("assemble");
    // 3 fused pairs (12B) + 2 unfused loads (8B) = 20B
    assert_eq!(out.code.len(), 20);
    let w0 = u32::from_le_bytes(out.code[0..4].try_into().unwrap());
    let w1 = u32::from_le_bytes(out.code[4..8].try_into().unwrap());
    let w2 = u32::from_le_bytes(out.code[8..12].try_into().unwrap());
    assert_eq!(
        w0,
        encode(&A64Inst::LoadStorePairFp {
            load: true,
            size: FpMemSize::D,
            rt: VReg::new(0),
            rt2: VReg::new(1),
            rn: Gpr::SP,
            mode: PairMode::Offset,
            offset: 16,
        })
    );
    assert_eq!(
        w1,
        encode(&A64Inst::LoadStorePairFp {
            load: false,
            size: FpMemSize::Q,
            rt: VReg::new(3),
            rt2: VReg::new(2),
            rn: Gpr::new(0),
            mode: PairMode::Offset,
            offset: 0,
        })
    );
    assert_eq!(
        w2,
        encode(&A64Inst::LoadStorePairFp {
            load: true,
            size: FpMemSize::S,
            rt: VReg::new(4),
            rt2: VReg::new(5),
            rn: Gpr::FP,
            mode: PairMode::Offset,
            offset: -16,
        })
    );
}
