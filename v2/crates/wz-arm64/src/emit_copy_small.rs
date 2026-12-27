//! Leaf inline dynamic `memcpy` emission for bounded small stack-slot sources (`<= 64` B).
//!
//! Emits a frameless, call-free, branch-tiered copy (`0`, `1..=3`, `4..=7`, `8..=15`,
//! `16..=32`, and `33..=64` when `max_len > 32`) using only `dst`, `src`, `len`, one
//! early-clobber GPR (`t0`), two early-clobber FP `Q` registers (`q0`, `q1`), and
//! emitter scratch registers `x16`/`x17`. Never clobbers caller-saved registers or `x30`.

use crate::enc::{
    A64Inst, AddSubOp, AddrMode, Assembler, Cond, FpMemSize, Gpr, LdStOp, RegExtend, Size, VReg,
};

const X16: Gpr = Gpr::IP0;
const X17: Gpr = Gpr::IP1;

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_copy_small_body(
    a: &mut Assembler,
    dst: Gpr,
    src: Gpr,
    len: Gpr,
    t0: Gpr,
    q0: VReg,
    q1: VReg,
    max_len: u8,
) {
    debug_assert!((1..=64).contains(&max_len));
    debug_assert_ne!(t0, dst);
    debug_assert_ne!(t0, src);
    debug_assert_ne!(t0, len);
    debug_assert_ne!(q0, q1);

    let done = a.new_label();
    let lt8 = a.new_label();
    let lt4 = a.new_label();

    a.cbz(Size::X, len, done);

    // Binary split at 8B: 8..=15B (typical formatted float/word) falls straight through
    // with zero taken branches; 4..=7B and 1..=3B take at most 1 and 2 branches.
    if max_len >= 8 {
        let ge16 = a.new_label();
        a.emit(A64Inst::cmp_imm(Size::X, len, 8));
        a.b_cond(Cond::Lo, lt8);
        if max_len >= 16 {
            a.emit(A64Inst::cmp_imm(Size::X, len, 16));
            a.b_cond(Cond::Hs, ge16);
        }

        // 8..=15 bytes: two overlapping 8B loads before two 8B stores.
        a.emit(A64Inst::ldst(LdStOp::LdrX, X16, src, AddrMode::Scaled(0)));
        a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, src, len));
        a.emit(A64Inst::ldst(LdStOp::LdrX, X17, X17, AddrMode::Unscaled(-8)));
        a.emit(A64Inst::ldst(LdStOp::StrX, X16, dst, AddrMode::Scaled(0)));
        a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, dst, len));
        a.emit(A64Inst::ldst(LdStOp::StrX, X17, X16, AddrMode::Unscaled(-8)));
        a.b(done);

        if max_len >= 16 {
            a.bind(ge16);
            let gt32 = a.new_label();
            if max_len > 32 {
                a.emit(A64Inst::cmp_imm(Size::X, len, 32));
                a.b_cond(Cond::Hi, gt32);
            }
            // 16..=32 bytes: two overlapping 16B NEON loads before two 16B stores.
            a.emit(A64Inst::LoadStoreFp {
                load: true,
                size: FpMemSize::Q,
                rt: q0,
                rn: src,
                mode: AddrMode::Scaled(0),
            });
            a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, src, len));
            a.emit(A64Inst::LoadStoreFp {
                load: true,
                size: FpMemSize::Q,
                rt: q1,
                rn: X16,
                mode: AddrMode::Unscaled(-16),
            });
            a.emit(A64Inst::LoadStoreFp {
                load: false,
                size: FpMemSize::Q,
                rt: q0,
                rn: dst,
                mode: AddrMode::Scaled(0),
            });
            a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, dst, len));
            a.emit(A64Inst::LoadStoreFp {
                load: false,
                size: FpMemSize::Q,
                rt: q1,
                rn: X17,
                mode: AddrMode::Unscaled(-16),
            });
            a.b(done);

            // 33..=64 bytes (non-overlapping): two 16B loads+stores at head, two at tail.
            if max_len > 32 {
                a.bind(gt32);
                a.emit(A64Inst::LoadStoreFp {
                    load: true,
                    size: FpMemSize::Q,
                    rt: q0,
                    rn: src,
                    mode: AddrMode::Scaled(0),
                });
                a.emit(A64Inst::LoadStoreFp {
                    load: true,
                    size: FpMemSize::Q,
                    rt: q1,
                    rn: src,
                    mode: AddrMode::Scaled(16),
                });
                a.emit(A64Inst::LoadStoreFp {
                    load: false,
                    size: FpMemSize::Q,
                    rt: q0,
                    rn: dst,
                    mode: AddrMode::Scaled(0),
                });
                a.emit(A64Inst::LoadStoreFp {
                    load: false,
                    size: FpMemSize::Q,
                    rt: q1,
                    rn: dst,
                    mode: AddrMode::Scaled(16),
                });
                a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, src, len));
                a.emit(A64Inst::LoadStoreFp {
                    load: true,
                    size: FpMemSize::Q,
                    rt: q0,
                    rn: X16,
                    mode: AddrMode::Unscaled(-32),
                });
                a.emit(A64Inst::LoadStoreFp {
                    load: true,
                    size: FpMemSize::Q,
                    rt: q1,
                    rn: X16,
                    mode: AddrMode::Unscaled(-16),
                });
                a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, dst, len));
                a.emit(A64Inst::LoadStoreFp {
                    load: false,
                    size: FpMemSize::Q,
                    rt: q0,
                    rn: X17,
                    mode: AddrMode::Unscaled(-32),
                });
                a.emit(A64Inst::LoadStoreFp {
                    load: false,
                    size: FpMemSize::Q,
                    rt: q1,
                    rn: X17,
                    mode: AddrMode::Unscaled(-16),
                });
                a.b(done);
            }
        }
    }

    // 4..=7 bytes: two overlapping 4B loads before two 4B stores.
    a.bind(lt8);
    if max_len >= 4 {
        a.emit(A64Inst::cmp_imm(Size::X, len, 4));
        a.b_cond(Cond::Lo, lt4);
        a.emit(A64Inst::ldst(LdStOp::LdrW, X16, src, AddrMode::Scaled(0)));
        a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, src, len));
        a.emit(A64Inst::ldst(LdStOp::LdrW, X17, X17, AddrMode::Unscaled(-4)));
        a.emit(A64Inst::ldst(LdStOp::StrW, X16, dst, AddrMode::Scaled(0)));
        a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, dst, len));
        a.emit(A64Inst::ldst(LdStOp::StrW, X17, X16, AddrMode::Unscaled(-4)));
        a.b(done);
    }

    // 1..=3 bytes (non-overlapping): offsets 0, len >> 1, len - 1 using single temp `t0`.
    a.bind(lt4);
    a.emit(A64Inst::ldst(LdStOp::Ldrb, t0, src, AddrMode::Scaled(0)));
    a.emit(A64Inst::ldst(LdStOp::Strb, t0, dst, AddrMode::Scaled(0)));
    a.emit(A64Inst::lsr_imm(Size::X, X16, len, 1));
    a.emit(A64Inst::ldst(
        LdStOp::Ldrb,
        t0,
        src,
        AddrMode::Reg {
            rm: X16,
            extend: RegExtend::Lsl,
            shifted: false,
        },
    ));
    a.emit(A64Inst::ldst(
        LdStOp::Strb,
        t0,
        dst,
        AddrMode::Reg {
            rm: X16,
            extend: RegExtend::Lsl,
            shifted: false,
        },
    ));
    a.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, X17, len, 1));
    a.emit(A64Inst::ldst(
        LdStOp::Ldrb,
        t0,
        src,
        AddrMode::Reg {
            rm: X17,
            extend: RegExtend::Lsl,
            shifted: false,
        },
    ));
    a.emit(A64Inst::ldst(
        LdStOp::Strb,
        t0,
        dst,
        AddrMode::Reg {
            rm: X17,
            extend: RegExtend::Lsl,
            shifted: false,
        },
    ));
    a.bind(done);
}
