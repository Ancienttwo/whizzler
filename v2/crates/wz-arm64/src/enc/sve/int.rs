//! A64 SVE integer arithmetic, bitwise, shift, compare, horizontal reduction,
//! dot-product, matrix-multiply (`i8mm`), `index`, `dup`/`cpy`, and `adr` encoders.

use super::{PRegSve, SvePredMode, SveSize, ZReg};
use crate::enc::Gpr;

// --- Unpredicated Integer Arithmetic & Bitwise ---

#[inline]
const fn int_unpred_bin(opc: u32, size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x0420_0000 | (size.enc() << 22) | (zm.hw() << 16) | (opc << 10) | (zn.hw() << 5) | zd.hw()
}

/// `add zd.<T>, zn.<T>, zm.<T>`.
#[inline]
pub const fn add_u(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    int_unpred_bin(0, size, zd, zn, zm)
}

/// `sub zd.<T>, zn.<T>, zm.<T>`.
#[inline]
pub const fn sub_u(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    int_unpred_bin(1, size, zd, zn, zm)
}

/// `sqadd zd.<T>, zn.<T>, zm.<T>`.
#[inline]
pub const fn sqadd_u(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    int_unpred_bin(4, size, zd, zn, zm)
}

/// `uqadd zd.<T>, zn.<T>, zm.<T>`.
#[inline]
pub const fn uqadd_u(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    int_unpred_bin(5, size, zd, zn, zm)
}

/// `sqsub zd.<T>, zn.<T>, zm.<T>`.
#[inline]
pub const fn sqsub_u(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    int_unpred_bin(6, size, zd, zn, zm)
}

/// `uqsub zd.<T>, zn.<T>, zm.<T>`.
#[inline]
pub const fn uqsub_u(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    int_unpred_bin(7, size, zd, zn, zm)
}

/// `and zd.d, zn.d, zm.d`.
#[inline]
pub const fn and_u(zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x0420_3000 | (zm.hw() << 16) | (zn.hw() << 5) | zd.hw()
}

/// `orr zd.d, zn.d, zm.d`.
#[inline]
pub const fn orr_u(zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x0460_3000 | (zm.hw() << 16) | (zn.hw() << 5) | zd.hw()
}

/// `eor zd.d, zn.d, zm.d`.
#[inline]
pub const fn eor_u(zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x04a0_3000 | (zm.hw() << 16) | (zn.hw() << 5) | zd.hw()
}

/// `bic zd.d, zn.d, zm.d`.
#[inline]
pub const fn bic_u(zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x04e0_3000 | (zm.hw() << 16) | (zn.hw() << 5) | zd.hw()
}

/// `mov zd.d, zn.d` (canonical alias `orr zd.d, zn.d, zn.d`).
#[inline]
pub const fn mov_z(zd: ZReg, zn: ZReg) -> u32 {
    orr_u(zd, zn, zn)
}

// --- Predicated Integer Binary (`/m`, destructive `zdn`) ---

#[inline]
const fn int_pred_bin(opc: u32, size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    0x0400_0000 | (size.enc() << 22) | (opc << 16) | (pg.hw3() << 10) | (zm.hw() << 5) | zdn.hw()
}

#[inline]
pub const fn add_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x00, size, zdn, pg, zm)
}
#[inline]
pub const fn sub_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x01, size, zdn, pg, zm)
}
#[inline]
pub const fn subr_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x03, size, zdn, pg, zm)
}
#[inline]
pub const fn smax_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x08, size, zdn, pg, zm)
}
#[inline]
pub const fn umax_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x09, size, zdn, pg, zm)
}
#[inline]
pub const fn smin_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x0a, size, zdn, pg, zm)
}
#[inline]
pub const fn umin_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x0b, size, zdn, pg, zm)
}
#[inline]
pub const fn sabd_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x0c, size, zdn, pg, zm)
}
#[inline]
pub const fn uabd_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x0d, size, zdn, pg, zm)
}
#[inline]
pub const fn mul_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x10, size, zdn, pg, zm)
}
#[inline]
pub const fn smulh_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x12, size, zdn, pg, zm)
}
#[inline]
pub const fn umulh_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x13, size, zdn, pg, zm)
}
#[inline]
pub const fn sdiv_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x14, size, zdn, pg, zm)
}
#[inline]
pub const fn udiv_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x15, size, zdn, pg, zm)
}
#[inline]
pub const fn sdivr_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x16, size, zdn, pg, zm)
}
#[inline]
pub const fn udivr_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x17, size, zdn, pg, zm)
}
#[inline]
pub const fn orr_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x18, size, zdn, pg, zm)
}
#[inline]
pub const fn eor_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x19, size, zdn, pg, zm)
}
#[inline]
pub const fn and_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x1a, size, zdn, pg, zm)
}
#[inline]
pub const fn bic_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pred_bin(0x1b, size, zdn, pg, zm)
}

// --- Predicated Integer Unary (`/m`) ---

#[inline]
const fn int_pred_un(opc: u32, size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x0410_a000 | (size.enc() << 22) | (opc << 16) | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}

#[inline]
pub const fn sxtb_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_pred_un(0x0, size, zd, pg, zn)
}
#[inline]
pub const fn uxtb_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_pred_un(0x1, size, zd, pg, zn)
}
#[inline]
pub const fn sxth_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_pred_un(0x2, size, zd, pg, zn)
}
#[inline]
pub const fn uxth_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_pred_un(0x3, size, zd, pg, zn)
}
#[inline]
pub const fn sxtw_m(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_pred_un(0x4, SveSize::D, zd, pg, zn)
}
#[inline]
pub const fn uxtw_m(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_pred_un(0x5, SveSize::D, zd, pg, zn)
}
#[inline]
pub const fn abs_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_pred_un(0x6, size, zd, pg, zn)
}
#[inline]
pub const fn neg_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_pred_un(0x7, size, zd, pg, zn)
}
#[inline]
pub const fn cls_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_pred_un(0x8, size, zd, pg, zn)
}
#[inline]
pub const fn clz_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_pred_un(0x9, size, zd, pg, zn)
}
#[inline]
pub const fn cnt_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_pred_un(0xa, size, zd, pg, zn)
}
#[inline]
pub const fn cnot_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_pred_un(0xb, size, zd, pg, zn)
}
#[inline]
pub const fn not_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_pred_un(0xe, size, zd, pg, zn)
}
#[inline]
pub const fn rbit_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x0527_8000 | (size.enc() << 22) | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}

// --- Predicated Integer Multiply-Add (`mla`/`mls`/`mad`/`msb`) ---

#[inline]
const fn int_mla(opc: u32, size: SveSize, zda: ZReg, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    0x0400_4000
        | (size.enc() << 22)
        | (zm.hw() << 16)
        | (opc << 13)
        | (pg.hw3() << 10)
        | (zn.hw() << 5)
        | zda.hw()
}

/// `mla zda.<T>, pg/m, zn.<T>, zm.<T>`.
#[inline]
pub const fn mla_m(size: SveSize, zda: ZReg, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    int_mla(0, size, zda, pg, zn, zm)
}
/// `mls zda.<T>, pg/m, zn.<T>, zm.<T>`.
#[inline]
pub const fn mls_m(size: SveSize, zda: ZReg, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    int_mla(1, size, zda, pg, zn, zm)
}
/// `mad zdn.<T>, pg/m, zm.<T>, za.<T>`.
#[inline]
pub const fn mad_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg, za: ZReg) -> u32 {
    int_mla(4, size, zdn, pg, za, zm)
}
/// `msb zdn.<T>, pg/m, zm.<T>, za.<T>`.
#[inline]
pub const fn msb_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg, za: ZReg) -> u32 {
    int_mla(5, size, zdn, pg, za, zm)
}

// --- Shifts (Predicated Vector, Wide, Immediate) ---

#[inline]
const fn shift_pred_vec(opc: u32, size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    0x0410_8000 | (size.enc() << 22) | (opc << 16) | (pg.hw3() << 10) | (zm.hw() << 5) | zdn.hw()
}

#[inline]
pub const fn asr_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    shift_pred_vec(0x0, size, zdn, pg, zm)
}
#[inline]
pub const fn lsr_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    shift_pred_vec(0x1, size, zdn, pg, zm)
}
#[inline]
pub const fn lsl_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    shift_pred_vec(0x3, size, zdn, pg, zm)
}
#[inline]
pub const fn asr_wide_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    shift_pred_vec(0x8, size, zdn, pg, zm)
}
#[inline]
pub const fn lsr_wide_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    shift_pred_vec(0x9, size, zdn, pg, zm)
}
#[inline]
pub const fn lsl_wide_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    shift_pred_vec(0xb, size, zdn, pg, zm)
}

/// Encodes `(tszh << 22) | (tszl << 8) | (imm3 << 5)` for SVE shift-by-immediate instructions.
#[inline]
const fn encode_shift_imm(size: SveSize, shift: u8, is_right: bool) -> u32 {
    let bits = size.bits() as u8;
    let tsz_imm = if is_right {
        assert!(shift >= 1 && shift <= bits, "right shift imm out of range");
        (2 * bits as u32) - (shift as u32)
    } else {
        assert!(shift < bits, "left shift imm out of range");
        (bits as u32) + (shift as u32)
    };
    let tszh = (tsz_imm >> 5) & 0x3;
    let tszl = (tsz_imm >> 3) & 0x3;
    let imm3 = tsz_imm & 0x7;
    (tszh << 22) | (tszl << 8) | (imm3 << 5)
}

/// `asr zdn.<T>, pg/m, zdn.<T>, #shift`.
#[inline]
pub const fn asr_imm_m(size: SveSize, zdn: ZReg, pg: PRegSve, shift: u8) -> u32 {
    0x0400_8000 | encode_shift_imm(size, shift, true) | (pg.hw3() << 10) | zdn.hw()
}
/// `lsr zdn.<T>, pg/m, zdn.<T>, #shift`.
#[inline]
pub const fn lsr_imm_m(size: SveSize, zdn: ZReg, pg: PRegSve, shift: u8) -> u32 {
    0x0401_8000 | encode_shift_imm(size, shift, true) | (pg.hw3() << 10) | zdn.hw()
}
/// `lsl zdn.<T>, pg/m, zdn.<T>, #shift`.
#[inline]
pub const fn lsl_imm_m(size: SveSize, zdn: ZReg, pg: PRegSve, shift: u8) -> u32 {
    0x0403_8000 | encode_shift_imm(size, shift, false) | (pg.hw3() << 10) | zdn.hw()
}
/// `asrd zdn.<T>, pg/m, zdn.<T>, #shift` (arithmetic shift right for divide).
#[inline]
pub const fn asrd_imm_m(size: SveSize, zdn: ZReg, pg: PRegSve, shift: u8) -> u32 {
    0x0404_8000 | encode_shift_imm(size, shift, true) | (pg.hw3() << 10) | zdn.hw()
}

// --- Integer Comparisons ---

#[inline]
const fn int_cmp(
    base: u32,
    ne: u32,
    size: SveSize,
    pd: PRegSve,
    pg: PRegSve,
    zn: ZReg,
    zm: ZReg,
) -> u32 {
    base | (size.enc() << 22)
        | (zm.hw() << 16)
        | (pg.hw3() << 10)
        | (zn.hw() << 5)
        | (ne << 4)
        | pd.hw()
}

#[inline]
pub const fn cmpeq(size: SveSize, pd: PRegSve, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    int_cmp(0x2400_a000, 0, size, pd, pg, zn, zm)
}
#[inline]
pub const fn cmpne(size: SveSize, pd: PRegSve, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    int_cmp(0x2400_a000, 1, size, pd, pg, zn, zm)
}
#[inline]
pub const fn cmpge(size: SveSize, pd: PRegSve, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    int_cmp(0x2400_8000, 0, size, pd, pg, zn, zm)
}
#[inline]
pub const fn cmpgt(size: SveSize, pd: PRegSve, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    int_cmp(0x2400_8000, 1, size, pd, pg, zn, zm)
}
#[inline]
pub const fn cmphs(size: SveSize, pd: PRegSve, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    int_cmp(0x2400_0000, 0, size, pd, pg, zn, zm)
}
#[inline]
pub const fn cmphi(size: SveSize, pd: PRegSve, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    int_cmp(0x2400_0000, 1, size, pd, pg, zn, zm)
}

// --- Horizontal Reductions ---

#[inline]
const fn int_reduce(opc: u32, size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x0400_2000 | (size.enc() << 22) | (opc << 16) | (pg.hw3() << 10) | (zn.hw() << 5) | vd.hw()
}

#[inline]
pub const fn saddv(size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_reduce(0x00, size, vd, pg, zn)
}
#[inline]
pub const fn uaddv(size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_reduce(0x01, size, vd, pg, zn)
}
#[inline]
pub const fn smaxv(size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_reduce(0x08, size, vd, pg, zn)
}
#[inline]
pub const fn umaxv(size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_reduce(0x09, size, vd, pg, zn)
}
#[inline]
pub const fn sminv(size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_reduce(0x0a, size, vd, pg, zn)
}
#[inline]
pub const fn uminv(size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_reduce(0x0b, size, vd, pg, zn)
}
#[inline]
pub const fn orv(size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_reduce(0x18, size, vd, pg, zn)
}
#[inline]
pub const fn eorv(size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_reduce(0x19, size, vd, pg, zn)
}
#[inline]
pub const fn andv(size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    int_reduce(0x1a, size, vd, pg, zn)
}

// --- Dot Products & Integer Matrix Multiply (`i8mm`) ---

/// `sdot zda.<s|d>, zn.<b|h>, zm.<b|h>`.
#[inline]
pub const fn sdot(is_64: bool, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    let sz = if is_64 { 3u32 } else { 2u32 };
    0x4400_0000 | (sz << 22) | (zm.hw() << 16) | (zn.hw() << 5) | zda.hw()
}
/// `udot zda.<s|d>, zn.<b|h>, zm.<b|h>`.
#[inline]
pub const fn udot(is_64: bool, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    let sz = if is_64 { 3u32 } else { 2u32 };
    0x4400_0400 | (sz << 22) | (zm.hw() << 16) | (zn.hw() << 5) | zda.hw()
}
/// `usdot zda.s, zn.b, zm.b` (`i8mm`).
#[inline]
pub const fn usdot(zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x4480_7800 | (zm.hw() << 16) | (zn.hw() << 5) | zda.hw()
}
/// `sdot zda.s, zn.b, zm.b[lane]` (`lane` in `0..=3`, `zm` in `z0..=z7`).
#[inline]
pub const fn sdot_lane_s(zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    assert!(lane <= 3);
    0x44a0_0000 | ((lane as u32) << 19) | (zm.hw3() << 16) | (zn.hw() << 5) | zda.hw()
}
/// `sdot zda.d, zn.h, zm.h[lane]` (`lane` in `0..=1`, `zm` in `z0..=z15`).
#[inline]
pub const fn sdot_lane_d(zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    assert!(lane <= 1);
    0x44e0_0000 | ((lane as u32) << 20) | (zm.hw4() << 16) | (zn.hw() << 5) | zda.hw()
}
/// `udot zda.s, zn.b, zm.b[lane]` (`lane` in `0..=3`, `zm` in `z0..=z7`).
#[inline]
pub const fn udot_lane_s(zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    assert!(lane <= 3);
    0x44a0_0400 | ((lane as u32) << 19) | (zm.hw3() << 16) | (zn.hw() << 5) | zda.hw()
}
/// `udot zda.d, zn.h, zm.h[lane]` (`lane` in `0..=1`, `zm` in `z0..=z15`).
#[inline]
pub const fn udot_lane_d(zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    assert!(lane <= 1);
    0x44e0_0400 | ((lane as u32) << 20) | (zm.hw4() << 16) | (zn.hw() << 5) | zda.hw()
}
/// `usdot zda.s, zn.b, zm.b[lane]` (`i8mm`, `lane` in `0..=3`, `zm` in `z0..=z7`).
#[inline]
pub const fn usdot_lane_s(zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    assert!(lane <= 3);
    0x44a0_1800 | ((lane as u32) << 19) | (zm.hw3() << 16) | (zn.hw() << 5) | zda.hw()
}
/// `sudot zda.s, zn.b, zm.b[lane]` (`i8mm`, `lane` in `0..=3`, `zm` in `z0..=z7`).
#[inline]
pub const fn sudot_lane_s(zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    assert!(lane <= 3);
    0x44a0_1c00 | ((lane as u32) << 19) | (zm.hw3() << 16) | (zn.hw() << 5) | zda.hw()
}
/// `smmla zda.s, zn.b, zm.b` (`i8mm`).
#[inline]
pub const fn smmla(zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x4500_9800 | (zm.hw() << 16) | (zn.hw() << 5) | zda.hw()
}
/// `ummla zda.s, zn.b, zm.b` (`i8mm`).
#[inline]
pub const fn ummla(zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x45c0_9800 | (zm.hw() << 16) | (zn.hw() << 5) | zda.hw()
}
/// `usmmla zda.s, zn.b, zm.b` (`i8mm`).
#[inline]
pub const fn usmmla(zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x4580_9800 | (zm.hw() << 16) | (zn.hw() << 5) | zda.hw()
}

// --- `index`, `dup`, `cpy` ---

/// `index zd.<T>, rn, rm` (register start, register step).
#[inline]
pub const fn index_rr(size: SveSize, zd: ZReg, rn: Gpr, rm: Gpr) -> u32 {
    debug_assert!(!rn.is_sp() && !rm.is_sp());
    0x0420_4c00 | (size.enc() << 22) | (rm.hw() << 16) | (rn.hw() << 5) | zd.hw()
}

/// `index zd.<T>, #imm5_start, #imm5_step` (signed 5-bit immediates `-16..=15`).
#[inline]
pub const fn index_ii(size: SveSize, zd: ZReg, start: i8, step: i8) -> u32 {
    assert!(start >= -16 && start <= 15 && step >= -16 && step <= 15);
    0x0420_4000
        | (size.enc() << 22)
        | (((step as u32) & 0x1f) << 16)
        | (((start as u32) & 0x1f) << 5)
        | zd.hw()
}

/// `dup zd.<T>, rn` (broadcast general-purpose register).
#[inline]
pub const fn dup_r(size: SveSize, zd: ZReg, rn: Gpr) -> u32 {
    debug_assert!(!rn.is_zr());
    0x0520_3800 | (size.enc() << 22) | (rn.hw() << 5) | zd.hw()
}

/// `dup zd.<T>, zn.<T>[lane]` (broadcast indexed lane within 512-bit chunk).
#[inline]
pub const fn dup_z_lane(size: SveSize, zd: ZReg, zn: ZReg, lane: u8) -> u32 {
    let shift = size.enc() + 1;
    let imm = ((lane as u32) << shift) | (1u32 << size.enc());
    assert!(imm < 128, "dup_z_lane index out of range");
    0x0520_2000 | (imm << 16) | (zn.hw() << 5) | zd.hw()
}

/// `dup zd.<T>, #imm8` (`lsl8 = true` shifts by 8 for `.h`/`.s`/`.d`).
#[inline]
pub const fn dup_imm(size: SveSize, zd: ZReg, imm8: i8, lsl8: bool) -> u32 {
    let sh = if lsl8 { 1u32 } else { 0u32 };
    0x2538_c000 | (size.enc() << 22) | (sh << 13) | (((imm8 as u32) & 0xff) << 5) | zd.hw()
}

/// `cpy zd.<T>, pg/m, rn` (predicated broadcast from GPR).
#[inline]
pub const fn cpy_r(size: SveSize, zd: ZReg, pg: PRegSve, rn: Gpr) -> u32 {
    debug_assert!(!rn.is_zr());
    0x0528_a000 | (size.enc() << 22) | (pg.hw3() << 10) | (rn.hw() << 5) | zd.hw()
}

/// `cpy zd.<T>, pg/{m,z}, #imm8` (`lsl8 = true` shifts by 8).
#[inline]
pub const fn cpy_imm(
    size: SveSize,
    zd: ZReg,
    pg: PRegSve,
    mode: SvePredMode,
    imm8: i8,
    lsl8: bool,
) -> u32 {
    let m = match mode {
        SvePredMode::Zeroing => 0u32,
        SvePredMode::Merging => 1u32,
    };
    let sh = if lsl8 { 1u32 } else { 0u32 };
    0x0510_0000
        | (size.enc() << 22)
        | (pg.hw() << 16)
        | (m << 14)
        | (sh << 13)
        | (((imm8 as u32) & 0xff) << 5)
        | zd.hw()
}

// --- Indexed-Lane Integer Multiply / MLA / MLS (SVE2) ---

/// Encodes `(size, lane, zm)` for same-width indexed-lane SVE/SVE2 ops (`.h`/`.s`/`.d`).
#[inline]
pub(super) const fn encode_same_lane(size: SveSize, zm: ZReg, lane: u8) -> u32 {
    match size {
        SveSize::H => {
            assert!(lane <= 7, "SVE .h lane index must be in 0..=7");
            let i3h = ((lane as u32) >> 2) & 1;
            let i3l = (lane as u32) & 3;
            (i3h << 22) | (i3l << 19) | (zm.hw3() << 16)
        }
        SveSize::S => {
            assert!(lane <= 3, "SVE .s lane index must be in 0..=3");
            (2u32 << 22) | ((lane as u32) << 19) | (zm.hw3() << 16)
        }
        SveSize::D => {
            assert!(lane <= 1, "SVE .d lane index must be in 0..=1");
            (3u32 << 22) | ((lane as u32) << 20) | (zm.hw4() << 16)
        }
        SveSize::B => panic!("indexed-lane SVE multiply does not support .b"),
    }
}

/// `mla zda.<h|s|d>, zn.<h|s|d>, zm.<h|s|d>[lane]` (SVE2).
#[inline]
pub const fn mla_lane(size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    0x4420_0800 | encode_same_lane(size, zm, lane) | (zn.hw() << 5) | zda.hw()
}
/// `mls zda.<h|s|d>, zn.<h|s|d>, zm.<h|s|d>[lane]` (SVE2).
#[inline]
pub const fn mls_lane(size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    0x4420_0c00 | encode_same_lane(size, zm, lane) | (zn.hw() << 5) | zda.hw()
}
/// `mul zd.<h|s|d>, zn.<h|s|d>, zm.<h|s|d>[lane]` (SVE2).
#[inline]
pub const fn mul_lane(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    0x4420_f800 | encode_same_lane(size, zm, lane) | (zn.hw() << 5) | zd.hw()
}

// --- Address Computation (`adr`) ---

/// `adr zd.<s|d>, [zn.<s|d>, zm.<s|d>, lsl #shift]` (`shift` in `0..=3`).
#[inline]
pub const fn adr(is_64: bool, zd: ZReg, zn: ZReg, zm: ZReg, shift: u8) -> u32 {
    assert!(shift <= 3, "SVE adr shift must be in 0..=3");
    let sz = if is_64 { 1u32 } else { 0u32 };
    0x04a0_a000
        | (sz << 22)
        | (zm.hw() << 16)
        | ((shift as u32) << 10)
        | (zn.hw() << 5)
        | zd.hw()
}

/// `adr zd.d, [zn.d, zm.d, {uxtw,sxtw} #shift]` (`shift` in `0..=3`).
#[inline]
pub const fn adr_ext(sxtw: bool, zd: ZReg, zn: ZReg, zm: ZReg, shift: u8) -> u32 {
    assert!(shift <= 3, "SVE adr shift must be in 0..=3");
    let u = if sxtw { 0u32 } else { 1u32 };
    0x0420_a000
        | (u << 22)
        | (zm.hw() << 16)
        | ((shift as u32) << 10)
        | (zn.hw() << 5)
        | zd.hw()
}

// --- Predicated Saturating Add/Sub (`sqadd`/`uqadd`/`sqsub`/`uqsub`/`suqadd`/`usqadd`, SVE2) ---

#[inline]
const fn sat_pred_bin(opc: u32, size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    0x4400_8000 | (size.enc() << 22) | (opc << 16) | (pg.hw3() << 10) | (zm.hw() << 5) | zdn.hw()
}

/// `sqadd zdn.<T>, pg/m, zdn.<T>, zm.<T>` (SVE2).
#[inline]
pub const fn sqadd_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sat_pred_bin(0x18, size, zdn, pg, zm)
}
/// `uqadd zdn.<T>, pg/m, zdn.<T>, zm.<T>` (SVE2).
#[inline]
pub const fn uqadd_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sat_pred_bin(0x19, size, zdn, pg, zm)
}
/// `sqsub zdn.<T>, pg/m, zdn.<T>, zm.<T>` (SVE2).
#[inline]
pub const fn sqsub_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sat_pred_bin(0x1a, size, zdn, pg, zm)
}
/// `uqsub zdn.<T>, pg/m, zdn.<T>, zm.<T>` (SVE2).
#[inline]
pub const fn uqsub_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sat_pred_bin(0x1b, size, zdn, pg, zm)
}
/// `suqadd zdn.<T>, pg/m, zdn.<T>, zm.<T>` (SVE2).
#[inline]
pub const fn suqadd_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sat_pred_bin(0x1c, size, zdn, pg, zm)
}
/// `usqadd zdn.<T>, pg/m, zdn.<T>, zm.<T>` (SVE2).
#[inline]
pub const fn usqadd_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sat_pred_bin(0x1d, size, zdn, pg, zm)
}
/// `sqsubr zdn.<T>, pg/m, zdn.<T>, zm.<T>` (SVE2).
#[inline]
pub const fn sqsubr_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sat_pred_bin(0x1e, size, zdn, pg, zm)
}
/// `uqsubr zdn.<T>, pg/m, zdn.<T>, zm.<T>` (SVE2).
#[inline]
pub const fn uqsubr_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sat_pred_bin(0x1f, size, zdn, pg, zm)
}
