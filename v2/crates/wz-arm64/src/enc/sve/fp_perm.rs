//! A64 SVE floating-point arithmetic, FMA, compare, reduction, rounding,
//! conversion, complex/BF16/FP matrix multiply, and vector permute encoders.

use super::int::encode_same_lane;
use super::{PRegSve, SveSize, ZReg};
use crate::enc::Gpr;

// --- Unpredicated FP Arithmetic ---

#[inline]
const fn fp_unpred_bin(opc: u32, size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x6500_0000 | (size.enc() << 22) | (zm.hw() << 16) | (opc << 10) | (zn.hw() << 5) | zd.hw()
}

#[inline]
pub const fn fadd_u(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    fp_unpred_bin(0, size, zd, zn, zm)
}
#[inline]
pub const fn fsub_u(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    fp_unpred_bin(1, size, zd, zn, zm)
}
#[inline]
pub const fn fmul_u(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    fp_unpred_bin(2, size, zd, zn, zm)
}
#[inline]
pub const fn ftsmul(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    fp_unpred_bin(3, size, zd, zn, zm)
}
#[inline]
pub const fn frecps(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    fp_unpred_bin(6, size, zd, zn, zm)
}
#[inline]
pub const fn frsqrts(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    fp_unpred_bin(7, size, zd, zn, zm)
}
#[inline]
pub const fn frecpe(size: SveSize, zd: ZReg, zn: ZReg) -> u32 {
    0x650e_3000 | (size.enc() << 22) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn frsqrte(size: SveSize, zd: ZReg, zn: ZReg) -> u32 {
    0x650f_3000 | (size.enc() << 22) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn fexpa(size: SveSize, zd: ZReg, zn: ZReg) -> u32 {
    0x0420_b800 | (size.enc() << 22) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn ftssel(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x0420_b000 | (size.enc() << 22) | (zm.hw() << 16) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn ftmad(size: SveSize, zdn: ZReg, zm: ZReg, imm3: u8) -> u32 {
    assert!(imm3 <= 7);
    0x6510_8000 | (size.enc() << 22) | ((imm3 as u32) << 16) | (zm.hw() << 5) | zdn.hw()
}

// --- Predicated FP Binary (`/m`) ---

#[inline]
const fn fp_pred_bin(opc: u32, size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    0x6500_8000 | (size.enc() << 22) | (opc << 16) | (pg.hw3() << 10) | (zm.hw() << 5) | zdn.hw()
}

#[inline]
pub const fn fadd_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pred_bin(0x0, size, zdn, pg, zm)
}
#[inline]
pub const fn fsub_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pred_bin(0x1, size, zdn, pg, zm)
}
#[inline]
pub const fn fmul_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pred_bin(0x2, size, zdn, pg, zm)
}
#[inline]
pub const fn fsubr_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pred_bin(0x3, size, zdn, pg, zm)
}
#[inline]
pub const fn fmaxnm_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pred_bin(0x4, size, zdn, pg, zm)
}
#[inline]
pub const fn fminnm_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pred_bin(0x5, size, zdn, pg, zm)
}
#[inline]
pub const fn fmax_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pred_bin(0x6, size, zdn, pg, zm)
}
#[inline]
pub const fn fmin_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pred_bin(0x7, size, zdn, pg, zm)
}
#[inline]
pub const fn fabd_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pred_bin(0x8, size, zdn, pg, zm)
}
#[inline]
pub const fn fscale_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pred_bin(0x9, size, zdn, pg, zm)
}
#[inline]
pub const fn fmulx_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pred_bin(0xa, size, zdn, pg, zm)
}
#[inline]
pub const fn fdivr_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pred_bin(0xc, size, zdn, pg, zm)
}
#[inline]
pub const fn fdiv_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pred_bin(0xd, size, zdn, pg, zm)
}

// --- Predicated FP Unary, Rounding & Conversion (`/m`) ---

#[inline]
pub const fn fabs_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x041c_a000 | (size.enc() << 22) | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn fneg_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x041d_a000 | (size.enc() << 22) | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
#[inline]
const fn fp_pred_un(opc: u32, size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x6500_a000 | (size.enc() << 22) | (opc << 16) | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn frintn_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    fp_pred_un(0x0, size, zd, pg, zn)
}
#[inline]
pub const fn frintp_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    fp_pred_un(0x1, size, zd, pg, zn)
}
#[inline]
pub const fn frintm_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    fp_pred_un(0x2, size, zd, pg, zn)
}
#[inline]
pub const fn frintz_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    fp_pred_un(0x3, size, zd, pg, zn)
}
#[inline]
pub const fn frinta_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    fp_pred_un(0x4, size, zd, pg, zn)
}
#[inline]
pub const fn frintx_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    fp_pred_un(0x6, size, zd, pg, zn)
}
#[inline]
pub const fn frinti_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    fp_pred_un(0x7, size, zd, pg, zn)
}
#[inline]
pub const fn frecpx_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    fp_pred_un(0xc, size, zd, pg, zn)
}
#[inline]
pub const fn fsqrt_m(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    fp_pred_un(0xd, size, zd, pg, zn)
}
/// `fcvt zd.h, pg/m, zn.s` (narrow `f32 -> f16`).
#[inline]
pub const fn fcvt_f16_f32(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x6588_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvt zd.s, pg/m, zn.h` (widen `f16 -> f32`).
#[inline]
pub const fn fcvt_f32_f16(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x6589_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvt zd.h, pg/m, zn.d` (narrow `f64 -> f16`).
#[inline]
pub const fn fcvt_f16_f64(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x65c8_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvt zd.d, pg/m, zn.h` (widen `f16 -> f64`).
#[inline]
pub const fn fcvt_f64_f16(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x65c9_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvt zd.s, pg/m, zn.d` (narrow `f64 -> f32`).
#[inline]
pub const fn fcvt_f32_f64(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x65ca_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvt zd.d, pg/m, zn.s` (widen `f32 -> f64`).
#[inline]
pub const fn fcvt_f64_f32(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x65cb_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `bfcvt zd.h, pg/m, zn.s` (`f32 -> bf16`).
#[inline]
pub const fn bfcvt(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x658a_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvtzs zd.<T>, pg/m, zn.<T>` (same-width FP -> signed int).
#[inline]
pub const fn fcvtzs_same(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    let base = match size {
        SveSize::H => 0x655a_a000,
        SveSize::S => 0x659c_a000,
        SveSize::D => 0x65de_a000,
        SveSize::B => panic!("fcvtzs does not support .b"),
    };
    base | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvtzs zd.s, pg/m, zn.d` (`f64 -> i32`).
#[inline]
pub const fn fcvtzs_s_d(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x65d8_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvtzs zd.d, pg/m, zn.s` (`f32 -> i64`).
#[inline]
pub const fn fcvtzs_d_s(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x65dc_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvtzs zd.s, pg/m, zn.h` (`f16 -> i32`).
#[inline]
pub const fn fcvtzs_s_h(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x655c_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvtzs zd.d, pg/m, zn.h` (`f16 -> i64`).
#[inline]
pub const fn fcvtzs_d_h(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x655e_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvtzu zd.<T>, pg/m, zn.<T>` (same-width FP -> unsigned int).
#[inline]
pub const fn fcvtzu_same(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    let base = match size {
        SveSize::H => 0x655b_a000,
        SveSize::S => 0x659d_a000,
        SveSize::D => 0x65df_a000,
        SveSize::B => panic!("fcvtzu does not support .b"),
    };
    base | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvtzu zd.s, pg/m, zn.d` (`f64 -> u32`).
#[inline]
pub const fn fcvtzu_s_d(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x65d9_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvtzu zd.d, pg/m, zn.s` (`f32 -> u64`).
#[inline]
pub const fn fcvtzu_d_s(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x65dd_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvtzu zd.s, pg/m, zn.h` (`f16 -> u32`).
#[inline]
pub const fn fcvtzu_s_h(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x655d_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvtzu zd.d, pg/m, zn.h` (`f16 -> u64`).
#[inline]
pub const fn fcvtzu_d_h(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x655f_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `scvtf zd.<T>, pg/m, zn.<T>` (same-width signed int -> FP).
#[inline]
pub const fn scvtf_same(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    let base = match size {
        SveSize::H => 0x6552_a000,
        SveSize::S => 0x6594_a000,
        SveSize::D => 0x65d6_a000,
        SveSize::B => panic!("scvtf does not support .b"),
    };
    base | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `scvtf zd.s, pg/m, zn.d` (`i64 -> f32`).
#[inline]
pub const fn scvtf_s_d(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x65d4_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `scvtf zd.d, pg/m, zn.s` (`i32 -> f64`).
#[inline]
pub const fn scvtf_d_s(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x65d0_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `scvtf zd.h, pg/m, zn.s` (`i32 -> f16`).
#[inline]
pub const fn scvtf_h_s(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x6554_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `scvtf zd.h, pg/m, zn.d` (`i64 -> f16`).
#[inline]
pub const fn scvtf_h_d(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x6556_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `ucvtf zd.<T>, pg/m, zn.<T>` (same-width unsigned int -> FP).
#[inline]
pub const fn ucvtf_same(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    let base = match size {
        SveSize::H => 0x6553_a000,
        SveSize::S => 0x6595_a000,
        SveSize::D => 0x65d7_a000,
        SveSize::B => panic!("ucvtf does not support .b"),
    };
    base | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `ucvtf zd.s, pg/m, zn.d` (`u64 -> f32`).
#[inline]
pub const fn ucvtf_s_d(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x65d5_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `ucvtf zd.d, pg/m, zn.s` (`u32 -> f64`).
#[inline]
pub const fn ucvtf_d_s(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x65d1_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `ucvtf zd.h, pg/m, zn.s` (`u32 -> f16`).
#[inline]
pub const fn ucvtf_h_s(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x6555_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `ucvtf zd.h, pg/m, zn.d` (`u64 -> f16`).
#[inline]
pub const fn ucvtf_h_d(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x6557_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}

// --- Predicated FP Multiply-Add (`fmla`/`fmls`/`fnmla`/`fnmls`/`fmad`/`fmsb`/`fnmad`/`fnmsb`) ---

#[inline]
const fn fp_fma(opc: u32, size: SveSize, zda: ZReg, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    0x6520_0000
        | (size.enc() << 22)
        | (zm.hw() << 16)
        | (opc << 13)
        | (pg.hw3() << 10)
        | (zn.hw() << 5)
        | zda.hw()
}

#[inline]
pub const fn fmla_m(size: SveSize, zda: ZReg, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    fp_fma(0, size, zda, pg, zn, zm)
}
#[inline]
pub const fn fmls_m(size: SveSize, zda: ZReg, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    fp_fma(1, size, zda, pg, zn, zm)
}
#[inline]
pub const fn fnmla_m(size: SveSize, zda: ZReg, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    fp_fma(2, size, zda, pg, zn, zm)
}
#[inline]
pub const fn fnmls_m(size: SveSize, zda: ZReg, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    fp_fma(3, size, zda, pg, zn, zm)
}
#[inline]
pub const fn fmad_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg, za: ZReg) -> u32 {
    fp_fma(4, size, zdn, pg, zm, za)
}
#[inline]
pub const fn fmsb_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg, za: ZReg) -> u32 {
    fp_fma(5, size, zdn, pg, zm, za)
}
#[inline]
pub const fn fnmad_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg, za: ZReg) -> u32 {
    fp_fma(6, size, zdn, pg, zm, za)
}
#[inline]
pub const fn fnmsb_m(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg, za: ZReg) -> u32 {
    fp_fma(7, size, zdn, pg, zm, za)
}

// --- FP Comparisons ---

#[inline]
const fn fp_cmp(
    base: u32,
    op_bit: u32,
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
        | (op_bit << 4)
        | pd.hw()
}

#[inline]
pub const fn fcmeq(size: SveSize, pd: PRegSve, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    fp_cmp(0x6500_6000, 0, size, pd, pg, zn, zm)
}
#[inline]
pub const fn fcmne(size: SveSize, pd: PRegSve, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    fp_cmp(0x6500_6000, 1, size, pd, pg, zn, zm)
}
#[inline]
pub const fn fcmge(size: SveSize, pd: PRegSve, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    fp_cmp(0x6500_4000, 0, size, pd, pg, zn, zm)
}
#[inline]
pub const fn fcmgt(size: SveSize, pd: PRegSve, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    fp_cmp(0x6500_4000, 1, size, pd, pg, zn, zm)
}
#[inline]
pub const fn fcmuo(size: SveSize, pd: PRegSve, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    fp_cmp(0x6500_c000, 0, size, pd, pg, zn, zm)
}
#[inline]
pub const fn facge(size: SveSize, pd: PRegSve, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    fp_cmp(0x6500_c000, 1, size, pd, pg, zn, zm)
}
#[inline]
pub const fn facgt(size: SveSize, pd: PRegSve, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    fp_cmp(0x6500_e000, 1, size, pd, pg, zn, zm)
}

// --- FP Reductions ---

#[inline]
const fn fp_reduce(opc: u32, size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x6500_2000 | (size.enc() << 22) | (opc << 16) | (pg.hw3() << 10) | (zn.hw() << 5) | vd.hw()
}

#[inline]
pub const fn faddv(size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    fp_reduce(0x00, size, vd, pg, zn)
}
#[inline]
pub const fn fmaxnmv(size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    fp_reduce(0x04, size, vd, pg, zn)
}
#[inline]
pub const fn fminnmv(size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    fp_reduce(0x05, size, vd, pg, zn)
}
#[inline]
pub const fn fmaxv(size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    fp_reduce(0x06, size, vd, pg, zn)
}
#[inline]
pub const fn fminv(size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    fp_reduce(0x07, size, vd, pg, zn)
}
#[inline]
pub const fn fadda(size: SveSize, vdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_reduce(0x18, size, vdn, pg, zm)
}

// --- FP Complex, Matrix Multiply (`f32mm`/`f64mm`), and BF16 ---

/// `fcadd zdn.<T>, pg/m, zdn.<T>, zm.<T>, #<rot>` (`rot90 = false => 90`, `true => 270`).
#[inline]
pub const fn fcadd(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg, rot270: bool) -> u32 {
    let r = if rot270 { 1u32 } else { 0u32 };
    0x6400_8000 | (size.enc() << 22) | (r << 16) | (pg.hw3() << 10) | (zm.hw() << 5) | zdn.hw()
}

/// `fcmla zda.<T>, pg/m, zn.<T>, zm.<T>, #<rot>` (`rot` in `0..=3` for 0/90/180/270).
#[inline]
pub const fn fcmla(size: SveSize, zda: ZReg, pg: PRegSve, zn: ZReg, zm: ZReg, rot: u8) -> u32 {
    assert!(rot <= 3);
    0x6400_0000
        | (size.enc() << 22)
        | (zm.hw() << 16)
        | ((rot as u32) << 13)
        | (pg.hw3() << 10)
        | (zn.hw() << 5)
        | zda.hw()
}

/// `fmmla zda.s, zn.s, zm.s` (`f32mm`).
#[inline]
pub const fn fmmla_s(zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x64a0_e400 | (zm.hw() << 16) | (zn.hw() << 5) | zda.hw()
}
/// `fmmla zda.d, zn.d, zm.d` (`f64mm`).
#[inline]
pub const fn fmmla_d(zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x64e0_e400 | (zm.hw() << 16) | (zn.hw() << 5) | zda.hw()
}
/// `bfdot zda.s, zn.h, zm.h`.
#[inline]
pub const fn bfdot(zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x6460_8000 | (zm.hw() << 16) | (zn.hw() << 5) | zda.hw()
}
/// `bfmmla zda.s, zn.h, zm.h`.
#[inline]
pub const fn bfmmla(zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x6460_e400 | (zm.hw() << 16) | (zn.hw() << 5) | zda.hw()
}
/// `bfmlalb zda.s, zn.h, zm.h`.
#[inline]
pub const fn bfmlalb(zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x64e0_8000 | (zm.hw() << 16) | (zn.hw() << 5) | zda.hw()
}
/// `bfmlalt zda.s, zn.h, zm.h`.
#[inline]
pub const fn bfmlalt(zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x64e0_8400 | (zm.hw() << 16) | (zn.hw() << 5) | zda.hw()
}

// --- Indexed-Lane FP, Complex FP & BF16 ---

/// `fmla zda.<h|s|d>, zn.<h|s|d>, zm.<h|s|d>[lane]`.
#[inline]
pub const fn fmla_lane(size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    0x6420_0000 | encode_same_lane(size, zm, lane) | (zn.hw() << 5) | zda.hw()
}
/// `fmls zda.<h|s|d>, zn.<h|s|d>, zm.<h|s|d>[lane]`.
#[inline]
pub const fn fmls_lane(size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    0x6420_0400 | encode_same_lane(size, zm, lane) | (zn.hw() << 5) | zda.hw()
}
/// `fmul zd.<h|s|d>, zn.<h|s|d>, zm.<h|s|d>[lane]`.
#[inline]
pub const fn fmul_lane(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    0x6420_2000 | encode_same_lane(size, zm, lane) | (zn.hw() << 5) | zd.hw()
}
/// `fcmla zda.<h|s>, zn.<h|s>, zm.<h|s>[lane], #<rot>` (`rot` in `0..=3`).
#[inline]
pub const fn fcmla_lane(size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8, rot: u8) -> u32 {
    assert!(rot <= 3);
    let hi = match size {
        SveSize::H => {
            assert!(lane <= 3);
            0x64a0_1000 | ((lane as u32) << 19) | (zm.hw3() << 16)
        }
        SveSize::S => {
            assert!(lane <= 1);
            0x64e0_1000 | ((lane as u32) << 20) | (zm.hw4() << 16)
        }
        _ => panic!("fcmla_lane supports only .h and .s"),
    };
    hi | ((rot as u32) << 10) | (zn.hw() << 5) | zda.hw()
}
/// `bfdot zda.s, zn.h, zm.h[lane]` (`lane` in `0..=3`, `zm` in `z0..=z7`).
#[inline]
pub const fn bfdot_lane(zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    assert!(lane <= 3);
    0x6460_4000 | ((lane as u32) << 19) | (zm.hw3() << 16) | (zn.hw() << 5) | zda.hw()
}
/// `bfmlalb zda.s, zn.h, zm.h[lane]` (`lane` in `0..=7`, `zm` in `z0..=z7`).
#[inline]
pub const fn bfmlalb_lane(zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    assert!(lane <= 7);
    let hi2 = ((lane as u32) >> 1) & 3;
    let lo1 = (lane as u32) & 1;
    0x64e0_4000 | (hi2 << 19) | (zm.hw3() << 16) | (lo1 << 11) | (zn.hw() << 5) | zda.hw()
}
/// `bfmlalt zda.s, zn.h, zm.h[lane]` (`lane` in `0..=7`, `zm` in `z0..=z7`).
#[inline]
pub const fn bfmlalt_lane(zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    assert!(lane <= 7);
    let hi2 = ((lane as u32) >> 1) & 3;
    let lo1 = (lane as u32) & 1;
    0x64e0_4400 | (hi2 << 19) | (zm.hw3() << 16) | (lo1 << 11) | (zn.hw() << 5) | zda.hw()
}

// --- Vector Permutes, Unpacks, Select, Extract & Table Lookup ---

/// `sel zd.<T>, pg, zn.<T>, zm.<T>`.
#[inline]
pub const fn sel(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    0x0520_c000
        | (size.enc() << 22)
        | (zm.hw() << 16)
        | (pg.hw() << 10)
        | (zn.hw() << 5)
        | zd.hw()
}

/// `ext zdn.b, zdn.b, zm.b, #imm8`.
#[inline]
pub const fn ext(zdn: ZReg, zm: ZReg, imm8: u8) -> u32 {
    let hi5 = ((imm8 as u32) >> 3) & 0x1f;
    let lo3 = (imm8 as u32) & 0x7;
    0x0520_0000 | (hi5 << 16) | (lo3 << 10) | (zm.hw() << 5) | zdn.hw()
}

/// `tbl zd.<T>, {zn.<T>}, zm.<T>` (single-register table lookup).
#[inline]
pub const fn tbl(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x0520_3000 | (size.enc() << 22) | (zm.hw() << 16) | (zn.hw() << 5) | zd.hw()
}

#[inline]
const fn perm_z(size: SveSize, opc: u32, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x0520_6000 | (size.enc() << 22) | (zm.hw() << 16) | (opc << 10) | (zn.hw() << 5) | zd.hw()
}

#[inline]
pub const fn zip1(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    perm_z(size, 0, zd, zn, zm)
}
#[inline]
pub const fn zip2(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    perm_z(size, 1, zd, zn, zm)
}
#[inline]
pub const fn uzp1(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    perm_z(size, 2, zd, zn, zm)
}
#[inline]
pub const fn uzp2(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    perm_z(size, 3, zd, zn, zm)
}
#[inline]
pub const fn trn1(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    perm_z(size, 4, zd, zn, zm)
}
#[inline]
pub const fn trn2(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    perm_z(size, 5, zd, zn, zm)
}

/// `rev zd.<T>, zn.<T>` (reverse vector elements).
#[inline]
pub const fn rev(size: SveSize, zd: ZReg, zn: ZReg) -> u32 {
    0x0538_3800 | (size.enc() << 22) | (zn.hw() << 5) | zd.hw()
}
/// `revb zd.<T>, pg/m, zn.<T>` (reverse bytes within elements).
#[inline]
pub const fn revb(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x0524_8000 | (size.enc() << 22) | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `revh zd.<T>, pg/m, zn.<T>` (reverse halfwords within elements).
#[inline]
pub const fn revh(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x0525_8000 | (size.enc() << 22) | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `revw zd.d, pg/m, zn.d` (reverse words within 64-bit elements).
#[inline]
pub const fn revw(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x05e6_8000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `compact zd.<s|d>, pg, zn.<s|d>`.
#[inline]
pub const fn compact(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x0521_8000 | (size.enc() << 22) | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `splice zdn.<T>, pg, zdn.<T>, zm.<T>`.
#[inline]
pub const fn splice(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    0x052c_8000 | (size.enc() << 22) | (pg.hw3() << 10) | (zm.hw() << 5) | zdn.hw()
}
/// `clasta zdn.<T>, pg, zdn.<T>, zm.<T>`.
#[inline]
pub const fn clasta_v(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    0x0528_8000 | (size.enc() << 22) | (pg.hw3() << 10) | (zm.hw() << 5) | zdn.hw()
}
/// `clasta rdn, pg, rdn, zm.<T>`.
#[inline]
pub const fn clasta_r(size: SveSize, rdn: Gpr, pg: PRegSve, zm: ZReg) -> u32 {
    debug_assert!(!rdn.is_sp());
    0x0530_a000 | (size.enc() << 22) | (pg.hw3() << 10) | (zm.hw() << 5) | rdn.hw()
}
/// `clastb zdn.<T>, pg, zdn.<T>, zm.<T>`.
#[inline]
pub const fn clastb_v(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    0x0529_8000 | (size.enc() << 22) | (pg.hw3() << 10) | (zm.hw() << 5) | zdn.hw()
}
/// `clastb rdn, pg, rdn, zm.<T>`.
#[inline]
pub const fn clastb_r(size: SveSize, rdn: Gpr, pg: PRegSve, zm: ZReg) -> u32 {
    debug_assert!(!rdn.is_sp());
    0x0531_a000 | (size.enc() << 22) | (pg.hw3() << 10) | (zm.hw() << 5) | rdn.hw()
}
/// `lasta vd, pg, zn.<T>` (scalar SIMD/FP result).
#[inline]
pub const fn lasta_v(size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x0522_8000 | (size.enc() << 22) | (pg.hw3() << 10) | (zn.hw() << 5) | vd.hw()
}
/// `lasta rd, pg, zn.<T>` (scalar GPR result).
#[inline]
pub const fn lasta_r(size: SveSize, rd: Gpr, pg: PRegSve, zn: ZReg) -> u32 {
    debug_assert!(!rd.is_sp());
    0x0520_a000 | (size.enc() << 22) | (pg.hw3() << 10) | (zn.hw() << 5) | rd.hw()
}
/// `lastb vd, pg, zn.<T>` (scalar SIMD/FP result).
#[inline]
pub const fn lastb_v(size: SveSize, vd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x0523_8000 | (size.enc() << 22) | (pg.hw3() << 10) | (zn.hw() << 5) | vd.hw()
}
/// `lastb rd, pg, zn.<T>` (scalar GPR result).
#[inline]
pub const fn lastb_r(size: SveSize, rd: Gpr, pg: PRegSve, zn: ZReg) -> u32 {
    debug_assert!(!rd.is_sp());
    0x0521_a000 | (size.enc() << 22) | (pg.hw3() << 10) | (zn.hw() << 5) | rd.hw()
}
/// `insr zdn.<T>, rm` (shift vector left and insert GPR into lane 0).
#[inline]
pub const fn insr_r(size: SveSize, zdn: ZReg, rm: Gpr) -> u32 {
    debug_assert!(!rm.is_sp());
    0x0524_3800 | (size.enc() << 22) | (rm.hw() << 5) | zdn.hw()
}
/// `insr zdn.<T>, vm` (shift vector left and insert scalar FP/SIMD into lane 0).
#[inline]
pub const fn insr_v(size: SveSize, zdn: ZReg, vm: ZReg) -> u32 {
    0x0534_3800 | (size.enc() << 22) | (vm.hw() << 5) | zdn.hw()
}
/// `sunpklo zd.<T>, zn.<T/2>`.
#[inline]
pub const fn sunpklo(size: SveSize, zd: ZReg, zn: ZReg) -> u32 {
    0x0530_3800 | (size.enc() << 22) | (zn.hw() << 5) | zd.hw()
}
/// `sunpkhi zd.<T>, zn.<T/2>`.
#[inline]
pub const fn sunpkhi(size: SveSize, zd: ZReg, zn: ZReg) -> u32 {
    0x0531_3800 | (size.enc() << 22) | (zn.hw() << 5) | zd.hw()
}
/// `uunpklo zd.<T>, zn.<T/2>`.
#[inline]
pub const fn uunpklo(size: SveSize, zd: ZReg, zn: ZReg) -> u32 {
    0x0532_3800 | (size.enc() << 22) | (zn.hw() << 5) | zd.hw()
}
/// `uunpkhi zd.<T>, zn.<T/2>`.
#[inline]
pub const fn uunpkhi(size: SveSize, zd: ZReg, zn: ZReg) -> u32 {
    0x0533_3800 | (size.enc() << 22) | (zn.hw() << 5) | zd.hw()
}
