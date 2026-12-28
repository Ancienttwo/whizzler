//! A64 SVE2, SVE2-AES, SVE2-SM4, SVE2-SHA3, and SVE2-BitPerm instruction encoders.

use super::int::encode_same_lane;
use super::{PRegSve, SveSize, ZReg};

// --- Narrowing High-Half Add/Sub (`addhnb/t`, `raddhnb/t`, `subhnb/t`, `rsubhnb/t`) ---

#[inline]
const fn sve2_hn(opc: u32, src_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x4520_6000 | (src_size.enc() << 22) | (zm.hw() << 16) | (opc << 10) | (zn.hw() << 5) | zd.hw()
}

#[inline]
pub const fn addhnb(src_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_hn(0, src_size, zd, zn, zm)
}
#[inline]
pub const fn addhnt(src_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_hn(1, src_size, zd, zn, zm)
}
#[inline]
pub const fn raddhnb(src_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_hn(2, src_size, zd, zn, zm)
}
#[inline]
pub const fn raddhnt(src_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_hn(3, src_size, zd, zn, zm)
}
#[inline]
pub const fn subhnb(src_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_hn(4, src_size, zd, zn, zm)
}
#[inline]
pub const fn subhnt(src_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_hn(5, src_size, zd, zn, zm)
}
#[inline]
pub const fn rsubhnb(src_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_hn(6, src_size, zd, zn, zm)
}
#[inline]
pub const fn rsubhnt(src_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_hn(7, src_size, zd, zn, zm)
}

// --- Add/Sub with Carry (`adclb/t`, `sbclb/t`) ---

#[inline]
pub const fn adclb(is_64: bool, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    let sz = if is_64 { 1u32 } else { 0u32 };
    0x4500_d000 | (sz << 22) | (zm.hw() << 16) | (zn.hw() << 5) | zda.hw()
}
#[inline]
pub const fn adclt(is_64: bool, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    let sz = if is_64 { 1u32 } else { 0u32 };
    0x4500_d400 | (sz << 22) | (zm.hw() << 16) | (zn.hw() << 5) | zda.hw()
}
#[inline]
pub const fn sbclb(is_64: bool, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    let sz = if is_64 { 1u32 } else { 0u32 };
    0x4580_d000 | (sz << 22) | (zm.hw() << 16) | (zn.hw() << 5) | zda.hw()
}
#[inline]
pub const fn sbclt(is_64: bool, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    let sz = if is_64 { 1u32 } else { 0u32 };
    0x4580_d400 | (sz << 22) | (zm.hw() << 16) | (zn.hw() << 5) | zda.hw()
}

// --- Pairwise Arithmetic (`addp`, `smaxp`/`umaxp`/`sminp`/`uminp`, `faddp`/`fmaxp`/`fminp`...) ---

#[inline]
const fn int_pair(opc: u32, size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    0x4410_a000 | (size.enc() << 22) | (opc << 16) | (pg.hw3() << 10) | (zm.hw() << 5) | zdn.hw()
}

#[inline]
pub const fn addp(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pair(0x1, size, zdn, pg, zm)
}
#[inline]
pub const fn smaxp(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pair(0x4, size, zdn, pg, zm)
}
#[inline]
pub const fn umaxp(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pair(0x5, size, zdn, pg, zm)
}
#[inline]
pub const fn sminp(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pair(0x6, size, zdn, pg, zm)
}
#[inline]
pub const fn uminp(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    int_pair(0x7, size, zdn, pg, zm)
}

#[inline]
const fn fp_pair(opc: u32, size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    0x6410_8000 | (size.enc() << 22) | (opc << 16) | (pg.hw3() << 10) | (zm.hw() << 5) | zdn.hw()
}

#[inline]
pub const fn faddp(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pair(0x0, size, zdn, pg, zm)
}
#[inline]
pub const fn fmaxnmp(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pair(0x4, size, zdn, pg, zm)
}
#[inline]
pub const fn fminnmp(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pair(0x5, size, zdn, pg, zm)
}
#[inline]
pub const fn fmaxp(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pair(0x6, size, zdn, pg, zm)
}
#[inline]
pub const fn fminp(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    fp_pair(0x7, size, zdn, pg, zm)
}

// --- Widening Add/Sub/AbsDiff/Mul (`saddlb/t`, `sabalb/t`, `smlalb/t`, `smullb/t`...) ---

#[inline]
const fn sve2_wide_bin(base: u32, dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    base | (dst_size.enc() << 22) | (zm.hw() << 16) | (zn.hw() << 5) | zd.hw()
}

#[inline]
pub const fn saba(size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_f800, size, zda, zn, zm)
}
#[inline]
pub const fn uaba(size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_fc00, size, zda, zn, zm)
}
#[inline]
pub const fn sabalb(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_c000, dst_size, zda, zn, zm)
}
#[inline]
pub const fn sabalt(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_c400, dst_size, zda, zn, zm)
}
#[inline]
pub const fn uabalb(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_c800, dst_size, zda, zn, zm)
}
#[inline]
pub const fn uabalt(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_cc00, dst_size, zda, zn, zm)
}
#[inline]
pub const fn sabdlb(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_3000, dst_size, zd, zn, zm)
}
#[inline]
pub const fn sabdlt(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_3400, dst_size, zd, zn, zm)
}
#[inline]
pub const fn uabdlb(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_3800, dst_size, zd, zn, zm)
}
#[inline]
pub const fn uabdlt(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_3c00, dst_size, zd, zn, zm)
}
#[inline]
pub const fn sadalp(dst_size: SveSize, zda: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x4404_a000 | (dst_size.enc() << 22) | (pg.hw3() << 10) | (zn.hw() << 5) | zda.hw()
}
#[inline]
pub const fn uadalp(dst_size: SveSize, zda: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x4405_a000 | (dst_size.enc() << 22) | (pg.hw3() << 10) | (zn.hw() << 5) | zda.hw()
}
#[inline]
pub const fn saddlb(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_0000, dst_size, zd, zn, zm)
}
#[inline]
pub const fn saddlt(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_0400, dst_size, zd, zn, zm)
}
#[inline]
pub const fn saddlbt(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_8000, dst_size, zd, zn, zm)
}
#[inline]
pub const fn uaddlb(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_0800, dst_size, zd, zn, zm)
}
#[inline]
pub const fn uaddlt(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_0c00, dst_size, zd, zn, zm)
}
#[inline]
pub const fn saddwb(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_4000, dst_size, zd, zn, zm)
}
#[inline]
pub const fn saddwt(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_4400, dst_size, zd, zn, zm)
}
#[inline]
pub const fn uaddwb(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_4800, dst_size, zd, zn, zm)
}
#[inline]
pub const fn uaddwt(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_4c00, dst_size, zd, zn, zm)
}
#[inline]
pub const fn ssublb(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_1000, dst_size, zd, zn, zm)
}
#[inline]
pub const fn ssublt(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_1400, dst_size, zd, zn, zm)
}
#[inline]
pub const fn ssublbt(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_8800, dst_size, zd, zn, zm)
}
#[inline]
pub const fn ssubltb(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_8c00, dst_size, zd, zn, zm)
}
#[inline]
pub const fn usublb(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_1800, dst_size, zd, zn, zm)
}
#[inline]
pub const fn usublt(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_1c00, dst_size, zd, zn, zm)
}
#[inline]
pub const fn ssubwb(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_5000, dst_size, zd, zn, zm)
}
#[inline]
pub const fn ssubwt(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_5400, dst_size, zd, zn, zm)
}
#[inline]
pub const fn usubwb(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_5800, dst_size, zd, zn, zm)
}
#[inline]
pub const fn usubwt(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_5c00, dst_size, zd, zn, zm)
}

// --- Halving Add/Sub, Saturating & Rounding Shifts ---

#[inline]
const fn sve2_pred_bin(opc: u32, size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    0x4400_8000 | (size.enc() << 22) | (opc << 16) | (pg.hw3() << 10) | (zm.hw() << 5) | zdn.hw()
}

#[inline]
pub const fn srshl(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sve2_pred_bin(0x02, size, zdn, pg, zm)
}
#[inline]
pub const fn urshl(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sve2_pred_bin(0x03, size, zdn, pg, zm)
}
#[inline]
pub const fn sqshl(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sve2_pred_bin(0x08, size, zdn, pg, zm)
}
#[inline]
pub const fn uqshl(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sve2_pred_bin(0x09, size, zdn, pg, zm)
}
#[inline]
pub const fn sqrshl(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sve2_pred_bin(0x0a, size, zdn, pg, zm)
}
#[inline]
pub const fn uqrshl(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sve2_pred_bin(0x0b, size, zdn, pg, zm)
}
#[inline]
pub const fn shadd(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sve2_pred_bin(0x10, size, zdn, pg, zm)
}
#[inline]
pub const fn uhadd(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sve2_pred_bin(0x11, size, zdn, pg, zm)
}
#[inline]
pub const fn shsub(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sve2_pred_bin(0x12, size, zdn, pg, zm)
}
#[inline]
pub const fn uhsub(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sve2_pred_bin(0x13, size, zdn, pg, zm)
}
#[inline]
pub const fn srhadd(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sve2_pred_bin(0x14, size, zdn, pg, zm)
}
#[inline]
pub const fn urhadd(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sve2_pred_bin(0x15, size, zdn, pg, zm)
}
#[inline]
pub const fn shsubr(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sve2_pred_bin(0x16, size, zdn, pg, zm)
}
#[inline]
pub const fn uhsubr(size: SveSize, zdn: ZReg, pg: PRegSve, zm: ZReg) -> u32 {
    sve2_pred_bin(0x17, size, zdn, pg, zm)
}

#[inline]
pub const fn sqabs(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x4408_a000 | (size.enc() << 22) | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn sqneg(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x4409_a000 | (size.enc() << 22) | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn urecpe(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x4480_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn ursqrte(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x4481_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}

// --- Widening / Saturating Multiplies ---

#[inline]
pub const fn smlalb(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4400_4000, dst_size, zda, zn, zm)
}
#[inline]
pub const fn smlalt(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4400_4400, dst_size, zda, zn, zm)
}
#[inline]
pub const fn umlalb(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4400_4800, dst_size, zda, zn, zm)
}
#[inline]
pub const fn umlalt(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4400_4c00, dst_size, zda, zn, zm)
}
#[inline]
pub const fn smlslb(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4400_5000, dst_size, zda, zn, zm)
}
#[inline]
pub const fn smlslt(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4400_5400, dst_size, zda, zn, zm)
}
#[inline]
pub const fn umlslb(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4400_5800, dst_size, zda, zn, zm)
}
#[inline]
pub const fn umlslt(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4400_5c00, dst_size, zda, zn, zm)
}
#[inline]
pub const fn smullb(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_7000, dst_size, zd, zn, zm)
}
#[inline]
pub const fn smullt(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_7400, dst_size, zd, zn, zm)
}
#[inline]
pub const fn umullb(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_7800, dst_size, zd, zn, zm)
}
#[inline]
pub const fn umullt(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_7c00, dst_size, zd, zn, zm)
}
#[inline]
pub const fn sqdmlalb(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4400_6000, dst_size, zda, zn, zm)
}
#[inline]
pub const fn sqdmlalt(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4400_6400, dst_size, zda, zn, zm)
}
#[inline]
pub const fn sqdmlalbt(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4400_0800, dst_size, zda, zn, zm)
}
#[inline]
pub const fn sqdmlslb(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4400_6800, dst_size, zda, zn, zm)
}
#[inline]
pub const fn sqdmlslt(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4400_6c00, dst_size, zda, zn, zm)
}
#[inline]
pub const fn sqdmlslbt(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4400_0c00, dst_size, zda, zn, zm)
}
#[inline]
pub const fn sqdmulh(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x0420_7000, size, zd, zn, zm)
}
#[inline]
pub const fn sqrdmulh(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x0420_7400, size, zd, zn, zm)
}
#[inline]
pub const fn sqrdmlah(size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4400_7000, size, zda, zn, zm)
}
#[inline]
pub const fn sqrdmlsh(size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4400_7400, size, zda, zn, zm)
}
#[inline]
pub const fn sqdmullb(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_6000, dst_size, zd, zn, zm)
}
#[inline]
pub const fn sqdmullt(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_6400, dst_size, zd, zn, zm)
}

// --- Immediate Shifts, Narrowing Shifts, and Saturating Narrowing Extract ---

#[inline]
const fn encode_sve2_shift_imm(size: SveSize, shift: u8, is_right: bool) -> u32 {
    let bits = size.bits() as u8;
    let val = if is_right {
        assert!(shift >= 1 && shift <= bits);
        (2 * bits as u32) - (shift as u32)
    } else {
        assert!(shift < bits);
        (bits as u32) + (shift as u32)
    };
    let tszh = (val >> 5) & 0x3;
    let tszl = (val >> 3) & 0x3;
    let imm3 = val & 0x7;
    (tszh << 22) | (tszl << 19) | (imm3 << 16)
}

/// Narrowing right shift `imm` encoding: `src_size` is `H`/`S`/`D`, `shift` in `1..=(src_bits/2)`.
#[inline]
const fn encode_narrow_shift_imm(src_size: SveSize, shift: u8) -> u32 {
    let half = (src_size.bits() / 2) as u8;
    assert!(half >= 8 && shift >= 1 && shift <= half);
    let val = (2 * half as u32) - (shift as u32);
    let tszh = (val >> 5) & 0x1;
    let tszl = (val >> 3) & 0x3;
    let imm3 = val & 0x7;
    (tszh << 22) | (tszl << 19) | (imm3 << 16)
}

/// `srshr zdn.<T>, pg/m, zdn.<T>, #shift` (predicated signed rounding shift right).
#[inline]
pub const fn srshr_imm_m(size: SveSize, zdn: ZReg, pg: PRegSve, shift: u8) -> u32 {
    let bits = size.bits() as u8;
    assert!(shift >= 1 && shift <= bits);
    let val = (2 * bits as u32) - (shift as u32);
    let tszh = (val >> 5) & 0x3;
    let tszl = (val >> 3) & 0x3;
    let imm3 = val & 0x7;
    0x040c_8000 | (tszh << 22) | (pg.hw3() << 10) | (tszl << 8) | (imm3 << 5) | zdn.hw()
}
/// `urshr zdn.<T>, pg/m, zdn.<T>, #shift` (predicated unsigned rounding shift right).
#[inline]
pub const fn urshr_imm_m(size: SveSize, zdn: ZReg, pg: PRegSve, shift: u8) -> u32 {
    let bits = size.bits() as u8;
    assert!(shift >= 1 && shift <= bits);
    let val = (2 * bits as u32) - (shift as u32);
    let tszh = (val >> 5) & 0x3;
    let tszl = (val >> 3) & 0x3;
    let imm3 = val & 0x7;
    0x040d_8000 | (tszh << 22) | (pg.hw3() << 10) | (tszl << 8) | (imm3 << 5) | zdn.hw()
}
/// `sqshlu zdn.<T>, pg/m, zdn.<T>, #shift` (predicated signed saturating shift left unsigned).
#[inline]
pub const fn sqshlu_imm_m(size: SveSize, zdn: ZReg, pg: PRegSve, shift: u8) -> u32 {
    let bits = size.bits() as u8;
    assert!(shift < bits);
    let val = (bits as u32) + (shift as u32);
    let tszh = (val >> 5) & 0x3;
    let tszl = (val >> 3) & 0x3;
    let imm3 = val & 0x7;
    0x040f_8000 | (tszh << 22) | (pg.hw3() << 10) | (tszl << 8) | (imm3 << 5) | zdn.hw()
}

/// `sshllb zd.<T>, zn.<T/2>, #shift`.
#[inline]
pub const fn sshllb(dst_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    let src_bits = (dst_size.bits() / 2) as u8;
    assert!(src_bits >= 8 && shift < src_bits);
    let val = (src_bits as u32) + (shift as u32);
    let tszh = (val >> 5) & 0x1;
    let tszl = (val >> 3) & 0x3;
    let imm3 = val & 0x7;
    0x4500_a000 | (tszh << 22) | (tszl << 19) | (imm3 << 16) | (zn.hw() << 5) | zd.hw()
}
/// `sshllt zd.<T>, zn.<T/2>, #shift`.
#[inline]
pub const fn sshllt(dst_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    sshllb(dst_size, zd, zn, shift) | 0x0000_0400
}
/// `ushllb zd.<T>, zn.<T/2>, #shift`.
#[inline]
pub const fn ushllb(dst_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    sshllb(dst_size, zd, zn, shift) | 0x0000_0800
}
/// `ushllt zd.<T>, zn.<T/2>, #shift`.
#[inline]
pub const fn ushllt(dst_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    sshllb(dst_size, zd, zn, shift) | 0x0000_0c00
}

#[inline]
pub const fn ssra(size: SveSize, zda: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4500_e000 | encode_sve2_shift_imm(size, shift, true) | (zn.hw() << 5) | zda.hw()
}
#[inline]
pub const fn usra(size: SveSize, zda: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4500_e400 | encode_sve2_shift_imm(size, shift, true) | (zn.hw() << 5) | zda.hw()
}
#[inline]
pub const fn srsra(size: SveSize, zda: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4500_e800 | encode_sve2_shift_imm(size, shift, true) | (zn.hw() << 5) | zda.hw()
}
#[inline]
pub const fn ursra(size: SveSize, zda: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4500_ec00 | encode_sve2_shift_imm(size, shift, true) | (zn.hw() << 5) | zda.hw()
}
#[inline]
pub const fn sli(size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4500_f400 | encode_sve2_shift_imm(size, shift, false) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn sri(size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4500_f000 | encode_sve2_shift_imm(size, shift, true) | (zn.hw() << 5) | zd.hw()
}

#[inline]
pub const fn shrnb(src_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4520_1000 | encode_narrow_shift_imm(src_size, shift) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn shrnt(src_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4520_1400 | encode_narrow_shift_imm(src_size, shift) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn rshrnb(src_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4520_1800 | encode_narrow_shift_imm(src_size, shift) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn rshrnt(src_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4520_1c00 | encode_narrow_shift_imm(src_size, shift) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn sqshrnb(src_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4520_2000 | encode_narrow_shift_imm(src_size, shift) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn sqshrnt(src_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4520_2400 | encode_narrow_shift_imm(src_size, shift) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn sqrshrnb(src_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4520_2800 | encode_narrow_shift_imm(src_size, shift) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn sqrshrnt(src_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4520_2c00 | encode_narrow_shift_imm(src_size, shift) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn uqshrnb(src_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4520_3000 | encode_narrow_shift_imm(src_size, shift) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn uqshrnt(src_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4520_3400 | encode_narrow_shift_imm(src_size, shift) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn uqrshrnb(src_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4520_3800 | encode_narrow_shift_imm(src_size, shift) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn uqrshrnt(src_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4520_3c00 | encode_narrow_shift_imm(src_size, shift) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn sqshrunb(src_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4520_0000 | encode_narrow_shift_imm(src_size, shift) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn sqshrunt(src_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4520_0400 | encode_narrow_shift_imm(src_size, shift) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn sqrshrunb(src_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4520_0800 | encode_narrow_shift_imm(src_size, shift) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn sqrshrunt(src_size: SveSize, zd: ZReg, zn: ZReg, shift: u8) -> u32 {
    0x4520_0c00 | encode_narrow_shift_imm(src_size, shift) | (zn.hw() << 5) | zd.hw()
}

#[inline]
const fn encode_qxtn_tsz(src_size: SveSize) -> u32 {
    match src_size {
        SveSize::H => 0b001,
        SveSize::S => 0b010,
        SveSize::D => 0b100,
        SveSize::B => panic!("qxtn requires src_size >= H"),
    }
}

#[inline]
const fn qxtn_base(opc: u32, src_size: SveSize, zd: ZReg, zn: ZReg) -> u32 {
    let tsz = encode_qxtn_tsz(src_size);
    let tszh = (tsz >> 2) & 1;
    let tszl = tsz & 3;
    0x4520_4000 | (tszh << 22) | (tszl << 19) | (opc << 10) | (zn.hw() << 5) | zd.hw()
}

#[inline]
pub const fn sqxtnb(src_size: SveSize, zd: ZReg, zn: ZReg) -> u32 {
    qxtn_base(0, src_size, zd, zn)
}
#[inline]
pub const fn sqxtnt(src_size: SveSize, zd: ZReg, zn: ZReg) -> u32 {
    qxtn_base(1, src_size, zd, zn)
}
#[inline]
pub const fn uqxtnb(src_size: SveSize, zd: ZReg, zn: ZReg) -> u32 {
    qxtn_base(2, src_size, zd, zn)
}
#[inline]
pub const fn uqxtnt(src_size: SveSize, zd: ZReg, zn: ZReg) -> u32 {
    qxtn_base(3, src_size, zd, zn)
}
#[inline]
pub const fn sqxtunb(src_size: SveSize, zd: ZReg, zn: ZReg) -> u32 {
    qxtn_base(4, src_size, zd, zn)
}
#[inline]
pub const fn sqxtunt(src_size: SveSize, zd: ZReg, zn: ZReg) -> u32 {
    qxtn_base(5, src_size, zd, zn)
}

// --- Ternary Bitwise (`bsl`, `eor3`, `bcax`, `xar`) & BitPerm (`bdep`/`bext`/`bgrp`) ---

#[inline]
pub const fn bsl(zdn: ZReg, zm: ZReg, zk: ZReg) -> u32 {
    0x0420_3c00 | (zm.hw() << 16) | (zk.hw() << 5) | zdn.hw()
}
#[inline]
pub const fn bsl1n(zdn: ZReg, zm: ZReg, zk: ZReg) -> u32 {
    0x0460_3c00 | (zm.hw() << 16) | (zk.hw() << 5) | zdn.hw()
}
#[inline]
pub const fn bsl2n(zdn: ZReg, zm: ZReg, zk: ZReg) -> u32 {
    0x04a0_3c00 | (zm.hw() << 16) | (zk.hw() << 5) | zdn.hw()
}
#[inline]
pub const fn nbsl(zdn: ZReg, zm: ZReg, zk: ZReg) -> u32 {
    0x04e0_3c00 | (zm.hw() << 16) | (zk.hw() << 5) | zdn.hw()
}
#[inline]
pub const fn eor3(zdn: ZReg, zm: ZReg, zk: ZReg) -> u32 {
    0x0420_3800 | (zm.hw() << 16) | (zk.hw() << 5) | zdn.hw()
}
#[inline]
pub const fn bcax(zdn: ZReg, zm: ZReg, zk: ZReg) -> u32 {
    0x0460_3800 | (zm.hw() << 16) | (zk.hw() << 5) | zdn.hw()
}
#[inline]
pub const fn xar(size: SveSize, zdn: ZReg, zm: ZReg, rot: u8) -> u32 {
    0x0420_3400 | encode_sve2_shift_imm(size, rot, true) | (zm.hw() << 5) | zdn.hw()
}
#[inline]
pub const fn eorbt(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_9000, size, zd, zn, zm)
}
#[inline]
pub const fn eortb(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_9400, size, zd, zn, zm)
}
/// `bext zd.<T>, zn.<T>, zm.<T>` (`sve2-bitperm`).
#[inline]
pub const fn bext(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_b000, size, zd, zn, zm)
}
/// `bdep zd.<T>, zn.<T>, zm.<T>` (`sve2-bitperm`).
#[inline]
pub const fn bdep(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_b400, size, zd, zn, zm)
}
/// `bgrp zd.<T>, zn.<T>, zm.<T>` (`sve2-bitperm`).
#[inline]
pub const fn bgrp(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_b800, size, zd, zn, zm)
}

// --- Complex Integer, Histogram, Match, Polynomial & Crypto Extensions ---

#[inline]
pub const fn cadd(size: SveSize, zdn: ZReg, zm: ZReg, rot270: bool) -> u32 {
    let r = if rot270 { 1u32 } else { 0u32 };
    0x4500_d800 | (size.enc() << 22) | (r << 10) | (zm.hw() << 5) | zdn.hw()
}
#[inline]
pub const fn sqcadd(size: SveSize, zdn: ZReg, zm: ZReg, rot270: bool) -> u32 {
    let r = if rot270 { 1u32 } else { 0u32 };
    0x4501_d800 | (size.enc() << 22) | (r << 10) | (zm.hw() << 5) | zdn.hw()
}
#[inline]
pub const fn cdot(size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, rot: u8) -> u32 {
    assert!(rot <= 3);
    0x4400_1000
        | (size.enc() << 22)
        | (zm.hw() << 16)
        | ((rot as u32) << 10)
        | (zn.hw() << 5)
        | zda.hw()
}
#[inline]
pub const fn cmla(size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, rot: u8) -> u32 {
    assert!(rot <= 3);
    0x4400_2000
        | (size.enc() << 22)
        | (zm.hw() << 16)
        | ((rot as u32) << 10)
        | (zn.hw() << 5)
        | zda.hw()
}
#[inline]
pub const fn sqrdcmlah(size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, rot: u8) -> u32 {
    assert!(rot <= 3);
    0x4400_3000
        | (size.enc() << 22)
        | (zm.hw() << 16)
        | ((rot as u32) << 10)
        | (zn.hw() << 5)
        | zda.hw()
}
#[inline]
pub const fn histcnt(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    0x4520_c000
        | (size.enc() << 22)
        | (zm.hw() << 16)
        | (pg.hw3() << 10)
        | (zn.hw() << 5)
        | zd.hw()
}
#[inline]
pub const fn histseg(zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x4520_a000 | (zm.hw() << 16) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn match_sve2(size: SveSize, pd: PRegSve, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    0x4520_8000
        | (size.enc() << 22)
        | (zm.hw() << 16)
        | (pg.hw3() << 10)
        | (zn.hw() << 5)
        | pd.hw()
}
#[inline]
pub const fn nmatch_sve2(size: SveSize, pd: PRegSve, pg: PRegSve, zn: ZReg, zm: ZReg) -> u32 {
    0x4520_8010
        | (size.enc() << 22)
        | (zm.hw() << 16)
        | (pg.hw3() << 10)
        | (zn.hw() << 5)
        | pd.hw()
}
#[inline]
pub const fn pmul(zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x0420_6400 | (zm.hw() << 16) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn pmullb(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_6800, dst_size, zd, zn, zm)
}
#[inline]
pub const fn pmullt(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    sve2_wide_bin(0x4500_6c00, dst_size, zd, zn, zm)
}
/// `aese zdn.b, zdn.b, zm.b` (`sve2-aes`).
#[inline]
pub const fn aese(zdn: ZReg, zm: ZReg) -> u32 {
    0x4522_e000 | (zm.hw() << 5) | zdn.hw()
}
/// `aesd zdn.b, zdn.b, zm.b` (`sve2-aes`).
#[inline]
pub const fn aesd(zdn: ZReg, zm: ZReg) -> u32 {
    0x4522_e400 | (zm.hw() << 5) | zdn.hw()
}
/// `aesmc zdn.b, zdn.b` (`sve2-aes`).
#[inline]
pub const fn aesmc(zdn: ZReg) -> u32 {
    0x4520_e000 | zdn.hw()
}
/// `aesimc zdn.b, zdn.b` (`sve2-aes`).
#[inline]
pub const fn aesimc(zdn: ZReg) -> u32 {
    0x4520_e400 | zdn.hw()
}
/// `sm4e zdn.s, zdn.s, zm.s` (`sve2-sm4`).
#[inline]
pub const fn sm4e(zdn: ZReg, zm: ZReg) -> u32 {
    0x4523_e000 | (zm.hw() << 5) | zdn.hw()
}
/// `sm4ekey zd.s, zn.s, zm.s` (`sve2-sm4`).
#[inline]
pub const fn sm4ekey(zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x4520_f000 | (zm.hw() << 16) | (zn.hw() << 5) | zd.hw()
}
/// `rax1 zd.d, zn.d, zm.d` (`sve2-sha3`).
#[inline]
pub const fn rax1(zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x4520_f400 | (zm.hw() << 16) | (zn.hw() << 5) | zd.hw()
}

// --- SVE2 Table & FP Conversions ---

/// `tbl zd.<T>, {zn.<T>, zn+1.<T>}, zm.<T>` (2-register table lookup).
#[inline]
pub const fn tbl2(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x0520_2800 | (size.enc() << 22) | (zm.hw() << 16) | (zn.hw() << 5) | zd.hw()
}
/// `tbx zd.<T>, zn.<T>, zm.<T>` (table lookup with merging).
#[inline]
pub const fn tbx(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg) -> u32 {
    0x0520_2c00 | (size.enc() << 22) | (zm.hw() << 16) | (zn.hw() << 5) | zd.hw()
}
/// `fcvtlt zd.d, pg/m, zn.s`.
#[inline]
pub const fn fcvtlt_f64_f32(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x64cb_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvtnt zd.s, pg/m, zn.d`.
#[inline]
pub const fn fcvtnt_f32_f64(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x64ca_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvtx zd.s, pg/m, zn.d` (round to odd).
#[inline]
pub const fn fcvtx_f32_f64(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x650a_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `fcvtxnt zd.s, pg/m, zn.d` (round to odd into top elements).
#[inline]
pub const fn fcvtxnt_f32_f64(zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    0x640a_a000 | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}
/// `flogb zd.<h|s|d>, pg/m, zn.<h|s|d>`.
#[inline]
pub const fn flogb(size: SveSize, zd: ZReg, pg: PRegSve, zn: ZReg) -> u32 {
    let base = match size {
        SveSize::H => 0x651a_a000,
        SveSize::S => 0x651c_a000,
        SveSize::D => 0x651e_a000,
        SveSize::B => panic!("flogb does not support .b"),
    };
    base | (pg.hw3() << 10) | (zn.hw() << 5) | zd.hw()
}

// --- SVE2 Indexed-Lane Widening, Saturating & Complex Multiplies ---

#[inline]
const fn encode_wide_lane(dst_size: SveSize, zm: ZReg, lane: u8) -> u32 {
    match dst_size {
        SveSize::S => {
            assert!(lane <= 7, "SVE2 widening .s lane index must be in 0..=7");
            let hi2 = ((lane as u32) >> 1) & 3;
            let lo1 = (lane as u32) & 1;
            (2u32 << 22) | (hi2 << 19) | (zm.hw3() << 16) | (lo1 << 11)
        }
        SveSize::D => {
            assert!(lane <= 3, "SVE2 widening .d lane index must be in 0..=3");
            let hi1 = ((lane as u32) >> 1) & 1;
            let lo1 = (lane as u32) & 1;
            (3u32 << 22) | (hi1 << 20) | (zm.hw4() << 16) | (lo1 << 11)
        }
        _ => panic!("SVE2 widening indexed-lane op requires dst_size S or D"),
    }
}

#[inline]
const fn wide_lane_op(base: u32, dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    base | encode_wide_lane(dst_size, zm, lane) | (zn.hw() << 5) | zd.hw()
}

#[inline]
pub const fn smullb_lane(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_c000, dst_size, zd, zn, zm, lane)
}
#[inline]
pub const fn smullt_lane(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_c400, dst_size, zd, zn, zm, lane)
}
#[inline]
pub const fn umullb_lane(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_d000, dst_size, zd, zn, zm, lane)
}
#[inline]
pub const fn umullt_lane(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_d400, dst_size, zd, zn, zm, lane)
}
#[inline]
pub const fn smlalb_lane(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_8000, dst_size, zda, zn, zm, lane)
}
#[inline]
pub const fn smlalt_lane(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_8400, dst_size, zda, zn, zm, lane)
}
#[inline]
pub const fn umlalb_lane(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_9000, dst_size, zda, zn, zm, lane)
}
#[inline]
pub const fn umlalt_lane(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_9400, dst_size, zda, zn, zm, lane)
}
#[inline]
pub const fn smlslb_lane(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_a000, dst_size, zda, zn, zm, lane)
}
#[inline]
pub const fn smlslt_lane(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_a400, dst_size, zda, zn, zm, lane)
}
#[inline]
pub const fn umlslb_lane(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_b000, dst_size, zda, zn, zm, lane)
}
#[inline]
pub const fn umlslt_lane(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_b400, dst_size, zda, zn, zm, lane)
}
#[inline]
pub const fn sqdmullb_lane(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_e000, dst_size, zd, zn, zm, lane)
}
#[inline]
pub const fn sqdmullt_lane(dst_size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_e400, dst_size, zd, zn, zm, lane)
}
#[inline]
pub const fn sqdmlalb_lane(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_2000, dst_size, zda, zn, zm, lane)
}
#[inline]
pub const fn sqdmlalt_lane(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_2400, dst_size, zda, zn, zm, lane)
}
#[inline]
pub const fn sqdmlslb_lane(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_3000, dst_size, zda, zn, zm, lane)
}
#[inline]
pub const fn sqdmlslt_lane(dst_size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    wide_lane_op(0x4420_3400, dst_size, zda, zn, zm, lane)
}
#[inline]
pub const fn sqdmulh_lane(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    0x4420_f000 | encode_same_lane(size, zm, lane) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn sqrdmulh_lane(size: SveSize, zd: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    0x4420_f400 | encode_same_lane(size, zm, lane) | (zn.hw() << 5) | zd.hw()
}
#[inline]
pub const fn sqrdmlah_lane(size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    0x4420_1000 | encode_same_lane(size, zm, lane) | (zn.hw() << 5) | zda.hw()
}
#[inline]
pub const fn sqrdmlsh_lane(size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8) -> u32 {
    0x4420_1400 | encode_same_lane(size, zm, lane) | (zn.hw() << 5) | zda.hw()
}

/// `cdot zda.<s|d>, zn.<b|h>, zm.<b|h>[lane], #<rot>` (`rot` in `0..=3`).
#[inline]
pub const fn cdot_lane(size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8, rot: u8) -> u32 {
    assert!(rot <= 3);
    let hi = match size {
        SveSize::S => {
            assert!(lane <= 3);
            0x44a0_4000 | ((lane as u32) << 19) | (zm.hw3() << 16)
        }
        SveSize::D => {
            assert!(lane <= 1);
            0x44e0_4000 | ((lane as u32) << 20) | (zm.hw4() << 16)
        }
        _ => panic!("cdot_lane supports only .s and .d"),
    };
    hi | ((rot as u32) << 10) | (zn.hw() << 5) | zda.hw()
}

/// `cmla zda.<h|s>, zn.<h|s>, zm.<h|s>[lane], #<rot>` (`rot` in `0..=3`).
#[inline]
pub const fn cmla_lane(size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8, rot: u8) -> u32 {
    assert!(rot <= 3);
    let hi = match size {
        SveSize::H => {
            assert!(lane <= 3);
            0x44a0_6000 | ((lane as u32) << 19) | (zm.hw3() << 16)
        }
        SveSize::S => {
            assert!(lane <= 1);
            0x44e0_6000 | ((lane as u32) << 20) | (zm.hw4() << 16)
        }
        _ => panic!("cmla_lane supports only .h and .s"),
    };
    hi | ((rot as u32) << 10) | (zn.hw() << 5) | zda.hw()
}

/// `sqrdcmlah zda.<h|s>, zn.<h|s>, zm.<h|s>[lane], #<rot>` (`rot` in `0..=3`).
#[inline]
pub const fn sqrdcmlah_lane(size: SveSize, zda: ZReg, zn: ZReg, zm: ZReg, lane: u8, rot: u8) -> u32 {
    assert!(rot <= 3);
    let hi = match size {
        SveSize::H => {
            assert!(lane <= 3);
            0x44a0_7000 | ((lane as u32) << 19) | (zm.hw3() << 16)
        }
        SveSize::S => {
            assert!(lane <= 1);
            0x44e0_7000 | ((lane as u32) << 20) | (zm.hw4() << 16)
        }
        _ => panic!("sqrdcmlah_lane supports only .h and .s"),
    };
    hi | ((rot as u32) << 10) | (zn.hw() << 5) | zda.hw()
}
