//! A64 SVE & SVE2 memory instruction encoders:
//! - Unpredicated scalable register spill/reload (`ldr`/`str zt/pt, [xn, #imm, mul vl]`)
//! - Contiguous `ld1`/`st1`/`ldff1`/`ldnf1`/`ldnt1`/`stnt1`/`ld1r*`/`ld2..4`/`st2..4`
//! - Gather loads & scatter stores (32-bit/64-bit vector offsets and vector-base+imm)
//! - SVE prefetches (`prfb`/`prfh`/`prfw`/`prfd`)

use super::{PRegSve, SvePrfOp, SveSize, ZReg};
use crate::enc::Gpr;

/// Splits a signed 9-bit `mul vl` immediate (`-256..=255`) into `(hi6 << 16) | (lo3 << 10)`.
#[inline]
const fn encode_vl_imm9(imm9: i16) -> u32 {
    assert!(
        imm9 >= -256 && imm9 <= 255,
        "SVE ldr/str mul vl immediate out of range (-256..=255)"
    );
    let u = (imm9 as u32) & 0x1ff;
    ((u >> 3) << 16) | ((u & 0x7) << 10)
}

/// `ldr zt, [xn|sp, #imm9, mul vl]` (unpredicated scalable vector reload).
#[inline]
pub const fn ldr_z(zt: ZReg, xn: Gpr, imm9: i16) -> u32 {
    debug_assert!(!xn.is_zr());
    0x8580_4000 | encode_vl_imm9(imm9) | (xn.hw() << 5) | zt.hw()
}

/// `str zt, [xn|sp, #imm9, mul vl]` (unpredicated scalable vector spill).
#[inline]
pub const fn str_z(zt: ZReg, xn: Gpr, imm9: i16) -> u32 {
    debug_assert!(!xn.is_zr());
    0xe580_4000 | encode_vl_imm9(imm9) | (xn.hw() << 5) | zt.hw()
}

/// `ldr pt, [xn|sp, #imm9, mul vl]` (unpredicated predicate register reload).
#[inline]
pub const fn ldr_p(pt: PRegSve, xn: Gpr, imm9: i16) -> u32 {
    debug_assert!(!xn.is_zr());
    0x8580_0000 | encode_vl_imm9(imm9) | (xn.hw() << 5) | pt.hw()
}

/// `str pt, [xn|sp, #imm9, mul vl]` (unpredicated predicate register spill).
#[inline]
pub const fn str_p(pt: PRegSve, xn: Gpr, imm9: i16) -> u32 {
    debug_assert!(!xn.is_zr());
    0xe580_0000 | encode_vl_imm9(imm9) | (xn.hw() << 5) | pt.hw()
}

/// 4-bit `dtype` encoding for contiguous SVE `ld1*` / `ldff1*` / `ldnf1*` loads.
///
/// Pairs `(mem_size, reg_size, signed_ext)` -> `0..=15`.
#[inline]
pub const fn ld1_dtype(mem_size: SveSize, reg_size: SveSize, signed_ext: bool) -> u32 {
    match (mem_size, reg_size, signed_ext) {
        (SveSize::B, SveSize::B, _) => 0b0000,
        (SveSize::B, SveSize::H, false) => 0b0001,
        (SveSize::B, SveSize::S, false) => 0b0010,
        (SveSize::B, SveSize::D, false) => 0b0011,
        (SveSize::H, SveSize::H, _) => 0b0101,
        (SveSize::H, SveSize::S, false) => 0b0110,
        (SveSize::H, SveSize::D, false) => 0b0111,
        (SveSize::S, SveSize::S, _) => 0b1010,
        (SveSize::S, SveSize::D, false) => 0b1011,
        (SveSize::D, SveSize::D, _) => 0b1111,
        (SveSize::S, SveSize::D, true) => 0b0100,
        (SveSize::H, SveSize::D, true) => 0b1000,
        (SveSize::H, SveSize::S, true) => 0b1001,
        (SveSize::B, SveSize::D, true) => 0b1100,
        (SveSize::B, SveSize::S, true) => 0b1101,
        (SveSize::B, SveSize::H, true) => 0b1110,
        _ => panic!("invalid ld1 (mem_size, reg_size, signed_ext) combination"),
    }
}

/// 4-bit `dtype` encoding for contiguous SVE `st1*` stores (`mem_size <= reg_size`).
#[inline]
pub const fn st1_dtype(mem_size: SveSize, reg_size: SveSize) -> u32 {
    match (mem_size, reg_size) {
        (SveSize::B, SveSize::B) => 0b0000,
        (SveSize::B, SveSize::H) => 0b0001,
        (SveSize::B, SveSize::S) => 0b0010,
        (SveSize::B, SveSize::D) => 0b0011,
        (SveSize::H, SveSize::H) => 0b0101,
        (SveSize::H, SveSize::S) => 0b0110,
        (SveSize::H, SveSize::D) => 0b0111,
        (SveSize::S, SveSize::S) => 0b1010,
        (SveSize::S, SveSize::D) => 0b1011,
        (SveSize::D, SveSize::D) => 0b1111,
        _ => panic!("invalid st1 (mem_size, reg_size) combination"),
    }
}

/// `ld1{b,h,w,d,sb,sh,sw} {zt.<T>}, pg/z, [xn|sp, #imm4, mul vl]` (`imm4` in `-8..=7`).
#[inline]
pub const fn ld1_imm(
    mem_size: SveSize,
    reg_size: SveSize,
    signed_ext: bool,
    zt: ZReg,
    pg: PRegSve,
    xn: Gpr,
    imm4: i8,
) -> u32 {
    assert!(imm4 >= -8 && imm4 <= 7, "ld1 imm4 out of range (-8..=7)");
    debug_assert!(!xn.is_zr());
    let dtype = ld1_dtype(mem_size, reg_size, signed_ext);
    0xa400_a000
        | (dtype << 21)
        | (((imm4 as u32) & 0xf) << 16)
        | (pg.hw3() << 10)
        | (xn.hw() << 5)
        | zt.hw()
}

/// `ld1{b,h,w,d,sb,sh,sw} {zt.<T>}, pg/z, [xn|sp, xm, lsl #msz]` (scalar + scalar).
#[inline]
pub const fn ld1_reg(
    mem_size: SveSize,
    reg_size: SveSize,
    signed_ext: bool,
    zt: ZReg,
    pg: PRegSve,
    xn: Gpr,
    xm: Gpr,
) -> u32 {
    debug_assert!(!xn.is_zr() && !xm.is_sp() && !xm.is_zr());
    let dtype = ld1_dtype(mem_size, reg_size, signed_ext);
    0xa400_4000 | (dtype << 21) | (xm.hw() << 16) | (pg.hw3() << 10) | (xn.hw() << 5) | zt.hw()
}

/// `st1{b,h,w,d} {zt.<T>}, pg, [xn|sp, #imm4, mul vl]` (`imm4` in `-8..=7`).
#[inline]
pub const fn st1_imm(
    mem_size: SveSize,
    reg_size: SveSize,
    zt: ZReg,
    pg: PRegSve,
    xn: Gpr,
    imm4: i8,
) -> u32 {
    assert!(imm4 >= -8 && imm4 <= 7, "st1 imm4 out of range (-8..=7)");
    debug_assert!(!xn.is_zr());
    let dtype = st1_dtype(mem_size, reg_size);
    0xe400_e000
        | (dtype << 21)
        | (((imm4 as u32) & 0xf) << 16)
        | (pg.hw3() << 10)
        | (xn.hw() << 5)
        | zt.hw()
}

/// `st1{b,h,w,d} {zt.<T>}, pg, [xn|sp, xm, lsl #msz]` (scalar + scalar).
#[inline]
pub const fn st1_reg(
    mem_size: SveSize,
    reg_size: SveSize,
    zt: ZReg,
    pg: PRegSve,
    xn: Gpr,
    xm: Gpr,
) -> u32 {
    debug_assert!(!xn.is_zr() && !xm.is_sp() && !xm.is_zr());
    let dtype = st1_dtype(mem_size, reg_size);
    0xe400_4000 | (dtype << 21) | (xm.hw() << 16) | (pg.hw3() << 10) | (xn.hw() << 5) | zt.hw()
}

/// `ldff1{b,h,w,d,sb,sh,sw} {zt.<T>}, pg/z, [xn|sp, xm]` (`xm = Gpr::ZR` encodes `[xn]`).
#[inline]
pub const fn ldff1_reg(
    mem_size: SveSize,
    reg_size: SveSize,
    signed_ext: bool,
    zt: ZReg,
    pg: PRegSve,
    xn: Gpr,
    xm: Gpr,
) -> u32 {
    debug_assert!(!xn.is_zr() && !xm.is_sp());
    let dtype = ld1_dtype(mem_size, reg_size, signed_ext);
    0xa400_6000 | (dtype << 21) | (xm.hw() << 16) | (pg.hw3() << 10) | (xn.hw() << 5) | zt.hw()
}

/// `ldnf1{b,h,w,d,sb,sh,sw} {zt.<T>}, pg/z, [xn|sp, #imm4, mul vl]`.
#[inline]
pub const fn ldnf1_imm(
    mem_size: SveSize,
    reg_size: SveSize,
    signed_ext: bool,
    zt: ZReg,
    pg: PRegSve,
    xn: Gpr,
    imm4: i8,
) -> u32 {
    assert!(imm4 >= -8 && imm4 <= 7, "ldnf1 imm4 out of range (-8..=7)");
    debug_assert!(!xn.is_zr());
    let dtype = ld1_dtype(mem_size, reg_size, signed_ext);
    0xa410_a000
        | (dtype << 21)
        | (((imm4 as u32) & 0xf) << 16)
        | (pg.hw3() << 10)
        | (xn.hw() << 5)
        | zt.hw()
}

/// `ldnt1{b,h,w,d} {zt.<T>}, pg/z, [xn|sp, #imm4, mul vl]`.
#[inline]
pub const fn ldnt1_imm(size: SveSize, zt: ZReg, pg: PRegSve, xn: Gpr, imm4: i8) -> u32 {
    assert!(imm4 >= -8 && imm4 <= 7, "ldnt1 imm4 out of range (-8..=7)");
    debug_assert!(!xn.is_zr());
    0xa400_e000
        | (size.enc() << 23)
        | (((imm4 as u32) & 0xf) << 16)
        | (pg.hw3() << 10)
        | (xn.hw() << 5)
        | zt.hw()
}

/// `stnt1{b,h,w,d} {zt.<T>}, pg, [xn|sp, #imm4, mul vl]`.
#[inline]
pub const fn stnt1_imm(size: SveSize, zt: ZReg, pg: PRegSve, xn: Gpr, imm4: i8) -> u32 {
    assert!(imm4 >= -8 && imm4 <= 7, "stnt1 imm4 out of range (-8..=7)");
    debug_assert!(!xn.is_zr());
    0xe410_e000
        | (size.enc() << 23)
        | (((imm4 as u32) & 0xf) << 16)
        | (pg.hw3() << 10)
        | (xn.hw() << 5)
        | zt.hw()
}

/// `ld1r{b,h,w,d} {zt.<T>}, pg/z, [xn|sp, #uimm6 * elem_bytes]` (load and replicate scalar).
#[inline]
pub const fn ld1r(
    mem_size: SveSize,
    reg_size: SveSize,
    signed_ext: bool,
    zt: ZReg,
    pg: PRegSve,
    xn: Gpr,
    uimm6: u8,
) -> u32 {
    assert!(uimm6 <= 63, "ld1r uimm6 out of range (0..=63)");
    debug_assert!(!xn.is_zr());
    let dtype = ld1_dtype(mem_size, reg_size, signed_ext);
    let msz = (dtype >> 2) & 3;
    let esz = dtype & 3;
    0x8440_8000
        | (msz << 23)
        | ((uimm6 as u32) << 16)
        | (esz << 13)
        | (pg.hw3() << 10)
        | (xn.hw() << 5)
        | zt.hw()
}

/// `ld1rq{b,h,w,d} {zt.<T>}, pg/z, [xn|sp, #imm4 * 16]` (load and replicate quadword).
#[inline]
pub const fn ld1rq_imm(size: SveSize, zt: ZReg, pg: PRegSve, xn: Gpr, imm4: i8) -> u32 {
    assert!(imm4 >= -8 && imm4 <= 7, "ld1rq imm4 out of range (-8..=7)");
    debug_assert!(!xn.is_zr());
    0xa400_2000
        | (size.enc() << 23)
        | (((imm4 as u32) & 0xf) << 16)
        | (pg.hw3() << 10)
        | (xn.hw() << 5)
        | zt.hw()
}

/// `ld1ro{b,h,w,d} {zt.<T>}, pg/z, [xn|sp, #imm4 * 32]` (load and replicate octoword, F64MM).
#[inline]
pub const fn ld1ro_imm(size: SveSize, zt: ZReg, pg: PRegSve, xn: Gpr, imm4: i8) -> u32 {
    assert!(imm4 >= -8 && imm4 <= 7, "ld1ro imm4 out of range (-8..=7)");
    debug_assert!(!xn.is_zr());
    0xa420_2000
        | (size.enc() << 23)
        | (((imm4 as u32) & 0xf) << 16)
        | (pg.hw3() << 10)
        | (xn.hw() << 5)
        | zt.hw()
}

/// `ld{2,3,4}{b,h,w,d} {zt.<T>..}, pg/z, [xn|sp, #imm4 * n, mul vl]` (`n` in `2..=4`).
#[inline]
pub const fn ld_struct_imm(
    n: u8,
    size: SveSize,
    zt: ZReg,
    pg: PRegSve,
    xn: Gpr,
    imm4: i8,
) -> u32 {
    assert!(n >= 2 && n <= 4, "ldN requires n in 2..=4");
    assert!(imm4 >= -8 && imm4 <= 7, "ldN imm4 out of range (-8..=7)");
    debug_assert!(!xn.is_zr());
    let nreg = (n - 1) as u32;
    0xa400_e000
        | (size.enc() << 23)
        | (nreg << 21)
        | (((imm4 as u32) & 0xf) << 16)
        | (pg.hw3() << 10)
        | (xn.hw() << 5)
        | zt.hw()
}

/// `st{2,3,4}{b,h,w,d} {zt.<T>..}, pg, [xn|sp, #imm4 * n, mul vl]` (`n` in `2..=4`).
#[inline]
pub const fn st_struct_imm(
    n: u8,
    size: SveSize,
    zt: ZReg,
    pg: PRegSve,
    xn: Gpr,
    imm4: i8,
) -> u32 {
    assert!(n >= 2 && n <= 4, "stN requires n in 2..=4");
    assert!(imm4 >= -8 && imm4 <= 7, "stN imm4 out of range (-8..=7)");
    debug_assert!(!xn.is_zr());
    let nreg = (n - 1) as u32;
    0xe410_e000
        | (size.enc() << 23)
        | (nreg << 21)
        | (((imm4 as u32) & 0xf) << 16)
        | (pg.hw3() << 10)
        | (xn.hw() << 5)
        | zt.hw()
}

/// `ld1{b,h,w,sb,sh} {zt.s}, pg/z, [xn|sp, zm.s, {uxtw,sxtw} (#scale)]` (32-bit gather).
#[allow(clippy::too_many_arguments)]
#[inline]
pub const fn ld1_gather_32(
    mem_size: SveSize,
    signed_ext: bool,
    sxtw: bool,
    scaled: bool,
    ff: bool,
    zt: ZReg,
    pg: PRegSve,
    xn: Gpr,
    zm: ZReg,
) -> u32 {
    debug_assert!(!xn.is_zr());
    let msz = mem_size.enc();
    let xs = if sxtw { 1u32 } else { 0u32 };
    let sc = if scaled { 1u32 } else { 0u32 };
    let u = if signed_ext { 0u32 } else { 1u32 };
    let f = if ff { 1u32 } else { 0u32 };
    0x8400_0000
        | (msz << 23)
        | (xs << 22)
        | (sc << 21)
        | (zm.hw() << 16)
        | (u << 14)
        | (f << 13)
        | (pg.hw3() << 10)
        | (xn.hw() << 5)
        | zt.hw()
}

/// `ld1{b,h,w,d,sb,sh,sw} {zt.d}, pg/z, [xn|sp, zm.d, lsl #scale]` (64-bit gather, unscaled or scaled).
#[allow(clippy::too_many_arguments)]
#[inline]
pub const fn ld1_gather_64(
    mem_size: SveSize,
    signed_ext: bool,
    scaled: bool,
    ff: bool,
    zt: ZReg,
    pg: PRegSve,
    xn: Gpr,
    zm: ZReg,
) -> u32 {
    debug_assert!(!xn.is_zr());
    let msz = mem_size.enc();
    let sc = if scaled { 1u32 } else { 0u32 };
    let u = if signed_ext { 0u32 } else { 1u32 };
    let f = if ff { 1u32 } else { 0u32 };
    0xc440_8000
        | (msz << 23)
        | (sc << 21)
        | (zm.hw() << 16)
        | (u << 14)
        | (f << 13)
        | (pg.hw3() << 10)
        | (xn.hw() << 5)
        | zt.hw()
}

/// `ld1{b,h,w,d,sb,sh,sw} {zt.d}, pg/z, [zn.d, #uimm5 * elem_bytes]` (vector base + imm gather).
#[inline]
pub const fn ld1_gather_vi_64(
    mem_size: SveSize,
    signed_ext: bool,
    ff: bool,
    zt: ZReg,
    pg: PRegSve,
    zn: ZReg,
    uimm5: u8,
) -> u32 {
    assert!(uimm5 <= 31, "gather vi uimm5 out of range (0..=31)");
    let msz = mem_size.enc();
    let u = if signed_ext { 0u32 } else { 1u32 };
    let f = if ff { 1u32 } else { 0u32 };
    0xc420_c000
        | (msz << 23)
        | ((uimm5 as u32) << 16)
        | (u << 14)
        | (f << 13)
        | (pg.hw3() << 10)
        | (zn.hw() << 5)
        | zt.hw()
}

/// `st1{b,h,w} {zt.s}, pg, [xn|sp, zm.s, {uxtw,sxtw} (#scale)]` (32-bit scatter).
#[inline]
pub const fn st1_scatter_32(
    mem_size: SveSize,
    sxtw: bool,
    scaled: bool,
    zt: ZReg,
    pg: PRegSve,
    xn: Gpr,
    zm: ZReg,
) -> u32 {
    debug_assert!(!xn.is_zr());
    let msz = mem_size.enc();
    let xs = if sxtw { 1u32 } else { 0u32 };
    let sc = if scaled { 1u32 } else { 0u32 };
    0xe440_8000
        | (msz << 23)
        | (xs << 14)
        | (sc << 21)
        | (zm.hw() << 16)
        | (pg.hw3() << 10)
        | (xn.hw() << 5)
        | zt.hw()
}

/// `st1{b,h,w,d} {zt.d}, pg, [xn|sp, zm.d, lsl #scale]` (64-bit scatter).
#[inline]
pub const fn st1_scatter_64(
    mem_size: SveSize,
    scaled: bool,
    zt: ZReg,
    pg: PRegSve,
    xn: Gpr,
    zm: ZReg,
) -> u32 {
    debug_assert!(!xn.is_zr());
    let msz = mem_size.enc();
    let sc = if scaled { 1u32 } else { 0u32 };
    0xe400_a000
        | (msz << 23)
        | (sc << 21)
        | (zm.hw() << 16)
        | (pg.hw3() << 10)
        | (xn.hw() << 5)
        | zt.hw()
}

/// `prf{b,h,w,d} <prfop>, pg, [xn|sp, #imm6, mul vl]` (contiguous scalar+imm prefetch).
#[inline]
pub const fn prf_imm(size: SveSize, prfop: SvePrfOp, pg: PRegSve, xn: Gpr, imm6: i8) -> u32 {
    assert!(imm6 >= -32 && imm6 <= 31, "prf imm6 out of range (-32..=31)");
    debug_assert!(!xn.is_zr());
    0x85c0_0000
        | (((imm6 as u32) & 0x3f) << 16)
        | (size.enc() << 13)
        | (pg.hw3() << 10)
        | (xn.hw() << 5)
        | prfop.enc()
}

/// `ld1{b,h,w,sb,sh} {zt.s}, pg/z, [zn.s, #uimm5 * elem_bytes]` (32-bit vector base + imm gather).
#[inline]
pub const fn ld1_gather_vi_32(
    mem_size: SveSize,
    signed_ext: bool,
    ff: bool,
    zt: ZReg,
    pg: PRegSve,
    zn: ZReg,
    uimm5: u8,
) -> u32 {
    assert!(uimm5 <= 31, "gather vi uimm5 out of range (0..=31)");
    assert!(mem_size as u8 != 3, "32-bit gather vi does not support .d");
    let msz = mem_size.enc();
    let u = if signed_ext && mem_size as u8 != 2 { 0u32 } else { 1u32 };
    let f = if ff { 1u32 } else { 0u32 };
    0x8420_8000
        | (msz << 23)
        | ((uimm5 as u32) << 16)
        | (u << 14)
        | (f << 13)
        | (pg.hw3() << 10)
        | (zn.hw() << 5)
        | zt.hw()
}

/// `st1{b,h,w} {zt.s}, pg, [zn.s, #uimm5 * elem_bytes]` (32-bit vector base + imm scatter).
#[inline]
pub const fn st1_scatter_vi_32(
    mem_size: SveSize,
    zt: ZReg,
    pg: PRegSve,
    zn: ZReg,
    uimm5: u8,
) -> u32 {
    assert!(uimm5 <= 31, "scatter vi uimm5 out of range (0..=31)");
    assert!(mem_size as u8 != 3, "32-bit scatter vi does not support .d");
    0xe460_a000
        | (mem_size.enc() << 23)
        | ((uimm5 as u32) << 16)
        | (pg.hw3() << 10)
        | (zn.hw() << 5)
        | zt.hw()
}

/// `st1{b,h,w,d} {zt.d}, pg, [zn.d, #uimm5 * elem_bytes]` (64-bit vector base + imm scatter).
#[inline]
pub const fn st1_scatter_vi_64(
    mem_size: SveSize,
    zt: ZReg,
    pg: PRegSve,
    zn: ZReg,
    uimm5: u8,
) -> u32 {
    assert!(uimm5 <= 31, "scatter vi uimm5 out of range (0..=31)");
    0xe440_a000
        | (mem_size.enc() << 23)
        | ((uimm5 as u32) << 16)
        | (pg.hw3() << 10)
        | (zn.hw() << 5)
        | zt.hw()
}

/// `ldnt1{b,h,w,sb,sh} {zt.s}, pg/z, [zn.s, xm]` (SVE2 32-bit non-temporal gather; `xm=xzr` for `[zn.s]`).
#[inline]
pub const fn ldnt1_gather_32(
    mem_size: SveSize,
    signed_ext: bool,
    zt: ZReg,
    pg: PRegSve,
    zn: ZReg,
    xm: Gpr,
) -> u32 {
    assert!(mem_size as u8 != 3, "32-bit ldnt1 gather does not support .d");
    debug_assert!(!xm.is_sp());
    let u = if signed_ext && mem_size as u8 != 2 { 0u32 } else { 1u32 };
    0x8400_8000
        | (mem_size.enc() << 23)
        | (xm.hw() << 16)
        | (u << 13)
        | (pg.hw3() << 10)
        | (zn.hw() << 5)
        | zt.hw()
}

/// `ldnt1{b,h,w,d,sb,sh,sw} {zt.d}, pg/z, [zn.d, xm]` (SVE2 64-bit non-temporal gather; `xm=xzr` for `[zn.d]`).
#[inline]
pub const fn ldnt1_gather_64(
    mem_size: SveSize,
    signed_ext: bool,
    zt: ZReg,
    pg: PRegSve,
    zn: ZReg,
    xm: Gpr,
) -> u32 {
    debug_assert!(!xm.is_sp());
    let u = if signed_ext && mem_size as u8 != 3 { 0u32 } else { 1u32 };
    0xc400_8000
        | (mem_size.enc() << 23)
        | (xm.hw() << 16)
        | (u << 14)
        | (pg.hw3() << 10)
        | (zn.hw() << 5)
        | zt.hw()
}

/// `stnt1{b,h,w} {zt.s}, pg, [zn.s, xm]` (SVE2 32-bit non-temporal scatter; `xm=xzr` for `[zn.s]`).
#[inline]
pub const fn stnt1_scatter_32(
    mem_size: SveSize,
    zt: ZReg,
    pg: PRegSve,
    zn: ZReg,
    xm: Gpr,
) -> u32 {
    assert!(mem_size as u8 != 3, "32-bit stnt1 scatter does not support .d");
    debug_assert!(!xm.is_sp());
    0xe440_2000
        | (mem_size.enc() << 23)
        | (xm.hw() << 16)
        | (pg.hw3() << 10)
        | (zn.hw() << 5)
        | zt.hw()
}

/// `stnt1{b,h,w,d} {zt.d}, pg, [zn.d, xm]` (SVE2 64-bit non-temporal scatter; `xm=xzr` for `[zn.d]`).
#[inline]
pub const fn stnt1_scatter_64(
    mem_size: SveSize,
    zt: ZReg,
    pg: PRegSve,
    zn: ZReg,
    xm: Gpr,
) -> u32 {
    debug_assert!(!xm.is_sp());
    0xe400_2000
        | (mem_size.enc() << 23)
        | (xm.hw() << 16)
        | (pg.hw3() << 10)
        | (zn.hw() << 5)
        | zt.hw()
}

/// `prf{b,h,w,d} <prfop>, pg, [xn|sp, zm.s, {uxtw,sxtw} (#scale)]` (32-bit scaled gather prefetch).
#[inline]
pub const fn prf_gather_scalar_vec_32(
    size: SveSize,
    prfop: SvePrfOp,
    sxtw: bool,
    pg: PRegSve,
    xn: Gpr,
    zm: ZReg,
) -> u32 {
    debug_assert!(!xn.is_zr());
    let xs = if sxtw { 1u32 } else { 0u32 };
    0x8420_0000
        | (xs << 22)
        | (zm.hw() << 16)
        | (size.enc() << 13)
        | (pg.hw3() << 10)
        | (xn.hw() << 5)
        | prfop.enc()
}

/// `prf{b,h,w,d} <prfop>, pg, [xn|sp, zm.d, lsl #scale]` (64-bit scaled gather prefetch).
#[inline]
pub const fn prf_gather_scalar_vec_64(
    size: SveSize,
    prfop: SvePrfOp,
    pg: PRegSve,
    xn: Gpr,
    zm: ZReg,
) -> u32 {
    debug_assert!(!xn.is_zr());
    0xc460_8000
        | (zm.hw() << 16)
        | (size.enc() << 13)
        | (pg.hw3() << 10)
        | (xn.hw() << 5)
        | prfop.enc()
}

/// `prf{b,h,w,d} <prfop>, pg, [zn.s, #uimm5 * elem_bytes]` (32-bit vector base + imm prefetch).
#[inline]
pub const fn prf_gather_vec_imm_32(
    size: SveSize,
    prfop: SvePrfOp,
    pg: PRegSve,
    zn: ZReg,
    uimm5: u8,
) -> u32 {
    assert!(uimm5 <= 31, "prf gather vi uimm5 out of range (0..=31)");
    0x8400_e000
        | (size.enc() << 23)
        | ((uimm5 as u32) << 16)
        | (pg.hw3() << 10)
        | (zn.hw() << 5)
        | prfop.enc()
}

/// `prf{b,h,w,d} <prfop>, pg, [zn.d, #uimm5 * elem_bytes]` (64-bit vector base + imm prefetch).
#[inline]
pub const fn prf_gather_vec_imm_64(
    size: SveSize,
    prfop: SvePrfOp,
    pg: PRegSve,
    zn: ZReg,
    uimm5: u8,
) -> u32 {
    assert!(uimm5 <= 31, "prf gather vi uimm5 out of range (0..=31)");
    0xc400_e000
        | (size.enc() << 23)
        | ((uimm5 as u32) << 16)
        | (pg.hw3() << 10)
        | (zn.hw() << 5)
        | prfop.enc()
}
