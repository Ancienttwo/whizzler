//! A64 SVE & SVE2 predicate, FFR, vector-length (`addvl`/`addpl`/`rdvl`),
//! `while*`, and `cnt*`/`inc*`/`dec*` instruction encoders.

use super::{PRegSve, PredPattern, SvePredMode, SveSize, ZReg};
use crate::enc::Gpr;

/// `ptrue pd.<T>, <pattern>` (`set_flags = false`) or `ptrues pd.<T>, <pattern>` (`set_flags = true`).
#[inline]
pub const fn ptrue(size: SveSize, pd: PRegSve, pat: u8, set_flags: bool) -> u32 {
    let s = if set_flags { 1u32 } else { 0u32 };
    0x2518_e000 | (size.enc() << 22) | (s << 16) | (((pat as u32) & 0x1f) << 5) | pd.hw()
}

/// `ptrue pd.<T>, all`.
#[inline]
pub const fn ptrue_all(size: SveSize, pd: PRegSve) -> u32 {
    ptrue(size, pd, PredPattern::All as u8, false)
}

/// `pfalse pd.b`.
#[inline]
pub const fn pfalse(pd: PRegSve) -> u32 {
    0x2518_e400 | pd.hw()
}

/// `ptest pg, pn.b` (sets NZCV flags from predicate `pn` under governing `pg`).
#[inline]
pub const fn ptest(pg: PRegSve, pn: PRegSve) -> u32 {
    0x2550_c000 | (pg.hw() << 10) | (pn.hw() << 5)
}

/// `cntp xd, pg, pn.<T>` (count active true elements).
#[inline]
pub const fn cntp(size: SveSize, xd: Gpr, pg: PRegSve, pn: PRegSve) -> u32 {
    debug_assert!(!xd.is_sp());
    0x2520_8000 | (size.enc() << 22) | (pg.hw() << 10) | (pn.hw() << 5) | xd.hw()
}

#[allow(clippy::too_many_arguments)]
#[inline]
const fn pred_logic(
    op_hi: u32,
    s: bool,
    o2: u32,
    o3: u32,
    pd: PRegSve,
    pg: PRegSve,
    pn: PRegSve,
    pm: PRegSve,
) -> u32 {
    let sf = if s { 1u32 } else { 0u32 };
    0x2500_4000
        | (op_hi << 23)
        | (sf << 22)
        | (pm.hw() << 16)
        | (pg.hw() << 10)
        | (o2 << 9)
        | (pn.hw() << 5)
        | (o3 << 4)
        | pd.hw()
}

/// `and pd.b, pg/z, pn.b, pm.b` (or `ands` when `set_flags`).
#[inline]
pub const fn and_p(pd: PRegSve, pg: PRegSve, pn: PRegSve, pm: PRegSve, set_flags: bool) -> u32 {
    pred_logic(0, set_flags, 0, 0, pd, pg, pn, pm)
}

/// `bic pd.b, pg/z, pn.b, pm.b` (or `bics` when `set_flags`).
#[inline]
pub const fn bic_p(pd: PRegSve, pg: PRegSve, pn: PRegSve, pm: PRegSve, set_flags: bool) -> u32 {
    pred_logic(0, set_flags, 0, 1, pd, pg, pn, pm)
}

/// `eor pd.b, pg/z, pn.b, pm.b` (or `eors` when `set_flags`).
#[inline]
pub const fn eor_p(pd: PRegSve, pg: PRegSve, pn: PRegSve, pm: PRegSve, set_flags: bool) -> u32 {
    pred_logic(0, set_flags, 1, 0, pd, pg, pn, pm)
}

/// `sel pd.b, pg, pn.b, pm.b` (predicate select).
#[inline]
pub const fn sel_p(pd: PRegSve, pg: PRegSve, pn: PRegSve, pm: PRegSve) -> u32 {
    pred_logic(0, false, 1, 1, pd, pg, pn, pm)
}

/// `orr pd.b, pg/z, pn.b, pm.b` (or `orrs` when `set_flags`).
#[inline]
pub const fn orr_p(pd: PRegSve, pg: PRegSve, pn: PRegSve, pm: PRegSve, set_flags: bool) -> u32 {
    pred_logic(1, set_flags, 0, 0, pd, pg, pn, pm)
}

/// `orn pd.b, pg/z, pn.b, pm.b` (or `orns` when `set_flags`).
#[inline]
pub const fn orn_p(pd: PRegSve, pg: PRegSve, pn: PRegSve, pm: PRegSve, set_flags: bool) -> u32 {
    pred_logic(1, set_flags, 0, 1, pd, pg, pn, pm)
}

/// `nor pd.b, pg/z, pn.b, pm.b` (or `nors` when `set_flags`).
#[inline]
pub const fn nor_p(pd: PRegSve, pg: PRegSve, pn: PRegSve, pm: PRegSve, set_flags: bool) -> u32 {
    pred_logic(1, set_flags, 1, 0, pd, pg, pn, pm)
}

/// `nand pd.b, pg/z, pn.b, pm.b` (or `nands` when `set_flags`).
#[inline]
pub const fn nand_p(pd: PRegSve, pg: PRegSve, pn: PRegSve, pm: PRegSve, set_flags: bool) -> u32 {
    pred_logic(1, set_flags, 1, 1, pd, pg, pn, pm)
}

/// `mov pd.b, pn.b` (canonical alias `orr pd.b, pn/z, pn.b, pn.b`).
#[inline]
pub const fn mov_p(pd: PRegSve, pn: PRegSve) -> u32 {
    orr_p(pd, pn, pn, pn, false)
}

/// `not pd.b, pg/z, pn.b` (canonical alias `eor pd.b, pg/z, pn.b, pg.b`).
#[inline]
pub const fn not_p(pd: PRegSve, pg: PRegSve, pn: PRegSve) -> u32 {
    eor_p(pd, pg, pn, pg, false)
}

/// `brka pd.b, pg/{m,z}, pn.b` (or `brkas` when `set_flags`).
#[inline]
pub const fn brka(
    pd: PRegSve,
    pg: PRegSve,
    pn: PRegSve,
    mode: SvePredMode,
    set_flags: bool,
) -> u32 {
    let m = match mode {
        SvePredMode::Zeroing => 0u32,
        SvePredMode::Merging => 1u32,
    };
    let s = if set_flags { 1u32 } else { 0u32 };
    0x2510_4000 | (s << 22) | (pg.hw() << 10) | (pn.hw() << 5) | (m << 4) | pd.hw()
}

/// `brkb pd.b, pg/{m,z}, pn.b` (or `brkbs` when `set_flags`).
#[inline]
pub const fn brkb(
    pd: PRegSve,
    pg: PRegSve,
    pn: PRegSve,
    mode: SvePredMode,
    set_flags: bool,
) -> u32 {
    let m = match mode {
        SvePredMode::Zeroing => 0u32,
        SvePredMode::Merging => 1u32,
    };
    let s = if set_flags { 1u32 } else { 0u32 };
    0x2590_4000 | (s << 22) | (pg.hw() << 10) | (pn.hw() << 5) | (m << 4) | pd.hw()
}

/// `brkn pdm.b, pg/z, pn.b, pdm.b` (or `brkns` when `set_flags`).
#[inline]
pub const fn brkn(pdm: PRegSve, pg: PRegSve, pn: PRegSve, set_flags: bool) -> u32 {
    let s = if set_flags { 1u32 } else { 0u32 };
    0x2518_4000 | (s << 22) | (pg.hw() << 10) | (pn.hw() << 5) | pdm.hw()
}

/// `brkpa pd.b, pg/z, pn.b, pm.b` (or `brkpas` when `set_flags`).
#[inline]
pub const fn brkpa(pd: PRegSve, pg: PRegSve, pn: PRegSve, pm: PRegSve, set_flags: bool) -> u32 {
    let s = if set_flags { 1u32 } else { 0u32 };
    0x2500_c000 | (s << 22) | (pm.hw() << 16) | (pg.hw() << 10) | (pn.hw() << 5) | pd.hw()
}

/// `brkpb pd.b, pg/z, pn.b, pm.b` (or `brkpbs` when `set_flags`).
#[inline]
pub const fn brkpb(pd: PRegSve, pg: PRegSve, pn: PRegSve, pm: PRegSve, set_flags: bool) -> u32 {
    let s = if set_flags { 1u32 } else { 0u32 };
    0x2500_c010 | (s << 22) | (pm.hw() << 16) | (pg.hw() << 10) | (pn.hw() << 5) | pd.hw()
}

/// `pfirst pdn.b, pg, pdn.b`.
#[inline]
pub const fn pfirst(pdn: PRegSve, pg: PRegSve) -> u32 {
    0x2558_c000 | (pg.hw() << 5) | pdn.hw()
}

/// `pnext pdn.<T>, pg, pdn.<T>`.
#[inline]
pub const fn pnext(size: SveSize, pdn: PRegSve, pg: PRegSve) -> u32 {
    0x2519_c400 | (size.enc() << 22) | (pg.hw() << 5) | pdn.hw()
}

/// `punpklo pd.h, pn.b`.
#[inline]
pub const fn punpklo(pd: PRegSve, pn: PRegSve) -> u32 {
    0x0530_4000 | (pn.hw() << 5) | pd.hw()
}

/// `punpkhi pd.h, pn.b`.
#[inline]
pub const fn punpkhi(pd: PRegSve, pn: PRegSve) -> u32 {
    0x0531_4000 | (pn.hw() << 5) | pd.hw()
}

/// `rev pd.<T>, pn.<T>` (predicate reverse).
#[inline]
pub const fn rev_p(size: SveSize, pd: PRegSve, pn: PRegSve) -> u32 {
    0x0534_4000 | (size.enc() << 22) | (pn.hw() << 5) | pd.hw()
}

#[inline]
const fn perm_p(size: SveSize, opc: u32, pd: PRegSve, pn: PRegSve, pm: PRegSve) -> u32 {
    0x0520_4000 | (size.enc() << 22) | (pm.hw() << 16) | (opc << 10) | (pn.hw() << 5) | pd.hw()
}

/// `zip1 pd.<T>, pn.<T>, pm.<T>`.
#[inline]
pub const fn zip1_p(size: SveSize, pd: PRegSve, pn: PRegSve, pm: PRegSve) -> u32 {
    perm_p(size, 0, pd, pn, pm)
}

/// `zip2 pd.<T>, pn.<T>, pm.<T>`.
#[inline]
pub const fn zip2_p(size: SveSize, pd: PRegSve, pn: PRegSve, pm: PRegSve) -> u32 {
    perm_p(size, 1, pd, pn, pm)
}

/// `uzp1 pd.<T>, pn.<T>, pm.<T>`.
#[inline]
pub const fn uzp1_p(size: SveSize, pd: PRegSve, pn: PRegSve, pm: PRegSve) -> u32 {
    perm_p(size, 2, pd, pn, pm)
}

/// `uzp2 pd.<T>, pn.<T>, pm.<T>`.
#[inline]
pub const fn uzp2_p(size: SveSize, pd: PRegSve, pn: PRegSve, pm: PRegSve) -> u32 {
    perm_p(size, 3, pd, pn, pm)
}

/// `trn1 pd.<T>, pn.<T>, pm.<T>`.
#[inline]
pub const fn trn1_p(size: SveSize, pd: PRegSve, pn: PRegSve, pm: PRegSve) -> u32 {
    perm_p(size, 4, pd, pn, pm)
}

/// `trn2 pd.<T>, pn.<T>, pm.<T>`.
#[inline]
pub const fn trn2_p(size: SveSize, pd: PRegSve, pn: PRegSve, pm: PRegSve) -> u32 {
    perm_p(size, 5, pd, pn, pm)
}

/// `rdffr pd.b` (unpredicated read of FFR).
#[inline]
pub const fn rdffr_unpred(pd: PRegSve) -> u32 {
    0x2519_f000 | pd.hw()
}

/// `rdffr pd.b, pg/z` (predicated read of FFR; `rdffrs` when `set_flags`).
#[inline]
pub const fn rdffr(pd: PRegSve, pg: PRegSve, set_flags: bool) -> u32 {
    let s = if set_flags { 1u32 } else { 0u32 };
    0x2518_f000 | (s << 22) | (pg.hw() << 5) | pd.hw()
}

/// `setffr` (set all bits of FFR to 1).
#[inline]
pub const fn setffr() -> u32 {
    0x252c_9000
}

/// `wrffr pn.b` (write predicate `pn` to FFR).
#[inline]
pub const fn wrffr(pn: PRegSve) -> u32 {
    0x2528_9000 | (pn.hw() << 5)
}

#[allow(clippy::too_many_arguments)]
#[inline]
const fn while_cmp(
    size: SveSize,
    is_64: bool,
    u_bit: u32,
    lt_bit: u32,
    eq_bit: u32,
    pd: PRegSve,
    rn: Gpr,
    rm: Gpr,
) -> u32 {
    debug_assert!(!rn.is_sp() && !rm.is_sp());
    let sf = if is_64 { 1u32 } else { 0u32 };
    0x2520_0000
        | (size.enc() << 22)
        | (rm.hw() << 16)
        | (sf << 12)
        | (u_bit << 11)
        | (lt_bit << 10)
        | (rn.hw() << 5)
        | (eq_bit << 4)
        | pd.hw()
}

/// `whilelt pd.<T>, rn, rm`.
#[inline]
pub const fn whilelt(size: SveSize, is_64: bool, pd: PRegSve, rn: Gpr, rm: Gpr) -> u32 {
    while_cmp(size, is_64, 0, 1, 0, pd, rn, rm)
}

/// `whilele pd.<T>, rn, rm`.
#[inline]
pub const fn whilele(size: SveSize, is_64: bool, pd: PRegSve, rn: Gpr, rm: Gpr) -> u32 {
    while_cmp(size, is_64, 0, 1, 1, pd, rn, rm)
}

/// `whilelo pd.<T>, rn, rm`.
#[inline]
pub const fn whilelo(size: SveSize, is_64: bool, pd: PRegSve, rn: Gpr, rm: Gpr) -> u32 {
    while_cmp(size, is_64, 1, 1, 0, pd, rn, rm)
}

/// `whilels pd.<T>, rn, rm`.
#[inline]
pub const fn whilels(size: SveSize, is_64: bool, pd: PRegSve, rn: Gpr, rm: Gpr) -> u32 {
    while_cmp(size, is_64, 1, 1, 1, pd, rn, rm)
}

/// `whilege pd.<T>, rn, rm` (SVE2).
#[inline]
pub const fn whilege(size: SveSize, is_64: bool, pd: PRegSve, rn: Gpr, rm: Gpr) -> u32 {
    while_cmp(size, is_64, 0, 0, 0, pd, rn, rm)
}

/// `whilegt pd.<T>, rn, rm` (SVE2).
#[inline]
pub const fn whilegt(size: SveSize, is_64: bool, pd: PRegSve, rn: Gpr, rm: Gpr) -> u32 {
    while_cmp(size, is_64, 0, 0, 1, pd, rn, rm)
}

/// `whilehs pd.<T>, rn, rm` (SVE2).
#[inline]
pub const fn whilehs(size: SveSize, is_64: bool, pd: PRegSve, rn: Gpr, rm: Gpr) -> u32 {
    while_cmp(size, is_64, 1, 0, 0, pd, rn, rm)
}

/// `whilehi pd.<T>, rn, rm` (SVE2).
#[inline]
pub const fn whilehi(size: SveSize, is_64: bool, pd: PRegSve, rn: Gpr, rm: Gpr) -> u32 {
    while_cmp(size, is_64, 1, 0, 1, pd, rn, rm)
}

/// `whilewr pd.<T>, xn, xm` (SVE2 pointer-conflict check).
#[inline]
pub const fn whilewr(size: SveSize, pd: PRegSve, xn: Gpr, xm: Gpr) -> u32 {
    debug_assert!(!xn.is_sp() && !xm.is_sp());
    0x2520_3000 | (size.enc() << 22) | (xm.hw() << 16) | (xn.hw() << 5) | pd.hw()
}

/// `whilerw pd.<T>, xn, xm` (SVE2 pointer-conflict check).
#[inline]
pub const fn whilerw(size: SveSize, pd: PRegSve, xn: Gpr, xm: Gpr) -> u32 {
    debug_assert!(!xn.is_sp() && !xm.is_sp());
    0x2520_3010 | (size.enc() << 22) | (xm.hw() << 16) | (xn.hw() << 5) | pd.hw()
}

/// `addvl xd|sp, xn|sp, #imm6` (`imm6` in `-32..=31`; adds `imm6 * VL` bytes).
#[inline]
pub const fn addvl(xd: Gpr, xn: Gpr, imm6: i8) -> u32 {
    assert!(imm6 >= -32 && imm6 <= 31, "addvl imm6 out of range (-32..=31)");
    debug_assert!(!xd.is_zr() && !xn.is_zr());
    0x0420_5000 | (xn.hw() << 16) | (((imm6 as u32) & 0x3f) << 5) | xd.hw()
}

/// `addpl xd|sp, xn|sp, #imm6` (`imm6` in `-32..=31`; adds `imm6 * PL` bytes).
#[inline]
pub const fn addpl(xd: Gpr, xn: Gpr, imm6: i8) -> u32 {
    assert!(imm6 >= -32 && imm6 <= 31, "addpl imm6 out of range (-32..=31)");
    debug_assert!(!xd.is_zr() && !xn.is_zr());
    0x0460_5000 | (xn.hw() << 16) | (((imm6 as u32) & 0x3f) << 5) | xd.hw()
}

/// `rdvl xd, #imm6` (`imm6` in `-32..=31`; sets `xd = imm6 * VL` bytes).
#[inline]
pub const fn rdvl(xd: Gpr, imm6: i8) -> u32 {
    assert!(imm6 >= -32 && imm6 <= 31, "rdvl imm6 out of range (-32..=31)");
    debug_assert!(!xd.is_sp());
    0x04bf_5000 | (((imm6 as u32) & 0x3f) << 5) | xd.hw()
}

/// `cnt{b,h,w,d} xd, <pattern>, mul #<imm4>` (`imm4` in `1..=16`).
#[inline]
pub const fn cnt_elem(size: SveSize, xd: Gpr, pat: u8, mul: u8) -> u32 {
    assert!(mul >= 1 && mul <= 16, "cnt* mul must be in 1..=16");
    debug_assert!(!xd.is_sp());
    0x0420_e000
        | (size.enc() << 22)
        | (((mul - 1) as u32) << 16)
        | (((pat as u32) & 0x1f) << 5)
        | xd.hw()
}

/// `sqinc{b,h,w,d}` / `sqdec{b,h,w,d}` / `uqinc{b,h,w,d}` / `uqdec{b,h,w,d}` scalar (32-bit or 64-bit).
#[inline]
pub const fn sat_incdec_scalar(
    size: SveSize,
    signed: bool,
    dec: bool,
    is_64: bool,
    rdn: Gpr,
    pat: u8,
    mul: u8,
) -> u32 {
    assert!(mul >= 1 && mul <= 16, "sat inc/dec mul must be in 1..=16");
    debug_assert!(!rdn.is_sp());
    let u = if signed { 0u32 } else { 1u32 };
    let d = if dec { 1u32 } else { 0u32 };
    let sf = if is_64 { 1u32 } else { 0u32 };
    // Base: sqinc* 32-bit = 0x0420_f000, 64-bit = 0x0430_f000, uqinc* adds bit 10, dec adds bit 11.
    0x0420_f000
        | (size.enc() << 22)
        | (sf << 20)
        | (((mul - 1) as u32) << 16)
        | (d << 11)
        | (u << 10)
        | (((pat as u32) & 0x1f) << 5)
        | rdn.hw()
}

/// `sqinc{h,w,d}` / `sqdec{h,w,d}` / `uqinc{h,w,d}` / `uqdec{h,w,d}` vector form (`size != B`).
#[inline]
pub const fn sat_incdec_vec(
    size: SveSize,
    signed: bool,
    dec: bool,
    zdn: ZReg,
    pat: u8,
    mul: u8,
) -> u32 {
    assert!(size as u8 != 0, "vector sqinc/sqdec does not exist for .b");
    assert!(mul >= 1 && mul <= 16, "sat inc/dec mul must be in 1..=16");
    let u = if signed { 0u32 } else { 1u32 };
    let d = if dec { 1u32 } else { 0u32 };
    0x0420_c000
        | (size.enc() << 22)
        | (((mul - 1) as u32) << 16)
        | (d << 11)
        | (u << 10)
        | (((pat as u32) & 0x1f) << 5)
        | zdn.hw()
}

/// `sqincp` / `sqdecp` / `uqincp` / `uqdecp` scalar form.
#[inline]
pub const fn sat_incdecp_scalar(
    size: SveSize,
    signed: bool,
    dec: bool,
    is_64: bool,
    rdn: Gpr,
    pm: PRegSve,
) -> u32 {
    debug_assert!(!rdn.is_sp());
    let u = if signed { 0u32 } else { 1u32 };
    let d = if dec { 1u32 } else { 0u32 };
    let sf = if is_64 { 1u32 } else { 0u32 };
    0x2528_8800
        | (size.enc() << 22)
        | (d << 17)
        | (u << 16)
        | (sf << 10)
        | (pm.hw() << 5)
        | rdn.hw()
}

/// `sqincp` / `sqdecp` / `uqincp` / `uqdecp` vector form (`size != B`).
#[inline]
pub const fn sat_incdecp_vec(
    size: SveSize,
    signed: bool,
    dec: bool,
    zdn: ZReg,
    pm: PRegSve,
) -> u32 {
    assert!(size as u8 != 0, "vector sqincp/sqdecp does not exist for .b");
    let u = if signed { 0u32 } else { 1u32 };
    let d = if dec { 1u32 } else { 0u32 };
    0x2528_8000 | (size.enc() << 22) | (d << 17) | (u << 16) | (pm.hw() << 5) | zdn.hw()
}
