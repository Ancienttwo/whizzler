//! Extended SVE/SVE2 machine emission helpers factored out of `emit_sve.rs` to keep
//! every source file strictly under the 2,000-line repository cap:
//! - Destructive 3-input Z and 2/3-input P clobber-safe preparation helpers (`z31`/`p15`)
//! - Indexed-lane (`SVE_FLAG_LANE`) SVE/SVE2 instruction dispatch
//! - Gather/scatter/non-temporal/prefetch emission
//! - Same-width and mixed-width FP/integer conversions (`fcvt`/`bfcvt`/`fcvtzs`/`scvtf`/...)
//! - Arbitrary-lane scalable `VectorInsert` lowering

use wz_ir::sve::{SVE_FLAG_SIGNED, SVE_FLAG_TOP, SveOpCode};

use crate::enc::sve::{self, PRegSve, PredPattern, SvePrfOp, SveSize, ZReg};
use crate::enc::{Gpr, Size, encode, materialize_imm64};

use super::{SveEmitRegs, emit_sve_move_p};

/// Prepares a destructive 3-input SVE bitwise op `op zdn, zdn, zm, zk` without clobbering
/// `zm` or `zk` when `zd != zn` (uses reserved scratch `z31`).
#[inline]
pub(super) fn prep_destructive_z3(
    out: &mut Vec<u32>,
    zd: ZReg,
    zn: ZReg,
    zm: ZReg,
    zk: ZReg,
) -> (ZReg, ZReg) {
    if zd == zn {
        (zm, zk)
    } else if zd == zm && zd == zk {
        let s = ZReg::new(31);
        out.push(sve::mov_z(s, zm));
        out.push(sve::mov_z(zd, zn));
        (s, s)
    } else if zd == zm {
        let s = ZReg::new(31);
        out.push(sve::mov_z(s, zm));
        out.push(sve::mov_z(zd, zn));
        (s, zk)
    } else if zd == zk {
        let s = ZReg::new(31);
        out.push(sve::mov_z(s, zk));
        out.push(sve::mov_z(zd, zn));
        (zm, s)
    } else {
        out.push(sve::mov_z(zd, zn));
        (zm, zk)
    }
}

/// Prepares a destructive 2-input predicate op (`pfirst`/`pnext`: `op pdn, pg, pdn`)
/// without clobbering `pg` when `pd == pg && pd != pn` (uses reserved scratch `p15`).
#[inline]
pub(super) fn prep_destructive_p2(
    out: &mut Vec<u32>,
    pd: PRegSve,
    pg: PRegSve,
    pn: PRegSve,
) -> PRegSve {
    if pd == pn {
        pg
    } else if pd == pg {
        let s = PRegSve::new(15);
        emit_sve_move_p(out, s, pg);
        emit_sve_move_p(out, pd, pn);
        s
    } else {
        emit_sve_move_p(out, pd, pn);
        pg
    }
}

/// Prepares destructive `brkn pdm.b, pg/z, pn.b, pdm.b` copying `pm -> pd` without
/// clobbering `pg` or `pn` when aliased to `pd` (uses reserved scratch `p15`).
#[inline]
pub(super) fn prep_destructive_p3(
    out: &mut Vec<u32>,
    pd: PRegSve,
    pg: PRegSve,
    pn: PRegSve,
    pm: PRegSve,
) -> (PRegSve, PRegSve) {
    if pd == pm {
        (pg, pn)
    } else if pd == pg && pd == pn {
        let s = PRegSve::new(15);
        emit_sve_move_p(out, s, pg);
        emit_sve_move_p(out, pd, pm);
        (s, s)
    } else if pd == pg {
        let s = PRegSve::new(15);
        emit_sve_move_p(out, s, pg);
        emit_sve_move_p(out, pd, pm);
        (s, pn)
    } else if pd == pn {
        let s = PRegSve::new(15);
        emit_sve_move_p(out, s, pn);
        emit_sve_move_p(out, pd, pm);
        (pg, s)
    } else {
        emit_sve_move_p(out, pd, pm);
        (pg, pn)
    }
}

#[inline]
const fn clamp_same_lane(size: SveSize, imm: i32) -> u8 {
    match size {
        SveSize::H => (imm & 7) as u8,
        SveSize::S => (imm & 3) as u8,
        SveSize::D => (imm & 1) as u8,
        SveSize::B => 0,
    }
}

#[inline]
const fn clamp_wide_lane(dst_size: SveSize, imm: i32) -> u8 {
    match dst_size {
        SveSize::S => (imm & 7) as u8,
        SveSize::D => (imm & 3) as u8,
        _ => 0,
    }
}

/// Dispatches indexed-lane (`SVE_FLAG_LANE`) SVE/SVE2 operations.
/// Returns `true` if handled.
pub(super) fn emit_sve_lane_op(
    op: SveOpCode,
    flags: u8,
    imm: i32,
    out: &mut Vec<u32>,
    r: &SveEmitRegs,
) -> bool {
    let signed = (flags & SVE_FLAG_SIGNED) != 0;
    let top = (flags & SVE_FLAG_TOP) != 0;
    let rot_packed = ((imm >> 8) & 3) as u8;

    let word = match op {
        SveOpCode::Sdot => {
            if r.size == SveSize::D {
                sve::sdot_lane_d(r.zd, r.zn, r.zm, (imm & 1) as u8)
            } else {
                sve::sdot_lane_s(r.zd, r.zn, r.zm, (imm & 3) as u8)
            }
        }
        SveOpCode::Udot => {
            if r.size == SveSize::D {
                sve::udot_lane_d(r.zd, r.zn, r.zm, (imm & 1) as u8)
            } else {
                sve::udot_lane_s(r.zd, r.zn, r.zm, (imm & 3) as u8)
            }
        }
        SveOpCode::Usdot => sve::usdot_lane_s(r.zd, r.zn, r.zm, (imm & 3) as u8),
        SveOpCode::Sudot => sve::sudot_lane_s(r.zd, r.zn, r.zm, (imm & 3) as u8),
        SveOpCode::Mla => sve::mla_lane(r.size, r.zd, r.zn, r.zm, clamp_same_lane(r.size, imm)),
        SveOpCode::Mls => sve::mls_lane(r.size, r.zd, r.zn, r.zm, clamp_same_lane(r.size, imm)),
        SveOpCode::Mul => sve::mul_lane(r.size, r.zd, r.zn, r.zm, clamp_same_lane(r.size, imm)),
        SveOpCode::Fmla => sve::fmla_lane(r.size, r.zd, r.zn, r.zm, clamp_same_lane(r.size, imm)),
        SveOpCode::Fmls => sve::fmls_lane(r.size, r.zd, r.zn, r.zm, clamp_same_lane(r.size, imm)),
        SveOpCode::Fmul => sve::fmul_lane(r.size, r.zd, r.zn, r.zm, clamp_same_lane(r.size, imm)),
        SveOpCode::Fcmla => {
            let lane = if r.size == SveSize::H { (imm & 3) as u8 } else { (imm & 1) as u8 };
            sve::fcmla_lane(r.size, r.zd, r.zn, r.zm, lane, rot_packed)
        }
        SveOpCode::Bfdot => sve::bfdot_lane(r.zd, r.zn, r.zm, (imm & 3) as u8),
        SveOpCode::Bfmlalb => sve::bfmlalb_lane(r.zd, r.zn, r.zm, (imm & 7) as u8),
        SveOpCode::Bfmlalt => sve::bfmlalt_lane(r.zd, r.zn, r.zm, (imm & 7) as u8),
        SveOpCode::Mull => {
            let lane = clamp_wide_lane(r.size, imm);
            match (signed, top) {
                (true, false) => sve::smullb_lane(r.size, r.zd, r.zn, r.zm, lane),
                (true, true) => sve::smullt_lane(r.size, r.zd, r.zn, r.zm, lane),
                (false, false) => sve::umullb_lane(r.size, r.zd, r.zn, r.zm, lane),
                (false, true) => sve::umullt_lane(r.size, r.zd, r.zn, r.zm, lane),
            }
        }
        SveOpCode::Mlal => {
            let lane = clamp_wide_lane(r.size, imm);
            match (signed, top) {
                (true, false) => sve::smlalb_lane(r.size, r.zd, r.zn, r.zm, lane),
                (true, true) => sve::smlalt_lane(r.size, r.zd, r.zn, r.zm, lane),
                (false, false) => sve::umlalb_lane(r.size, r.zd, r.zn, r.zm, lane),
                (false, true) => sve::umlalt_lane(r.size, r.zd, r.zn, r.zm, lane),
            }
        }
        SveOpCode::Mlsl => {
            let lane = clamp_wide_lane(r.size, imm);
            match (signed, top) {
                (true, false) => sve::smlslb_lane(r.size, r.zd, r.zn, r.zm, lane),
                (true, true) => sve::smlslt_lane(r.size, r.zd, r.zn, r.zm, lane),
                (false, false) => sve::umlslb_lane(r.size, r.zd, r.zn, r.zm, lane),
                (false, true) => sve::umlslt_lane(r.size, r.zd, r.zn, r.zm, lane),
            }
        }
        SveOpCode::Sqdmulh => {
            sve::sqdmulh_lane(r.size, r.zd, r.zn, r.zm, clamp_same_lane(r.size, imm))
        }
        SveOpCode::Sqrdmulh => {
            sve::sqrdmulh_lane(r.size, r.zd, r.zn, r.zm, clamp_same_lane(r.size, imm))
        }
        SveOpCode::Sqrdmlah => {
            sve::sqrdmlah_lane(r.size, r.zd, r.zn, r.zm, clamp_same_lane(r.size, imm))
        }
        SveOpCode::Sqrdmlsh => {
            sve::sqrdmlsh_lane(r.size, r.zd, r.zn, r.zm, clamp_same_lane(r.size, imm))
        }
        SveOpCode::Sqdmull => {
            let lane = clamp_wide_lane(r.size, imm);
            if top {
                sve::sqdmullt_lane(r.size, r.zd, r.zn, r.zm, lane)
            } else {
                sve::sqdmullb_lane(r.size, r.zd, r.zn, r.zm, lane)
            }
        }
        SveOpCode::Sqdmlal => {
            let lane = clamp_wide_lane(r.size, imm);
            if top {
                sve::sqdmlalt_lane(r.size, r.zd, r.zn, r.zm, lane)
            } else {
                sve::sqdmlalb_lane(r.size, r.zd, r.zn, r.zm, lane)
            }
        }
        SveOpCode::Sqdmlsl => {
            let lane = clamp_wide_lane(r.size, imm);
            if top {
                sve::sqdmlslt_lane(r.size, r.zd, r.zn, r.zm, lane)
            } else {
                sve::sqdmlslb_lane(r.size, r.zd, r.zn, r.zm, lane)
            }
        }
        SveOpCode::Cdot => {
            let lane = if r.size == SveSize::D { (imm & 1) as u8 } else { (imm & 3) as u8 };
            sve::cdot_lane(r.size, r.zd, r.zn, r.zm, lane, rot_packed)
        }
        SveOpCode::Cmla => {
            let lane = if r.size == SveSize::H { (imm & 3) as u8 } else { (imm & 1) as u8 };
            sve::cmla_lane(r.size, r.zd, r.zn, r.zm, lane, rot_packed)
        }
        SveOpCode::Sqrdcmlah => {
            let lane = if r.size == SveSize::H { (imm & 3) as u8 } else { (imm & 1) as u8 };
            sve::sqrdcmlah_lane(r.size, r.zd, r.zn, r.zm, lane, rot_packed)
        }
        SveOpCode::DupqLane => sve::dup_z_lane(r.size, r.zd, r.zn, (imm & 0xf) as u8),
        _ => return false,
    };
    out.push(word);
    true
}

#[inline]
const fn decode_prfop(imm: i32) -> SvePrfOp {
    match imm & 0xf {
        0 => SvePrfOp::Pldl1Keep,
        1 => SvePrfOp::Pldl1Strm,
        2 => SvePrfOp::Pldl2Keep,
        3 => SvePrfOp::Pldl2Strm,
        4 => SvePrfOp::Pldl3Keep,
        5 => SvePrfOp::Pldl3Strm,
        8 => SvePrfOp::Pstl1Keep,
        9 => SvePrfOp::Pstl1Strm,
        10 => SvePrfOp::Pstl2Keep,
        11 => SvePrfOp::Pstl2Strm,
        12 => SvePrfOp::Pstl3Keep,
        _ => SvePrfOp::Pstl3Strm,
    }
}

#[inline]
const fn prf_elem_size(r: &SveEmitRegs, imm: i32) -> SveSize {
    match (imm >> 8) & 0xf {
        1 => SveSize::B,
        2 => SveSize::H,
        3 => SveSize::S,
        4 => SveSize::D,
        _ => r.mem_size,
    }
}

/// Emits gather, scatter, non-temporal gather/scatter, and prefetch SVE/SVE2 operations.
/// Returns `true` if `op` was handled.
pub(super) fn emit_sve_gather_scatter_prf(
    op: SveOpCode,
    signed: bool,
    imm: i32,
    out: &mut Vec<u32>,
    r: &SveEmitRegs,
) -> bool {
    match op {
        SveOpCode::Ld1Gather | SveOpCode::Ldff1Gather => {
            let ff = matches!(op, SveOpCode::Ldff1Gather);
            out.push(sve::ld1_gather_64(r.mem_size, signed, false, ff, r.zd, r.pg, r.xn, r.zm));
        }
        SveOpCode::Ld1GatherIndex | SveOpCode::Ldff1GatherIndex => {
            let ff = matches!(op, SveOpCode::Ldff1GatherIndex);
            out.push(sve::ld1_gather_64(r.mem_size, signed, true, ff, r.zd, r.pg, r.xn, r.zm));
        }
        SveOpCode::Ld1GatherScalarOffset | SveOpCode::Ldff1GatherScalarOffset => {
            let ff = matches!(op, SveOpCode::Ldff1GatherScalarOffset);
            let uimm5 = (imm & 0x1f) as u8;
            if r.size == SveSize::S {
                out.push(sve::ld1_gather_vi_32(r.mem_size, signed, ff, r.zd, r.pg, r.zn, uimm5));
            } else {
                out.push(sve::ld1_gather_vi_64(r.mem_size, signed, ff, r.zd, r.pg, r.zn, uimm5));
            }
        }
        SveOpCode::Ld1GatherSxtw | SveOpCode::Ldff1GatherSxtw => {
            let ff = matches!(op, SveOpCode::Ldff1GatherSxtw);
            out.push(sve::ld1_gather_32(r.mem_size, signed, true, false, ff, r.zd, r.pg, r.xn, r.zm));
        }
        SveOpCode::Ld1GatherSxtwIndex | SveOpCode::Ldff1GatherSxtwIndex => {
            let ff = matches!(op, SveOpCode::Ldff1GatherSxtwIndex);
            out.push(sve::ld1_gather_32(r.mem_size, signed, true, true, ff, r.zd, r.pg, r.xn, r.zm));
        }
        SveOpCode::Ld1GatherUxtw | SveOpCode::Ldff1GatherUxtw => {
            let ff = matches!(op, SveOpCode::Ldff1GatherUxtw);
            out.push(sve::ld1_gather_32(r.mem_size, signed, false, false, ff, r.zd, r.pg, r.xn, r.zm));
        }
        SveOpCode::Ld1GatherUxtwIndex | SveOpCode::Ldff1GatherUxtwIndex => {
            let ff = matches!(op, SveOpCode::Ldff1GatherUxtwIndex);
            out.push(sve::ld1_gather_32(r.mem_size, signed, false, true, ff, r.zd, r.pg, r.xn, r.zm));
        }
        SveOpCode::Ldnt1Gather => {
            out.push(sve::ldnt1_gather_64(r.mem_size, signed, r.zd, r.pg, r.zm, r.xn));
        }
        SveOpCode::Ldnt1GatherIndex => {
            let shift = r.mem_size.enc() as u8;
            let addr_z = if shift > 0 {
                let s = ZReg::new(31);
                out.push(sve::mov_z(s, r.zm));
                out.push(sve::lsl_imm_m(SveSize::D, s, r.pg, shift));
                s
            } else {
                r.zm
            };
            out.push(sve::ldnt1_gather_64(r.mem_size, signed, r.zd, r.pg, addr_z, r.xn));
        }
        SveOpCode::Ldnt1GatherScalarOffset => {
            if r.size == SveSize::S {
                out.push(sve::ldnt1_gather_32(r.mem_size, signed, r.zd, r.pg, r.zn, r.xn));
            } else {
                out.push(sve::ldnt1_gather_64(r.mem_size, signed, r.zd, r.pg, r.zn, r.xn));
            }
        }
        SveOpCode::Ldnt1GatherUxtw => {
            out.push(sve::ldnt1_gather_32(r.mem_size, signed, r.zd, r.pg, r.zm, r.xn));
        }
        SveOpCode::St1Scatter => {
            out.push(sve::st1_scatter_64(r.mem_size, false, r.zn, r.pg, r.xn, r.zm));
        }
        SveOpCode::St1ScatterIndex => {
            out.push(sve::st1_scatter_64(r.mem_size, true, r.zn, r.pg, r.xn, r.zm));
        }
        SveOpCode::St1ScatterScalarOffset => {
            let uimm5 = (imm & 0x1f) as u8;
            if r.size == SveSize::S {
                out.push(sve::st1_scatter_vi_32(r.mem_size, r.zn, r.pg, r.zm, uimm5));
            } else {
                out.push(sve::st1_scatter_vi_64(r.mem_size, r.zn, r.pg, r.zm, uimm5));
            }
        }
        SveOpCode::St1ScatterSxtw => {
            out.push(sve::st1_scatter_32(r.mem_size, true, false, r.zn, r.pg, r.xn, r.zm));
        }
        SveOpCode::St1ScatterSxtwIndex => {
            out.push(sve::st1_scatter_32(r.mem_size, true, true, r.zn, r.pg, r.xn, r.zm));
        }
        SveOpCode::St1ScatterUxtw => {
            out.push(sve::st1_scatter_32(r.mem_size, false, false, r.zn, r.pg, r.xn, r.zm));
        }
        SveOpCode::St1ScatterUxtwIndex => {
            out.push(sve::st1_scatter_32(r.mem_size, false, true, r.zn, r.pg, r.xn, r.zm));
        }
        SveOpCode::Stnt1Scatter => {
            out.push(sve::stnt1_scatter_64(r.mem_size, r.zn, r.pg, r.zm, r.xn));
        }
        SveOpCode::Stnt1ScatterIndex => {
            let shift = r.mem_size.enc() as u8;
            let addr_z = if shift > 0 {
                let s = ZReg::new(31);
                out.push(sve::mov_z(s, r.zm));
                out.push(sve::lsl_imm_m(SveSize::D, s, r.pg, shift));
                s
            } else {
                r.zm
            };
            out.push(sve::stnt1_scatter_64(r.mem_size, r.zn, r.pg, addr_z, r.xn));
        }
        SveOpCode::Stnt1ScatterScalarOffset => {
            if r.size == SveSize::S {
                out.push(sve::stnt1_scatter_32(r.mem_size, r.zn, r.pg, r.zm, r.xn));
            } else {
                out.push(sve::stnt1_scatter_64(r.mem_size, r.zn, r.pg, r.zm, r.xn));
            }
        }
        SveOpCode::Stnt1ScatterUxtw => {
            out.push(sve::stnt1_scatter_32(r.mem_size, r.zn, r.pg, r.zm, r.xn));
        }
        SveOpCode::Prf => {
            out.push(sve::prf_imm(prf_elem_size(r, imm), decode_prfop(imm), r.pg, r.xn, 0));
        }
        SveOpCode::PrfGatherIndex => {
            out.push(sve::prf_gather_scalar_vec_64(
                prf_elem_size(r, imm),
                decode_prfop(imm),
                r.pg,
                r.xn,
                r.zm,
            ));
        }
        SveOpCode::PrfGatherSxtwIndex => {
            out.push(sve::prf_gather_scalar_vec_32(
                prf_elem_size(r, imm),
                decode_prfop(imm),
                true,
                r.pg,
                r.xn,
                r.zm,
            ));
        }
        SveOpCode::PrfGatherUxtwIndex => {
            out.push(sve::prf_gather_scalar_vec_32(
                prf_elem_size(r, imm),
                decode_prfop(imm),
                false,
                r.pg,
                r.xn,
                r.zm,
            ));
        }
        SveOpCode::PrfGatherScalarOffset => {
            let sz = prf_elem_size(r, imm);
            let prfop = decode_prfop(imm);
            let uimm5 = ((imm >> 12) & 0x1f) as u8;
            if r.size == SveSize::S {
                out.push(sve::prf_gather_vec_imm_32(sz, prfop, r.pg, r.zn, uimm5));
            } else {
                out.push(sve::prf_gather_vec_imm_64(sz, prfop, r.pg, r.zn, uimm5));
            }
        }
        _ => return false,
    }
    true
}

/// Emits same-width and mixed-width SVE FP/int conversions (`fcvt`, `bfcvt`, `fcvtzs`,
/// `fcvtzu`, `scvtf`, `ucvtf`) honoring both `(r.size = dst, r.mem_size = src)` and `imm`.
pub(super) fn emit_sve_convert(op: SveOpCode, imm: i32, out: &mut Vec<u32>, r: &SveEmitRegs) {
    let word = match op {
        SveOpCode::Fcvt => {
            if imm == 6 {
                sve::bfcvt(r.zd, r.pg, r.zn)
            } else {
                match (r.size, r.mem_size) {
                    (SveSize::H, SveSize::S) => sve::fcvt_f16_f32(r.zd, r.pg, r.zn),
                    (SveSize::S, SveSize::H) => sve::fcvt_f32_f16(r.zd, r.pg, r.zn),
                    (SveSize::H, SveSize::D) => sve::fcvt_f16_f64(r.zd, r.pg, r.zn),
                    (SveSize::D, SveSize::H) => sve::fcvt_f64_f16(r.zd, r.pg, r.zn),
                    (SveSize::S, SveSize::D) => sve::fcvt_f32_f64(r.zd, r.pg, r.zn),
                    (SveSize::D, SveSize::S) => sve::fcvt_f64_f32(r.zd, r.pg, r.zn),
                    _ => match imm {
                        1 => sve::fcvt_f64_f32(r.zd, r.pg, r.zn),
                        2 => sve::fcvt_f16_f32(r.zd, r.pg, r.zn),
                        3 => sve::fcvt_f32_f16(r.zd, r.pg, r.zn),
                        4 => sve::fcvt_f16_f64(r.zd, r.pg, r.zn),
                        5 => sve::fcvt_f64_f16(r.zd, r.pg, r.zn),
                        _ => sve::fcvt_f32_f64(r.zd, r.pg, r.zn),
                    },
                }
            }
        }
        SveOpCode::Fcvtzs => match (r.size, r.mem_size) {
            (SveSize::S, SveSize::D) => sve::fcvtzs_s_d(r.zd, r.pg, r.zn),
            (SveSize::D, SveSize::S) => sve::fcvtzs_d_s(r.zd, r.pg, r.zn),
            (SveSize::S, SveSize::H) => sve::fcvtzs_s_h(r.zd, r.pg, r.zn),
            (SveSize::D, SveSize::H) => sve::fcvtzs_d_h(r.zd, r.pg, r.zn),
            _ => match imm {
                1 => sve::fcvtzs_s_d(r.zd, r.pg, r.zn),
                2 => sve::fcvtzs_d_s(r.zd, r.pg, r.zn),
                _ => sve::fcvtzs_same(r.size, r.zd, r.pg, r.zn),
            },
        },
        SveOpCode::Fcvtzu => match (r.size, r.mem_size) {
            (SveSize::S, SveSize::D) => sve::fcvtzu_s_d(r.zd, r.pg, r.zn),
            (SveSize::D, SveSize::S) => sve::fcvtzu_d_s(r.zd, r.pg, r.zn),
            (SveSize::S, SveSize::H) => sve::fcvtzu_s_h(r.zd, r.pg, r.zn),
            (SveSize::D, SveSize::H) => sve::fcvtzu_d_h(r.zd, r.pg, r.zn),
            _ => match imm {
                1 => sve::fcvtzu_s_d(r.zd, r.pg, r.zn),
                2 => sve::fcvtzu_d_s(r.zd, r.pg, r.zn),
                _ => sve::fcvtzu_same(r.size, r.zd, r.pg, r.zn),
            },
        },
        SveOpCode::Scvtf => match (r.size, r.mem_size) {
            (SveSize::S, SveSize::D) => sve::scvtf_s_d(r.zd, r.pg, r.zn),
            (SveSize::D, SveSize::S) => sve::scvtf_d_s(r.zd, r.pg, r.zn),
            (SveSize::H, SveSize::S) => sve::scvtf_h_s(r.zd, r.pg, r.zn),
            (SveSize::H, SveSize::D) => sve::scvtf_h_d(r.zd, r.pg, r.zn),
            _ => match imm {
                1 => sve::scvtf_s_d(r.zd, r.pg, r.zn),
                2 => sve::scvtf_d_s(r.zd, r.pg, r.zn),
                _ => sve::scvtf_same(r.size, r.zd, r.pg, r.zn),
            },
        },
        SveOpCode::Ucvtf => match (r.size, r.mem_size) {
            (SveSize::S, SveSize::D) => sve::ucvtf_s_d(r.zd, r.pg, r.zn),
            (SveSize::D, SveSize::S) => sve::ucvtf_d_s(r.zd, r.pg, r.zn),
            (SveSize::H, SveSize::S) => sve::ucvtf_h_s(r.zd, r.pg, r.zn),
            (SveSize::H, SveSize::D) => sve::ucvtf_h_d(r.zd, r.pg, r.zn),
            _ => match imm {
                1 => sve::ucvtf_s_d(r.zd, r.pg, r.zn),
                2 => sve::ucvtf_d_s(r.zd, r.pg, r.zn),
                _ => sve::ucvtf_same(r.size, r.zd, r.pg, r.zn),
            },
        },
        _ => unreachable!(),
    };
    out.push(word);
}

/// Emits scalable `VectorInsert` (`llvm.vector.insert.nxv*`), inserting a 128-bit
/// subvector `r.zm` into scalable vector `r.zn` at element lane `imm` (`>= 0`).
pub(super) fn emit_sve_vector_insert(imm: i32, out: &mut Vec<u32>, r: &SveEmitRegs) {
    let scratch_p = PRegSve::new(15);
    if imm <= 0 {
        let pat = match r.size {
            SveSize::B => PredPattern::Vl16 as u8,
            SveSize::H => PredPattern::Vl8 as u8,
            SveSize::S => PredPattern::Vl4 as u8,
            SveSize::D => PredPattern::Vl2 as u8,
        };
        out.push(sve::ptrue(r.size, scratch_p, pat, false));
        out.push(sve::sel(r.size, r.zd, scratch_p, r.zm, r.zn));
        return;
    }

    let lane = imm as u64;
    let subvec_lanes = u64::from(16 / r.size.bytes());
    let scratch_z = ZReg::new(31);

    // 1. Build `z31[i] = i - lane`, then `tbl z31, {zm}, z31` places `zm[0..subvec_lanes]`
    //    into `z31[lane..(lane + subvec_lanes)]`.
    for inst in materialize_imm64(Gpr::IP0, (-(imm as i64)) as u64, Size::X).iter() {
        out.push(encode(inst));
    }
    for inst in materialize_imm64(Gpr::IP1, 1, Size::X).iter() {
        out.push(encode(inst));
    }
    out.push(sve::index_rr(r.size, scratch_z, Gpr::IP0, Gpr::IP1));
    out.push(sve::tbl(r.size, scratch_z, r.zm, scratch_z));

    // 2. Preserve tail lanes `[lane + subvec_lanes ..)` from `zn`.
    for inst in materialize_imm64(Gpr::IP0, 0, Size::X).iter() {
        out.push(encode(inst));
    }
    for inst in materialize_imm64(Gpr::IP1, lane + subvec_lanes, Size::X).iter() {
        out.push(encode(inst));
    }
    out.push(sve::whilelo(r.size, true, scratch_p, Gpr::IP0, Gpr::IP1));
    out.push(sve::sel(r.size, scratch_z, scratch_p, scratch_z, r.zn));

    // 3. Preserve head lanes `[0 .. lane)` from `zn` into final `zd`.
    for inst in materialize_imm64(Gpr::IP1, lane, Size::X).iter() {
        out.push(encode(inst));
    }
    out.push(sve::whilelo(r.size, true, scratch_p, Gpr::IP0, Gpr::IP1));
    out.push(sve::sel(r.size, r.zd, scratch_p, r.zn, scratch_z));
}
