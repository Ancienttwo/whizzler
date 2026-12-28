//! Predicate, FFR, `svbool` conversion, `while*`, and `cnt*`/`sqinc*`/`sqdec*`
//! SVE/SVE2 intrinsic resolution.

use wz_ir::sve::{SVE_FLAG_SCALAR, SVE_FLAG_SIGNED, SveOpCode};
use wz_ir::{PRED_MERGING, PRED_NONE, PRED_ZEROING};

use super::SveIntrinsicSpec;

pub(crate) fn resolve_pred(stem: &str) -> Option<SveIntrinsicSpec> {
    let spec = match stem {
        // Predicate creation & testing
        "ptrue" => SveIntrinsicSpec::new(SveOpCode::Ptrue, PRED_NONE, 0).with_const_last(),
        "pfalse" => SveIntrinsicSpec::new(SveOpCode::Pfalse, PRED_NONE, 0),
        "ptest.any" => SveIntrinsicSpec::new(SveOpCode::PtestAny, PRED_NONE, 0),
        "ptest.first" => SveIntrinsicSpec::new(SveOpCode::PtestFirst, PRED_NONE, 0),
        "ptest.last" => SveIntrinsicSpec::new(SveOpCode::PtestLast, PRED_NONE, 0),
        "cntp" => SveIntrinsicSpec::new(SveOpCode::Cntp, PRED_NONE, 0),

        // Predicate bitwise (`/z`)
        "and.z" => SveIntrinsicSpec::new(SveOpCode::PAnd, PRED_ZEROING, 0),
        "orr.z" => SveIntrinsicSpec::new(SveOpCode::POrr, PRED_ZEROING, 0),
        "eor.z" => SveIntrinsicSpec::new(SveOpCode::PEor, PRED_ZEROING, 0),
        "bic.z" => SveIntrinsicSpec::new(SveOpCode::PBic, PRED_ZEROING, 0),
        "nand.z" => SveIntrinsicSpec::new(SveOpCode::PNand, PRED_ZEROING, 0),
        "nor.z" => SveIntrinsicSpec::new(SveOpCode::PNor, PRED_ZEROING, 0),
        "orn.z" => SveIntrinsicSpec::new(SveOpCode::POrn, PRED_ZEROING, 0),

        // Predicate break / propagation / unpack / permute
        "brka" => SveIntrinsicSpec::new(SveOpCode::Brka, PRED_MERGING, 0),
        "brka.z" => SveIntrinsicSpec::new(SveOpCode::Brka, PRED_ZEROING, 0),
        "brkb" => SveIntrinsicSpec::new(SveOpCode::Brkb, PRED_MERGING, 0),
        "brkb.z" => SveIntrinsicSpec::new(SveOpCode::Brkb, PRED_ZEROING, 0),
        "brkn.z" => SveIntrinsicSpec::new(SveOpCode::Brkn, PRED_ZEROING, 0),
        "brkpa.z" => SveIntrinsicSpec::new(SveOpCode::Brkpa, PRED_ZEROING, 0),
        "brkpb.z" => SveIntrinsicSpec::new(SveOpCode::Brkpb, PRED_ZEROING, 0),
        "pfirst" => SveIntrinsicSpec::new(SveOpCode::Pfirst, PRED_NONE, 0),
        "pnext" => SveIntrinsicSpec::new(SveOpCode::Pnext, PRED_NONE, 0),
        "punpklo" => SveIntrinsicSpec::new(SveOpCode::Punpklo, PRED_NONE, 0),
        "punpkhi" => SveIntrinsicSpec::new(SveOpCode::Punpkhi, PRED_NONE, 0),
        "rev.b16" => SveIntrinsicSpec::new(SveOpCode::PRev, PRED_NONE, 0).with_imm(1),
        "rev.b32" => SveIntrinsicSpec::new(SveOpCode::PRev, PRED_NONE, 0).with_imm(2),
        "rev.b64" => SveIntrinsicSpec::new(SveOpCode::PRev, PRED_NONE, 0).with_imm(3),
        "trn1.b16" => SveIntrinsicSpec::new(SveOpCode::PTrn1, PRED_NONE, 0).with_imm(1),
        "trn1.b32" => SveIntrinsicSpec::new(SveOpCode::PTrn1, PRED_NONE, 0).with_imm(2),
        "trn1.b64" => SveIntrinsicSpec::new(SveOpCode::PTrn1, PRED_NONE, 0).with_imm(3),
        "trn2.b16" => SveIntrinsicSpec::new(SveOpCode::PTrn2, PRED_NONE, 0).with_imm(1),
        "trn2.b32" => SveIntrinsicSpec::new(SveOpCode::PTrn2, PRED_NONE, 0).with_imm(2),
        "trn2.b64" => SveIntrinsicSpec::new(SveOpCode::PTrn2, PRED_NONE, 0).with_imm(3),
        "uzp1.b16" => SveIntrinsicSpec::new(SveOpCode::PUzp1, PRED_NONE, 0).with_imm(1),
        "uzp1.b32" => SveIntrinsicSpec::new(SveOpCode::PUzp1, PRED_NONE, 0).with_imm(2),
        "uzp1.b64" => SveIntrinsicSpec::new(SveOpCode::PUzp1, PRED_NONE, 0).with_imm(3),
        "uzp2.b16" => SveIntrinsicSpec::new(SveOpCode::PUzp2, PRED_NONE, 0).with_imm(1),
        "uzp2.b32" => SveIntrinsicSpec::new(SveOpCode::PUzp2, PRED_NONE, 0).with_imm(2),
        "uzp2.b64" => SveIntrinsicSpec::new(SveOpCode::PUzp2, PRED_NONE, 0).with_imm(3),
        "zip1.b16" => SveIntrinsicSpec::new(SveOpCode::PZip1, PRED_NONE, 0).with_imm(1),
        "zip1.b32" => SveIntrinsicSpec::new(SveOpCode::PZip1, PRED_NONE, 0).with_imm(2),
        "zip1.b64" => SveIntrinsicSpec::new(SveOpCode::PZip1, PRED_NONE, 0).with_imm(3),
        "zip2.b16" => SveIntrinsicSpec::new(SveOpCode::PZip2, PRED_NONE, 0).with_imm(1),
        "zip2.b32" => SveIntrinsicSpec::new(SveOpCode::PZip2, PRED_NONE, 0).with_imm(2),
        "zip2.b64" => SveIntrinsicSpec::new(SveOpCode::PZip2, PRED_NONE, 0).with_imm(3),

        // FFR & `svbool` conversions (`concat!` in `sve/mod.rs`)
        "rdffr" => SveIntrinsicSpec::new(SveOpCode::Rdffr, PRED_NONE, 0),
        "rdffr.z" => SveIntrinsicSpec::new(SveOpCode::Rdffr, PRED_ZEROING, 0),
        "setffr" => SveIntrinsicSpec::new(SveOpCode::Setffr, PRED_NONE, 0),
        "wrffr" => SveIntrinsicSpec::new(SveOpCode::Wrffr, PRED_NONE, 0),
        "convert.from.svbool" => SveIntrinsicSpec::new(SveOpCode::ConvertFromSvbool, PRED_NONE, 0),
        "convert.to.svbool" => SveIntrinsicSpec::new(SveOpCode::ConvertToSvbool, PRED_NONE, 0),

        // `while*` loop control predicates (SVE1 + SVE2)
        "whilelt" => SveIntrinsicSpec::new(SveOpCode::Whilelt, PRED_NONE, SVE_FLAG_SIGNED),
        "whilele" => SveIntrinsicSpec::new(SveOpCode::Whilele, PRED_NONE, SVE_FLAG_SIGNED),
        "whilelo" => SveIntrinsicSpec::new(SveOpCode::Whilelo, PRED_NONE, 0),
        "whilels" => SveIntrinsicSpec::new(SveOpCode::Whilels, PRED_NONE, 0),
        "whilege" => SveIntrinsicSpec::new(SveOpCode::Whilege, PRED_NONE, SVE_FLAG_SIGNED),
        "whilegt" => SveIntrinsicSpec::new(SveOpCode::Whilegt, PRED_NONE, SVE_FLAG_SIGNED),
        "whilehi" => SveIntrinsicSpec::new(SveOpCode::Whilehi, PRED_NONE, 0),
        "whilehs" => SveIntrinsicSpec::new(SveOpCode::Whilehs, PRED_NONE, 0),
        "whilerw.b" => SveIntrinsicSpec::new(SveOpCode::Whilerw, PRED_NONE, 0).with_imm(0),
        "whilerw.h" => SveIntrinsicSpec::new(SveOpCode::Whilerw, PRED_NONE, 0).with_imm(1),
        "whilerw.s" => SveIntrinsicSpec::new(SveOpCode::Whilerw, PRED_NONE, 0).with_imm(2),
        "whilerw.d" => SveIntrinsicSpec::new(SveOpCode::Whilerw, PRED_NONE, 0).with_imm(3),
        "whilewr.b" => SveIntrinsicSpec::new(SveOpCode::Whilewr, PRED_NONE, 0).with_imm(0),
        "whilewr.h" => SveIntrinsicSpec::new(SveOpCode::Whilewr, PRED_NONE, 0).with_imm(1),
        "whilewr.s" => SveIntrinsicSpec::new(SveOpCode::Whilewr, PRED_NONE, 0).with_imm(2),
        "whilewr.d" => SveIntrinsicSpec::new(SveOpCode::Whilewr, PRED_NONE, 0).with_imm(3),

        // Element counts (`cntb/h/w/d`)
        "cntb" => SveIntrinsicSpec::new(SveOpCode::Cntb, PRED_NONE, 0).with_const_last(),
        "cnth" => SveIntrinsicSpec::new(SveOpCode::Cnth, PRED_NONE, 0).with_const_last(),
        "cntw" => SveIntrinsicSpec::new(SveOpCode::Cntw, PRED_NONE, 0).with_const_last(),
        "cntd" => SveIntrinsicSpec::new(SveOpCode::Cntd, PRED_NONE, 0).with_const_last(),

        // Saturating inc/dec (scalar `.n32`/`.n64` and vector)
        "sqincb.n32" | "sqincb.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Sqinc, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_SCALAR)
                .with_imm(0)
                .with_const_last()
        }
        "sqinch.n32" | "sqinch.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Sqinc, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_SCALAR)
                .with_imm(1)
                .with_const_last()
        }
        "sqincw.n32" | "sqincw.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Sqinc, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_SCALAR)
                .with_imm(2)
                .with_const_last()
        }
        "sqincd.n32" | "sqincd.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Sqinc, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_SCALAR)
                .with_imm(3)
                .with_const_last()
        }
        "sqinch" | "sqincw" | "sqincd" => {
            SveIntrinsicSpec::new(SveOpCode::Sqinc, PRED_NONE, SVE_FLAG_SIGNED).with_const_last()
        }
        "sqdecb.n32" | "sqdecb.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Sqdec, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_SCALAR)
                .with_imm(0)
                .with_const_last()
        }
        "sqdech.n32" | "sqdech.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Sqdec, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_SCALAR)
                .with_imm(1)
                .with_const_last()
        }
        "sqdecw.n32" | "sqdecw.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Sqdec, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_SCALAR)
                .with_imm(2)
                .with_const_last()
        }
        "sqdecd.n32" | "sqdecd.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Sqdec, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_SCALAR)
                .with_imm(3)
                .with_const_last()
        }
        "sqdech" | "sqdecw" | "sqdecd" => {
            SveIntrinsicSpec::new(SveOpCode::Sqdec, PRED_NONE, SVE_FLAG_SIGNED).with_const_last()
        }
        "uqincb.n32" | "uqincb.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Uqinc, PRED_NONE, SVE_FLAG_SCALAR)
                .with_imm(0)
                .with_const_last()
        }
        "uqinch.n32" | "uqinch.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Uqinc, PRED_NONE, SVE_FLAG_SCALAR)
                .with_imm(1)
                .with_const_last()
        }
        "uqincw.n32" | "uqincw.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Uqinc, PRED_NONE, SVE_FLAG_SCALAR)
                .with_imm(2)
                .with_const_last()
        }
        "uqincd.n32" | "uqincd.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Uqinc, PRED_NONE, SVE_FLAG_SCALAR)
                .with_imm(3)
                .with_const_last()
        }
        "uqinch" | "uqincw" | "uqincd" => {
            SveIntrinsicSpec::new(SveOpCode::Uqinc, PRED_NONE, 0).with_const_last()
        }
        "uqdecb.n32" | "uqdecb.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Uqdec, PRED_NONE, SVE_FLAG_SCALAR)
                .with_imm(0)
                .with_const_last()
        }
        "uqdech.n32" | "uqdech.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Uqdec, PRED_NONE, SVE_FLAG_SCALAR)
                .with_imm(1)
                .with_const_last()
        }
        "uqdecw.n32" | "uqdecw.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Uqdec, PRED_NONE, SVE_FLAG_SCALAR)
                .with_imm(2)
                .with_const_last()
        }
        "uqdecd.n32" | "uqdecd.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Uqdec, PRED_NONE, SVE_FLAG_SCALAR)
                .with_imm(3)
                .with_const_last()
        }
        "uqdech" | "uqdecw" | "uqdecd" => {
            SveIntrinsicSpec::new(SveOpCode::Uqdec, PRED_NONE, 0).with_const_last()
        }
        "sqincp" => SveIntrinsicSpec::new(SveOpCode::Sqincp, PRED_NONE, SVE_FLAG_SIGNED),
        "sqincp.n32" | "sqincp.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Sqincp, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_SCALAR)
        }
        "sqdecp" => SveIntrinsicSpec::new(SveOpCode::Sqdecp, PRED_NONE, SVE_FLAG_SIGNED),
        "sqdecp.n32" | "sqdecp.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Sqdecp, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_SCALAR)
        }
        "uqincp" => SveIntrinsicSpec::new(SveOpCode::Uqincp, PRED_NONE, 0),
        "uqincp.n32" | "uqincp.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Uqincp, PRED_NONE, SVE_FLAG_SCALAR)
        }
        "uqdecp" => SveIntrinsicSpec::new(SveOpCode::Uqdecp, PRED_NONE, 0),
        "uqdecp.n32" | "uqdecp.n64" => {
            SveIntrinsicSpec::new(SveOpCode::Uqdecp, PRED_NONE, SVE_FLAG_SCALAR)
        }

        _ => return None,
    };
    Some(spec)
}
