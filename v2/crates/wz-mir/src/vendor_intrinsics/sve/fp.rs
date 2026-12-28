//! SVE & SVE2 floating-point arithmetic, FMA, compare, reduction, rounding,
//! conversion, complex, matrix-multiply (`f32mm`/`f64mm`), and BF16 intrinsic resolution.

use wz_ir::sve::{SVE_FLAG_LANE, SVE_FLAG_REVERSED, SveOpCode};
use wz_ir::{PRED_MERGING, PRED_NONE, PRED_ZEROING};

use super::SveIntrinsicSpec;

pub(crate) fn resolve_fp(stem: &str) -> Option<SveIntrinsicSpec> {
    let spec = match stem {
        // Basic FP arithmetic
        "fadd" => SveIntrinsicSpec::new(SveOpCode::Fadd, PRED_MERGING, 0),
        "fsub" => SveIntrinsicSpec::new(SveOpCode::Fsub, PRED_MERGING, 0),
        "fsubr" => SveIntrinsicSpec::new(SveOpCode::Fsub, PRED_MERGING, SVE_FLAG_REVERSED),
        "fmul" => SveIntrinsicSpec::new(SveOpCode::Fmul, PRED_MERGING, 0),
        "fmul.lane" => SveIntrinsicSpec::new(SveOpCode::Fmul, PRED_NONE, SVE_FLAG_LANE)
            .with_const_last(),
        "fmulx" => SveIntrinsicSpec::new(SveOpCode::Fmulx, PRED_MERGING, 0),
        "fdiv" => SveIntrinsicSpec::new(SveOpCode::Fdiv, PRED_MERGING, 0),
        "fdivr" => SveIntrinsicSpec::new(SveOpCode::Fdiv, PRED_MERGING, SVE_FLAG_REVERSED),
        "fmin" => SveIntrinsicSpec::new(SveOpCode::Fmin, PRED_MERGING, 0),
        "fmax" => SveIntrinsicSpec::new(SveOpCode::Fmax, PRED_MERGING, 0),
        "fminnm" => SveIntrinsicSpec::new(SveOpCode::Fminnm, PRED_MERGING, 0),
        "fmaxnm" => SveIntrinsicSpec::new(SveOpCode::Fmaxnm, PRED_MERGING, 0),
        "fabd" => SveIntrinsicSpec::new(SveOpCode::Fabd, PRED_MERGING, 0),
        "fscale" => SveIntrinsicSpec::new(SveOpCode::Fscale, PRED_MERGING, 0),

        // Unary FP & transcendental helpers
        "fabs" => SveIntrinsicSpec::new(SveOpCode::Fabs, PRED_MERGING, 0),
        "fneg" => SveIntrinsicSpec::new(SveOpCode::Fneg, PRED_MERGING, 0),
        "fsqrt" => SveIntrinsicSpec::new(SveOpCode::Fsqrt, PRED_MERGING, 0),
        "frecpe.x" => SveIntrinsicSpec::new(SveOpCode::Frecpe, PRED_NONE, 0),
        "frecps.x" => SveIntrinsicSpec::new(SveOpCode::Frecps, PRED_NONE, 0),
        "frecpx" => SveIntrinsicSpec::new(SveOpCode::Frecpx, PRED_MERGING, 0),
        "frsqrte.x" => SveIntrinsicSpec::new(SveOpCode::Frsqrte, PRED_NONE, 0),
        "frsqrts.x" => SveIntrinsicSpec::new(SveOpCode::Frsqrts, PRED_NONE, 0),
        "fexpa.x" => SveIntrinsicSpec::new(SveOpCode::Fexpa, PRED_NONE, 0),
        "ftmad.x" => SveIntrinsicSpec::new(SveOpCode::Ftmad, PRED_NONE, 0).with_const_last(),
        "ftsmul.x" => SveIntrinsicSpec::new(SveOpCode::Ftsmul, PRED_NONE, 0),
        "ftssel.x" => SveIntrinsicSpec::new(SveOpCode::Ftssel, PRED_NONE, 0),

        // FMA (predicated & indexed `.lane`)
        "fmla" => SveIntrinsicSpec::new(SveOpCode::Fmla, PRED_MERGING, 0),
        "fmla.lane" => SveIntrinsicSpec::new(SveOpCode::Fmla, PRED_NONE, SVE_FLAG_LANE)
            .with_const_last(),
        "fmls" => SveIntrinsicSpec::new(SveOpCode::Fmls, PRED_MERGING, 0),
        "fmls.lane" => SveIntrinsicSpec::new(SveOpCode::Fmls, PRED_NONE, SVE_FLAG_LANE)
            .with_const_last(),
        "fnmla" => SveIntrinsicSpec::new(SveOpCode::Fnmla, PRED_MERGING, 0),
        "fnmls" => SveIntrinsicSpec::new(SveOpCode::Fnmls, PRED_MERGING, 0),
        "fmad" => SveIntrinsicSpec::new(SveOpCode::Fmad, PRED_MERGING, 0),
        "fmsb" => SveIntrinsicSpec::new(SveOpCode::Fmsb, PRED_MERGING, 0),
        "fnmad" => SveIntrinsicSpec::new(SveOpCode::Fnmad, PRED_MERGING, 0),
        "fnmsb" => SveIntrinsicSpec::new(SveOpCode::Fnmsb, PRED_MERGING, 0),

        // FP comparisons
        "fcmpeq" => SveIntrinsicSpec::new(SveOpCode::Fcmpeq, PRED_ZEROING, 0),
        "fcmpne" => SveIntrinsicSpec::new(SveOpCode::Fcmpne, PRED_ZEROING, 0),
        "fcmpgt" => SveIntrinsicSpec::new(SveOpCode::Fcmpgt, PRED_ZEROING, 0),
        "fcmpge" => SveIntrinsicSpec::new(SveOpCode::Fcmpge, PRED_ZEROING, 0),
        "fcmpuo" => SveIntrinsicSpec::new(SveOpCode::Fcmpuo, PRED_ZEROING, 0),
        "facge" => SveIntrinsicSpec::new(SveOpCode::Facge, PRED_ZEROING, 0),
        "facgt" => SveIntrinsicSpec::new(SveOpCode::Facgt, PRED_ZEROING, 0),

        // FP reductions & pairwise (SVE2)
        "fadda" => SveIntrinsicSpec::new(SveOpCode::Fadda, PRED_NONE, 0),
        "faddv" => SveIntrinsicSpec::new(SveOpCode::Faddv, PRED_NONE, 0),
        "fminv" => SveIntrinsicSpec::new(SveOpCode::Fminv, PRED_NONE, 0),
        "fmaxv" => SveIntrinsicSpec::new(SveOpCode::Fmaxv, PRED_NONE, 0),
        "fminnmv" => SveIntrinsicSpec::new(SveOpCode::Fminnmv, PRED_NONE, 0),
        "fmaxnmv" => SveIntrinsicSpec::new(SveOpCode::Fmaxnmv, PRED_NONE, 0),
        "faddp" => SveIntrinsicSpec::new(SveOpCode::Faddp, PRED_MERGING, 0),
        "fminp" => SveIntrinsicSpec::new(SveOpCode::Fminp, PRED_MERGING, 0),
        "fmaxp" => SveIntrinsicSpec::new(SveOpCode::Fmaxp, PRED_MERGING, 0),
        "fminnmp" => SveIntrinsicSpec::new(SveOpCode::Fminnmp, PRED_MERGING, 0),
        "fmaxnmp" => SveIntrinsicSpec::new(SveOpCode::Fmaxnmp, PRED_MERGING, 0),

        // FP rounding
        "frinta" => SveIntrinsicSpec::new(SveOpCode::Frinta, PRED_MERGING, 0),
        "frinti" => SveIntrinsicSpec::new(SveOpCode::Frinti, PRED_MERGING, 0),
        "frintm" => SveIntrinsicSpec::new(SveOpCode::Frintm, PRED_MERGING, 0),
        "frintn" => SveIntrinsicSpec::new(SveOpCode::Frintn, PRED_MERGING, 0),
        "frintp" => SveIntrinsicSpec::new(SveOpCode::Frintp, PRED_MERGING, 0),
        "frintx" => SveIntrinsicSpec::new(SveOpCode::Frintx, PRED_MERGING, 0),
        "frintz" => SveIntrinsicSpec::new(SveOpCode::Frintz, PRED_MERGING, 0),

        // FP conversions (SVE1 + SVE2) & flogb
        "fcvt.f32f64" => SveIntrinsicSpec::new(SveOpCode::Fcvt, PRED_MERGING, 0).with_imm(0),
        "fcvt.f64f32" => SveIntrinsicSpec::new(SveOpCode::Fcvt, PRED_MERGING, 0).with_imm(1),
        "fcvt.f16f32" => SveIntrinsicSpec::new(SveOpCode::Fcvt, PRED_MERGING, 0).with_imm(2),
        "fcvt.f32f16" => SveIntrinsicSpec::new(SveOpCode::Fcvt, PRED_MERGING, 0).with_imm(3),
        "fcvt.f16f64" => SveIntrinsicSpec::new(SveOpCode::Fcvt, PRED_MERGING, 0).with_imm(4),
        "fcvt.f64f16" => SveIntrinsicSpec::new(SveOpCode::Fcvt, PRED_MERGING, 0).with_imm(5),
        "bfcvt" | "fcvt.bf16f32" => {
            SveIntrinsicSpec::new(SveOpCode::Fcvt, PRED_MERGING, 0).with_imm(6)
        }
        "fcvtlt.f64f32" => SveIntrinsicSpec::new(SveOpCode::Fcvtlt, PRED_MERGING, 0),
        "fcvtnt.f32f64" => SveIntrinsicSpec::new(SveOpCode::Fcvtnt, PRED_MERGING, 0),
        "fcvtx.f32f64" => SveIntrinsicSpec::new(SveOpCode::Fcvtx, PRED_MERGING, 0),
        "fcvtxnt.f32f64" => SveIntrinsicSpec::new(SveOpCode::Fcvtxnt, PRED_MERGING, 0),
        "fcvtzs" => SveIntrinsicSpec::new(SveOpCode::Fcvtzs, PRED_MERGING, 0),
        "fcvtzs.i32f64" => SveIntrinsicSpec::new(SveOpCode::Fcvtzs, PRED_MERGING, 0).with_imm(1),
        "fcvtzs.i64f32" => SveIntrinsicSpec::new(SveOpCode::Fcvtzs, PRED_MERGING, 0).with_imm(2),
        "fcvtzu" => SveIntrinsicSpec::new(SveOpCode::Fcvtzu, PRED_MERGING, 0),
        "fcvtzu.i32f64" => SveIntrinsicSpec::new(SveOpCode::Fcvtzu, PRED_MERGING, 0).with_imm(1),
        "fcvtzu.i64f32" => SveIntrinsicSpec::new(SveOpCode::Fcvtzu, PRED_MERGING, 0).with_imm(2),
        "scvtf" => SveIntrinsicSpec::new(SveOpCode::Scvtf, PRED_MERGING, 0),
        "scvtf.f32i64" => SveIntrinsicSpec::new(SveOpCode::Scvtf, PRED_MERGING, 0).with_imm(1),
        "scvtf.f64i32" => SveIntrinsicSpec::new(SveOpCode::Scvtf, PRED_MERGING, 0).with_imm(2),
        "ucvtf" => SveIntrinsicSpec::new(SveOpCode::Ucvtf, PRED_MERGING, 0),
        "ucvtf.f32i64" => SveIntrinsicSpec::new(SveOpCode::Ucvtf, PRED_MERGING, 0).with_imm(1),
        "ucvtf.f64i32" => SveIntrinsicSpec::new(SveOpCode::Ucvtf, PRED_MERGING, 0).with_imm(2),
        "flogb" => SveIntrinsicSpec::new(SveOpCode::Flogb, PRED_MERGING, 0),

        // Complex FP, matrix multiply (`f32mm`/`f64mm`), BF16
        "fcadd" => SveIntrinsicSpec::new(SveOpCode::Fcadd, PRED_MERGING, 0).with_const_last(),
        "fcmla" => SveIntrinsicSpec::new(SveOpCode::Fcmla, PRED_MERGING, 0).with_const_last(),
        "fcmla.lane" => SveIntrinsicSpec::new(SveOpCode::Fcmla, PRED_NONE, SVE_FLAG_LANE)
            .with_const_last2(),
        "fmmla" => SveIntrinsicSpec::new(SveOpCode::Fmmla, PRED_NONE, 0),
        "bfdot" => SveIntrinsicSpec::new(SveOpCode::Bfdot, PRED_NONE, 0),
        "bfdot.lane" => SveIntrinsicSpec::new(SveOpCode::Bfdot, PRED_NONE, SVE_FLAG_LANE)
            .with_const_last(),
        "bfmmla" => SveIntrinsicSpec::new(SveOpCode::Bfmmla, PRED_NONE, 0),
        "bfmlalb" => SveIntrinsicSpec::new(SveOpCode::Bfmlalb, PRED_NONE, 0),
        "bfmlalb.lane" => SveIntrinsicSpec::new(SveOpCode::Bfmlalb, PRED_NONE, SVE_FLAG_LANE)
            .with_const_last(),
        "bfmlalt" => SveIntrinsicSpec::new(SveOpCode::Bfmlalt, PRED_NONE, 0),
        "bfmlalt.lane" => SveIntrinsicSpec::new(SveOpCode::Bfmlalt, PRED_NONE, SVE_FLAG_LANE)
            .with_const_last(),

        _ => return None,
    };
    Some(spec)
}
