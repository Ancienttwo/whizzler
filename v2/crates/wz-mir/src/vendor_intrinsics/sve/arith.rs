//! SVE integer arithmetic, bitwise, shift, compare, horizontal reduction,
//! dot-product, `i8mm` matrix multiply, `adr`, `index`, and `dup` intrinsic resolution.

use wz_ir::sve::{
    SVE_FLAG_LANE, SVE_FLAG_REVERSED, SVE_FLAG_SATURATING, SVE_FLAG_SIGNED, SVE_FLAG_WIDE,
    SveOpCode,
};
use wz_ir::{PRED_MERGING, PRED_NONE, PRED_ZEROING};

use super::SveIntrinsicSpec;

pub(crate) fn resolve_arith(stem: &str) -> Option<SveIntrinsicSpec> {
    let spec = match stem {
        // Basic arithmetic & bitwise
        "add" => SveIntrinsicSpec::new(SveOpCode::Add, PRED_MERGING, 0),
        "sub" => SveIntrinsicSpec::new(SveOpCode::Sub, PRED_MERGING, 0),
        "subr" => SveIntrinsicSpec::new(SveOpCode::Sub, PRED_MERGING, SVE_FLAG_REVERSED),
        "mul" => SveIntrinsicSpec::new(SveOpCode::Mul, PRED_MERGING, 0),
        "mul.lane" => SveIntrinsicSpec::new(SveOpCode::Mul, PRED_NONE, SVE_FLAG_LANE).with_const_last(),
        "smulh" => SveIntrinsicSpec::new(SveOpCode::Mulh, PRED_MERGING, SVE_FLAG_SIGNED),
        "umulh" => SveIntrinsicSpec::new(SveOpCode::Mulh, PRED_MERGING, 0),
        "mla" => SveIntrinsicSpec::new(SveOpCode::Mla, PRED_MERGING, 0),
        "mla.lane" => SveIntrinsicSpec::new(SveOpCode::Mla, PRED_NONE, SVE_FLAG_LANE).with_const_last(),
        "mls" => SveIntrinsicSpec::new(SveOpCode::Mls, PRED_MERGING, 0),
        "mls.lane" => SveIntrinsicSpec::new(SveOpCode::Mls, PRED_NONE, SVE_FLAG_LANE).with_const_last(),
        "mad" => SveIntrinsicSpec::new(SveOpCode::Mad, PRED_MERGING, 0),
        "msb" => SveIntrinsicSpec::new(SveOpCode::Msb, PRED_MERGING, 0),
        "sdiv" => SveIntrinsicSpec::new(SveOpCode::Div, PRED_MERGING, SVE_FLAG_SIGNED),
        "udiv" => SveIntrinsicSpec::new(SveOpCode::Div, PRED_MERGING, 0),
        "sdivr" => {
            SveIntrinsicSpec::new(SveOpCode::Div, PRED_MERGING, SVE_FLAG_SIGNED | SVE_FLAG_REVERSED)
        }
        "udivr" => SveIntrinsicSpec::new(SveOpCode::Div, PRED_MERGING, SVE_FLAG_REVERSED),

        // Unary integer & bit ops
        "abs" => SveIntrinsicSpec::new(SveOpCode::Abs, PRED_MERGING, SVE_FLAG_SIGNED),
        "neg" => SveIntrinsicSpec::new(SveOpCode::Neg, PRED_MERGING, SVE_FLAG_SIGNED),
        "not" => SveIntrinsicSpec::new(SveOpCode::Not, PRED_MERGING, 0),
        "cnot" => SveIntrinsicSpec::new(SveOpCode::Cnot, PRED_MERGING, 0),
        "cls" => SveIntrinsicSpec::new(SveOpCode::Cls, PRED_MERGING, SVE_FLAG_SIGNED),
        "clz" => SveIntrinsicSpec::new(SveOpCode::Clz, PRED_MERGING, 0),
        "cnt" => SveIntrinsicSpec::new(SveOpCode::Cnt, PRED_MERGING, 0),
        "rbit" => SveIntrinsicSpec::new(SveOpCode::Rbit, PRED_MERGING, 0),
        "sxtb" => SveIntrinsicSpec::new(SveOpCode::Sxtb, PRED_MERGING, SVE_FLAG_SIGNED),
        "sxth" => SveIntrinsicSpec::new(SveOpCode::Sxth, PRED_MERGING, SVE_FLAG_SIGNED),
        "sxtw" => SveIntrinsicSpec::new(SveOpCode::Sxtw, PRED_MERGING, SVE_FLAG_SIGNED),
        "uxtb" => SveIntrinsicSpec::new(SveOpCode::Uxtb, PRED_MERGING, 0),
        "uxth" => SveIntrinsicSpec::new(SveOpCode::Uxth, PRED_MERGING, 0),
        "uxtw" => SveIntrinsicSpec::new(SveOpCode::Uxtw, PRED_MERGING, 0),

        // Bitwise binary & min/max/abd
        "and" => SveIntrinsicSpec::new(SveOpCode::And, PRED_MERGING, 0),
        "orr" => SveIntrinsicSpec::new(SveOpCode::Orr, PRED_MERGING, 0),
        "eor" => SveIntrinsicSpec::new(SveOpCode::Eor, PRED_MERGING, 0),
        "bic" => SveIntrinsicSpec::new(SveOpCode::Bic, PRED_MERGING, 0),
        "smin" => SveIntrinsicSpec::new(SveOpCode::Min, PRED_MERGING, SVE_FLAG_SIGNED),
        "umin" => SveIntrinsicSpec::new(SveOpCode::Min, PRED_MERGING, 0),
        "smax" => SveIntrinsicSpec::new(SveOpCode::Max, PRED_MERGING, SVE_FLAG_SIGNED),
        "umax" => SveIntrinsicSpec::new(SveOpCode::Max, PRED_MERGING, 0),
        "sabd" => SveIntrinsicSpec::new(SveOpCode::Abd, PRED_MERGING, SVE_FLAG_SIGNED),
        "uabd" => SveIntrinsicSpec::new(SveOpCode::Abd, PRED_MERGING, 0),

        // Shifts
        "lsl" => SveIntrinsicSpec::new(SveOpCode::Lsl, PRED_MERGING, 0),
        "lsl.wide" => SveIntrinsicSpec::new(SveOpCode::Lsl, PRED_MERGING, SVE_FLAG_WIDE),
        "lsr" => SveIntrinsicSpec::new(SveOpCode::Lsr, PRED_MERGING, 0),
        "lsr.wide" => SveIntrinsicSpec::new(SveOpCode::Lsr, PRED_MERGING, SVE_FLAG_WIDE),
        "asr" => SveIntrinsicSpec::new(SveOpCode::Asr, PRED_MERGING, SVE_FLAG_SIGNED),
        "asr.wide" => {
            SveIntrinsicSpec::new(SveOpCode::Asr, PRED_MERGING, SVE_FLAG_SIGNED | SVE_FLAG_WIDE)
        }
        "asrd" => SveIntrinsicSpec::new(SveOpCode::Asrd, PRED_MERGING, SVE_FLAG_SIGNED)
            .with_const_last(),

        // Saturating add/sub (SVE1 unpredicated `.x` & SVE2 predicated)
        "sqadd" => {
            SveIntrinsicSpec::new(SveOpCode::Sqadd, PRED_MERGING, SVE_FLAG_SIGNED | SVE_FLAG_SATURATING)
        }
        "sqadd.x" => {
            SveIntrinsicSpec::new(SveOpCode::Sqadd, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_SATURATING)
        }
        "uqadd" => SveIntrinsicSpec::new(SveOpCode::Uqadd, PRED_MERGING, SVE_FLAG_SATURATING),
        "uqadd.x" => SveIntrinsicSpec::new(SveOpCode::Uqadd, PRED_NONE, SVE_FLAG_SATURATING),
        "sqsub" => {
            SveIntrinsicSpec::new(SveOpCode::Sqsub, PRED_MERGING, SVE_FLAG_SIGNED | SVE_FLAG_SATURATING)
        }
        "sqsub.x" => {
            SveIntrinsicSpec::new(SveOpCode::Sqsub, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_SATURATING)
        }
        "sqsubr" => SveIntrinsicSpec::new(
            SveOpCode::Sqsub,
            PRED_MERGING,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_REVERSED,
        ),
        "uqsub" => SveIntrinsicSpec::new(SveOpCode::Uqsub, PRED_MERGING, SVE_FLAG_SATURATING),
        "uqsub.x" => SveIntrinsicSpec::new(SveOpCode::Uqsub, PRED_NONE, SVE_FLAG_SATURATING),
        "uqsubr" => SveIntrinsicSpec::new(
            SveOpCode::Uqsub,
            PRED_MERGING,
            SVE_FLAG_SATURATING | SVE_FLAG_REVERSED,
        ),
        "suqadd" => SveIntrinsicSpec::new(
            SveOpCode::Suqadd,
            PRED_MERGING,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING,
        ),
        "usqadd" => SveIntrinsicSpec::new(SveOpCode::Usqadd, PRED_MERGING, SVE_FLAG_SATURATING),

        // Integer comparisons (vector & `.wide`)
        "cmpeq" => SveIntrinsicSpec::new(SveOpCode::Cmpeq, PRED_ZEROING, 0),
        "cmpeq.wide" => SveIntrinsicSpec::new(SveOpCode::Cmpeq, PRED_ZEROING, SVE_FLAG_WIDE),
        "cmpne" => SveIntrinsicSpec::new(SveOpCode::Cmpne, PRED_ZEROING, 0),
        "cmpne.wide" => SveIntrinsicSpec::new(SveOpCode::Cmpne, PRED_ZEROING, SVE_FLAG_WIDE),
        "cmpgt" => SveIntrinsicSpec::new(SveOpCode::Cmpgt, PRED_ZEROING, SVE_FLAG_SIGNED),
        "cmpgt.wide" => {
            SveIntrinsicSpec::new(SveOpCode::Cmpgt, PRED_ZEROING, SVE_FLAG_SIGNED | SVE_FLAG_WIDE)
        }
        "cmpge" => SveIntrinsicSpec::new(SveOpCode::Cmpge, PRED_ZEROING, SVE_FLAG_SIGNED),
        "cmpge.wide" => {
            SveIntrinsicSpec::new(SveOpCode::Cmpge, PRED_ZEROING, SVE_FLAG_SIGNED | SVE_FLAG_WIDE)
        }
        "cmplt" => SveIntrinsicSpec::new(SveOpCode::Cmplt, PRED_ZEROING, SVE_FLAG_SIGNED),
        "cmplt.wide" => {
            SveIntrinsicSpec::new(SveOpCode::Cmplt, PRED_ZEROING, SVE_FLAG_SIGNED | SVE_FLAG_WIDE)
        }
        "cmple" => SveIntrinsicSpec::new(SveOpCode::Cmple, PRED_ZEROING, SVE_FLAG_SIGNED),
        "cmple.wide" => {
            SveIntrinsicSpec::new(SveOpCode::Cmple, PRED_ZEROING, SVE_FLAG_SIGNED | SVE_FLAG_WIDE)
        }
        "cmphi" => SveIntrinsicSpec::new(SveOpCode::Cmphi, PRED_ZEROING, 0),
        "cmphi.wide" => SveIntrinsicSpec::new(SveOpCode::Cmphi, PRED_ZEROING, SVE_FLAG_WIDE),
        "cmphs" => SveIntrinsicSpec::new(SveOpCode::Cmphs, PRED_ZEROING, 0),
        "cmphs.wide" => SveIntrinsicSpec::new(SveOpCode::Cmphs, PRED_ZEROING, SVE_FLAG_WIDE),
        "cmplo" => SveIntrinsicSpec::new(SveOpCode::Cmplo, PRED_ZEROING, 0),
        "cmplo.wide" => SveIntrinsicSpec::new(SveOpCode::Cmplo, PRED_ZEROING, SVE_FLAG_WIDE),
        "cmpls" => SveIntrinsicSpec::new(SveOpCode::Cmpls, PRED_ZEROING, 0),
        "cmpls.wide" => SveIntrinsicSpec::new(SveOpCode::Cmpls, PRED_ZEROING, SVE_FLAG_WIDE),

        // Horizontal reductions
        "saddv" => SveIntrinsicSpec::new(SveOpCode::Addv, PRED_NONE, SVE_FLAG_SIGNED),
        "uaddv" => SveIntrinsicSpec::new(SveOpCode::Addv, PRED_NONE, 0),
        "sminv" => SveIntrinsicSpec::new(SveOpCode::Minv, PRED_NONE, SVE_FLAG_SIGNED),
        "uminv" => SveIntrinsicSpec::new(SveOpCode::Minv, PRED_NONE, 0),
        "smaxv" => SveIntrinsicSpec::new(SveOpCode::Maxv, PRED_NONE, SVE_FLAG_SIGNED),
        "umaxv" => SveIntrinsicSpec::new(SveOpCode::Maxv, PRED_NONE, 0),
        "andv" => SveIntrinsicSpec::new(SveOpCode::Andv, PRED_NONE, 0),
        "orv" => SveIntrinsicSpec::new(SveOpCode::Orv, PRED_NONE, 0),
        "eorv" => SveIntrinsicSpec::new(SveOpCode::Eorv, PRED_NONE, 0),

        // Dot products & matrix multiply (`i8mm`)
        "sdot" => SveIntrinsicSpec::new(SveOpCode::Sdot, PRED_NONE, SVE_FLAG_SIGNED),
        "sdot.lane" => {
            SveIntrinsicSpec::new(SveOpCode::Sdot, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_LANE)
                .with_const_last()
        }
        "udot" => SveIntrinsicSpec::new(SveOpCode::Udot, PRED_NONE, 0),
        "udot.lane" => SveIntrinsicSpec::new(SveOpCode::Udot, PRED_NONE, SVE_FLAG_LANE)
            .with_const_last(),
        "usdot" => SveIntrinsicSpec::new(SveOpCode::Usdot, PRED_NONE, 0),
        "usdot.lane" => SveIntrinsicSpec::new(SveOpCode::Usdot, PRED_NONE, SVE_FLAG_LANE)
            .with_const_last(),
        "sudot.lane" => SveIntrinsicSpec::new(SveOpCode::Sudot, PRED_NONE, SVE_FLAG_LANE)
            .with_const_last(),
        "smmla" => SveIntrinsicSpec::new(SveOpCode::Smmla, PRED_NONE, SVE_FLAG_SIGNED),
        "ummla" => SveIntrinsicSpec::new(SveOpCode::Ummla, PRED_NONE, 0),
        "usmmla" => SveIntrinsicSpec::new(SveOpCode::Usmmla, PRED_NONE, 0),

        // Address computation, index, broadcast
        "adrb" => SveIntrinsicSpec::new(SveOpCode::Adr, PRED_NONE, 0).with_imm(0),
        "adrh" => SveIntrinsicSpec::new(SveOpCode::Adr, PRED_NONE, 0).with_imm(1),
        "adrw" => SveIntrinsicSpec::new(SveOpCode::Adr, PRED_NONE, 0).with_imm(2),
        "adrd" => SveIntrinsicSpec::new(SveOpCode::Adr, PRED_NONE, 0).with_imm(3),
        "index" => SveIntrinsicSpec::new(SveOpCode::Index, PRED_NONE, 0),
        "dup" => SveIntrinsicSpec::new(SveOpCode::Dup, PRED_MERGING, 0),
        "dup.x" => SveIntrinsicSpec::new(SveOpCode::DupX, PRED_NONE, 0),
        "dupq.lane" => SveIntrinsicSpec::new(SveOpCode::DupqLane, PRED_NONE, SVE_FLAG_LANE)
            .with_const_last(),

        _ => return None,
    };
    Some(spec)
}
