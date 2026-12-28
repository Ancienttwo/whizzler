//! SVE2, SVE2-AES, SVE2-SM4, SVE2-SHA3, and SVE2-BitPerm intrinsic resolution.

use wz_ir::sve::{
    SVE_FLAG_LANE, SVE_FLAG_REVERSED, SVE_FLAG_ROUNDING, SVE_FLAG_SATURATING, SVE_FLAG_SIGNED,
    SVE_FLAG_TOP, SveOpCode,
};
use wz_ir::{PRED_MERGING, PRED_NONE, PRED_ZEROING};

use super::SveIntrinsicSpec;

pub(crate) fn resolve_sve2(stem: &str) -> Option<SveIntrinsicSpec> {
    let spec = match stem {
        // High-half narrowing add/sub
        "addhnb" => SveIntrinsicSpec::new(SveOpCode::Addhn, PRED_NONE, 0),
        "addhnt" => SveIntrinsicSpec::new(SveOpCode::Addhn, PRED_NONE, SVE_FLAG_TOP),
        "raddhnb" => SveIntrinsicSpec::new(SveOpCode::Addhn, PRED_NONE, SVE_FLAG_ROUNDING),
        "raddhnt" => {
            SveIntrinsicSpec::new(SveOpCode::Addhn, PRED_NONE, SVE_FLAG_ROUNDING | SVE_FLAG_TOP)
        }
        "subhnb" => SveIntrinsicSpec::new(SveOpCode::Subhn, PRED_NONE, 0),
        "subhnt" => SveIntrinsicSpec::new(SveOpCode::Subhn, PRED_NONE, SVE_FLAG_TOP),
        "rsubhnb" => SveIntrinsicSpec::new(SveOpCode::Subhn, PRED_NONE, SVE_FLAG_ROUNDING),
        "rsubhnt" => {
            SveIntrinsicSpec::new(SveOpCode::Subhn, PRED_NONE, SVE_FLAG_ROUNDING | SVE_FLAG_TOP)
        }

        // Carry add/sub & integer pairwise
        "adclb" => SveIntrinsicSpec::new(SveOpCode::Adcl, PRED_NONE, 0),
        "adclt" => SveIntrinsicSpec::new(SveOpCode::Adcl, PRED_NONE, SVE_FLAG_TOP),
        "sbclb" => SveIntrinsicSpec::new(SveOpCode::Sbcl, PRED_NONE, 0),
        "sbclt" => SveIntrinsicSpec::new(SveOpCode::Sbcl, PRED_NONE, SVE_FLAG_TOP),
        "addp" => SveIntrinsicSpec::new(SveOpCode::Addp, PRED_MERGING, 0),
        "sminp" => SveIntrinsicSpec::new(SveOpCode::Minp, PRED_MERGING, SVE_FLAG_SIGNED),
        "uminp" => SveIntrinsicSpec::new(SveOpCode::Minp, PRED_MERGING, 0),
        "smaxp" => SveIntrinsicSpec::new(SveOpCode::Maxp, PRED_MERGING, SVE_FLAG_SIGNED),
        "umaxp" => SveIntrinsicSpec::new(SveOpCode::Maxp, PRED_MERGING, 0),

        // Absolute difference accumulate & widening add/sub
        "saba" => SveIntrinsicSpec::new(SveOpCode::Aba, PRED_NONE, SVE_FLAG_SIGNED),
        "uaba" => SveIntrinsicSpec::new(SveOpCode::Aba, PRED_NONE, 0),
        "sabalb" => SveIntrinsicSpec::new(SveOpCode::Abal, PRED_NONE, SVE_FLAG_SIGNED),
        "sabalt" => {
            SveIntrinsicSpec::new(SveOpCode::Abal, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_TOP)
        }
        "uabalb" => SveIntrinsicSpec::new(SveOpCode::Abal, PRED_NONE, 0),
        "uabalt" => SveIntrinsicSpec::new(SveOpCode::Abal, PRED_NONE, SVE_FLAG_TOP),
        "sabdlb" => SveIntrinsicSpec::new(SveOpCode::Abdl, PRED_NONE, SVE_FLAG_SIGNED),
        "sabdlt" => {
            SveIntrinsicSpec::new(SveOpCode::Abdl, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_TOP)
        }
        "uabdlb" => SveIntrinsicSpec::new(SveOpCode::Abdl, PRED_NONE, 0),
        "uabdlt" => SveIntrinsicSpec::new(SveOpCode::Abdl, PRED_NONE, SVE_FLAG_TOP),
        "sadalp" => SveIntrinsicSpec::new(SveOpCode::Adalp, PRED_MERGING, SVE_FLAG_SIGNED),
        "uadalp" => SveIntrinsicSpec::new(SveOpCode::Adalp, PRED_MERGING, 0),
        "saddlb" => SveIntrinsicSpec::new(SveOpCode::Addl, PRED_NONE, SVE_FLAG_SIGNED),
        "saddlt" => {
            SveIntrinsicSpec::new(SveOpCode::Addl, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_TOP)
        }
        "saddlbt" => SveIntrinsicSpec::new(SveOpCode::Saddlbt, PRED_NONE, SVE_FLAG_SIGNED),
        "uaddlb" => SveIntrinsicSpec::new(SveOpCode::Addl, PRED_NONE, 0),
        "uaddlt" => SveIntrinsicSpec::new(SveOpCode::Addl, PRED_NONE, SVE_FLAG_TOP),
        "saddwb" => SveIntrinsicSpec::new(SveOpCode::Addw, PRED_NONE, SVE_FLAG_SIGNED),
        "saddwt" => {
            SveIntrinsicSpec::new(SveOpCode::Addw, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_TOP)
        }
        "uaddwb" => SveIntrinsicSpec::new(SveOpCode::Addw, PRED_NONE, 0),
        "uaddwt" => SveIntrinsicSpec::new(SveOpCode::Addw, PRED_NONE, SVE_FLAG_TOP),
        "ssublb" => SveIntrinsicSpec::new(SveOpCode::Subl, PRED_NONE, SVE_FLAG_SIGNED),
        "ssublt" => {
            SveIntrinsicSpec::new(SveOpCode::Subl, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_TOP)
        }
        "ssublbt" => SveIntrinsicSpec::new(SveOpCode::Ssublbt, PRED_NONE, SVE_FLAG_SIGNED),
        "ssubltb" => SveIntrinsicSpec::new(SveOpCode::Ssubltb, PRED_NONE, SVE_FLAG_SIGNED),
        "usublb" => SveIntrinsicSpec::new(SveOpCode::Subl, PRED_NONE, 0),
        "usublt" => SveIntrinsicSpec::new(SveOpCode::Subl, PRED_NONE, SVE_FLAG_TOP),
        "ssubwb" => SveIntrinsicSpec::new(SveOpCode::Subw, PRED_NONE, SVE_FLAG_SIGNED),
        "ssubwt" => {
            SveIntrinsicSpec::new(SveOpCode::Subw, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_TOP)
        }
        "usubwb" => SveIntrinsicSpec::new(SveOpCode::Subw, PRED_NONE, 0),
        "usubwt" => SveIntrinsicSpec::new(SveOpCode::Subw, PRED_NONE, SVE_FLAG_TOP),

        // Halving add/sub
        "shadd" => SveIntrinsicSpec::new(SveOpCode::Hadd, PRED_MERGING, SVE_FLAG_SIGNED),
        "uhadd" => SveIntrinsicSpec::new(SveOpCode::Hadd, PRED_MERGING, 0),
        "srhadd" => {
            SveIntrinsicSpec::new(SveOpCode::Hadd, PRED_MERGING, SVE_FLAG_SIGNED | SVE_FLAG_ROUNDING)
        }
        "urhadd" => SveIntrinsicSpec::new(SveOpCode::Hadd, PRED_MERGING, SVE_FLAG_ROUNDING),
        "shsub" => SveIntrinsicSpec::new(SveOpCode::Hsub, PRED_MERGING, SVE_FLAG_SIGNED),
        "uhsub" => SveIntrinsicSpec::new(SveOpCode::Hsub, PRED_MERGING, 0),
        "shsubr" => {
            SveIntrinsicSpec::new(SveOpCode::Hsub, PRED_MERGING, SVE_FLAG_SIGNED | SVE_FLAG_REVERSED)
        }
        "uhsubr" => SveIntrinsicSpec::new(SveOpCode::Hsub, PRED_MERGING, SVE_FLAG_REVERSED),

        // Widening & saturating multiplies (vector & `.lane`)
        "smlalb" => SveIntrinsicSpec::new(SveOpCode::Mlal, PRED_NONE, SVE_FLAG_SIGNED),
        "smlalb.lane" => {
            SveIntrinsicSpec::new(SveOpCode::Mlal, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_LANE)
                .with_const_last()
        }
        "smlalt" => {
            SveIntrinsicSpec::new(SveOpCode::Mlal, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_TOP)
        }
        "smlalt.lane" => SveIntrinsicSpec::new(
            SveOpCode::Mlal,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_TOP | SVE_FLAG_LANE,
        )
        .with_const_last(),
        "umlalb" => SveIntrinsicSpec::new(SveOpCode::Mlal, PRED_NONE, 0),
        "umlalb.lane" => SveIntrinsicSpec::new(SveOpCode::Mlal, PRED_NONE, SVE_FLAG_LANE)
            .with_const_last(),
        "umlalt" => SveIntrinsicSpec::new(SveOpCode::Mlal, PRED_NONE, SVE_FLAG_TOP),
        "umlalt.lane" => {
            SveIntrinsicSpec::new(SveOpCode::Mlal, PRED_NONE, SVE_FLAG_TOP | SVE_FLAG_LANE)
                .with_const_last()
        }
        "smlslb" => SveIntrinsicSpec::new(SveOpCode::Mlsl, PRED_NONE, SVE_FLAG_SIGNED),
        "smlslb.lane" => {
            SveIntrinsicSpec::new(SveOpCode::Mlsl, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_LANE)
                .with_const_last()
        }
        "smlslt" => {
            SveIntrinsicSpec::new(SveOpCode::Mlsl, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_TOP)
        }
        "smlslt.lane" => SveIntrinsicSpec::new(
            SveOpCode::Mlsl,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_TOP | SVE_FLAG_LANE,
        )
        .with_const_last(),
        "umlslb" => SveIntrinsicSpec::new(SveOpCode::Mlsl, PRED_NONE, 0),
        "umlslb.lane" => SveIntrinsicSpec::new(SveOpCode::Mlsl, PRED_NONE, SVE_FLAG_LANE)
            .with_const_last(),
        "umlslt" => SveIntrinsicSpec::new(SveOpCode::Mlsl, PRED_NONE, SVE_FLAG_TOP),
        "umlslt.lane" => {
            SveIntrinsicSpec::new(SveOpCode::Mlsl, PRED_NONE, SVE_FLAG_TOP | SVE_FLAG_LANE)
                .with_const_last()
        }
        "smullb" => SveIntrinsicSpec::new(SveOpCode::Mull, PRED_NONE, SVE_FLAG_SIGNED),
        "smullb.lane" => {
            SveIntrinsicSpec::new(SveOpCode::Mull, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_LANE)
                .with_const_last()
        }
        "smullt" => {
            SveIntrinsicSpec::new(SveOpCode::Mull, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_TOP)
        }
        "smullt.lane" => SveIntrinsicSpec::new(
            SveOpCode::Mull,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_TOP | SVE_FLAG_LANE,
        )
        .with_const_last(),
        "umullb" => SveIntrinsicSpec::new(SveOpCode::Mull, PRED_NONE, 0),
        "umullb.lane" => SveIntrinsicSpec::new(SveOpCode::Mull, PRED_NONE, SVE_FLAG_LANE)
            .with_const_last(),
        "umullt" => SveIntrinsicSpec::new(SveOpCode::Mull, PRED_NONE, SVE_FLAG_TOP),
        "umullt.lane" => {
            SveIntrinsicSpec::new(SveOpCode::Mull, PRED_NONE, SVE_FLAG_TOP | SVE_FLAG_LANE)
                .with_const_last()
        }

        // Saturating doubling multiply-accumulate / multiply-high
        "sqdmlalb" => SveIntrinsicSpec::new(
            SveOpCode::Sqdmlal,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING,
        ),
        "sqdmlalb.lane" => SveIntrinsicSpec::new(
            SveOpCode::Sqdmlal,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_LANE,
        )
        .with_const_last(),
        "sqdmlalt" => SveIntrinsicSpec::new(
            SveOpCode::Sqdmlal,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_TOP,
        ),
        "sqdmlalt.lane" => SveIntrinsicSpec::new(
            SveOpCode::Sqdmlal,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_TOP | SVE_FLAG_LANE,
        )
        .with_const_last(),
        "sqdmlalbt" => SveIntrinsicSpec::new(
            SveOpCode::Sqdmlalbt,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING,
        ),
        "sqdmlslb" => SveIntrinsicSpec::new(
            SveOpCode::Sqdmlsl,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING,
        ),
        "sqdmlslb.lane" => SveIntrinsicSpec::new(
            SveOpCode::Sqdmlsl,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_LANE,
        )
        .with_const_last(),
        "sqdmlslt" => SveIntrinsicSpec::new(
            SveOpCode::Sqdmlsl,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_TOP,
        ),
        "sqdmlslt.lane" => SveIntrinsicSpec::new(
            SveOpCode::Sqdmlsl,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_TOP | SVE_FLAG_LANE,
        )
        .with_const_last(),
        "sqdmlslbt" => SveIntrinsicSpec::new(
            SveOpCode::Sqdmlslbt,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING,
        ),
        "sqdmulh" => SveIntrinsicSpec::new(
            SveOpCode::Sqdmulh,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING,
        ),
        "sqdmulh.lane" => SveIntrinsicSpec::new(
            SveOpCode::Sqdmulh,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_LANE,
        )
        .with_const_last(),
        "sqrdmulh" => SveIntrinsicSpec::new(
            SveOpCode::Sqrdmulh,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_ROUNDING,
        ),
        "sqrdmulh.lane" => SveIntrinsicSpec::new(
            SveOpCode::Sqrdmulh,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_ROUNDING | SVE_FLAG_LANE,
        )
        .with_const_last(),
        "sqrdmlah" => SveIntrinsicSpec::new(
            SveOpCode::Sqrdmlah,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_ROUNDING,
        ),
        "sqrdmlah.lane" => SveIntrinsicSpec::new(
            SveOpCode::Sqrdmlah,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_ROUNDING | SVE_FLAG_LANE,
        )
        .with_const_last(),
        "sqrdmlsh" => SveIntrinsicSpec::new(
            SveOpCode::Sqrdmlsh,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_ROUNDING,
        ),
        "sqrdmlsh.lane" => SveIntrinsicSpec::new(
            SveOpCode::Sqrdmlsh,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_ROUNDING | SVE_FLAG_LANE,
        )
        .with_const_last(),
        "sqdmullb" => SveIntrinsicSpec::new(
            SveOpCode::Sqdmull,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING,
        ),
        "sqdmullb.lane" => SveIntrinsicSpec::new(
            SveOpCode::Sqdmull,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_LANE,
        )
        .with_const_last(),
        "sqdmullt" => SveIntrinsicSpec::new(
            SveOpCode::Sqdmull,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_TOP,
        ),
        "sqdmullt.lane" => SveIntrinsicSpec::new(
            SveOpCode::Sqdmull,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_TOP | SVE_FLAG_LANE,
        )
        .with_const_last(),

        // Saturating unary, shifts, narrowing, extract & reciprocal estimates
        "sqabs" => SveIntrinsicSpec::new(
            SveOpCode::Sqabs,
            PRED_MERGING,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING,
        ),
        "sqneg" => SveIntrinsicSpec::new(
            SveOpCode::Sqneg,
            PRED_MERGING,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING,
        ),
        "sqshl" => SveIntrinsicSpec::new(
            SveOpCode::Qshl,
            PRED_MERGING,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING,
        ),
        "uqshl" => SveIntrinsicSpec::new(SveOpCode::Qshl, PRED_MERGING, SVE_FLAG_SATURATING),
        "sqrshl" => SveIntrinsicSpec::new(
            SveOpCode::Qshl,
            PRED_MERGING,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_ROUNDING,
        ),
        "uqrshl" => SveIntrinsicSpec::new(
            SveOpCode::Qshl,
            PRED_MERGING,
            SVE_FLAG_SATURATING | SVE_FLAG_ROUNDING,
        ),
        "sqshlu" => SveIntrinsicSpec::new(
            SveOpCode::Sqshlu,
            PRED_MERGING,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING,
        )
        .with_const_last(),
        "srshl" => {
            SveIntrinsicSpec::new(SveOpCode::Rshl, PRED_MERGING, SVE_FLAG_SIGNED | SVE_FLAG_ROUNDING)
        }
        "urshl" => SveIntrinsicSpec::new(SveOpCode::Rshl, PRED_MERGING, SVE_FLAG_ROUNDING),
        "srshr" => {
            SveIntrinsicSpec::new(SveOpCode::Rshr, PRED_MERGING, SVE_FLAG_SIGNED | SVE_FLAG_ROUNDING)
                .with_const_last()
        }
        "urshr" => SveIntrinsicSpec::new(SveOpCode::Rshr, PRED_MERGING, SVE_FLAG_ROUNDING)
            .with_const_last(),
        "ssra" => {
            SveIntrinsicSpec::new(SveOpCode::Sra, PRED_NONE, SVE_FLAG_SIGNED).with_const_last()
        }
        "usra" => SveIntrinsicSpec::new(SveOpCode::Sra, PRED_NONE, 0).with_const_last(),
        "srsra" => {
            SveIntrinsicSpec::new(SveOpCode::Sra, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_ROUNDING)
                .with_const_last()
        }
        "ursra" => SveIntrinsicSpec::new(SveOpCode::Sra, PRED_NONE, SVE_FLAG_ROUNDING)
            .with_const_last(),
        "sshllb" => {
            SveIntrinsicSpec::new(SveOpCode::Shll, PRED_NONE, SVE_FLAG_SIGNED).with_const_last()
        }
        "sshllt" => {
            SveIntrinsicSpec::new(SveOpCode::Shll, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_TOP)
                .with_const_last()
        }
        "ushllb" => SveIntrinsicSpec::new(SveOpCode::Shll, PRED_NONE, 0).with_const_last(),
        "ushllt" => {
            SveIntrinsicSpec::new(SveOpCode::Shll, PRED_NONE, SVE_FLAG_TOP).with_const_last()
        }
        "sli" => SveIntrinsicSpec::new(SveOpCode::Sli, PRED_NONE, 0).with_const_last(),
        "sri" => SveIntrinsicSpec::new(SveOpCode::Sri, PRED_NONE, 0).with_const_last(),
        "shrnb" => SveIntrinsicSpec::new(SveOpCode::Shrn, PRED_NONE, 0).with_const_last(),
        "shrnt" => {
            SveIntrinsicSpec::new(SveOpCode::Shrn, PRED_NONE, SVE_FLAG_TOP).with_const_last()
        }
        "rshrnb" => {
            SveIntrinsicSpec::new(SveOpCode::Shrn, PRED_NONE, SVE_FLAG_ROUNDING).with_const_last()
        }
        "rshrnt" => {
            SveIntrinsicSpec::new(SveOpCode::Shrn, PRED_NONE, SVE_FLAG_ROUNDING | SVE_FLAG_TOP)
                .with_const_last()
        }
        "sqshrnb" => SveIntrinsicSpec::new(
            SveOpCode::Qshrn,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING,
        )
        .with_const_last(),
        "sqshrnt" => SveIntrinsicSpec::new(
            SveOpCode::Qshrn,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_TOP,
        )
        .with_const_last(),
        "sqrshrnb" => SveIntrinsicSpec::new(
            SveOpCode::Qshrn,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_ROUNDING,
        )
        .with_const_last(),
        "sqrshrnt" => SveIntrinsicSpec::new(
            SveOpCode::Qshrn,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_ROUNDING | SVE_FLAG_TOP,
        )
        .with_const_last(),
        "uqshrnb" => {
            SveIntrinsicSpec::new(SveOpCode::Qshrn, PRED_NONE, SVE_FLAG_SATURATING).with_const_last()
        }
        "uqshrnt" => SveIntrinsicSpec::new(
            SveOpCode::Qshrn,
            PRED_NONE,
            SVE_FLAG_SATURATING | SVE_FLAG_TOP,
        )
        .with_const_last(),
        "uqrshrnb" => SveIntrinsicSpec::new(
            SveOpCode::Qshrn,
            PRED_NONE,
            SVE_FLAG_SATURATING | SVE_FLAG_ROUNDING,
        )
        .with_const_last(),
        "uqrshrnt" => SveIntrinsicSpec::new(
            SveOpCode::Qshrn,
            PRED_NONE,
            SVE_FLAG_SATURATING | SVE_FLAG_ROUNDING | SVE_FLAG_TOP,
        )
        .with_const_last(),
        "sqshrunb" => SveIntrinsicSpec::new(
            SveOpCode::Sqshrun,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING,
        )
        .with_const_last(),
        "sqshrunt" => SveIntrinsicSpec::new(
            SveOpCode::Sqshrun,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_TOP,
        )
        .with_const_last(),
        "sqrshrunb" => SveIntrinsicSpec::new(
            SveOpCode::Sqshrun,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_ROUNDING,
        )
        .with_const_last(),
        "sqrshrunt" => SveIntrinsicSpec::new(
            SveOpCode::Sqshrun,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_ROUNDING | SVE_FLAG_TOP,
        )
        .with_const_last(),
        "sqxtnb" => SveIntrinsicSpec::new(
            SveOpCode::Qxtn,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING,
        ),
        "sqxtnt" => SveIntrinsicSpec::new(
            SveOpCode::Qxtn,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_TOP,
        ),
        "uqxtnb" => SveIntrinsicSpec::new(SveOpCode::Qxtn, PRED_NONE, SVE_FLAG_SATURATING),
        "uqxtnt" => {
            SveIntrinsicSpec::new(SveOpCode::Qxtn, PRED_NONE, SVE_FLAG_SATURATING | SVE_FLAG_TOP)
        }
        "sqxtunb" => SveIntrinsicSpec::new(
            SveOpCode::Sqxtun,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING,
        ),
        "sqxtunt" => SveIntrinsicSpec::new(
            SveOpCode::Sqxtun,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_TOP,
        ),
        "urecpe" => SveIntrinsicSpec::new(SveOpCode::Urecpe, PRED_MERGING, 0),
        "ursqrte" => SveIntrinsicSpec::new(SveOpCode::Ursqrte, PRED_MERGING, 0),

        // Ternary bitwise, interleaved XOR, BitPerm
        "bsl" => SveIntrinsicSpec::new(SveOpCode::Bsl, PRED_NONE, 0),
        "bsl1n" => SveIntrinsicSpec::new(SveOpCode::Bsl1n, PRED_NONE, 0),
        "bsl2n" => SveIntrinsicSpec::new(SveOpCode::Bsl2n, PRED_NONE, 0),
        "nbsl" => SveIntrinsicSpec::new(SveOpCode::Nbsl, PRED_NONE, 0),
        "eor3" => SveIntrinsicSpec::new(SveOpCode::Eor3, PRED_NONE, 0),
        "bcax" => SveIntrinsicSpec::new(SveOpCode::Bcax, PRED_NONE, 0),
        "xar" => SveIntrinsicSpec::new(SveOpCode::Xar, PRED_NONE, 0).with_const_last(),
        "eorbt" => SveIntrinsicSpec::new(SveOpCode::Eorbt, PRED_NONE, 0),
        "eortb" => SveIntrinsicSpec::new(SveOpCode::Eortb, PRED_NONE, 0),
        "bdep.x" => SveIntrinsicSpec::new(SveOpCode::Bdep, PRED_NONE, 0),
        "bext.x" => SveIntrinsicSpec::new(SveOpCode::Bext, PRED_NONE, 0),
        "bgrp.x" => SveIntrinsicSpec::new(SveOpCode::Bgrp, PRED_NONE, 0),

        // Complex integer, histogram, string match, polynomial & crypto
        "cadd.x" => SveIntrinsicSpec::new(SveOpCode::Cadd, PRED_NONE, 0).with_const_last(),
        "sqcadd.x" => SveIntrinsicSpec::new(
            SveOpCode::Sqcadd,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING,
        )
        .with_const_last(),
        "cdot" => SveIntrinsicSpec::new(SveOpCode::Cdot, PRED_NONE, 0).with_const_last(),
        "cdot.lane" => {
            SveIntrinsicSpec::new(SveOpCode::Cdot, PRED_NONE, SVE_FLAG_LANE).with_const_last2()
        }
        "cmla.x" => SveIntrinsicSpec::new(SveOpCode::Cmla, PRED_NONE, 0).with_const_last(),
        "cmla.lane.x" => {
            SveIntrinsicSpec::new(SveOpCode::Cmla, PRED_NONE, SVE_FLAG_LANE).with_const_last2()
        }
        "sqrdcmlah.x" => SveIntrinsicSpec::new(
            SveOpCode::Sqrdcmlah,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_ROUNDING,
        )
        .with_const_last(),
        "sqrdcmlah.lane.x" => SveIntrinsicSpec::new(
            SveOpCode::Sqrdcmlah,
            PRED_NONE,
            SVE_FLAG_SIGNED | SVE_FLAG_SATURATING | SVE_FLAG_ROUNDING | SVE_FLAG_LANE,
        )
        .with_const_last2(),
        "histcnt" => SveIntrinsicSpec::new(SveOpCode::Histcnt, PRED_ZEROING, 0),
        "histseg" => SveIntrinsicSpec::new(SveOpCode::Histseg, PRED_NONE, 0),
        "match" => SveIntrinsicSpec::new(SveOpCode::Match, PRED_ZEROING, 0),
        "nmatch" => SveIntrinsicSpec::new(SveOpCode::Nmatch, PRED_ZEROING, 0),
        "pmul" => SveIntrinsicSpec::new(SveOpCode::Pmul, PRED_NONE, 0),
        "pmullb.pair" => SveIntrinsicSpec::new(SveOpCode::PmullPair, PRED_NONE, 0),
        "pmullt.pair" => SveIntrinsicSpec::new(SveOpCode::PmullPair, PRED_NONE, SVE_FLAG_TOP),
        "aesd" => SveIntrinsicSpec::new(SveOpCode::Aesd, PRED_NONE, 0),
        "aese" => SveIntrinsicSpec::new(SveOpCode::Aese, PRED_NONE, 0),
        "aesimc" => SveIntrinsicSpec::new(SveOpCode::Aesimc, PRED_NONE, 0),
        "aesmc" => SveIntrinsicSpec::new(SveOpCode::Aesmc, PRED_NONE, 0),
        "sm4e" => SveIntrinsicSpec::new(SveOpCode::Sm4e, PRED_NONE, 0),
        "sm4ekey" => SveIntrinsicSpec::new(SveOpCode::Sm4ekey, PRED_NONE, 0),
        "rax1" => SveIntrinsicSpec::new(SveOpCode::Rax1, PRED_NONE, 0),

        _ => return None,
    };
    Some(spec)
}
