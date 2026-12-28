//! SVE & SVE2 memory load, store, gather, scatter, tuple structure, and prefetch
//! intrinsic resolution.

use wz_ir::sve::SveOpCode;
use wz_ir::{PRED_NONE, PRED_ZEROING};

use super::SveIntrinsicSpec;

pub(crate) fn resolve_mem(stem: &str) -> Option<SveIntrinsicSpec> {
    let spec = match stem {
        // Contiguous & extending loads
        "ld1" => SveIntrinsicSpec::new(SveOpCode::Ld1, PRED_ZEROING, 0),
        "ld1.gather" => SveIntrinsicSpec::new(SveOpCode::Ld1Gather, PRED_ZEROING, 0),
        "ld1.gather.index" => SveIntrinsicSpec::new(SveOpCode::Ld1GatherIndex, PRED_ZEROING, 0),
        "ld1.gather.scalar.offset" => {
            SveIntrinsicSpec::new(SveOpCode::Ld1GatherScalarOffset, PRED_ZEROING, 0)
        }
        "ld1.gather.sxtw" => SveIntrinsicSpec::new(SveOpCode::Ld1GatherSxtw, PRED_ZEROING, 0),
        "ld1.gather.sxtw.index" => {
            SveIntrinsicSpec::new(SveOpCode::Ld1GatherSxtwIndex, PRED_ZEROING, 0)
        }
        "ld1.gather.uxtw" => SveIntrinsicSpec::new(SveOpCode::Ld1GatherUxtw, PRED_ZEROING, 0),
        "ld1.gather.uxtw.index" => {
            SveIntrinsicSpec::new(SveOpCode::Ld1GatherUxtwIndex, PRED_ZEROING, 0)
        }
        "ld1rq" => SveIntrinsicSpec::new(SveOpCode::Ld1rq, PRED_ZEROING, 0),
        "ld1ro" => SveIntrinsicSpec::new(SveOpCode::Ld1ro, PRED_ZEROING, 0),

        // First-faulting & non-faulting loads
        "ldff1" => SveIntrinsicSpec::new(SveOpCode::Ldff1, PRED_ZEROING, 0),
        "ldff1.gather" => SveIntrinsicSpec::new(SveOpCode::Ldff1Gather, PRED_ZEROING, 0),
        "ldff1.gather.index" => {
            SveIntrinsicSpec::new(SveOpCode::Ldff1GatherIndex, PRED_ZEROING, 0)
        }
        "ldff1.gather.scalar.offset" => {
            SveIntrinsicSpec::new(SveOpCode::Ldff1GatherScalarOffset, PRED_ZEROING, 0)
        }
        "ldff1.gather.sxtw" => SveIntrinsicSpec::new(SveOpCode::Ldff1GatherSxtw, PRED_ZEROING, 0),
        "ldff1.gather.sxtw.index" => {
            SveIntrinsicSpec::new(SveOpCode::Ldff1GatherSxtwIndex, PRED_ZEROING, 0)
        }
        "ldff1.gather.uxtw" => SveIntrinsicSpec::new(SveOpCode::Ldff1GatherUxtw, PRED_ZEROING, 0),
        "ldff1.gather.uxtw.index" => {
            SveIntrinsicSpec::new(SveOpCode::Ldff1GatherUxtwIndex, PRED_ZEROING, 0)
        }
        "ldnf1" => SveIntrinsicSpec::new(SveOpCode::Ldnf1, PRED_ZEROING, 0),

        // Non-temporal loads (SVE1 contiguous + SVE2 gather)
        "ldnt1" => SveIntrinsicSpec::new(SveOpCode::Ldnt1, PRED_ZEROING, 0),
        "ldnt1.gather" => SveIntrinsicSpec::new(SveOpCode::Ldnt1Gather, PRED_ZEROING, 0),
        "ldnt1.gather.index" => {
            SveIntrinsicSpec::new(SveOpCode::Ldnt1GatherIndex, PRED_ZEROING, 0)
        }
        "ldnt1.gather.scalar.offset" => {
            SveIntrinsicSpec::new(SveOpCode::Ldnt1GatherScalarOffset, PRED_ZEROING, 0)
        }
        "ldnt1.gather.uxtw" => SveIntrinsicSpec::new(SveOpCode::Ldnt1GatherUxtw, PRED_ZEROING, 0),

        // Interleaving structure loads (`ld2..4`)
        "ld2.sret" => SveIntrinsicSpec::new(SveOpCode::Ld2, PRED_ZEROING, 0),
        "ld3.sret" => SveIntrinsicSpec::new(SveOpCode::Ld3, PRED_ZEROING, 0),
        "ld4.sret" => SveIntrinsicSpec::new(SveOpCode::Ld4, PRED_ZEROING, 0),

        // Contiguous, scatter, non-temporal & structure stores
        "st1" => SveIntrinsicSpec::new(SveOpCode::St1, PRED_NONE, 0),
        "st1.scatter" => SveIntrinsicSpec::new(SveOpCode::St1Scatter, PRED_NONE, 0),
        "st1.scatter.index" => SveIntrinsicSpec::new(SveOpCode::St1ScatterIndex, PRED_NONE, 0),
        "st1.scatter.scalar.offset" => {
            SveIntrinsicSpec::new(SveOpCode::St1ScatterScalarOffset, PRED_NONE, 0)
        }
        "st1.scatter.sxtw" => SveIntrinsicSpec::new(SveOpCode::St1ScatterSxtw, PRED_NONE, 0),
        "st1.scatter.sxtw.index" => {
            SveIntrinsicSpec::new(SveOpCode::St1ScatterSxtwIndex, PRED_NONE, 0)
        }
        "st1.scatter.uxtw" => SveIntrinsicSpec::new(SveOpCode::St1ScatterUxtw, PRED_NONE, 0),
        "st1.scatter.uxtw.index" => {
            SveIntrinsicSpec::new(SveOpCode::St1ScatterUxtwIndex, PRED_NONE, 0)
        }
        "stnt1" => SveIntrinsicSpec::new(SveOpCode::Stnt1, PRED_NONE, 0),
        "stnt1.scatter" => SveIntrinsicSpec::new(SveOpCode::Stnt1Scatter, PRED_NONE, 0),
        "stnt1.scatter.index" => {
            SveIntrinsicSpec::new(SveOpCode::Stnt1ScatterIndex, PRED_NONE, 0)
        }
        "stnt1.scatter.scalar.offset" => {
            SveIntrinsicSpec::new(SveOpCode::Stnt1ScatterScalarOffset, PRED_NONE, 0)
        }
        "stnt1.scatter.uxtw" => SveIntrinsicSpec::new(SveOpCode::Stnt1ScatterUxtw, PRED_NONE, 0),
        "st2" => SveIntrinsicSpec::new(SveOpCode::St2, PRED_NONE, 0),
        "st3" => SveIntrinsicSpec::new(SveOpCode::St3, PRED_NONE, 0),
        "st4" => SveIntrinsicSpec::new(SveOpCode::St4, PRED_NONE, 0),

        // Prefetches (contiguous & gather); bits [11:8] carry element size tag (1=B, 2=H, 3=S, 4=D).
        "prf" => SveIntrinsicSpec::new(SveOpCode::Prf, PRED_NONE, 0).with_const_last(),
        "prfb.gather.index" => {
            SveIntrinsicSpec::new(SveOpCode::PrfGatherIndex, PRED_NONE, 0).with_imm(1 << 8).with_const_last()
        }
        "prfh.gather.index" => {
            SveIntrinsicSpec::new(SveOpCode::PrfGatherIndex, PRED_NONE, 0).with_imm(2 << 8).with_const_last()
        }
        "prfw.gather.index" => {
            SveIntrinsicSpec::new(SveOpCode::PrfGatherIndex, PRED_NONE, 0).with_imm(3 << 8).with_const_last()
        }
        "prfd.gather.index" => {
            SveIntrinsicSpec::new(SveOpCode::PrfGatherIndex, PRED_NONE, 0).with_imm(4 << 8).with_const_last()
        }
        "prfb.gather.scalar.offset" => {
            SveIntrinsicSpec::new(SveOpCode::PrfGatherScalarOffset, PRED_NONE, 0).with_imm(1 << 8).with_const_last()
        }
        "prfh.gather.scalar.offset" => {
            SveIntrinsicSpec::new(SveOpCode::PrfGatherScalarOffset, PRED_NONE, 0).with_imm(2 << 8).with_const_last()
        }
        "prfw.gather.scalar.offset" => {
            SveIntrinsicSpec::new(SveOpCode::PrfGatherScalarOffset, PRED_NONE, 0).with_imm(3 << 8).with_const_last()
        }
        "prfd.gather.scalar.offset" => {
            SveIntrinsicSpec::new(SveOpCode::PrfGatherScalarOffset, PRED_NONE, 0).with_imm(4 << 8).with_const_last()
        }
        "prfb.gather.sxtw.index" => {
            SveIntrinsicSpec::new(SveOpCode::PrfGatherSxtwIndex, PRED_NONE, 0).with_imm(1 << 8).with_const_last()
        }
        "prfh.gather.sxtw.index" => {
            SveIntrinsicSpec::new(SveOpCode::PrfGatherSxtwIndex, PRED_NONE, 0).with_imm(2 << 8).with_const_last()
        }
        "prfw.gather.sxtw.index" => {
            SveIntrinsicSpec::new(SveOpCode::PrfGatherSxtwIndex, PRED_NONE, 0).with_imm(3 << 8).with_const_last()
        }
        "prfd.gather.sxtw.index" => {
            SveIntrinsicSpec::new(SveOpCode::PrfGatherSxtwIndex, PRED_NONE, 0).with_imm(4 << 8).with_const_last()
        }
        "prfb.gather.uxtw.index" => {
            SveIntrinsicSpec::new(SveOpCode::PrfGatherUxtwIndex, PRED_NONE, 0).with_imm(1 << 8).with_const_last()
        }
        "prfh.gather.uxtw.index" => {
            SveIntrinsicSpec::new(SveOpCode::PrfGatherUxtwIndex, PRED_NONE, 0).with_imm(2 << 8).with_const_last()
        }
        "prfw.gather.uxtw.index" => {
            SveIntrinsicSpec::new(SveOpCode::PrfGatherUxtwIndex, PRED_NONE, 0).with_imm(3 << 8).with_const_last()
        }
        "prfd.gather.uxtw.index" => {
            SveIntrinsicSpec::new(SveOpCode::PrfGatherUxtwIndex, PRED_NONE, 0).with_imm(4 << 8).with_const_last()
        }

        _ => return None,
    };
    Some(spec)
}
