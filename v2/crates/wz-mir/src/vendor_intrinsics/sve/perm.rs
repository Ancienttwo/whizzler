//! SVE & SVE2 permute, unpack, lane, table-lookup, and generic scalable
//! `llvm.vector.{insert,reverse}.nxv*` intrinsic resolution.

use wz_ir::sve::{SVE_FLAG_SCALAR, SveOpCode};
use wz_ir::{PRED_MERGING, PRED_NONE};

use super::SveIntrinsicSpec;

/// Resolves the 13 `llvm.vector.{insert,reverse}.nxv*` intrinsics used by `stdarch/aarch64/sve`.
pub(crate) fn resolve_vector_scalable(llvm_name: &str) -> Option<SveIntrinsicSpec> {
    if llvm_name.starts_with("llvm.vector.insert.nxv") {
        return Some(
            SveIntrinsicSpec::new(SveOpCode::VectorInsert, PRED_NONE, 0).with_const_last(),
        );
    }
    if llvm_name.starts_with("llvm.vector.reverse.nxv") {
        return Some(SveIntrinsicSpec::new(SveOpCode::VectorReverse, PRED_NONE, 0));
    }
    None
}

pub(crate) fn resolve_perm(stem: &str) -> Option<SveIntrinsicSpec> {
    let spec = match stem {
        "sel" => SveIntrinsicSpec::new(SveOpCode::Sel, PRED_NONE, 0),
        "ext" => SveIntrinsicSpec::new(SveOpCode::Ext, PRED_NONE, 0).with_const_last(),
        "tbl" => SveIntrinsicSpec::new(SveOpCode::Tbl, PRED_NONE, 0),
        "tbl2" => SveIntrinsicSpec::new(SveOpCode::Tbl2, PRED_NONE, 0),
        "tbx" => SveIntrinsicSpec::new(SveOpCode::Tbx, PRED_NONE, 0),
        "trn1" => SveIntrinsicSpec::new(SveOpCode::Trn1, PRED_NONE, 0),
        "trn2" => SveIntrinsicSpec::new(SveOpCode::Trn2, PRED_NONE, 0),
        "uzp1" => SveIntrinsicSpec::new(SveOpCode::Uzp1, PRED_NONE, 0),
        "uzp2" => SveIntrinsicSpec::new(SveOpCode::Uzp2, PRED_NONE, 0),
        "zip1" => SveIntrinsicSpec::new(SveOpCode::Zip1, PRED_NONE, 0),
        "zip2" => SveIntrinsicSpec::new(SveOpCode::Zip2, PRED_NONE, 0),
        "trn1q" => SveIntrinsicSpec::new(SveOpCode::Trn1q, PRED_NONE, 0),
        "trn2q" => SveIntrinsicSpec::new(SveOpCode::Trn2q, PRED_NONE, 0),
        "uzp1q" => SveIntrinsicSpec::new(SveOpCode::Uzp1q, PRED_NONE, 0),
        "uzp2q" => SveIntrinsicSpec::new(SveOpCode::Uzp2q, PRED_NONE, 0),
        "zip1q" => SveIntrinsicSpec::new(SveOpCode::Zip1q, PRED_NONE, 0),
        "zip2q" => SveIntrinsicSpec::new(SveOpCode::Zip2q, PRED_NONE, 0),
        "rev" => SveIntrinsicSpec::new(SveOpCode::Rev, PRED_NONE, 0),
        "revb" => SveIntrinsicSpec::new(SveOpCode::Revb, PRED_MERGING, 0),
        "revh" => SveIntrinsicSpec::new(SveOpCode::Revh, PRED_MERGING, 0),
        "revw" => SveIntrinsicSpec::new(SveOpCode::Revw, PRED_MERGING, 0),
        "compact" => SveIntrinsicSpec::new(SveOpCode::Compact, PRED_NONE, 0),
        "splice" => SveIntrinsicSpec::new(SveOpCode::Splice, PRED_NONE, 0),
        "clasta" => SveIntrinsicSpec::new(SveOpCode::Clasta, PRED_NONE, 0),
        "clasta.n" => SveIntrinsicSpec::new(SveOpCode::Clasta, PRED_NONE, SVE_FLAG_SCALAR),
        "clastb" => SveIntrinsicSpec::new(SveOpCode::Clastb, PRED_NONE, 0),
        "clastb.n" => SveIntrinsicSpec::new(SveOpCode::Clastb, PRED_NONE, SVE_FLAG_SCALAR),
        "lasta" => SveIntrinsicSpec::new(SveOpCode::Lasta, PRED_NONE, 0),
        "lastb" => SveIntrinsicSpec::new(SveOpCode::Lastb, PRED_NONE, 0),
        "insr" => SveIntrinsicSpec::new(SveOpCode::Insr, PRED_NONE, 0),
        "sunpklo" => SveIntrinsicSpec::new(SveOpCode::Sunpklo, PRED_NONE, 0),
        "sunpkhi" => SveIntrinsicSpec::new(SveOpCode::Sunpkhi, PRED_NONE, 0),
        "uunpklo" => SveIntrinsicSpec::new(SveOpCode::Uunpklo, PRED_NONE, 0),
        "uunpkhi" => SveIntrinsicSpec::new(SveOpCode::Uunpkhi, PRED_NONE, 0),
        _ => return None,
    };
    Some(spec)
}
