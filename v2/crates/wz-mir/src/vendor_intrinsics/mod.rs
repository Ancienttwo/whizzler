//! Table-driven lowering for `stdarch` `llvm.aarch64.*` (all non-SVE) and
//! `llvm.x86.*` (all SSE–AVX2, crypto, and scalar) intrinsics.
//!
//! Organized into focused submodules (each strictly <= 2,000 lines).

pub(crate) mod aarch64;
pub(crate) mod sve;
pub(crate) mod wasm;
pub(crate) mod x86;

use rustc_codegen_ssa::mir::operand::OperandRef;

use crate::builder::WzBuilder;
use crate::repr::{WzType, WzValue};

/// Dispatches vendor `llvm.aarch64.*`, `llvm.aarch64.sve.*`, `llvm.vector.*` (SVE),
/// `llvm.x86.*`, and `llvm.wasm.*` intrinsics to the table-driven lowerers.
pub(crate) fn try_lower_table_vendor_intrinsic<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    if llvm_name.starts_with("llvm.aarch64.sve.") || llvm_name.starts_with("llvm.vector.") {
        if let Some(v) = sve::try_lower_sve_intrinsic(bx, llvm_name, args, ret_ty) {
            return Some(v);
        }
    }
    if llvm_name.starts_with("llvm.aarch64.") {
        return aarch64::try_lower(bx, llvm_name, args, ret_ty);
    }
    if llvm_name.starts_with("llvm.x86.") {
        return x86::try_lower(bx, llvm_name, args, ret_ty);
    }
    if llvm_name.starts_with("llvm.wasm.") {
        return wasm::try_lower_wasm_intrinsic(bx, llvm_name, args, ret_ty);
    }
    aarch64::try_lower_f16_round(bx, llvm_name, args, ret_ty)
}
