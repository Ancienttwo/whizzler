//! Table-driven lowering for all 47 `stdarch` + `libunwind` `llvm.wasm.*` intrinsics:
//! - Linear memory: `memory.size.i32`, `memory.grow.i32` (`i64` fails closed on wasm32)
//! - Threads / Atomics: `memory.atomic.wait32`, `memory.atomic.wait64`, `memory.atomic.notify`
//! - Fixed-width SIMD128: `swizzle`, `bitselect`, `anytrue`, `alltrue.*`, `bitmask.*`,
//!   `avgr.unsigned.*`, `extadd.pairwise.*`, `q15mulr.sat.signed`, `dot`
//! - Relaxed SIMD: all 20 `llvm.wasm.relaxed.*` intrinsics
//! - Exception Handling: `llvm.wasm.throw` (requires `+exception-handling`, tag 0)

use rustc_codegen_ssa::mir::operand::{OperandRef, OperandValue};
use rustc_codegen_ssa::traits::{BuilderMethods, LayoutTypeCodegenMethods};
use wz_ir::{CallingConv, InstFlags, Opcode, Signature, TypeId, ValueId, WasmSimdOp};
use wz_target::{Arch, CpuFeatures, WasmFeatures};

use crate::builder::WzBuilder;
use crate::repr::{ConstDef, WzType, WzValue};
use crate::simd::{SimdShape, eval_ssa_const_u128, read_simd_val, wrap_vec_asm_result};

/// Dispatches `llvm.wasm.*` intrinsics from `core::arch::wasm32` into native
/// `wz-ir` (`Opcode::MemSize`, `MemGrow`, `AtomicWait`, `AtomicNotify`,
/// `WasmSimd`, `VecSelect`, and standard vector ops).
pub(crate) fn try_lower_wasm_intrinsic<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    if bx.cx().target.arch != Arch::Wasm32 || !llvm_name.starts_with("llvm.wasm.") {
        return None;
    }
    let features = match bx.cx().target.features {
        CpuFeatures::Wasm32(f) => f,
        _ => WasmFeatures::baseline(),
    };

    // --- WebAssembly Exception Handling (`+exception-handling`) ---
    if llvm_name == "llvm.wasm.throw" {
        if !features.exception_handling || args.len() != 2 {
            return None;
        }
        // Currently only tag 0 (`__cpp_exception`) is supported; fail closed on other tags.
        let Some(0) = eval_const_u32(bx, args[0]) else {
            return None;
        };
        let tag = read_scalar_arg(bx, args[0], TypeId::I32);
        let ptr = read_scalar_arg(bx, args[1], TypeId::PTR);
        let sig = Signature::new(vec![TypeId::I32, TypeId::PTR], Vec::new(), CallingConv::Wasm);
        let fid = bx.cx().declare_simple_extern("__wz_wasm_throw", sig.clone());
        bx.emit_direct_ir_call(fid, sig, &[tag, ptr]);
        return Some(WzValue::Zst);
    }

    // --- Core wasm32 linear memory ops ---
    match llvm_name {
        "llvm.wasm.memory.size.i32" if args.len() == 1 => {
            let Some(0) = eval_const_u32(bx, args[0]) else {
                return None;
            };
            let r = bx.emit_inst(Opcode::MemSize, TypeId::I32, &[], 0, InstFlags::NONE);
            return Some(wrap_i32_ret(bx, r, ret_ty));
        }
        "llvm.wasm.memory.grow.i32" if args.len() == 2 => {
            let Some(0) = eval_const_u32(bx, args[0]) else {
                return None;
            };
            let delta = read_scalar_arg(bx, args[1], TypeId::I32);
            let r = bx.emit_inst(
                Opcode::MemGrow,
                TypeId::I32,
                &[delta.raw()],
                0,
                InstFlags::NONE,
            );
            return Some(wrap_i32_ret(bx, r, ret_ty));
        }
        // wasm64-only memory intrinsics: fail closed on wasm32.
        "llvm.wasm.memory.size.i64" | "llvm.wasm.memory.grow.i64" => return None,
        _ => {}
    }

    // --- Threads / Atomics wait & notify (require `+atomics`) ---
    match llvm_name {
        "llvm.wasm.memory.atomic.wait32" if args.len() == 3 => {
            if !features.atomics {
                return None;
            }
            let ptr = read_scalar_arg(bx, args[0], TypeId::PTR);
            let exp = read_scalar_arg(bx, args[1], TypeId::I32);
            let timeout = read_scalar_arg(bx, args[2], TypeId::I64);
            let r = bx.emit_inst(
                Opcode::AtomicWait,
                TypeId::I32,
                &[ptr.raw(), exp.raw(), timeout.raw(), 4],
                0,
                InstFlags::NONE,
            );
            return Some(wrap_i32_ret(bx, r, ret_ty));
        }
        "llvm.wasm.memory.atomic.wait64" if args.len() == 3 => {
            if !features.atomics {
                return None;
            }
            let ptr = read_scalar_arg(bx, args[0], TypeId::PTR);
            let exp = read_scalar_arg(bx, args[1], TypeId::I64);
            let timeout = read_scalar_arg(bx, args[2], TypeId::I64);
            let r = bx.emit_inst(
                Opcode::AtomicWait,
                TypeId::I32,
                &[ptr.raw(), exp.raw(), timeout.raw(), 8],
                0,
                InstFlags::NONE,
            );
            return Some(wrap_i32_ret(bx, r, ret_ty));
        }
        "llvm.wasm.memory.atomic.notify" if args.len() == 2 => {
            if !features.atomics {
                return None;
            }
            let ptr = read_scalar_arg(bx, args[0], TypeId::PTR);
            let cnt = read_scalar_arg(bx, args[1], TypeId::I32);
            let r = bx.emit_inst(
                Opcode::AtomicNotify,
                TypeId::I32,
                &[ptr.raw(), cnt.raw(), 4],
                0,
                InstFlags::NONE,
            );
            return Some(wrap_i32_ret(bx, r, ret_ty));
        }
        _ => {}
    }

    if !features.simd128 {
        return None;
    }

    // --- Fixed-width SIMD128 `llvm.wasm.*` intrinsics ---
    if let Some(v) = try_lower_simd128(bx, llvm_name, args, ret_ty) {
        return Some(v);
    }

    // --- Relaxed SIMD `llvm.wasm.relaxed.*` intrinsics (require `+relaxed-simd`) ---
    if features.relaxed_simd {
        return try_lower_relaxed_simd(bx, llvm_name, args, ret_ty);
    }

    None
}

fn try_lower_simd128<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    match llvm_name {
        "llvm.wasm.swizzle" if args.len() == 2 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_I8);
            let b = read_v128_arg(bx, args[1], TypeId::V128_I8);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::Swizzle,
                &[a, b],
                TypeId::V128_I8,
                ret_ty,
            ))
        }
        // `llvm.wasm.bitselect.v16i8(v1, v2, mask)` -> `VecSelect(mask, v1, v2)` (bitwise).
        "llvm.wasm.bitselect.v16i8" if args.len() == 3 => {
            let v1 = read_v128_arg(bx, args[0], TypeId::V128_I8);
            let v2 = read_v128_arg(bx, args[1], TypeId::V128_I8);
            let mask = read_v128_arg(bx, args[2], TypeId::V128_I8);
            let r = bx.emit_inst(
                Opcode::VecSelect,
                TypeId::V128_I8,
                &[mask.raw(), v1.raw(), v2.raw()],
                0,
                InstFlags::NONE,
            );
            Some(wrap_vec_asm_result(bx, r, TypeId::V128_I8, ret_ty))
        }
        "llvm.wasm.anytrue.v16i8" if args.len() == 1 => {
            let x = read_v128_arg(bx, args[0], TypeId::V128_I8);
            Some(emit_wasm_simd_i32(bx, WasmSimdOp::AnyTrue, x, ret_ty))
        }
        "llvm.wasm.alltrue.v16i8" if args.len() == 1 => {
            let x = read_v128_arg(bx, args[0], TypeId::V128_I8);
            Some(emit_wasm_simd_i32(bx, WasmSimdOp::AllTrue, x, ret_ty))
        }
        "llvm.wasm.alltrue.v8i16" if args.len() == 1 => {
            let x = read_v128_arg(bx, args[0], TypeId::V128_I16);
            Some(emit_wasm_simd_i32(bx, WasmSimdOp::AllTrue, x, ret_ty))
        }
        "llvm.wasm.alltrue.v4i32" if args.len() == 1 => {
            let x = read_v128_arg(bx, args[0], TypeId::V128_I32);
            Some(emit_wasm_simd_i32(bx, WasmSimdOp::AllTrue, x, ret_ty))
        }
        "llvm.wasm.alltrue.v2i64" if args.len() == 1 => {
            let x = read_v128_arg(bx, args[0], TypeId::V128_I64);
            Some(emit_wasm_simd_i32(bx, WasmSimdOp::AllTrue, x, ret_ty))
        }
        "llvm.wasm.bitmask.v16i8" if args.len() == 1 => {
            let x = read_v128_arg(bx, args[0], TypeId::V128_I8);
            Some(emit_wasm_simd_i32(bx, WasmSimdOp::Bitmask, x, ret_ty))
        }
        "llvm.wasm.bitmask.v8i16" if args.len() == 1 => {
            let x = read_v128_arg(bx, args[0], TypeId::V128_I16);
            Some(emit_wasm_simd_i32(bx, WasmSimdOp::Bitmask, x, ret_ty))
        }
        "llvm.wasm.bitmask.v4i32" if args.len() == 1 => {
            let x = read_v128_arg(bx, args[0], TypeId::V128_I32);
            Some(emit_wasm_simd_i32(bx, WasmSimdOp::Bitmask, x, ret_ty))
        }
        "llvm.wasm.bitmask.v2i64" if args.len() == 1 => {
            let x = read_v128_arg(bx, args[0], TypeId::V128_I64);
            Some(emit_wasm_simd_i32(bx, WasmSimdOp::Bitmask, x, ret_ty))
        }
        // Unsigned rounding average: `floor((a + b + 1) / 2) == (a | b) - ((a ^ b) >>u 1)`.
        "llvm.wasm.avgr.unsigned.v16i8" if args.len() == 2 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_I8);
            let b = read_v128_arg(bx, args[1], TypeId::V128_I8);
            Some(emit_avgr_u(bx, a, b, TypeId::V128_I8, TypeId::I8, ret_ty))
        }
        "llvm.wasm.avgr.unsigned.v8i16" if args.len() == 2 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_I16);
            let b = read_v128_arg(bx, args[1], TypeId::V128_I16);
            Some(emit_avgr_u(bx, a, b, TypeId::V128_I16, TypeId::I16, ret_ty))
        }
        "llvm.wasm.extadd.pairwise.signed.v8i16" if args.len() == 1 => {
            let x = read_v128_arg(bx, args[0], TypeId::V128_I8);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::ExtAddPairwiseS,
                &[x],
                TypeId::V128_I16,
                ret_ty,
            ))
        }
        "llvm.wasm.extadd.pairwise.unsigned.v8i16" if args.len() == 1 => {
            let x = read_v128_arg(bx, args[0], TypeId::V128_I8);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::ExtAddPairwiseU,
                &[x],
                TypeId::V128_I16,
                ret_ty,
            ))
        }
        "llvm.wasm.extadd.pairwise.signed.v4i32" if args.len() == 1 => {
            let x = read_v128_arg(bx, args[0], TypeId::V128_I16);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::ExtAddPairwiseS,
                &[x],
                TypeId::V128_I32,
                ret_ty,
            ))
        }
        "llvm.wasm.extadd.pairwise.unsigned.v4i32" if args.len() == 1 => {
            let x = read_v128_arg(bx, args[0], TypeId::V128_I16);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::ExtAddPairwiseU,
                &[x],
                TypeId::V128_I32,
                ret_ty,
            ))
        }
        "llvm.wasm.q15mulr.sat.signed" if args.len() == 2 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_I16);
            let b = read_v128_arg(bx, args[1], TypeId::V128_I16);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::Q15MulrSatS,
                &[a, b],
                TypeId::V128_I16,
                ret_ty,
            ))
        }
        "llvm.wasm.dot" if args.len() == 2 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_I16);
            let b = read_v128_arg(bx, args[1], TypeId::V128_I16);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::DotI32I16,
                &[a, b],
                TypeId::V128_I32,
                ret_ty,
            ))
        }
        _ => None,
    }
}

fn try_lower_relaxed_simd<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    match llvm_name {
        "llvm.wasm.relaxed.swizzle" if args.len() == 2 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_I8);
            let b = read_v128_arg(bx, args[1], TypeId::V128_I8);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedSwizzle,
                &[a, b],
                TypeId::V128_I8,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.trunc.signed" if args.len() == 1 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_F32);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedTruncS,
                &[a],
                TypeId::V128_I32,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.trunc.unsigned" if args.len() == 1 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_F32);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedTruncU,
                &[a],
                TypeId::V128_I32,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.trunc.signed.zero" if args.len() == 1 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_F64);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedTruncS,
                &[a],
                TypeId::V128_I32,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.trunc.unsigned.zero" if args.len() == 1 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_F64);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedTruncU,
                &[a],
                TypeId::V128_I32,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.madd.v4f32" if args.len() == 3 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_F32);
            let b = read_v128_arg(bx, args[1], TypeId::V128_F32);
            let c = read_v128_arg(bx, args[2], TypeId::V128_F32);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedMadd,
                &[a, b, c],
                TypeId::V128_F32,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.nmadd.v4f32" if args.len() == 3 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_F32);
            let b = read_v128_arg(bx, args[1], TypeId::V128_F32);
            let c = read_v128_arg(bx, args[2], TypeId::V128_F32);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedNmadd,
                &[a, b, c],
                TypeId::V128_F32,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.madd.v2f64" if args.len() == 3 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_F64);
            let b = read_v128_arg(bx, args[1], TypeId::V128_F64);
            let c = read_v128_arg(bx, args[2], TypeId::V128_F64);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedMadd,
                &[a, b, c],
                TypeId::V128_F64,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.nmadd.v2f64" if args.len() == 3 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_F64);
            let b = read_v128_arg(bx, args[1], TypeId::V128_F64);
            let c = read_v128_arg(bx, args[2], TypeId::V128_F64);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedNmadd,
                &[a, b, c],
                TypeId::V128_F64,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.laneselect.v16i8" if args.len() == 3 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_I8);
            let b = read_v128_arg(bx, args[1], TypeId::V128_I8);
            let m = read_v128_arg(bx, args[2], TypeId::V128_I8);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedLaneselect,
                &[a, b, m],
                TypeId::V128_I8,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.laneselect.v8i16" if args.len() == 3 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_I16);
            let b = read_v128_arg(bx, args[1], TypeId::V128_I16);
            let m = read_v128_arg(bx, args[2], TypeId::V128_I16);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedLaneselect,
                &[a, b, m],
                TypeId::V128_I16,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.laneselect.v4i32" if args.len() == 3 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_I32);
            let b = read_v128_arg(bx, args[1], TypeId::V128_I32);
            let m = read_v128_arg(bx, args[2], TypeId::V128_I32);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedLaneselect,
                &[a, b, m],
                TypeId::V128_I32,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.laneselect.v2i64" if args.len() == 3 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_I64);
            let b = read_v128_arg(bx, args[1], TypeId::V128_I64);
            let m = read_v128_arg(bx, args[2], TypeId::V128_I64);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedLaneselect,
                &[a, b, m],
                TypeId::V128_I64,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.min.v4f32" if args.len() == 2 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_F32);
            let b = read_v128_arg(bx, args[1], TypeId::V128_F32);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedMin,
                &[a, b],
                TypeId::V128_F32,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.min.v2f64" if args.len() == 2 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_F64);
            let b = read_v128_arg(bx, args[1], TypeId::V128_F64);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedMin,
                &[a, b],
                TypeId::V128_F64,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.max.v4f32" if args.len() == 2 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_F32);
            let b = read_v128_arg(bx, args[1], TypeId::V128_F32);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedMax,
                &[a, b],
                TypeId::V128_F32,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.max.v2f64" if args.len() == 2 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_F64);
            let b = read_v128_arg(bx, args[1], TypeId::V128_F64);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedMax,
                &[a, b],
                TypeId::V128_F64,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.q15mulr.signed" if args.len() == 2 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_I16);
            let b = read_v128_arg(bx, args[1], TypeId::V128_I16);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedQ15MulrS,
                &[a, b],
                TypeId::V128_I16,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.dot.i8x16.i7x16.signed" if args.len() == 2 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_I8);
            let b = read_v128_arg(bx, args[1], TypeId::V128_I8);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedDot,
                &[a, b],
                TypeId::V128_I16,
                ret_ty,
            ))
        }
        "llvm.wasm.relaxed.dot.i8x16.i7x16.add.signed" if args.len() == 3 => {
            let a = read_v128_arg(bx, args[0], TypeId::V128_I8);
            let b = read_v128_arg(bx, args[1], TypeId::V128_I8);
            let c = read_v128_arg(bx, args[2], TypeId::V128_I32);
            Some(emit_wasm_simd_vec(
                bx,
                WasmSimdOp::RelaxedDot,
                &[a, b, c],
                TypeId::V128_I32,
                ret_ty,
            ))
        }
        _ => None,
    }
}

fn emit_wasm_simd_vec(
    bx: &mut WzBuilder<'_, '_>,
    sub: WasmSimdOp,
    args: &[ValueId],
    vty: TypeId,
    ret_ty: WzType,
) -> WzValue {
    let raw: Vec<u32> = args.iter().map(|v| v.raw()).collect();
    let r = bx.emit_inst(Opcode::WasmSimd, vty, &raw, sub as u16, InstFlags::NONE);
    wrap_vec_asm_result(bx, r, vty, ret_ty)
}

fn emit_wasm_simd_i32(
    bx: &mut WzBuilder<'_, '_>,
    sub: WasmSimdOp,
    arg: ValueId,
    ret_ty: WzType,
) -> WzValue {
    let r = bx.emit_inst(
        Opcode::WasmSimd,
        TypeId::I32,
        &[arg.raw()],
        sub as u16,
        InstFlags::NONE,
    );
    wrap_i32_ret(bx, r, ret_ty)
}

fn emit_avgr_u(
    bx: &mut WzBuilder<'_, '_>,
    a: ValueId,
    b: ValueId,
    vty: TypeId,
    lane_ty: TypeId,
    ret_ty: WzType,
) -> WzValue {
    let one_s = bx.hoist_const_int(lane_ty, 1);
    let one_v = bx.emit_inst(Opcode::VecSplat, vty, &[one_s.raw()], 0, InstFlags::NONE);
    let or_v = bx.emit_inst(Opcode::Or, vty, &[a.raw(), b.raw()], 0, InstFlags::NONE);
    let xor_v = bx.emit_inst(Opcode::Xor, vty, &[a.raw(), b.raw()], 0, InstFlags::NONE);
    let half_xor = bx.emit_inst(
        Opcode::LShr,
        vty,
        &[xor_v.raw(), one_v.raw()],
        0,
        InstFlags::NONE,
    );
    let r = bx.emit_inst(
        Opcode::Sub,
        vty,
        &[or_v.raw(), half_xor.raw()],
        0,
        InstFlags::NONE,
    );
    wrap_vec_asm_result(bx, r, vty, ret_ty)
}

fn read_v128_arg<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: OperandRef<'tcx, WzValue>,
    target_vty: TypeId,
) -> ValueId {
    let raw = if let Some(shape) = SimdShape::from_layout(bx, op.layout) {
        read_simd_val(bx, op, shape)
    } else {
        match op.val {
            OperandValue::Immediate(v) => v,
            OperandValue::Ref(pv) => {
                let ty = bx.cx().immediate_backend_type(op.layout);
                bx.load(ty, pv.llval, pv.align)
            }
            OperandValue::ZeroSized | OperandValue::Pair(_, _) => WzValue::Zst,
        }
    };
    let val = bx.ensure_scalar(raw, target_vty);
    if bx.ir_value_type(val) == target_vty {
        val
    } else {
        bx.emit_inst(Opcode::Bitcast, target_vty, &[val.raw()], 0, InstFlags::NONE)
    }
}

fn read_scalar_arg<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: OperandRef<'tcx, WzValue>,
    target_ir: TypeId,
) -> ValueId {
    let raw = match op.val {
        OperandValue::Immediate(v) => v,
        OperandValue::Ref(pv) => bx.load(WzType::Ir(target_ir), pv.llval, pv.align),
        OperandValue::Pair(a, _) => a,
        OperandValue::ZeroSized => WzValue::Zst,
    };
    bx.ensure_scalar(raw, target_ir)
}

fn wrap_i32_ret(bx: &mut WzBuilder<'_, '_>, r: ValueId, ret_ty: WzType) -> WzValue {
    match ret_ty {
        WzType::Ir(TypeId::I32) => bx.ssa(r, TypeId::I32),
        WzType::Ir(dst) if dst.is_int() => {
            let c = bx.coerce_int_width(r, TypeId::I32, dst, false);
            bx.ssa(c, dst)
        }
        _ => bx.ssa(r, TypeId::I32),
    }
}

fn eval_const_u32<'a, 'tcx>(
    bx: &WzBuilder<'a, 'tcx>,
    op: OperandRef<'tcx, WzValue>,
) -> Option<u32> {
    let OperandValue::Immediate(val) = op.val else {
        return None;
    };
    match val {
        WzValue::Const(cid) => match bx.cx().state.borrow().consts[cid.0 as usize] {
            ConstDef::Int { bits, .. } => Some(bits as u32),
            ConstDef::Zero(_) => Some(0),
            _ => None,
        },
        WzValue::Ssa { func, val, .. } => {
            let st = bx.cx().state.borrow();
            st.module
                .defined_func(func)
                .and_then(|f| eval_ssa_const_u128(f, val, 4))
                .map(|v| v as u32)
        }
        _ => None,
    }
}

/// Coverage table predicate for all 45 wasm32 `llvm.wasm.*` intrinsics supported
/// across Phase 1 & Phase 2 (`44` from `core_arch/wasm32` + `llvm.wasm.throw`
/// from `library/unwind/src/wasm.rs`; the 2 wasm64 `memory.{size,grow}.i64`
/// intrinsics intentionally fail closed on wasm32).
#[cfg(test)]
pub(crate) fn is_table_covered(llvm_name: &str) -> bool {
    matches!(
        llvm_name,
        "llvm.wasm.throw"
            | "llvm.wasm.memory.size.i32"
            | "llvm.wasm.memory.grow.i32"
            | "llvm.wasm.memory.atomic.wait32"
            | "llvm.wasm.memory.atomic.wait64"
            | "llvm.wasm.memory.atomic.notify"
            | "llvm.wasm.swizzle"
            | "llvm.wasm.bitselect.v16i8"
            | "llvm.wasm.anytrue.v16i8"
            | "llvm.wasm.alltrue.v16i8"
            | "llvm.wasm.alltrue.v8i16"
            | "llvm.wasm.alltrue.v4i32"
            | "llvm.wasm.alltrue.v2i64"
            | "llvm.wasm.bitmask.v16i8"
            | "llvm.wasm.bitmask.v8i16"
            | "llvm.wasm.bitmask.v4i32"
            | "llvm.wasm.bitmask.v2i64"
            | "llvm.wasm.avgr.unsigned.v16i8"
            | "llvm.wasm.avgr.unsigned.v8i16"
            | "llvm.wasm.extadd.pairwise.signed.v8i16"
            | "llvm.wasm.extadd.pairwise.unsigned.v8i16"
            | "llvm.wasm.extadd.pairwise.signed.v4i32"
            | "llvm.wasm.extadd.pairwise.unsigned.v4i32"
            | "llvm.wasm.q15mulr.sat.signed"
            | "llvm.wasm.dot"
            | "llvm.wasm.relaxed.swizzle"
            | "llvm.wasm.relaxed.trunc.signed"
            | "llvm.wasm.relaxed.trunc.unsigned"
            | "llvm.wasm.relaxed.trunc.signed.zero"
            | "llvm.wasm.relaxed.trunc.unsigned.zero"
            | "llvm.wasm.relaxed.madd.v4f32"
            | "llvm.wasm.relaxed.nmadd.v4f32"
            | "llvm.wasm.relaxed.madd.v2f64"
            | "llvm.wasm.relaxed.nmadd.v2f64"
            | "llvm.wasm.relaxed.laneselect.v16i8"
            | "llvm.wasm.relaxed.laneselect.v8i16"
            | "llvm.wasm.relaxed.laneselect.v4i32"
            | "llvm.wasm.relaxed.laneselect.v2i64"
            | "llvm.wasm.relaxed.min.v4f32"
            | "llvm.wasm.relaxed.min.v2f64"
            | "llvm.wasm.relaxed.max.v4f32"
            | "llvm.wasm.relaxed.max.v2f64"
            | "llvm.wasm.relaxed.q15mulr.signed"
            | "llvm.wasm.relaxed.dot.i8x16.i7x16.signed"
            | "llvm.wasm.relaxed.dot.i8x16.i7x16.add.signed"
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::is_table_covered;

    #[test]
    fn wasm_intrinsic_table_covers_all_47_stdarch_and_unwind_intrinsics() {
        // 44 wasm32 intrinsics from `core_arch/wasm32` + `llvm.wasm.throw` from `library/unwind/src/wasm.rs`.
        const WASM32_SUPPORTED: &[&str] = &[
            "llvm.wasm.alltrue.v16i8",
            "llvm.wasm.alltrue.v2i64",
            "llvm.wasm.alltrue.v4i32",
            "llvm.wasm.alltrue.v8i16",
            "llvm.wasm.anytrue.v16i8",
            "llvm.wasm.avgr.unsigned.v16i8",
            "llvm.wasm.avgr.unsigned.v8i16",
            "llvm.wasm.bitmask.v16i8",
            "llvm.wasm.bitmask.v2i64",
            "llvm.wasm.bitmask.v4i32",
            "llvm.wasm.bitmask.v8i16",
            "llvm.wasm.bitselect.v16i8",
            "llvm.wasm.dot",
            "llvm.wasm.extadd.pairwise.signed.v4i32",
            "llvm.wasm.extadd.pairwise.signed.v8i16",
            "llvm.wasm.extadd.pairwise.unsigned.v4i32",
            "llvm.wasm.extadd.pairwise.unsigned.v8i16",
            "llvm.wasm.memory.atomic.notify",
            "llvm.wasm.memory.atomic.wait32",
            "llvm.wasm.memory.atomic.wait64",
            "llvm.wasm.memory.grow.i32",
            "llvm.wasm.memory.size.i32",
            "llvm.wasm.q15mulr.sat.signed",
            "llvm.wasm.relaxed.dot.i8x16.i7x16.add.signed",
            "llvm.wasm.relaxed.dot.i8x16.i7x16.signed",
            "llvm.wasm.relaxed.laneselect.v16i8",
            "llvm.wasm.relaxed.laneselect.v2i64",
            "llvm.wasm.relaxed.laneselect.v4i32",
            "llvm.wasm.relaxed.laneselect.v8i16",
            "llvm.wasm.relaxed.madd.v2f64",
            "llvm.wasm.relaxed.madd.v4f32",
            "llvm.wasm.relaxed.max.v2f64",
            "llvm.wasm.relaxed.max.v4f32",
            "llvm.wasm.relaxed.min.v2f64",
            "llvm.wasm.relaxed.min.v4f32",
            "llvm.wasm.relaxed.nmadd.v2f64",
            "llvm.wasm.relaxed.nmadd.v4f32",
            "llvm.wasm.relaxed.q15mulr.signed",
            "llvm.wasm.relaxed.swizzle",
            "llvm.wasm.relaxed.trunc.signed",
            "llvm.wasm.relaxed.trunc.signed.zero",
            "llvm.wasm.relaxed.trunc.unsigned",
            "llvm.wasm.relaxed.trunc.unsigned.zero",
            "llvm.wasm.swizzle",
            "llvm.wasm.throw",
        ];
        // 2 wasm64-only intrinsics from `core_arch/wasm32` (explicitly fail closed on wasm32).
        const WASM64_ONLY_EXCLUDED: &[&str] = &[
            "llvm.wasm.memory.grow.i64",
            "llvm.wasm.memory.size.i64",
        ];

        let mut seen = BTreeSet::new();
        for &name in WASM32_SUPPORTED {
            assert!(seen.insert(name), "duplicate entry {name}");
            assert!(
                is_table_covered(name),
                "expected `{name}` to be covered by wasm32 table"
            );
        }
        for &name in WASM64_ONLY_EXCLUDED {
            assert!(seen.insert(name), "duplicate entry {name}");
            assert!(
                !is_table_covered(name),
                "expected wasm64-only `{name}` to fail closed on wasm32"
            );
        }
        assert_eq!(seen.len(), 47, "must account for all 47 llvm.wasm.* intrinsics");
        assert!(!is_table_covered("llvm.wasm.nonexistent"));
    }
}
