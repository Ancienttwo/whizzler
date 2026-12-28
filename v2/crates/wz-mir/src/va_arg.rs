//! Cross-ABI `va_arg` lowering for System V AMD64 (`SysV64`), ARM64 AAPCS64
//! (`Aapcs64`), Apple ARM64 (`AppleAapcs64`), Microsoft x64 (`Win64`),
//! Microsoft ARM64 (`WinArm64`), and WebAssembly (`Wasm32`).
//!
//! Dispatches strictly on the enclosing function's effective calling convention
//! (so `extern "sysv64"` on Windows and `extern "win64"` on Linux use the exact
//! `va_list` representation of that calling convention) and supports scalar
//! integers/pointers, `i128`/`u128`, `f16`/`f32`/`f64`/`f128`, 128-bit SIMD
//! vectors, HFAs/HVAs, and arbitrary aggregate structs (`<= 16` B and `> 16` B).

use rustc_abi::{Align, BackendRepr, Size};
use rustc_codegen_ssa::MemFlags;
use rustc_codegen_ssa::mir::IntrinsicResult;
use rustc_codegen_ssa::mir::operand::OperandValue;
use rustc_codegen_ssa::mir::place::PlaceValue;
use rustc_codegen_ssa::traits::{
    BuilderMethods, ConstCodegenMethods, LayoutTypeCodegenMethods,
};
use rustc_middle::ty;
use rustc_middle::ty::layout::{HasTypingEnv, LayoutOf, TyAndLayout};
use wz_ir::{ICmpPred, InstFlags, Opcode, TypeId, ValueId};
use wz_target::{Arch, CallingConv, Os, TargetSpec};

use crate::builder::WzBuilder;
use crate::cx::{WzCodegenCx, align_up};
use crate::repr::{AggTypeDef, WzType, WzValue};
use crate::rustc_compat::layout_align;
use crate::types::scalar_to_ir;

/// Effective `va_list` layout selected for a `va_arg` operation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum VaListAbi {
    /// Microsoft x64 Windows: `char*` walking 8-byte slots; arguments
    /// `> 8` bytes (or non-power-of-two aggregates) are passed indirectly by pointer.
    Win64,
    /// Microsoft ARM64 Windows (`aarch64-pc-windows-msvc`): `char*` walking contiguous
    /// 8-byte slots; types `<= 16` bytes (including `i128`, `v128`, and non-pow2 structs)
    /// are passed directly across 1–2 slots (16-byte aligned when `align >= 16`), while
    /// composites `> 16` bytes are passed indirectly by pointer.
    WinArm64,
    /// System V AMD64: 24-byte `struct __va_list_tag`
    /// `{ gp_offset: u32, fp_offset: u32, overflow_arg_area: *mut u8, reg_save_area: *mut u8 }`.
    SysV64,
    /// Linux / ELF ARM64 AAPCS64: 32-byte `struct __va_list`
    /// `{ __stack: *mut u8, __gr_top: *mut u8, __vr_top: *mut u8, __gr_offs: i32, __vr_offs: i32 }`.
    Aapcs64,
    /// Apple ARM64: `char*` walking naturally-aligned 8-byte stack slots.
    AppleAapcs64,
    /// WebAssembly 32-bit C ABI: 32-bit `char*` walking 4-byte-aligned slots.
    Wasm32,
}

/// Resolves the `va_list` ABI from the enclosing function's `CallingConv` and
/// target platform, allowing cross-ABI variadic functions (`extern "sysv64"`
/// on Windows, `extern "win64"` on Linux) to use the exact ABI `va_list` layout.
pub(crate) fn resolve_va_list_abi(func_cc: CallingConv, target: &TargetSpec) -> VaListAbi {
    match func_cc {
        CallingConv::Win64 | CallingConv::Vectorcall => VaListAbi::Win64,
        CallingConv::EfiApi => match target.arch {
            Arch::X86_64 => VaListAbi::Win64,
            Arch::AArch64 => VaListAbi::Aapcs64,
            Arch::Wasm32 => VaListAbi::Wasm32,
        },
        CallingConv::SysV64 => VaListAbi::SysV64,
        CallingConv::AppleAapcs64 => VaListAbi::AppleAapcs64,
        CallingConv::Aapcs64 => {
            // Windows ARM64 uses Microsoft's `char*` contiguous 8-byte slot layout
            // (`size <= 16` direct across 1-2 slots, `> 16` indirect pointer).
            if target.os == Os::Windows {
                VaListAbi::WinArm64
            } else {
                VaListAbi::Aapcs64
            }
        }
        CallingConv::Wasm => VaListAbi::Wasm32,
        // `C`, `Rust`, and internal conventions inherit the target's C variadic ABI
        // (e.g. a Rust helper function receiving `VaList<'_>` from an `extern "C"` fn).
        _ => match (target.arch, target.os) {
            (Arch::Wasm32, _) | (_, Os::Wasi | Os::Unknown) => VaListAbi::Wasm32,
            (Arch::AArch64, Os::Windows) => VaListAbi::WinArm64,
            (_, Os::Windows) => VaListAbi::Win64,
            (Arch::AArch64, Os::MacOs) => VaListAbi::AppleAapcs64,
            (Arch::AArch64, _) => VaListAbi::Aapcs64,
            (Arch::X86_64, _) => VaListAbi::SysV64,
        },
    }
}

/// Primitive leaf field inside a `va_arg` target type (used for ABI classification).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum VaLeafKind {
    Int,
    Ptr,
    /// IEEE-754 float with bit width (`16`, `32`, `64`, or `128`).
    Float(u8),
    /// 64-bit short SIMD vector (`v64`).
    Vec64,
    /// 128-bit SIMD vector (`v128`).
    Vec128,
    /// Wide SIMD vector (`> 128` bits, byte size).
    VecWide(u32),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct VaLeaf {
    pub offset: u64,
    pub size: u64,
    pub kind: VaLeafKind,
}

/// Target-independent flattened description of a `va_arg` argument type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VaTypeDesc {
    pub size: u64,
    pub align: u32,
    pub is_aggregate: bool,
    pub has_unaligned_field: bool,
    pub has_union: bool,
    pub leaves: Vec<VaLeaf>,
}

/// System V AMD64 `va_arg` passing classification (§3.2.3 & §3.5.7).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum SysV64Class {
    /// 1 GP register (`gp_offset <= 40`, step 8) or overflow slot.
    Gp1,
    /// 2 consecutive GP registers (`gp_offset <= 32`, step 16) or overflow slot.
    Gp2,
    /// 1 XMM register (`fp_offset <= 160`, step 16) or overflow slot.
    Sse1,
    /// 2 XMM registers (`fp_offset <= 144`, step 32, 16-byte RSA stride) or overflow slot.
    Sse2,
    /// 1 GP + 1 XMM register (`gp_offset <= 40 && fp_offset <= 160`).
    /// `first_is_gp == true` => eightbyte 0 in GP, eightbyte 1 in XMM.
    Mixed { first_is_gp: bool },
    /// Always passed in `overflow_arg_area` (`size > 16` or unaligned packed field).
    Memory,
}

/// ARM64 AAPCS64 `va_arg` passing classification (ARM IHI 0055B §6.8 & §B.3).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Aapcs64Class {
    /// 1 or 2 GP registers in `__gr_offs` (with optional 16-byte register-pair alignment).
    Gp { nreg: u8, align16: bool },
    /// 1..=4 homogeneous FP/SIMD registers in `__vr_offs` (16-byte RSA slot per element).
    Vr { elem_size: u64, count: u8 },
    /// Composite `> 16` bytes (non-HFA/HVA): caller passes an 8-byte pointer in GP/`__stack`.
    IndirectPtr,
}

/// Microsoft x64 Windows `va_arg` passing classification.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Win64Class {
    /// Passed directly inside the 8-byte slot (`1`, `2`, `4`, or `8` bytes).
    DirectSlot,
    /// Passed indirectly by pointer stored inside the 8-byte slot (`> 8` B or non-pow2 aggregate).
    IndirectPtr,
}

/// Microsoft Windows ARM64 (`aarch64-pc-windows-msvc`) `va_arg` passing classification.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum WinArm64Class {
    /// Passed directly across 1–2 contiguous 8-byte slots (`size <= 16`).
    /// When `align16` is true (`align >= 16`), the `va_list` pointer aligns up to 16 bytes first.
    DirectSlot { step: u64, align16: bool },
    /// Composite `> 16` bytes: passed indirectly by an 8-byte pointer stored in the slot.
    IndirectPtr,
}

/// Apple ARM64 `va_arg` passing classification.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum AppleAapcs64Class {
    /// Passed directly on the stack (aligned to `align.max(8)`, step `align_up(size.max(8), 8)`).
    DirectStack,
    /// Composite `> 16` bytes (non-HFA/HVA): passed indirectly by pointer in an 8-byte stack slot.
    IndirectPtr,
}

fn leaf_from_ir_ty(ir_ty: TypeId, offset: u64, ptr_bytes: u32) -> Option<(VaLeaf, u32)> {
    let sz = u64::from(ir_ty.byte_size(ptr_bytes)?);
    let natural_align = (sz as u32).clamp(1, 16).next_power_of_two();
    let kind = if ir_ty.is_ptr() {
        VaLeafKind::Ptr
    } else if let Some(fbits) = ir_ty.float_bits() {
        VaLeafKind::Float(fbits)
    } else if ir_ty.is_int() {
        VaLeafKind::Int
    } else if let Some((width, _, _)) = ir_ty.vec_info() {
        match width.bytes() {
            16 => VaLeafKind::Vec128,
            w => VaLeafKind::VecWide(w),
        }
    } else {
        return None;
    };
    Some((
        VaLeaf {
            offset,
            size: sz,
            kind,
        },
        natural_align,
    ))
}

fn collect_leaves_from_wz_type(
    ty: WzType,
    agg_types: &[AggTypeDef],
    ptr_bytes: u32,
    base_off: u64,
    leaves: &mut Vec<VaLeaf>,
    has_unaligned: &mut bool,
    depth: usize,
) {
    if depth >= 16 {
        return;
    }
    match ty {
        WzType::Void => {}
        WzType::Ir(ir_ty) => {
            if let Some((a, b)) = ir_ty.pair_elements() {
                let sa = u64::from(a.byte_size(ptr_bytes).unwrap_or(0));
                let ab = u64::from(b.byte_size(ptr_bytes).unwrap_or(1).clamp(1, 16).next_power_of_two());
                let off1 = align_up(sa, ab);
                collect_leaves_from_wz_type(
                    WzType::Ir(a),
                    agg_types,
                    ptr_bytes,
                    base_off,
                    leaves,
                    has_unaligned,
                    depth + 1,
                );
                collect_leaves_from_wz_type(
                    WzType::Ir(b),
                    agg_types,
                    ptr_bytes,
                    base_off + off1,
                    leaves,
                    has_unaligned,
                    depth + 1,
                );
            } else if let Some((elem, count)) = ir_ty.multi_elements() {
                let se = u64::from(elem.byte_size(ptr_bytes).unwrap_or(0));
                let ae = u64::from((se as u32).clamp(1, 16).next_power_of_two());
                let stride = align_up(se, ae);
                for i in 0..u64::from(count) {
                    collect_leaves_from_wz_type(
                        WzType::Ir(elem),
                        agg_types,
                        ptr_bytes,
                        base_off + i * stride,
                        leaves,
                        has_unaligned,
                        depth + 1,
                    );
                }
            } else if let Some((leaf, nat_al)) = leaf_from_ir_ty(ir_ty, base_off, ptr_bytes) {
                if nat_al > 1 && !base_off.is_multiple_of(u64::from(nat_al)) {
                    *has_unaligned = true;
                }
                leaves.push(leaf);
            }
        }
        WzType::Agg(id) => {
            let Some(def) = agg_types.get(id.0 as usize) else {
                return;
            };
            match def {
                AggTypeDef::Struct { fields, packed, .. } => {
                    for &(off, fty) in fields {
                        let f_off = base_off + off;
                        if *packed {
                            let (_, fal) = wz_type_size_align_in(fty, agg_types, ptr_bytes);
                            if fal > 1 && !f_off.is_multiple_of(u64::from(fal)) {
                                *has_unaligned = true;
                            }
                        }
                        collect_leaves_from_wz_type(
                            fty,
                            agg_types,
                            ptr_bytes,
                            f_off,
                            leaves,
                            has_unaligned,
                            depth + 1,
                        );
                    }
                }
                AggTypeDef::Array { elem, count } => {
                    let (es, ea) = wz_type_size_align_in(*elem, agg_types, ptr_bytes);
                    let stride = align_up(es, u64::from(ea));
                    // Cap leaf expansion for huge arrays (> 16 bytes is always MEMORY / IndirectPtr).
                    if stride.saturating_mul(*count) <= 64 {
                        for i in 0..*count {
                            collect_leaves_from_wz_type(
                                *elem,
                                agg_types,
                                ptr_bytes,
                                base_off + i * stride,
                                leaves,
                                has_unaligned,
                                depth + 1,
                            );
                        }
                    }
                }
                AggTypeDef::SoftVec { elem, count } => {
                    let es = u64::from(elem.byte_size(ptr_bytes).unwrap_or(1));
                    let total = es.saturating_mul(*count);
                    if total == 8 {
                        if !base_off.is_multiple_of(8) {
                            *has_unaligned = true;
                        }
                        leaves.push(VaLeaf {
                            offset: base_off,
                            size: 8,
                            kind: VaLeafKind::Vec64,
                        });
                    } else if total == 16 {
                        if !base_off.is_multiple_of(16) {
                            *has_unaligned = true;
                        }
                        leaves.push(VaLeaf {
                            offset: base_off,
                            size: 16,
                            kind: VaLeafKind::Vec128,
                        });
                    } else if total > 16 {
                        leaves.push(VaLeaf {
                            offset: base_off,
                            size: total,
                            kind: VaLeafKind::VecWide(total as u32),
                        });
                    } else {
                        for i in 0..*count {
                            collect_leaves_from_wz_type(
                                WzType::Ir(*elem),
                                agg_types,
                                ptr_bytes,
                                base_off + i * es,
                                leaves,
                                has_unaligned,
                                depth + 1,
                            );
                        }
                    }
                }
                AggTypeDef::Opaque { .. } => {}
            }
        }
    }
}

fn wz_type_size_align_in(ty: WzType, agg_types: &[AggTypeDef], ptr_bytes: u32) -> (u64, u32) {
    match ty {
        WzType::Void => (0, 1),
        WzType::Ir(ir_ty) => {
            if let Some((a, b)) = ir_ty.pair_elements() {
                let (sa, aa) = wz_type_size_align_in(WzType::Ir(a), agg_types, ptr_bytes);
                let (sb, ab) = wz_type_size_align_in(WzType::Ir(b), agg_types, ptr_bytes);
                let b_off = align_up(sa, u64::from(ab));
                let max_a = aa.max(ab);
                (align_up(b_off + sb, u64::from(max_a)), max_a)
            } else if let Some((elem, count)) = ir_ty.multi_elements() {
                let (se, ae) = wz_type_size_align_in(WzType::Ir(elem), agg_types, ptr_bytes);
                let stride = align_up(se, u64::from(ae));
                (stride.saturating_mul(u64::from(count)), ae)
            } else {
                let sz = u64::from(ir_ty.byte_size(ptr_bytes).unwrap_or(0));
                let align = (sz as u32).clamp(1, 16).next_power_of_two();
                (sz, align)
            }
        }
        WzType::Agg(id) => match agg_types.get(id.0 as usize) {
            Some(AggTypeDef::Struct { size, align, .. }) => (*size, (*align).max(1)),
            Some(AggTypeDef::Array { elem, count }) => {
                let (es, ea) = wz_type_size_align_in(*elem, agg_types, ptr_bytes);
                let stride = align_up(es, u64::from(ea));
                (stride.saturating_mul(*count), ea)
            }
            Some(AggTypeDef::SoftVec { elem, count }) => {
                let es = u64::from(elem.byte_size(ptr_bytes).unwrap_or(1));
                let total = es.saturating_mul(*count);
                let align = (total.min(64) as u32).max(1).next_power_of_two();
                (total, align)
            }
            Some(AggTypeDef::Opaque { size, align }) => (*size, (*align).max(1)),
            None => (0, 1),
        },
    }
}

/// Builds a [`VaTypeDesc`] from a [`WzType`] and the module's `agg_types` table.
pub(crate) fn va_type_desc_from_wz_type(
    ty: WzType,
    agg_types: &[AggTypeDef],
    ptr_bytes: u32,
) -> VaTypeDesc {
    let (size, align) = wz_type_size_align_in(ty, agg_types, ptr_bytes);
    let is_aggregate = match ty {
        WzType::Agg(id) => !matches!(
            agg_types.get(id.0 as usize),
            Some(AggTypeDef::SoftVec { .. })
        ),
        WzType::Ir(ir) => ir.is_pair() || ir.is_multi(),
        WzType::Void => false,
    };
    let mut leaves = Vec::new();
    let mut has_unaligned_field = false;
    collect_leaves_from_wz_type(
        ty,
        agg_types,
        ptr_bytes,
        0,
        &mut leaves,
        &mut has_unaligned_field,
        0,
    );
    VaTypeDesc {
        size,
        align,
        is_aggregate,
        has_unaligned_field,
        has_union: false,
        leaves,
    }
}

fn collect_leaves_from_layout<'tcx>(
    cx: &WzCodegenCx<'tcx>,
    layout: TyAndLayout<'tcx>,
    base_off: u64,
    leaves: &mut Vec<VaLeaf>,
    has_unaligned: &mut bool,
    has_union: &mut bool,
    depth: usize,
) {
    if depth >= 16 || layout.is_zst() {
        return;
    }
    let ptr_bytes = cx.target.pointer_bytes() as u32;
    match layout.backend_repr {
        BackendRepr::Scalar(scalar) => {
            let ir_ty = scalar_to_ir(scalar, false);
            if let Some((leaf, nat_al)) = leaf_from_ir_ty(ir_ty, base_off, ptr_bytes) {
                if nat_al > 1 && !base_off.is_multiple_of(u64::from(nat_al)) {
                    *has_unaligned = true;
                }
                leaves.push(leaf);
            }
        }
        BackendRepr::ScalarPair { a, b, b_offset } => {
            let ta = scalar_to_ir(a, false);
            let tb = scalar_to_ir(b, false);
            if let Some((leaf, nat_al)) = leaf_from_ir_ty(ta, base_off, ptr_bytes) {
                if nat_al > 1 && !base_off.is_multiple_of(u64::from(nat_al)) {
                    *has_unaligned = true;
                }
                leaves.push(leaf);
            }
            let off_b = base_off + b_offset.bytes();
            if let Some((leaf, nat_al)) = leaf_from_ir_ty(tb, off_b, ptr_bytes) {
                if nat_al > 1 && !off_b.is_multiple_of(u64::from(nat_al)) {
                    *has_unaligned = true;
                }
                leaves.push(leaf);
            }
        }
        BackendRepr::SimdVector { element, count } => {
            let total = layout.size.bytes();
            if total == 8 {
                if !base_off.is_multiple_of(8) {
                    *has_unaligned = true;
                }
                leaves.push(VaLeaf {
                    offset: base_off,
                    size: 8,
                    kind: VaLeafKind::Vec64,
                });
            } else if total == 16 {
                if !base_off.is_multiple_of(16) {
                    *has_unaligned = true;
                }
                leaves.push(VaLeaf {
                    offset: base_off,
                    size: 16,
                    kind: VaLeafKind::Vec128,
                });
            } else if total > 16 {
                leaves.push(VaLeaf {
                    offset: base_off,
                    size: total,
                    kind: VaLeafKind::VecWide(total as u32),
                });
            } else {
                let elem_ir = scalar_to_ir(element, false);
                let es = u64::from(elem_ir.byte_size(ptr_bytes).unwrap_or(1));
                for i in 0..count.as_u64() {
                    if let Some((leaf, nat_al)) =
                        leaf_from_ir_ty(elem_ir, base_off + i * es, ptr_bytes)
                    {
                        if nat_al > 1 && !(base_off + i * es).is_multiple_of(u64::from(nat_al)) {
                            *has_unaligned = true;
                        }
                        leaves.push(leaf);
                    }
                }
            }
        }
        BackendRepr::SimdScalableVector { .. } => {
            leaves.push(VaLeaf {
                offset: base_off,
                size: layout.size.bytes(),
                kind: VaLeafKind::VecWide(layout.size.bytes() as u32),
            });
        }
        BackendRepr::Memory { .. } => {
            // Only expand leaves for aggregates that can plausibly fit in registers
            // (SysV64 <= 16 B, AAPCS64 HFA/HVA <= 4 x 16 B = 64 B).
            if layout.size.bytes() > 64 {
                return;
            }
            match *layout.ty.kind() {
                ty::Array(elem_ty, _) => {
                    let elem_layout = cx.layout_of(elem_ty);
                    let es = elem_layout.size.bytes();
                    if es > 0 {
                        let count = layout.size.bytes() / es;
                        for i in 0..count {
                            collect_leaves_from_layout(
                                cx,
                                elem_layout,
                                base_off + i * es,
                                leaves,
                                has_unaligned,
                                has_union,
                                depth + 1,
                            );
                        }
                    }
                }
                ty::Tuple(elems) => {
                    let fcount = layout.fields.count();
                    for (i, elem_ty) in elems.iter().enumerate() {
                        if i >= fcount {
                            break;
                        }
                        let off = base_off + layout.fields.offset(i).bytes();
                        let fl = cx.layout_of(elem_ty);
                        collect_leaves_from_layout(
                            cx,
                            fl,
                            off,
                            leaves,
                            has_unaligned,
                            has_union,
                            depth + 1,
                        );
                    }
                }
                ty::Adt(adt_def, args) if adt_def.is_struct() => {
                    let fcount = layout.fields.count();
                    let typing_env = cx.typing_env();
                    for (i, field) in adt_def.all_fields().enumerate() {
                        if i >= fcount {
                            break;
                        }
                        let off = base_off + layout.fields.offset(i).bytes();
                        let fty = cx
                            .tcx
                            .normalize_erasing_regions(typing_env, field.ty(cx.tcx, args));
                        let fl = cx.layout_of(fty);
                        collect_leaves_from_layout(
                            cx,
                            fl,
                            off,
                            leaves,
                            has_unaligned,
                            has_union,
                            depth + 1,
                        );
                    }
                }
                ty::Adt(adt_def, args) if adt_def.is_union() => {
                    *has_union = true;
                    let typing_env = cx.typing_env();
                    for field in adt_def.all_fields() {
                        let fty = cx
                            .tcx
                            .normalize_erasing_regions(typing_env, field.ty(cx.tcx, args));
                        let fl = cx.layout_of(fty);
                        collect_leaves_from_layout(
                            cx,
                            fl,
                            base_off,
                            leaves,
                            has_unaligned,
                            has_union,
                            depth + 1,
                        );
                    }
                }
                _ => {
                    // Conservative fallback (e.g. multi-variant enums): INTEGER bytes.
                    let sz = layout.size.bytes();
                    let mut cur = 0u64;
                    while cur < sz {
                        let chunk = (sz - cur).min(8);
                        leaves.push(VaLeaf {
                            offset: base_off + cur,
                            size: chunk,
                            kind: VaLeafKind::Int,
                        });
                        cur += chunk;
                    }
                }
            }
        }
    }
}

/// Builds a [`VaTypeDesc`] from a rustc [`TyAndLayout`], preserving full field
/// structure even for `BackendRepr::Memory` structs/tuples/arrays.
pub(crate) fn va_type_desc_from_layout<'tcx>(
    cx: &WzCodegenCx<'tcx>,
    layout: TyAndLayout<'tcx>,
) -> VaTypeDesc {
    let size = layout.size.bytes();
    let align = (layout_align(layout.align).bytes() as u32).max(1);
    let is_aggregate = matches!(
        layout.backend_repr,
        BackendRepr::ScalarPair { .. } | BackendRepr::Memory { .. }
    );
    let mut leaves = Vec::new();
    let mut has_unaligned_field = false;
    let mut has_union = false;
    collect_leaves_from_layout(
        cx,
        layout,
        0,
        &mut leaves,
        &mut has_unaligned_field,
        &mut has_union,
        0,
    );
    VaTypeDesc {
        size,
        align,
        is_aggregate,
        has_unaligned_field,
        has_union,
        leaves,
    }
}

/// Classifies a `va_arg` type under the System V AMD64 ABI (§3.2.3).
pub(crate) fn classify_sysv64(desc: &VaTypeDesc) -> SysV64Class {
    if desc.size == 0 || desc.size > 16 || desc.has_unaligned_field {
        return SysV64Class::Memory;
    }

    // Single 16-byte SIMD vector (`v128`) or `f128` -> 1 XMM register (SSE + SSEUP).
    if desc.leaves.len() == 1
        && matches!(desc.leaves[0].kind, VaLeafKind::Vec128 | VaLeafKind::Float(128))
    {
        return SysV64Class::Sse1;
    }
    if desc.leaves.iter().any(|l| matches!(l.kind, VaLeafKind::VecWide(_))) {
        return SysV64Class::Memory;
    }

    // Eightbyte classification: 0 = NO_CLASS, 1 = SSE, 2 = INTEGER.
    const NO_CLASS: u8 = 0;
    const SSE: u8 = 1;
    const INTEGER: u8 = 2;

    let mut eb = [NO_CLASS; 2];
    if desc.leaves.is_empty() {
        // Opaque aggregate with no field breakdown: treat as INTEGER eightbytes.
        eb[0] = INTEGER;
        if desc.size > 8 {
            eb[1] = INTEGER;
        }
    } else {
        for leaf in &desc.leaves {
            if leaf.size == 0 {
                continue;
            }
            let cls = match leaf.kind {
                VaLeafKind::Int | VaLeafKind::Ptr => INTEGER,
                VaLeafKind::Float(_) | VaLeafKind::Vec64 | VaLeafKind::Vec128 => SSE,
                VaLeafKind::VecWide(_) => return SysV64Class::Memory,
            };
            let start = leaf.offset;
            let end = leaf.offset.saturating_add(leaf.size);
            if start < 8 {
                eb[0] = eb[0].max(cls);
            }
            if end > 8 && start < 16 {
                eb[1] = eb[1].max(cls);
            }
        }
    }

    if desc.size <= 8 {
        match eb[0] {
            SSE => SysV64Class::Sse1,
            _ => SysV64Class::Gp1,
        }
    } else {
        // 9..=16 bytes: two eightbytes.
        let c0 = if eb[0] == NO_CLASS { INTEGER } else { eb[0] };
        let c1 = if eb[1] == NO_CLASS { INTEGER } else { eb[1] };
        match (c0, c1) {
            (INTEGER, INTEGER) => SysV64Class::Gp2,
            (SSE, SSE) => SysV64Class::Sse2,
            (INTEGER, SSE) => SysV64Class::Mixed { first_is_gp: true },
            (SSE, INTEGER) => SysV64Class::Mixed { first_is_gp: false },
            _ => SysV64Class::Memory,
        }
    }
}

/// Checks if `desc` is an AAPCS64 HFA (Homogeneous Floating-Point Aggregate) or
/// HVA (Homogeneous Short-Vector Aggregate) — including single scalar FP / V64 / V128.
fn detect_aapcs64_hfa_hva(desc: &VaTypeDesc) -> Option<(u64, u8)> {
    if desc.leaves.is_empty() || desc.leaves.len() > 4 {
        return None;
    }
    if desc.has_union && desc.leaves.len() > 1 {
        return None;
    }
    let first = desc.leaves[0];
    let elem_size = match first.kind {
        VaLeafKind::Float(16) => 2u64,
        VaLeafKind::Float(32) => 4u64,
        VaLeafKind::Float(64) | VaLeafKind::Vec64 => 8u64,
        VaLeafKind::Float(128) | VaLeafKind::Vec128 => 16u64,
        VaLeafKind::Int | VaLeafKind::Ptr | VaLeafKind::VecWide(_) | VaLeafKind::Float(_) => {
            return None;
        }
    };
    for (i, leaf) in desc.leaves.iter().enumerate() {
        if leaf.kind != first.kind
            || leaf.size != elem_size
            || leaf.offset != (i as u64) * elem_size
        {
            return None;
        }
    }
    let count = desc.leaves.len() as u8;
    if desc.size != u64::from(count) * elem_size {
        return None;
    }
    Some((elem_size, count))
}

/// Classifies a `va_arg` type under the ARM64 AAPCS64 ABI (IHI 0055B §6.8 & §B.3).
pub(crate) fn classify_aapcs64(desc: &VaTypeDesc) -> Aapcs64Class {
    if let Some((elem_size, count)) = detect_aapcs64_hfa_hva(desc) {
        return Aapcs64Class::Vr { elem_size, count };
    }
    if desc.size > 16 {
        return Aapcs64Class::IndirectPtr;
    }
    let nreg = if desc.size <= 8 { 1u8 } else { 2u8 };
    let align16 = desc.align >= 16;
    Aapcs64Class::Gp { nreg, align16 }
}

/// Classifies a `va_arg` type under Microsoft x64 (`Win64`).
pub(crate) fn classify_win64(desc: &VaTypeDesc) -> Win64Class {
    if desc.size > 8 || (desc.is_aggregate && !desc.size.is_power_of_two()) {
        Win64Class::IndirectPtr
    } else {
        Win64Class::DirectSlot
    }
}

/// Classifies a `va_arg` type under Microsoft Windows ARM64 (`WinArm64`).
pub(crate) fn classify_win_arm64(desc: &VaTypeDesc) -> WinArm64Class {
    if desc.size > 16 {
        WinArm64Class::IndirectPtr
    } else {
        let step = align_up(desc.size.max(8), 8);
        let align16 = desc.align >= 16;
        WinArm64Class::DirectSlot { step, align16 }
    }
}

/// Classifies a `va_arg` type under Apple ARM64 (`AppleAapcs64`).
pub(crate) fn classify_apple_aapcs64(desc: &VaTypeDesc) -> AppleAapcs64Class {
    if desc.size > 16 && detect_aapcs64_hfa_hva(desc).is_none() {
        AppleAapcs64Class::IndirectPtr
    } else {
        AppleAapcs64Class::DirectStack
    }
}

/// Returns the enclosing function's effective [`VaListAbi`].
fn effective_va_list_abi(bx: &WzBuilder<'_, '_>) -> VaListAbi {
    let func_cc = bx
        .cx
        .state
        .borrow()
        .module
        .defined_func(bx.func)
        .map_or(CallingConv::C, |f| f.sig.calling_conv);
    resolve_va_list_abi(func_cc, &bx.cx.target)
}

/// Aligns a pointer up to a power-of-two byte alignment `align`, preserving provenance.
fn emit_align_ptr_up(
    bx: &mut WzBuilder<'_, '_>,
    ptr: ValueId,
    align: u64,
    is_32bit: bool,
) -> ValueId {
    let int_ty = if is_32bit { TypeId::I32 } else { TypeId::I64 };
    let cur_int = bx.emit_inst(Opcode::PtrToInt, int_ty, &[ptr.raw()], 0, InstFlags::NONE);
    let neg_int = bx.emit_inst(Opcode::Neg, int_ty, &[cur_int.raw()], 0, InstFlags::NONE);
    let mask = bx.hoist_const_int(int_ty, align - 1);
    let delta = bx.emit_inst(
        Opcode::And,
        int_ty,
        &[neg_int.raw(), mask.raw()],
        0,
        InstFlags::NONE,
    );
    bx.emit_inst(
        Opcode::PtrOffset,
        TypeId::PTR,
        &[ptr.raw(), delta.raw()],
        0,
        InstFlags::NONE,
    )
}

fn emit_ptr_add_const(bx: &mut WzBuilder<'_, '_>, base: ValueId, off: u64) -> ValueId {
    if off == 0 {
        return base;
    }
    let off_c = bx.hoist_const_int(TypeId::I64, off);
    bx.emit_inst(
        Opcode::PtrOffset,
        TypeId::PTR,
        &[base.raw(), off_c.raw()],
        0,
        InstFlags::NONE,
    )
}

/// Advances SysV64 `overflow_arg_area` (field at offset 8) and returns the aligned argument pointer.
fn emit_sysv64_overflow_ptr(
    bx: &mut WzBuilder<'_, '_>,
    list_ptr: ValueId,
    sz: u64,
    al: u32,
) -> ValueId {
    let ovf_field = emit_ptr_add_const(bx, list_ptr, 8);
    let ovf_ptr = bx.emit_inst(Opcode::Load, TypeId::PTR, &[ovf_field.raw(), 8], 0, InstFlags::NONE);
    let aligned_ovf = if al > 8 {
        emit_align_ptr_up(bx, ovf_ptr, u64::from(al), false)
    } else {
        ovf_ptr
    };
    let step = align_up(sz.max(8), 8);
    let next_ovf = emit_ptr_add_const(bx, aligned_ovf, step);
    bx.emit_void(Opcode::Store, InstFlags::NONE, &[ovf_field.raw(), next_ovf.raw(), 8], 0);
    aligned_ovf
}

/// Emits SysV64 `va_arg` pointer selection + `va_list` update, returning `(arg_ptr, load_align)`.
fn emit_sysv64_va_arg_ptr(
    bx: &mut WzBuilder<'_, '_>,
    list_ptr: ValueId,
    desc: &VaTypeDesc,
) -> (ValueId, Align) {
    let sz = desc.size;
    let al = desc.align;
    let class = classify_sysv64(desc);
    let safe_align = Align::from_bytes(u64::from(al.clamp(1, 8))).unwrap_or(Align::ONE);

    if class == SysV64Class::Memory {
        let ovf_ptr = emit_sysv64_overflow_ptr(bx, list_ptr, sz, al);
        let load_align = Align::from_bytes(u64::from(al.max(8))).unwrap_or(Align::EIGHT);
        return (ovf_ptr, load_align);
    }

    let ptr_slot = bx.alloca(Size::from_bytes(8), Align::EIGHT);
    let needs_temp = matches!(class, SysV64Class::Sse2 | SysV64Class::Mixed { .. });
    let temp_slot = if needs_temp {
        Some(bx.alloca(Size::from_bytes(16), Align::EIGHT))
    } else {
        None
    };

    let gp_off_ptr = list_ptr;
    let fp_off_ptr = emit_ptr_add_const(bx, list_ptr, 4);

    let (in_regs, cur_gp_opt, cur_fp_opt) = match class {
        SysV64Class::Gp1 | SysV64Class::Gp2 => {
            let max_off = if class == SysV64Class::Gp2 { 32u64 } else { 40u64 };
            let cur_gp = bx.emit_inst(Opcode::Load, TypeId::I32, &[gp_off_ptr.raw(), 4], 0, InstFlags::NONE);
            let max_v = bx.hoist_const_int(TypeId::I32, max_off);
            let ok = bx.emit_inst(
                Opcode::ICmp,
                TypeId::I1,
                &[cur_gp.raw(), max_v.raw()],
                ICmpPred::Ule as u16,
                InstFlags::NONE,
            );
            (ok, Some(cur_gp), None)
        }
        SysV64Class::Sse1 | SysV64Class::Sse2 => {
            let max_off = if class == SysV64Class::Sse2 { 144u64 } else { 160u64 };
            let cur_fp = bx.emit_inst(Opcode::Load, TypeId::I32, &[fp_off_ptr.raw(), 4], 0, InstFlags::NONE);
            let max_v = bx.hoist_const_int(TypeId::I32, max_off);
            let ok = bx.emit_inst(
                Opcode::ICmp,
                TypeId::I1,
                &[cur_fp.raw(), max_v.raw()],
                ICmpPred::Ule as u16,
                InstFlags::NONE,
            );
            (ok, None, Some(cur_fp))
        }
        SysV64Class::Mixed { .. } => {
            let cur_gp = bx.emit_inst(Opcode::Load, TypeId::I32, &[gp_off_ptr.raw(), 4], 0, InstFlags::NONE);
            let cur_fp = bx.emit_inst(Opcode::Load, TypeId::I32, &[fp_off_ptr.raw(), 4], 0, InstFlags::NONE);
            let max_gp = bx.hoist_const_int(TypeId::I32, 40);
            let max_fp = bx.hoist_const_int(TypeId::I32, 160);
            let gp_ok = bx.emit_inst(
                Opcode::ICmp,
                TypeId::I1,
                &[cur_gp.raw(), max_gp.raw()],
                ICmpPred::Ule as u16,
                InstFlags::NONE,
            );
            let fp_ok = bx.emit_inst(
                Opcode::ICmp,
                TypeId::I1,
                &[cur_fp.raw(), max_fp.raw()],
                ICmpPred::Ule as u16,
                InstFlags::NONE,
            );
            let both_ok = bx.emit_inst(
                Opcode::And,
                TypeId::I1,
                &[gp_ok.raw(), fp_ok.raw()],
                0,
                InstFlags::NONE,
            );
            (both_ok, Some(cur_gp), Some(cur_fp))
        }
        SysV64Class::Memory => unreachable!(),
    };

    let reg_bb = bx.append_sibling_block("va_sysv_reg");
    let ovf_bb = bx.append_sibling_block("va_sysv_ovf");
    let merge_bb = bx.append_sibling_block("va_sysv_merge");
    bx.cond_br(bx.ssa(in_regs, TypeId::I1), reg_bb, ovf_bb);

    // ---- Register save area path ----
    bx.switch_to_block(reg_bb);
    let rsa_field = emit_ptr_add_const(bx, list_ptr, 16);
    let rsa = bx.emit_inst(Opcode::Load, TypeId::PTR, &[rsa_field.raw(), 8], 0, InstFlags::NONE);

    let reg_ptr = match class {
        SysV64Class::Gp1 | SysV64Class::Gp2 => {
            let cur_gp = cur_gp_opt.unwrap();
            let off64 = bx.emit_inst(Opcode::ZExt, TypeId::I64, &[cur_gp.raw()], 0, InstFlags::NONE);
            let p = bx.emit_inst(Opcode::PtrOffset, TypeId::PTR, &[rsa.raw(), off64.raw()], 0, InstFlags::NONE);
            let step = bx.hoist_const_int(TypeId::I32, if class == SysV64Class::Gp2 { 16 } else { 8 });
            let next_gp = bx.emit_inst(Opcode::Add, TypeId::I32, &[cur_gp.raw(), step.raw()], 0, InstFlags::NONE);
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[gp_off_ptr.raw(), next_gp.raw(), 4], 0);
            p
        }
        SysV64Class::Sse1 => {
            let cur_fp = cur_fp_opt.unwrap();
            let off64 = bx.emit_inst(Opcode::ZExt, TypeId::I64, &[cur_fp.raw()], 0, InstFlags::NONE);
            let p = bx.emit_inst(Opcode::PtrOffset, TypeId::PTR, &[rsa.raw(), off64.raw()], 0, InstFlags::NONE);
            let step = bx.hoist_const_int(TypeId::I32, 16);
            let next_fp = bx.emit_inst(Opcode::Add, TypeId::I32, &[cur_fp.raw(), step.raw()], 0, InstFlags::NONE);
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[fp_off_ptr.raw(), next_fp.raw(), 4], 0);
            p
        }
        SysV64Class::Sse2 => {
            let cur_fp = cur_fp_opt.unwrap();
            let off64 = bx.emit_inst(Opcode::ZExt, TypeId::I64, &[cur_fp.raw()], 0, InstFlags::NONE);
            let slot0 = bx.emit_inst(Opcode::PtrOffset, TypeId::PTR, &[rsa.raw(), off64.raw()], 0, InstFlags::NONE);
            // Each XMM register in SysV64 `reg_save_area` occupies 16 bytes, so eightbyte 1 is at +16.
            let slot1 = emit_ptr_add_const(bx, slot0, 16);
            let dst0 = bx.materialize_ir(temp_slot.unwrap());
            let dst1 = emit_ptr_add_const(bx, dst0, 8);
            let w0 = bx.emit_inst(Opcode::Load, TypeId::I64, &[slot0.raw(), 8], 0, InstFlags::NONE);
            let w1 = bx.emit_inst(Opcode::Load, TypeId::I64, &[slot1.raw(), 8], 0, InstFlags::NONE);
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[dst0.raw(), w0.raw(), 8], 0);
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[dst1.raw(), w1.raw(), 8], 0);
            let step = bx.hoist_const_int(TypeId::I32, 32);
            let next_fp = bx.emit_inst(Opcode::Add, TypeId::I32, &[cur_fp.raw(), step.raw()], 0, InstFlags::NONE);
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[fp_off_ptr.raw(), next_fp.raw(), 4], 0);
            dst0
        }
        SysV64Class::Mixed { first_is_gp } => {
            let cur_gp = cur_gp_opt.unwrap();
            let cur_fp = cur_fp_opt.unwrap();
            let gp_off64 = bx.emit_inst(Opcode::ZExt, TypeId::I64, &[cur_gp.raw()], 0, InstFlags::NONE);
            let fp_off64 = bx.emit_inst(Opcode::ZExt, TypeId::I64, &[cur_fp.raw()], 0, InstFlags::NONE);
            let gp_src = bx.emit_inst(Opcode::PtrOffset, TypeId::PTR, &[rsa.raw(), gp_off64.raw()], 0, InstFlags::NONE);
            let fp_src = bx.emit_inst(Opcode::PtrOffset, TypeId::PTR, &[rsa.raw(), fp_off64.raw()], 0, InstFlags::NONE);
            let (src0, src1) = if first_is_gp {
                (gp_src, fp_src)
            } else {
                (fp_src, gp_src)
            };
            let dst0 = bx.materialize_ir(temp_slot.unwrap());
            let dst1 = emit_ptr_add_const(bx, dst0, 8);
            let w0 = bx.emit_inst(Opcode::Load, TypeId::I64, &[src0.raw(), 8], 0, InstFlags::NONE);
            let w1 = bx.emit_inst(Opcode::Load, TypeId::I64, &[src1.raw(), 8], 0, InstFlags::NONE);
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[dst0.raw(), w0.raw(), 8], 0);
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[dst1.raw(), w1.raw(), 8], 0);
            let step8 = bx.hoist_const_int(TypeId::I32, 8);
            let step16 = bx.hoist_const_int(TypeId::I32, 16);
            let next_gp = bx.emit_inst(Opcode::Add, TypeId::I32, &[cur_gp.raw(), step8.raw()], 0, InstFlags::NONE);
            let next_fp = bx.emit_inst(Opcode::Add, TypeId::I32, &[cur_fp.raw(), step16.raw()], 0, InstFlags::NONE);
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[gp_off_ptr.raw(), next_gp.raw(), 4], 0);
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[fp_off_ptr.raw(), next_fp.raw(), 4], 0);
            dst0
        }
        SysV64Class::Memory => unreachable!(),
    };
    bx.store(bx.ssa(reg_ptr, TypeId::PTR), ptr_slot, Align::EIGHT);
    bx.br(merge_bb);

    // ---- Overflow stack path ----
    bx.switch_to_block(ovf_bb);
    let ovf_ptr = emit_sysv64_overflow_ptr(bx, list_ptr, sz, al);
    bx.store(bx.ssa(ovf_ptr, TypeId::PTR), ptr_slot, Align::EIGHT);
    bx.br(merge_bb);

    bx.switch_to_block(merge_bb);
    let chosen_wz = bx.load(WzType::Ir(TypeId::PTR), ptr_slot, Align::EIGHT);
    let chosen = bx.ensure_scalar(chosen_wz, TypeId::PTR);
    (chosen, safe_align)
}

/// Emits an AAPCS64 GP or VR fetch (updating `__gr_offs`/`__vr_offs` or `__stack`),
/// returning the pointer to the argument bytes.
fn emit_aapcs64_direct_ptr(
    bx: &mut WzBuilder<'_, '_>,
    list_ptr: ValueId,
    sz: u64,
    al: u32,
    class: Aapcs64Class,
) -> ValueId {
    let (top_field_byte, offs_field_byte, reg_bytes, align16_reg, unpack_vr) = match class {
        Aapcs64Class::Gp { nreg, align16 } => {
            (8u64, 24u64, u64::from(nreg) * 8, align16, None)
        }
        Aapcs64Class::Vr { elem_size, count } => {
            let unpack = if count > 1 && elem_size < 16 {
                Some((elem_size, count))
            } else {
                None
            };
            (16u64, 28u64, u64::from(count) * 16, false, unpack)
        }
        Aapcs64Class::IndirectPtr => unreachable!(),
    };

    let ptr_slot = bx.alloca(Size::from_bytes(8), Align::EIGHT);
    let temp_slot = unpack_vr.map(|_| {
        let slot_al = Align::from_bytes(u64::from(al.max(1))).unwrap_or(Align::EIGHT);
        bx.alloca(Size::from_bytes(sz), slot_al)
    });

    let offs_ptr = emit_ptr_add_const(bx, list_ptr, offs_field_byte);
    let cur_offs = bx.emit_inst(Opcode::Load, TypeId::I32, &[offs_ptr.raw(), 4], 0, InstFlags::NONE);
    let zero32 = bx.hoist_const_int(TypeId::I32, 0);
    let is_neg = bx.emit_inst(
        Opcode::ICmp,
        TypeId::I1,
        &[cur_offs.raw(), zero32.raw()],
        ICmpPred::Slt as u16,
        InstFlags::NONE,
    );
    // AAPCS64 §B.3: 16-byte-aligned GP args (`i128` / `align(16)` composites) round
    // `__gr_offs` up toward zero to a multiple of 16: `eff_offs = (cur_offs + 15) & -16`.
    let eff_offs = if align16_reg {
        let c15 = bx.hoist_const_int(TypeId::I32, 15);
        let mask_m16 = bx.hoist_const_int(TypeId::I32, u64::from((-16i32) as u32));
        let added = bx.emit_inst(Opcode::Add, TypeId::I32, &[cur_offs.raw(), c15.raw()], 0, InstFlags::NONE);
        bx.emit_inst(Opcode::And, TypeId::I32, &[added.raw(), mask_m16.raw()], 0, InstFlags::NONE)
    } else {
        cur_offs
    };
    let step32 = bx.hoist_const_int(TypeId::I32, reg_bytes);
    let next_offs = bx.emit_inst(Opcode::Add, TypeId::I32, &[eff_offs.raw(), step32.raw()], 0, InstFlags::NONE);
    let fits = bx.emit_inst(
        Opcode::ICmp,
        TypeId::I1,
        &[next_offs.raw(), zero32.raw()],
        ICmpPred::Sle as u16,
        InstFlags::NONE,
    );
    let in_regs = bx.emit_inst(Opcode::And, TypeId::I1, &[is_neg.raw(), fits.raw()], 0, InstFlags::NONE);

    let reg_bb = bx.append_sibling_block("va_aapcs_reg");
    let stk_bb = bx.append_sibling_block("va_aapcs_stk");
    let merge_bb = bx.append_sibling_block("va_aapcs_merge");
    bx.cond_br(bx.ssa(in_regs, TypeId::I1), reg_bb, stk_bb);

    // ---- Register save area path ----
    bx.switch_to_block(reg_bb);
    let top_field = emit_ptr_add_const(bx, list_ptr, top_field_byte);
    let top_ptr = bx.emit_inst(Opcode::Load, TypeId::PTR, &[top_field.raw(), 8], 0, InstFlags::NONE);
    let eff_offs_64 = bx.emit_inst(Opcode::SExt, TypeId::I64, &[eff_offs.raw()], 0, InstFlags::NONE);
    let reg_base = bx.emit_inst(
        Opcode::PtrOffset,
        TypeId::PTR,
        &[top_ptr.raw(), eff_offs_64.raw()],
        0,
        InstFlags::NONE,
    );
    bx.emit_void(Opcode::Store, InstFlags::NONE, &[offs_ptr.raw(), next_offs.raw(), 4], 0);
    let reg_ptr = if let Some((elem_size, count)) = unpack_vr {
        // Multi-element HFA with `< 16`-byte elements (`f16`/`f32`/`f64`): each lane
        // resides in its own 16-byte VR slot (`reg_base + i * 16`). Copy as raw
        // integer units to preserve exact bit patterns across all element types.
        let dst_base = bx.materialize_ir(temp_slot.unwrap());
        let (copy_ty, elem_al) = match elem_size {
            2 => (TypeId::I16, 2u32),
            4 => (TypeId::I32, 4u32),
            _ => (TypeId::I64, 8u32),
        };
        for i in 0..u64::from(count) {
            let src_i = emit_ptr_add_const(bx, reg_base, i * 16);
            let dst_i = emit_ptr_add_const(bx, dst_base, i * elem_size);
            let v = bx.emit_inst(Opcode::Load, copy_ty, &[src_i.raw(), elem_al], 0, InstFlags::NONE);
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[dst_i.raw(), v.raw(), elem_al], 0);
        }
        dst_base
    } else {
        reg_base
    };
    bx.store(bx.ssa(reg_ptr, TypeId::PTR), ptr_slot, Align::EIGHT);
    bx.br(merge_bb);

    // ---- Stack overflow path ----
    bx.switch_to_block(stk_bb);
    // If registers were not yet exhausted (`cur_offs < 0`) but this multi-register
    // or 16-byte-aligned argument didn't fit, mark registers exhausted (`offs = 0`)
    // per AAPCS64 §B.3 so smaller later args cannot backfill skipped registers.
    if align16_reg || reg_bytes > 8 {
        let updated = bx.emit_inst(
            Opcode::Select,
            TypeId::I32,
            &[is_neg.raw(), zero32.raw(), cur_offs.raw()],
            0,
            InstFlags::NONE,
        );
        bx.emit_void(Opcode::Store, InstFlags::NONE, &[offs_ptr.raw(), updated.raw(), 4], 0);
    }
    let stk_ptr = bx.emit_inst(Opcode::Load, TypeId::PTR, &[list_ptr.raw(), 8], 0, InstFlags::NONE);
    let aligned_stk = if al > 8 {
        emit_align_ptr_up(bx, stk_ptr, u64::from(al), false)
    } else {
        stk_ptr
    };
    let step = align_up(sz.max(8), 8);
    let next_stk = emit_ptr_add_const(bx, aligned_stk, step);
    bx.emit_void(Opcode::Store, InstFlags::NONE, &[list_ptr.raw(), next_stk.raw(), 8], 0);
    bx.store(bx.ssa(aligned_stk, TypeId::PTR), ptr_slot, Align::EIGHT);
    bx.br(merge_bb);

    bx.switch_to_block(merge_bb);
    let chosen_wz = bx.load(WzType::Ir(TypeId::PTR), ptr_slot, Align::EIGHT);
    bx.ensure_scalar(chosen_wz, TypeId::PTR)
}

/// Emits AAPCS64 `va_arg` pointer selection + `__va_list` update, returning `(arg_ptr, load_align)`.
fn emit_aapcs64_va_arg_ptr(
    bx: &mut WzBuilder<'_, '_>,
    list_ptr: ValueId,
    desc: &VaTypeDesc,
) -> (ValueId, Align) {
    let class = classify_aapcs64(desc);
    let safe_align = Align::from_bytes(u64::from(desc.align.clamp(1, 8))).unwrap_or(Align::ONE);
    match class {
        Aapcs64Class::IndirectPtr => {
            let slot_ptr = emit_aapcs64_direct_ptr(
                bx,
                list_ptr,
                8,
                8,
                Aapcs64Class::Gp {
                    nreg: 1,
                    align16: false,
                },
            );
            let indirect =
                bx.emit_inst(Opcode::Load, TypeId::PTR, &[slot_ptr.raw(), 8], 0, InstFlags::NONE);
            let load_align =
                Align::from_bytes(u64::from(desc.align.max(1))).unwrap_or(Align::EIGHT);
            (indirect, load_align)
        }
        direct => {
            let arg_ptr = emit_aapcs64_direct_ptr(bx, list_ptr, desc.size, desc.align, direct);
            (arg_ptr, safe_align)
        }
    }
}

/// Minimal IR emission surface shared by [`WzBuilder`] and unit tests for `WinArm64` `va_arg`.
trait VaIrEmitter {
    fn emit_val(&mut self, op: Opcode, ty: TypeId, words: &[u32]) -> ValueId;
    fn emit_void_op(&mut self, op: Opcode, words: &[u32]);
    fn const_i64(&mut self, val: u64) -> ValueId;
}

impl VaIrEmitter for WzBuilder<'_, '_> {
    #[inline]
    fn emit_val(&mut self, op: Opcode, ty: TypeId, words: &[u32]) -> ValueId {
        self.emit_inst(op, ty, words, 0, InstFlags::NONE)
    }

    #[inline]
    fn emit_void_op(&mut self, op: Opcode, words: &[u32]) {
        self.emit_void(op, InstFlags::NONE, words, 0);
    }

    #[inline]
    fn const_i64(&mut self, val: u64) -> ValueId {
        self.hoist_const_int(TypeId::I64, val)
    }
}

/// Lowers `VaListAbi::WinArm64` (`aarch64-pc-windows-msvc`), returning `(arg_ptr, load_align)`.
fn emit_win_arm64_va_arg_ptr<E: VaIrEmitter>(
    em: &mut E,
    list_ptr: ValueId,
    desc: &VaTypeDesc,
) -> (ValueId, Align) {
    let cur_ptr = em.emit_val(Opcode::Load, TypeId::PTR, &[list_ptr.raw(), 8]);
    match classify_win_arm64(desc) {
        WinArm64Class::IndirectPtr => {
            let off8 = em.const_i64(8);
            let next_ptr = em.emit_val(Opcode::PtrOffset, TypeId::PTR, &[cur_ptr.raw(), off8.raw()]);
            em.emit_void_op(Opcode::Store, &[list_ptr.raw(), next_ptr.raw(), 8]);
            let indirect_ptr = em.emit_val(Opcode::Load, TypeId::PTR, &[cur_ptr.raw(), 8]);
            let load_align = Align::from_bytes(u64::from(desc.align.max(1))).unwrap_or(Align::EIGHT);
            (indirect_ptr, load_align)
        }
        WinArm64Class::DirectSlot { step, align16 } => {
            let arg_ptr = if align16 {
                let cur_int = em.emit_val(Opcode::PtrToInt, TypeId::I64, &[cur_ptr.raw()]);
                let neg_int = em.emit_val(Opcode::Neg, TypeId::I64, &[cur_int.raw()]);
                let mask = em.const_i64(15);
                let delta = em.emit_val(Opcode::And, TypeId::I64, &[neg_int.raw(), mask.raw()]);
                em.emit_val(Opcode::PtrOffset, TypeId::PTR, &[cur_ptr.raw(), delta.raw()])
            } else {
                cur_ptr
            };
            let step_c = em.const_i64(step);
            let next_ptr = em.emit_val(Opcode::PtrOffset, TypeId::PTR, &[arg_ptr.raw(), step_c.raw()]);
            em.emit_void_op(Opcode::Store, &[list_ptr.raw(), next_ptr.raw(), 8]);
            let load_align = if align16 {
                Align::from_bytes(16).unwrap_or(Align::EIGHT)
            } else {
                Align::from_bytes(u64::from(desc.align.clamp(1, 8))).unwrap_or(Align::ONE)
            };
            (arg_ptr, load_align)
        }
    }
}

/// Emits pointer-slot `va_arg` for `Win64`, `WinArm64`, `AppleAapcs64`, `SysV64`, `Aapcs64`, or `Wasm32`,
/// returning `(arg_ptr, load_align)` to the argument's memory bytes.
fn emit_va_arg_ptr(
    bx: &mut WzBuilder<'_, '_>,
    list_ptr: ValueId,
    desc: &VaTypeDesc,
    abi: VaListAbi,
) -> (ValueId, Align) {
    let sz = desc.size;
    let al = desc.align;

    match abi {
        VaListAbi::SysV64 => emit_sysv64_va_arg_ptr(bx, list_ptr, desc),
        VaListAbi::Aapcs64 => emit_aapcs64_va_arg_ptr(bx, list_ptr, desc),
        VaListAbi::WinArm64 => emit_win_arm64_va_arg_ptr(bx, list_ptr, desc),
        VaListAbi::Win64 => {
            let cur_ptr =
                bx.emit_inst(Opcode::Load, TypeId::PTR, &[list_ptr.raw(), 8], 0, InstFlags::NONE);
            let next_ptr = emit_ptr_add_const(bx, cur_ptr, 8);
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[list_ptr.raw(), next_ptr.raw(), 8], 0);
            match classify_win64(desc) {
                Win64Class::IndirectPtr => {
                    let indirect_ptr = bx.emit_inst(
                        Opcode::Load,
                        TypeId::PTR,
                        &[cur_ptr.raw(), 8],
                        0,
                        InstFlags::NONE,
                    );
                    let load_align =
                        Align::from_bytes(u64::from(al.max(1))).unwrap_or(Align::EIGHT);
                    (indirect_ptr, load_align)
                }
                Win64Class::DirectSlot => {
                    let load_align =
                        Align::from_bytes(u64::from(al.clamp(1, 8))).unwrap_or(Align::ONE);
                    (cur_ptr, load_align)
                }
            }
        }
        VaListAbi::AppleAapcs64 => {
            let cur_ptr =
                bx.emit_inst(Opcode::Load, TypeId::PTR, &[list_ptr.raw(), 8], 0, InstFlags::NONE);
            match classify_apple_aapcs64(desc) {
                AppleAapcs64Class::IndirectPtr => {
                    let next_ptr = emit_ptr_add_const(bx, cur_ptr, 8);
                    bx.emit_void(
                        Opcode::Store,
                        InstFlags::NONE,
                        &[list_ptr.raw(), next_ptr.raw(), 8],
                        0,
                    );
                    let indirect_ptr = bx.emit_inst(
                        Opcode::Load,
                        TypeId::PTR,
                        &[cur_ptr.raw(), 8],
                        0,
                        InstFlags::NONE,
                    );
                    let load_align =
                        Align::from_bytes(u64::from(al.max(1))).unwrap_or(Align::EIGHT);
                    (indirect_ptr, load_align)
                }
                AppleAapcs64Class::DirectStack => {
                    let aligned_ptr = if al > 8 {
                        emit_align_ptr_up(bx, cur_ptr, u64::from(al), false)
                    } else {
                        cur_ptr
                    };
                    let step = align_up(sz.max(8), 8);
                    let next_ptr = emit_ptr_add_const(bx, aligned_ptr, step);
                    bx.emit_void(
                        Opcode::Store,
                        InstFlags::NONE,
                        &[list_ptr.raw(), next_ptr.raw(), 8],
                        0,
                    );
                    let load_align =
                        Align::from_bytes(u64::from(al.max(8))).unwrap_or(Align::EIGHT);
                    (aligned_ptr, load_align)
                }
            }
        }
        VaListAbi::Wasm32 => {
            let cur_ptr =
                bx.emit_inst(Opcode::Load, TypeId::PTR, &[list_ptr.raw(), 4], 0, InstFlags::NONE);
            let slot_align = u64::from(al.max(4));
            let aligned_ptr = if slot_align > 4 {
                emit_align_ptr_up(bx, cur_ptr, slot_align, true)
            } else {
                cur_ptr
            };
            let step = align_up(sz, 4);
            let step_v = bx.hoist_const_int(TypeId::I32, step);
            let next_ptr = bx.emit_inst(
                Opcode::PtrOffset,
                TypeId::PTR,
                &[aligned_ptr.raw(), step_v.raw()],
                0,
                InstFlags::NONE,
            );
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[list_ptr.raw(), next_ptr.raw(), 4], 0);
            let load_align = Align::from_bytes(u64::from(al.clamp(1, 8))).unwrap_or(Align::ONE);
            (aligned_ptr, load_align)
        }
    }
}

/// Returns `(byte_size, align)` of the `va_list` representation for `abi`.
pub(crate) const fn va_list_size_align(abi: VaListAbi) -> (u64, u32) {
    match abi {
        VaListAbi::SysV64 => (24, 8),
        VaListAbi::Aapcs64 => (32, 8),
        VaListAbi::Wasm32 => (4, 4),
        VaListAbi::Win64 | VaListAbi::WinArm64 | VaListAbi::AppleAapcs64 => (8, 8),
    }
}

/// Emits `va_copy(dst, src)` by copying the ABI-sized `va_list` storage.
pub(crate) fn emit_va_copy(bx: &mut WzBuilder<'_, '_>, dst: WzValue, src: WzValue) {
    let dst_p = bx.materialize_ir(dst);
    let src_p = bx.materialize_ir(src);
    let (sz, al) = va_list_size_align(effective_va_list_abi(bx));
    let len_ty = bx.cx.ptr_sized_ir_int();
    let len_v = bx.hoist_const_int(len_ty, sz);
    bx.emit_void(
        Opcode::Memcpy,
        InstFlags::NONE,
        &[dst_p.raw(), src_p.raw(), len_v.raw(), al],
        0,
    );
}

/// Emits `va_end(list)` (a no-op on all supported ABIs).
#[inline]
pub(crate) fn emit_va_end(_bx: &mut WzBuilder<'_, '_>, _list: WzValue) {}

/// Lowers `BuilderMethods::va_arg(list, ty)` using the enclosing function's calling convention.
pub(crate) fn lower_va_arg<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    list: WzValue,
    ty: WzType,
) -> WzValue {
    let list_ptr = bx.materialize_ir(list);
    let desc = {
        let st = bx.cx.state.borrow();
        let ptr_bytes = bx.cx.target.pointer_bytes() as u32;
        va_type_desc_from_wz_type(ty, &st.agg_types, ptr_bytes)
    };
    if desc.size == 0 {
        return WzValue::Zst;
    }
    let abi = effective_va_list_abi(bx);
    let (arg_ptr, load_align) = emit_va_arg_ptr(bx, list_ptr, &desc, abi);
    bx.load(ty, bx.ssa(arg_ptr, TypeId::PTR), load_align)
}

/// Lowers `core::intrinsics::va_arg` with full `TyAndLayout` field knowledge and
/// direct placement into `result_place` for memory/pair aggregates.
pub(crate) fn codegen_va_arg_intrinsic<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    list: WzValue,
    result_layout: TyAndLayout<'tcx>,
    result_place: Option<PlaceValue<WzValue>>,
) -> IntrinsicResult<'tcx, WzValue> {
    if result_layout.is_zst() {
        return IntrinsicResult::Operand(OperandValue::ZeroSized);
    }
    let list_ptr = bx.materialize_ir(list);
    let desc = va_type_desc_from_layout(bx.cx(), result_layout);
    let abi = effective_va_list_abi(bx);
    let (arg_ptr, load_align) = emit_va_arg_ptr(bx, list_ptr, &desc, abi);
    let arg_ptr_val = bx.ssa(arg_ptr, TypeId::PTR);

    match result_layout.backend_repr {
        BackendRepr::Scalar(scalar) => {
            let ty = bx.cx().backend_type(result_layout);
            let v = bx.load(ty, arg_ptr_val, load_align);
            IntrinsicResult::Operand(OperandValue::Immediate(bx.to_immediate_scalar(v, scalar)))
        }
        BackendRepr::SimdVector { .. } | BackendRepr::SimdScalableVector { .. } => {
            let ty = bx.cx().backend_type(result_layout);
            let v = bx.load(ty, arg_ptr_val, load_align);
            IntrinsicResult::Operand(OperandValue::Immediate(v))
        }
        BackendRepr::ScalarPair { .. } => {
            let pv = PlaceValue::new_sized(arg_ptr_val, load_align);
            IntrinsicResult::Operand(bx.load_operand(pv.with_type(result_layout)).val)
        }
        BackendRepr::Memory { .. } => {
            let res_al = layout_align(result_layout.align);
            let dst = result_place
                .unwrap_or_else(|| PlaceValue::alloca(bx, result_layout.size, res_al));
            let sz = bx.const_usize(result_layout.size.bytes());
            bx.memcpy(
                dst.llval,
                dst.align,
                arg_ptr_val,
                load_align,
                sz,
                MemFlags::empty(),
                None,
            );
            if result_place.is_some() {
                IntrinsicResult::WroteIntoPlace
            } else {
                IntrinsicResult::Operand(OperandValue::Ref(dst))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::repr::AggTypeId;

    #[test]
    fn resolve_va_list_abi_respects_cross_abi_calling_conventions() {
        let win_x64 = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let lin_x64 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let lin_arm = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
        let mac_arm = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let win_arm = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
        let wasm = TargetSpec::parse("wasm32-wasip1").unwrap();

        // Cross-ABI: `extern "sysv64"` on Windows uses SysV64; `extern "win64"` on Linux uses Win64.
        assert_eq!(resolve_va_list_abi(CallingConv::SysV64, &win_x64), VaListAbi::SysV64);
        assert_eq!(resolve_va_list_abi(CallingConv::Win64, &lin_x64), VaListAbi::Win64);

        // Native defaults & Rust helpers inherit target C ABI.
        assert_eq!(resolve_va_list_abi(CallingConv::C, &win_x64), VaListAbi::Win64);
        assert_eq!(resolve_va_list_abi(CallingConv::Rust, &win_x64), VaListAbi::Win64);
        assert_eq!(resolve_va_list_abi(CallingConv::C, &lin_x64), VaListAbi::SysV64);
        assert_eq!(resolve_va_list_abi(CallingConv::C, &lin_arm), VaListAbi::Aapcs64);
        assert_eq!(resolve_va_list_abi(CallingConv::Aapcs64, &lin_arm), VaListAbi::Aapcs64);
        assert_eq!(resolve_va_list_abi(CallingConv::Aapcs64, &win_arm), VaListAbi::WinArm64);
        assert_eq!(resolve_va_list_abi(CallingConv::C, &win_arm), VaListAbi::WinArm64);
        assert_eq!(resolve_va_list_abi(CallingConv::Rust, &win_arm), VaListAbi::WinArm64);
        assert_eq!(resolve_va_list_abi(CallingConv::AppleAapcs64, &mac_arm), VaListAbi::AppleAapcs64);
        assert_eq!(resolve_va_list_abi(CallingConv::Wasm, &wasm), VaListAbi::Wasm32);

        // Windows `__vectorcall` uses Microsoft's `Win64` `va_list` layout everywhere;
        // UEFI `efiapi` uses `Win64` on x86-64 and standard `Aapcs64` on AArch64.
        assert_eq!(resolve_va_list_abi(CallingConv::Vectorcall, &win_x64), VaListAbi::Win64);
        assert_eq!(resolve_va_list_abi(CallingConv::Vectorcall, &lin_x64), VaListAbi::Win64);
        assert_eq!(resolve_va_list_abi(CallingConv::EfiApi, &win_x64), VaListAbi::Win64);
        assert_eq!(resolve_va_list_abi(CallingConv::EfiApi, &lin_x64), VaListAbi::Win64);
        assert_eq!(resolve_va_list_abi(CallingConv::EfiApi, &lin_arm), VaListAbi::Aapcs64);
        assert_eq!(resolve_va_list_abi(CallingConv::EfiApi, &mac_arm), VaListAbi::Aapcs64);
        assert_eq!(resolve_va_list_abi(CallingConv::EfiApi, &win_arm), VaListAbi::Aapcs64);
    }

    #[test]
    fn classify_scalars_i128_f16_and_simd128_across_abis() {
        let empty: &[AggTypeDef] = &[];

        // `f16` (2 bytes, align 2): 1 SSE reg on SysV64, 1 VR reg on AAPCS64, direct slot on Win64.
        let d_f16 = va_type_desc_from_wz_type(WzType::Ir(TypeId::F16), empty, 8);
        assert_eq!(classify_sysv64(&d_f16), SysV64Class::Sse1);
        assert_eq!(
            classify_aapcs64(&d_f16),
            Aapcs64Class::Vr {
                elem_size: 2,
                count: 1
            }
        );
        assert_eq!(classify_win64(&d_f16), Win64Class::DirectSlot);

        // `i128` (16 bytes, align 16): 2 GP regs on SysV64, 16B-aligned 2 GP regs on AAPCS64, indirect on Win64.
        let d_i128 = va_type_desc_from_wz_type(WzType::Ir(TypeId::I128), empty, 8);
        assert_eq!(classify_sysv64(&d_i128), SysV64Class::Gp2);
        assert_eq!(
            classify_aapcs64(&d_i128),
            Aapcs64Class::Gp {
                nreg: 2,
                align16: true
            }
        );
        assert_eq!(classify_win64(&d_i128), Win64Class::IndirectPtr);

        // 128-bit SIMD vector (`v128<f32>`): 1 XMM reg on SysV64, 1 VR reg on AAPCS64, indirect on Win64.
        let d_v128 = va_type_desc_from_wz_type(WzType::Ir(TypeId::V128_F32), empty, 8);
        assert_eq!(classify_sysv64(&d_v128), SysV64Class::Sse1);
        assert_eq!(
            classify_aapcs64(&d_v128),
            Aapcs64Class::Vr {
                elem_size: 16,
                count: 1
            }
        );
        assert_eq!(classify_win64(&d_v128), Win64Class::IndirectPtr);

        // 256-bit SIMD vector (`v256<i32>`): stack memory on SysV64, indirect on AAPCS64 & Win64.
        let d_v256 = va_type_desc_from_wz_type(WzType::Ir(TypeId::V256_I32), empty, 8);
        assert_eq!(classify_sysv64(&d_v256), SysV64Class::Memory);
        assert_eq!(classify_aapcs64(&d_v256), Aapcs64Class::IndirectPtr);
        assert_eq!(classify_win64(&d_v256), Win64Class::IndirectPtr);
    }

    #[test]
    fn classify_aggregates_le_16b_hfa_and_gt_16b_across_abis() {
        let aggs = vec![
            // 0: `struct { i64, f64 }` (16B, align 8) -> SysV64 Mixed(GP+FP), AAPCS64 Gp(2), Win64 Indirect
            AggTypeDef::Struct {
                fields: vec![(0, WzType::Ir(TypeId::I64)), (8, WzType::Ir(TypeId::F64))],
                size: 16,
                align: 8,
                packed: false,
            },
            // 1: `struct { f64, i64 }` (16B, align 8) -> SysV64 Mixed(FP+GP), AAPCS64 Gp(2)
            AggTypeDef::Struct {
                fields: vec![(0, WzType::Ir(TypeId::F64)), (8, WzType::Ir(TypeId::I64))],
                size: 16,
                align: 8,
                packed: false,
            },
            // 2: `struct { f64, f64 }` (16B, align 8) -> SysV64 Sse2, AAPCS64 HFA(2 x f64)
            AggTypeDef::Struct {
                fields: vec![(0, WzType::Ir(TypeId::F64)), (8, WzType::Ir(TypeId::F64))],
                size: 16,
                align: 8,
                packed: false,
            },
            // 3: `[f32; 4]` (16B, align 4) -> SysV64 Sse2, AAPCS64 HFA(4 x f32)
            AggTypeDef::Array {
                elem: WzType::Ir(TypeId::F32),
                count: 4,
            },
            // 4: `[f64; 4]` (32B, align 8) -> SysV64 Memory (>16B), AAPCS64 HFA(4 x f64), Apple DirectStack
            AggTypeDef::Array {
                elem: WzType::Ir(TypeId::F64),
                count: 4,
            },
            // 5: `[u64; 3]` (24B, align 8) -> SysV64 Memory, AAPCS64 IndirectPtr, Win64 IndirectPtr, Apple IndirectPtr
            AggTypeDef::Array {
                elem: WzType::Ir(TypeId::I64),
                count: 3,
            },
            // 6: `struct { u8, u8, u8 }` (3B, align 1) -> SysV64 Gp1, AAPCS64 Gp(1), Win64 IndirectPtr (non-pow2!)
            AggTypeDef::Array {
                elem: WzType::Ir(TypeId::I8),
                count: 3,
            },
            // 7: `#[repr(C, packed)] struct { u8, u64 }` (9B, align 1, unaligned) -> SysV64 Memory
            AggTypeDef::Struct {
                fields: vec![(0, WzType::Ir(TypeId::I8)), (1, WzType::Ir(TypeId::I64))],
                size: 9,
                align: 1,
                packed: true,
            },
        ];

        let d0 = va_type_desc_from_wz_type(WzType::Agg(AggTypeId(0)), &aggs, 8);
        assert_eq!(classify_sysv64(&d0), SysV64Class::Mixed { first_is_gp: true });
        assert_eq!(classify_aapcs64(&d0), Aapcs64Class::Gp { nreg: 2, align16: false });
        assert_eq!(classify_win64(&d0), Win64Class::IndirectPtr);

        let d1 = va_type_desc_from_wz_type(WzType::Agg(AggTypeId(1)), &aggs, 8);
        assert_eq!(classify_sysv64(&d1), SysV64Class::Mixed { first_is_gp: false });
        assert_eq!(classify_aapcs64(&d1), Aapcs64Class::Gp { nreg: 2, align16: false });

        let d2 = va_type_desc_from_wz_type(WzType::Agg(AggTypeId(2)), &aggs, 8);
        assert_eq!(classify_sysv64(&d2), SysV64Class::Sse2);
        assert_eq!(
            classify_aapcs64(&d2),
            Aapcs64Class::Vr {
                elem_size: 8,
                count: 2
            }
        );

        let d3 = va_type_desc_from_wz_type(WzType::Agg(AggTypeId(3)), &aggs, 8);
        assert_eq!(classify_sysv64(&d3), SysV64Class::Sse2);
        assert_eq!(
            classify_aapcs64(&d3),
            Aapcs64Class::Vr {
                elem_size: 4,
                count: 4
            }
        );

        let d4 = va_type_desc_from_wz_type(WzType::Agg(AggTypeId(4)), &aggs, 8);
        assert_eq!(classify_sysv64(&d4), SysV64Class::Memory);
        assert_eq!(
            classify_aapcs64(&d4),
            Aapcs64Class::Vr {
                elem_size: 8,
                count: 4
            }
        );
        assert_eq!(classify_apple_aapcs64(&d4), AppleAapcs64Class::DirectStack);

        let d5 = va_type_desc_from_wz_type(WzType::Agg(AggTypeId(5)), &aggs, 8);
        assert_eq!(classify_sysv64(&d5), SysV64Class::Memory);
        assert_eq!(classify_aapcs64(&d5), Aapcs64Class::IndirectPtr);
        assert_eq!(classify_win64(&d5), Win64Class::IndirectPtr);
        assert_eq!(classify_apple_aapcs64(&d5), AppleAapcs64Class::IndirectPtr);

        let d6 = va_type_desc_from_wz_type(WzType::Agg(AggTypeId(6)), &aggs, 8);
        assert_eq!(classify_sysv64(&d6), SysV64Class::Gp1);
        assert_eq!(classify_aapcs64(&d6), Aapcs64Class::Gp { nreg: 1, align16: false });
        assert_eq!(classify_win64(&d6), Win64Class::IndirectPtr);

        let d7 = va_type_desc_from_wz_type(WzType::Agg(AggTypeId(7)), &aggs, 8);
        assert!(d7.has_unaligned_field);
        assert_eq!(classify_sysv64(&d7), SysV64Class::Memory);
    }

    #[test]
    fn classify_and_lower_win_arm64_for_3_8_12_16_and_24_byte_types() {
        use crate::cx::{HoistedConstKey, ModuleState};
        use crate::repr::{ParamAbi, RetAbi, WzFnSigDef};
        use wz_ir::{BlockId, FuncId, FunctionMeta, Inst, InstId, Signature, ValueFlags, verify_module};

        struct StateEmitter<'a> {
            st: &'a mut ModuleState,
            func: FuncId,
            bb: BlockId,
        }
        impl VaIrEmitter for StateEmitter<'_> {
            fn emit_val(&mut self, op: Opcode, ty: TypeId, words: &[u32]) -> ValueId {
                let f = self.st.module.defined_func_mut(self.func).unwrap();
                let iid = InstId::from_usize(f.insts.len());
                let vid = f.alloc_value(iid.raw(), ty, ValueFlags::NONE);
                let (ops_start, ops_len) = f.push_operands(words);
                let actual = f.append_inst(
                    self.bb,
                    Inst { op, flags: InstFlags::NONE, result: vid, ops_start, ops_len, aux: 0 },
                );
                debug_assert_eq!(actual, iid);
                vid
            }
            fn emit_void_op(&mut self, op: Opcode, words: &[u32]) {
                let f = self.st.module.defined_func_mut(self.func).unwrap();
                let (ops_start, ops_len) = f.push_operands(words);
                f.append_inst(
                    self.bb,
                    Inst {
                        op,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start,
                        ops_len,
                        aux: 0,
                    },
                );
            }
            fn const_i64(&mut self, val: u64) -> ValueId {
                self.st
                    .materialize_hoisted_const(self.func, HoistedConstKey::Int(TypeId::I64, u128::from(val)))
            }
        }

        let aggs = vec![
            // 0: 3-byte non-pow2 struct -> DirectSlot { step: 8, align16: false }
            AggTypeDef::Array { elem: WzType::Ir(TypeId::I8), count: 3 },
            // 1: 12-byte non-pow2 struct -> DirectSlot { step: 16, align16: false }
            AggTypeDef::Array { elem: WzType::Ir(TypeId::I32), count: 3 },
            // 2: 16-byte align-8 struct -> DirectSlot { step: 16, align16: false }
            AggTypeDef::Struct {
                fields: vec![(0, WzType::Ir(TypeId::I64)), (8, WzType::Ir(TypeId::F64))],
                size: 16,
                align: 8,
                packed: false,
            },
            // 3: 16-byte align-16 struct -> DirectSlot { step: 16, align16: true }
            AggTypeDef::Struct {
                fields: vec![(0, WzType::Ir(TypeId::I128))],
                size: 16,
                align: 16,
                packed: false,
            },
            // 4: 24-byte struct -> IndirectPtr
            AggTypeDef::Array { elem: WzType::Ir(TypeId::I64), count: 3 },
        ];

        let d3 = va_type_desc_from_wz_type(WzType::Agg(AggTypeId(0)), &aggs, 8);
        let d8 = va_type_desc_from_wz_type(WzType::Ir(TypeId::I64), &aggs, 8);
        let d12 = va_type_desc_from_wz_type(WzType::Agg(AggTypeId(1)), &aggs, 8);
        let d16_a8 = va_type_desc_from_wz_type(WzType::Agg(AggTypeId(2)), &aggs, 8);
        let d16_a16 = va_type_desc_from_wz_type(WzType::Agg(AggTypeId(3)), &aggs, 8);
        let d_i128 = va_type_desc_from_wz_type(WzType::Ir(TypeId::I128), &aggs, 8);
        let d_v128 = va_type_desc_from_wz_type(WzType::Ir(TypeId::V128_F32), &aggs, 8);
        let d24 = va_type_desc_from_wz_type(WzType::Agg(AggTypeId(4)), &aggs, 8);

        assert_eq!(classify_win_arm64(&d3), WinArm64Class::DirectSlot { step: 8, align16: false });
        assert_eq!(classify_win_arm64(&d8), WinArm64Class::DirectSlot { step: 8, align16: false });
        assert_eq!(classify_win_arm64(&d12), WinArm64Class::DirectSlot { step: 16, align16: false });
        assert_eq!(classify_win_arm64(&d16_a8), WinArm64Class::DirectSlot { step: 16, align16: false });
        assert_eq!(classify_win_arm64(&d16_a16), WinArm64Class::DirectSlot { step: 16, align16: true });
        assert_eq!(classify_win_arm64(&d_i128), WinArm64Class::DirectSlot { step: 16, align16: true });
        assert_eq!(classify_win_arm64(&d_v128), WinArm64Class::DirectSlot { step: 16, align16: true });
        assert_eq!(classify_win_arm64(&d24), WinArm64Class::IndirectPtr);

        // Verify IR lowering produces valid, verifier-clean IR with expected load/align/step shapes.
        let target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
        let cases: &[(&str, &VaTypeDesc, usize, bool, u64)] = &[
            ("win_arm64_3b", &d3, 1, false, 1),
            ("win_arm64_8b", &d8, 1, false, 8),
            ("win_arm64_12b", &d12, 1, false, 4),
            ("win_arm64_16b_a8", &d16_a8, 1, false, 8),
            ("win_arm64_16b_a16", &d16_a16, 1, true, 16),
            ("win_arm64_24b_indirect", &d24, 2, false, 8),
        ];
        for &(name, desc, expected_loads, expect_align16, expected_align) in cases {
            let mut st = ModuleState::new(name.to_owned(), target);
            let sig = Signature::new(vec![TypeId::PTR], vec![TypeId::PTR], CallingConv::Aapcs64);
            let sig_id = st.intern_fn_sig(WzFnSigDef {
                ir_sig: sig.clone(),
                logical_params: vec![(0, 1, WzType::Ir(TypeId::PTR))],
                param_abis: vec![ParamAbi::Direct {
                    ir_ty: TypeId::PTR,
                    zext: false,
                    sext: false,
                    nonnull: false,
                    noalias: false,
                    readonly: false,
                }],
                ret_abi: RetAbi::Direct { ir_ty: TypeId::PTR, zext: false, sext: false },
                logical_ret_ty: WzType::Ir(TypeId::PTR),
                fixed_arg_count: None,
                synthetic_sret: false,
            });
            let fid = st
                .module
                .define_function(name, sig, Some(FunctionMeta::new(target.features)));
            st.func_sig_map.insert(fid, sig_id);
            let bb = st.append_block(fid);
            let list_ptr = st.module.defined_func(fid).unwrap().params[0];
            let (arg_ptr, load_align) = {
                let mut em = StateEmitter { st: &mut st, func: fid, bb };
                emit_win_arm64_va_arg_ptr(&mut em, list_ptr, desc)
            };
            {
                let mut em = StateEmitter { st: &mut st, func: fid, bb };
                em.emit_void_op(Opcode::Return, &[arg_ptr.raw()]);
            }
            assert_eq!(load_align.bytes(), expected_align, "{name}: load align");

            let wz = st.into_wz_module();
            verify_module(&wz.ir).unwrap_or_else(|e| panic!("{name}: IR failed verification: {e:?}"));
            let f = wz.ir.defined_func(fid).unwrap();
            let loads = f.insts.iter().filter(|i| i.op == Opcode::Load).count();
            let has_align_and = f.insts.iter().any(|i| i.op == Opcode::And);
            assert_eq!(loads, expected_loads, "{name}: load count");
            assert_eq!(has_align_and, expect_align16, "{name}: 16B pointer alignment");
        }
    }
}
