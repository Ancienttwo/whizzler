//! ABI-aware lowering for C-variadic operations (`va_start`, `va_arg`, `va_copy`, `va_end`).
//!
//! Extracted from `builder.rs` to keep legacy files under the repo line cap while
//! supporting full scalar (`i1..i128`, `f16`, `f32`, `f64`, `f128`, `ptr`) and
//! aggregate (`<= 16B` register-classified & `> 16B` memory/indirect) `va_arg`
//! across SysV64, Win64, Linux AAPCS64, Apple Darwin ARM64, Windows ARM64, and Wasm32.

use rustc_abi::{Align, Size};
use rustc_codegen_ssa::traits::BuilderMethods;

use wz_ir::{Arch, ICmpPred, InstFlags, Opcode, Os, TypeId, ValueFlags, ValueId};

use crate::builder::{WzBuilder, align_up};
use crate::repr::{AggTypeDef, WzType, WzValue};

/// Returns `(byte_size, align)` of the target's `va_list` representation.
pub(crate) fn va_list_size_align(arch: Arch, os: Os) -> (u64, u32) {
    match (arch, os) {
        (Arch::X86_64, Os::Linux | Os::MacOs) => (24, 8),
        (Arch::AArch64, Os::Linux) => (32, 8),
        (Arch::Wasm32, _) | (_, Os::Wasi | Os::Unknown) => (4, 4),
        _ => (8, 8),
    }
}

/// Emits `va_copy(dst, src)` by copying the ABI-sized `va_list` storage.
pub(crate) fn emit_va_copy(bx: &mut WzBuilder<'_, '_>, dst: WzValue, src: WzValue) {
    let dst_p = bx.materialize_ir(dst);
    let src_p = bx.materialize_ir(src);
    let (sz, al) = va_list_size_align(bx.cx.target.arch, bx.cx.target.os);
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

/// Emits pointer alignment `align_up(ptr, align)` for a 64-bit pointer when `align > base_align`.
fn emit_align_ptr64(bx: &mut WzBuilder<'_, '_>, ptr: ValueId, align: u32) -> ValueId {
    if align <= 8 {
        return ptr;
    }
    let cur_int = bx
        .emit_val(
            Opcode::PtrToInt,
            InstFlags::NONE,
            TypeId::I64,
            ValueFlags::NONE,
            &[ptr.raw()],
            0,
        )
        .1;
    let neg_int = bx
        .emit_val(
            Opcode::Neg,
            InstFlags::NONE,
            TypeId::I64,
            ValueFlags::NONE,
            &[cur_int.raw()],
            0,
        )
        .1;
    let mask = bx.hoist_const_int(TypeId::I64, u64::from(align - 1));
    let delta = bx
        .emit_val(
            Opcode::And,
            InstFlags::NONE,
            TypeId::I64,
            ValueFlags::NONE,
            &[neg_int.raw(), mask.raw()],
            0,
        )
        .1;
    bx.emit_val(
        Opcode::PtrOffset,
        InstFlags::NONE,
        TypeId::PTR,
        ValueFlags::NONE,
        &[ptr.raw(), delta.raw()],
        0,
    )
    .1
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum EightbyteClass {
    NoClass,
    Sse,
    Integer,
    Memory,
}

impl EightbyteClass {
    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (a, b) if a == b => a,
            (Self::NoClass, x) | (x, Self::NoClass) => x,
            (Self::Memory, _) | (_, Self::Memory) => Self::Memory,
            (Self::Integer, _) | (_, Self::Integer) => Self::Integer,
            (Self::Sse, Self::Sse) => Self::Sse,
        }
    }
}

/// Recursively classifies fields of a `<= 16`-byte type into SysV64 eightbyte classes.
fn classify_sysv_eightbytes(
    st: &crate::cx::ModuleState,
    ty: WzType,
    base_off: u64,
    classes: &mut [EightbyteClass; 2],
) {
    match ty {
        WzType::Void => {}
        WzType::Ir(ir) => {
            let (sz, _) = st.type_size_align(ty);
            let cls = if ir.is_float() || ir.is_vec() {
                EightbyteClass::Sse
            } else {
                EightbyteClass::Integer
            };
            let start = base_off;
            let end = base_off.saturating_add(sz.max(1));
            for eb in 0..2u64 {
                let lo = eb * 8;
                let hi = lo + 8;
                if start < hi && end > lo {
                    classes[eb as usize] = classes[eb as usize].merge(cls);
                }
            }
        }
        WzType::Agg(aid) => {
            let Some(def) = st.agg_types.get(aid.0 as usize).cloned() else {
                classes[0] = EightbyteClass::Memory;
                return;
            };
            match def {
                AggTypeDef::Struct { fields, packed, .. } => {
                    if packed {
                        for &(foff, fty) in &fields {
                            let (_, fal) = st.type_size_align(fty);
                            if (base_off + foff) % u64::from(fal.max(1)) != 0 {
                                classes[0] = EightbyteClass::Memory;
                                return;
                            }
                        }
                    }
                    for (foff, fty) in fields {
                        classify_sysv_eightbytes(st, fty, base_off + foff, classes);
                    }
                }
                AggTypeDef::Array { elem, count } => {
                    let (esz, _) = st.type_size_align(elem);
                    for i in 0..count {
                        classify_sysv_eightbytes(st, elem, base_off + i * esz, classes);
                    }
                }
                AggTypeDef::SoftVec { elem, count } => {
                    let esz = u64::from(elem.byte_size(8).unwrap_or(1));
                    for i in 0..count {
                        classify_sysv_eightbytes(st, WzType::Ir(elem), base_off + i * esz, classes);
                    }
                }
                AggTypeDef::Opaque { size, .. } => {
                    for eb in 0..2u64 {
                        let lo = eb * 8;
                        if base_off < lo + 8 && base_off + size > lo {
                            classes[eb as usize] = classes[eb as usize].merge(EightbyteClass::Integer);
                        }
                    }
                }
            }
        }
    }
}

#[derive(Copy, Clone, Debug)]
enum SysVVaPlan {
    Gp { regs: u32, ovf_align: u32, ovf_step: u64 },
    Fp { regs: u32, ovf_align: u32, ovf_step: u64 },
    Mixed { gp_first: bool },
    Memory { ovf_align: u32, ovf_step: u64 },
}

fn plan_sysv64_va(st: &crate::cx::ModuleState, ty: WzType, sz: u64, al: u32) -> SysVVaPlan {
    if let Some(ir) = ty.as_ir() {
        return match ir {
            TypeId::F16 | TypeId::F32 | TypeId::F64 => SysVVaPlan::Fp {
                regs: 1,
                ovf_align: 8,
                ovf_step: 8,
            },
            TypeId::F128 => SysVVaPlan::Fp {
                regs: 1,
                ovf_align: 16,
                ovf_step: 16,
            },
            TypeId::I128 => SysVVaPlan::Gp {
                regs: 2,
                ovf_align: 16,
                ovf_step: 16,
            },
            _ if (ir.is_int() || ir.is_ptr()) && sz <= 8 => SysVVaPlan::Gp {
                regs: 1,
                ovf_align: 8,
                ovf_step: 8,
            },
            _ if ir.is_vec() && sz == 16 => SysVVaPlan::Fp {
                regs: 1,
                ovf_align: 16,
                ovf_step: 16,
            },
            _ => SysVVaPlan::Memory {
                ovf_align: al.max(8),
                ovf_step: align_up(sz.max(8), 8),
            },
        };
    }
    if sz > 16 {
        return SysVVaPlan::Memory {
            ovf_align: al.max(8),
            ovf_step: align_up(sz, 8),
        };
    }
    let mut cls = [EightbyteClass::NoClass; 2];
    classify_sysv_eightbytes(st, ty, 0, &mut cls);
    let ovf_align = al.max(8);
    let ovf_step = align_up(sz.max(8), 8);
    match (cls[0], cls[1]) {
        (EightbyteClass::Memory, _) | (_, EightbyteClass::Memory) => {
            SysVVaPlan::Memory { ovf_align, ovf_step }
        }
        (EightbyteClass::Integer, EightbyteClass::NoClass) => {
            SysVVaPlan::Gp { regs: 1, ovf_align, ovf_step }
        }
        (EightbyteClass::Integer, EightbyteClass::Integer) => {
            SysVVaPlan::Gp { regs: 2, ovf_align, ovf_step }
        }
        (EightbyteClass::Sse, EightbyteClass::NoClass) => {
            SysVVaPlan::Fp { regs: 1, ovf_align, ovf_step }
        }
        (EightbyteClass::Sse, EightbyteClass::Sse) => {
            SysVVaPlan::Fp { regs: 2, ovf_align, ovf_step }
        }
        (EightbyteClass::Integer, EightbyteClass::Sse) => SysVVaPlan::Mixed { gp_first: true },
        (EightbyteClass::Sse, EightbyteClass::Integer) => SysVVaPlan::Mixed { gp_first: false },
        _ => SysVVaPlan::Memory { ovf_align, ovf_step },
    }
}

/// Checks if `ty` is an AAPCS64 Homogeneous Floating-point Aggregate (1..=4 identical float members).
fn detect_aapcs64_hfa(st: &crate::cx::ModuleState, ty: WzType) -> Option<(TypeId, u32)> {
    fn collect(st: &crate::cx::ModuleState, ty: WzType, out: &mut Vec<TypeId>) -> bool {
        if out.len() > 4 {
            return false;
        }
        match ty {
            WzType::Void => true,
            WzType::Ir(ir) if ir.is_float() => {
                out.push(ir);
                out.len() <= 4
            }
            WzType::Ir(_) => false,
            WzType::Agg(aid) => match st.agg_types.get(aid.0 as usize).cloned() {
                Some(AggTypeDef::Struct { fields, packed: false, .. }) => {
                    fields.into_iter().all(|(_, fty)| collect(st, fty, out))
                }
                Some(AggTypeDef::Array { elem, count }) if count <= 4 => {
                    (0..count).all(|_| collect(st, elem, out))
                }
                _ => false,
            },
        }
    }
    let mut elems = Vec::new();
    if collect(st, ty, &mut elems) && !elems.is_empty() && elems.len() <= 4 {
        let first = elems[0];
        if elems.iter().all(|&e| e == first) {
            return Some((first, elems.len() as u32));
        }
    }
    None
}

#[derive(Copy, Clone, Debug)]
enum Aapcs64VaPlan {
    Gp { regs: u32, align_even: bool, stk_align: u32, stk_step: u64 },
    Fp { count: u32, elem_ty: TypeId, stk_align: u32, stk_step: u64 },
    Indirect,
}

fn plan_aapcs64_va(st: &crate::cx::ModuleState, ty: WzType, sz: u64, al: u32) -> Aapcs64VaPlan {
    if let Some(ir) = ty.as_ir() {
        return match ir {
            TypeId::F16 | TypeId::F32 | TypeId::F64 => Aapcs64VaPlan::Fp {
                count: 1,
                elem_ty: ir,
                stk_align: 8,
                stk_step: 8,
            },
            TypeId::F128 => Aapcs64VaPlan::Fp {
                count: 1,
                elem_ty: TypeId::F128,
                stk_align: 16,
                stk_step: 16,
            },
            TypeId::I128 => Aapcs64VaPlan::Gp {
                regs: 2,
                align_even: true,
                stk_align: 16,
                stk_step: 16,
            },
            _ if ir.is_vec() && sz == 16 => Aapcs64VaPlan::Fp {
                count: 1,
                elem_ty: ir,
                stk_align: 16,
                stk_step: 16,
            },
            _ => Aapcs64VaPlan::Gp {
                regs: 1,
                align_even: false,
                stk_align: 8,
                stk_step: 8,
            },
        };
    }
    if let Some((elem_ty, count)) = detect_aapcs64_hfa(st, ty) {
        return Aapcs64VaPlan::Fp {
            count,
            elem_ty,
            stk_align: al.max(8),
            stk_step: align_up(sz.max(8), 8),
        };
    }
    if sz > 16 {
        return Aapcs64VaPlan::Indirect;
    }
    let regs = align_up(sz.max(8), 8) / 8;
    Aapcs64VaPlan::Gp {
        regs: regs as u32,
        align_even: al >= 16,
        stk_align: al.max(8),
        stk_step: align_up(sz.max(8), 8),
    }
}

/// Lowers `va_arg(list, ty)` for all supported targets, scalars (`i128`/`f16`/`f128`), and aggregates.
pub(crate) fn lower_va_arg(bx: &mut WzBuilder<'_, '_>, list: WzValue, ty: WzType) -> WzValue {
    let list_ptr = bx.materialize_ir(list);
    let (sz, al) = bx.cx.state.borrow().type_size_align(ty);
    if sz == 0 {
        return WzValue::Zst;
    }

    match (bx.cx.target.arch, bx.cx.target.os) {
        // Apple ARM64 (`AppleAapcs64`): `va_list` is a `char*` over stack slots.
        (Arch::AArch64, Os::MacOs) => lower_darwin_arm64_va_arg(bx, list_ptr, ty, sz, al),

        // Windows targets walk a contiguous register home area and stack.
        (_, Os::Windows) => lower_windows_va_arg(bx, list_ptr, ty, sz, al),

        // System V AMD64 (`SysV64` on Linux/macOS x86_64): 24-byte `struct __va_list_tag`.
        (Arch::X86_64, Os::Linux | Os::MacOs) => lower_sysv64_va_arg(bx, list_ptr, ty, sz, al),

        // Standard ARM64 AAPCS64 (Linux): 32-byte `struct __va_list`.
        (Arch::AArch64, Os::Linux) => lower_linux_aapcs64_va_arg(bx, list_ptr, ty, sz, al),

        // WebAssembly basic C ABI (`wasm32`): 32-bit `char*` over 4-byte-aligned slots.
        (Arch::Wasm32, _) | (_, Os::Wasi | Os::Unknown) => {
            lower_wasm32_va_arg(bx, list_ptr, ty, sz, al)
        }
    }
}

fn lower_darwin_arm64_va_arg(
    bx: &mut WzBuilder<'_, '_>,
    list_ptr: ValueId,
    ty: WzType,
    sz: u64,
    al: u32,
) -> WzValue {
    let cur_ptr = bx
        .emit_val(Opcode::Load, InstFlags::NONE, TypeId::PTR, ValueFlags::NONE, &[list_ptr.raw(), 8], 0)
        .1;
    let aligned_ptr = emit_align_ptr64(bx, cur_ptr, al);
    let load_align = Align::from_bytes(u64::from(al.max(8))).unwrap_or(Align::EIGHT);
    let loaded = bx.load(ty, bx.ssa(aligned_ptr, TypeId::PTR), load_align);
    let step = align_up(sz.max(8), 8);
    let step_v = bx.hoist_const_int(TypeId::I64, step);
    let next_ptr = bx
        .emit_val(
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            ValueFlags::NONE,
            &[aligned_ptr.raw(), step_v.raw()],
            0,
        )
        .1;
    bx.emit_void(Opcode::Store, InstFlags::NONE, &[list_ptr.raw(), next_ptr.raw(), 8], 0);
    loaded
}

/// Slot size/alignment and whether the slot holds a pointer to the value.
fn windows_va_slot(arch: Arch, ty: WzType, size: u64) -> (u32, bool) {
    // ARM64 i128 follows the caller's even-register rule. The register home
    // area and the incoming stack both start at 16-byte boundaries.
    if arch == Arch::AArch64 && ty.as_ir() == Some(TypeId::I128) {
        return (16, false);
    }
    (8, size > 8 || (ty.as_ir().is_none() && !matches!(size, 1 | 2 | 4 | 8)))
}

fn lower_windows_va_arg(
    bx: &mut WzBuilder<'_, '_>,
    list_ptr: ValueId,
    ty: WzType,
    sz: u64,
    al: u32,
) -> WzValue {
    let cur_ptr = bx
        .emit_val(Opcode::Load, InstFlags::NONE, TypeId::PTR, ValueFlags::NONE, &[list_ptr.raw(), 8], 0)
        .1;
    let (slot_bytes, indirect) = windows_va_slot(bx.cx.target.arch, ty, sz);
    let cur_ptr = emit_align_ptr64(bx, cur_ptr, slot_bytes);
    let step_v = bx.hoist_const_int(TypeId::I64, u64::from(slot_bytes));
    let next_ptr = bx
        .emit_val(
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            ValueFlags::NONE,
            &[cur_ptr.raw(), step_v.raw()],
            0,
        )
        .1;
    bx.emit_void(Opcode::Store, InstFlags::NONE, &[list_ptr.raw(), next_ptr.raw(), 8], 0);
    if indirect {
        let indirect_ptr = bx
            .emit_val(Opcode::Load, InstFlags::NONE, TypeId::PTR, ValueFlags::NONE, &[cur_ptr.raw(), 8], 0)
            .1;
        let load_align = Align::from_bytes(u64::from(al.max(1))).unwrap_or(Align::EIGHT);
        bx.load(ty, bx.ssa(indirect_ptr, TypeId::PTR), load_align)
    } else {
        let load_align = Align::from_bytes(u64::from(al.clamp(1, slot_bytes))).unwrap_or(Align::ONE);
        bx.load(ty, bx.ssa(cur_ptr, TypeId::PTR), load_align)
    }
}

fn sysv_take_overflow(
    bx: &mut WzBuilder<'_, '_>,
    list_ptr: ValueId,
    ovf_align: u32,
    ovf_step: u64,
) -> ValueId {
    let ovf_off_c = bx.hoist_const_int(TypeId::I64, 8);
    let ovf_field = bx
        .emit_val(
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            ValueFlags::NONE,
            &[list_ptr.raw(), ovf_off_c.raw()],
            0,
        )
        .1;
    let ovf_ptr = bx
        .emit_val(Opcode::Load, InstFlags::NONE, TypeId::PTR, ValueFlags::NONE, &[ovf_field.raw(), 8], 0)
        .1;
    let aligned = emit_align_ptr64(bx, ovf_ptr, ovf_align);
    let step_v = bx.hoist_const_int(TypeId::I64, ovf_step);
    let next_ovf = bx
        .emit_val(
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            ValueFlags::NONE,
            &[aligned.raw(), step_v.raw()],
            0,
        )
        .1;
    bx.emit_void(Opcode::Store, InstFlags::NONE, &[ovf_field.raw(), next_ovf.raw(), 8], 0);
    aligned
}

fn lower_sysv64_va_arg(
    bx: &mut WzBuilder<'_, '_>,
    list_ptr: ValueId,
    ty: WzType,
    sz: u64,
    al: u32,
) -> WzValue {
    let plan = {
        let st = bx.cx.state.borrow();
        plan_sysv64_va(&st, ty, sz, al)
    };
    let load_align = Align::from_bytes(u64::from(al.max(1))).unwrap_or(Align::EIGHT);

    match plan {
        SysVVaPlan::Memory { ovf_align, ovf_step } => {
            let p = sysv_take_overflow(bx, list_ptr, ovf_align, ovf_step);
            bx.load(ty, bx.ssa(p, TypeId::PTR), load_align)
        }
        SysVVaPlan::Gp { regs, ovf_align, ovf_step }
        | SysVVaPlan::Fp { regs, ovf_align, ovf_step } => {
            let is_fp = matches!(plan, SysVVaPlan::Fp { .. });
            let (off_field_byte, max_off, reg_step) = if is_fp {
                (4u64, u64::from(176 - regs * 16), u64::from(regs * 16))
            } else {
                (0u64, u64::from(48 - regs * 8), u64::from(regs * 8))
            };
            let ptr_slot = bx.alloca(Size::from_bytes(8), Align::EIGHT);
            let off_ptr = if off_field_byte == 0 {
                list_ptr
            } else {
                let off_c = bx.hoist_const_int(TypeId::I64, off_field_byte);
                bx.emit_val(
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    ValueFlags::NONE,
                    &[list_ptr.raw(), off_c.raw()],
                    0,
                )
                .1
            };
            let cur_off = bx
                .emit_val(Opcode::Load, InstFlags::NONE, TypeId::I32, ValueFlags::NONE, &[off_ptr.raw(), 4], 0)
                .1;
            let max_off_v = bx.hoist_const_int(TypeId::I32, max_off);
            let in_regs = bx
                .emit_val(
                    Opcode::ICmp,
                    InstFlags::NONE,
                    TypeId::I1,
                    ValueFlags::NONE,
                    &[cur_off.raw(), max_off_v.raw()],
                    ICmpPred::Ule as u16,
                )
                .1;

            let reg_bb = bx.append_sibling_block("va_sysv_reg");
            let ovf_bb = bx.append_sibling_block("va_sysv_ovf");
            let merge_bb = bx.append_sibling_block("va_sysv_merge");
            bx.cond_br(bx.ssa(in_regs, TypeId::I1), reg_bb, ovf_bb);

            bx.switch_to_block(reg_bb);
            let rsa_off_c = bx.hoist_const_int(TypeId::I64, 16);
            let rsa_field = bx
                .emit_val(
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    ValueFlags::NONE,
                    &[list_ptr.raw(), rsa_off_c.raw()],
                    0,
                )
                .1;
            let rsa = bx
                .emit_val(Opcode::Load, InstFlags::NONE, TypeId::PTR, ValueFlags::NONE, &[rsa_field.raw(), 8], 0)
                .1;
            let cur_off_64 = bx
                .emit_val(Opcode::ZExt, InstFlags::NONE, TypeId::I64, ValueFlags::NONE, &[cur_off.raw()], 0)
                .1;
            let reg_arg_ptr = bx
                .emit_val(
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    ValueFlags::NONE,
                    &[rsa.raw(), cur_off_64.raw()],
                    0,
                )
                .1;
            let step32 = bx.hoist_const_int(TypeId::I32, reg_step);
            let next_off = bx
                .emit_val(
                    Opcode::Add,
                    InstFlags::NONE,
                    TypeId::I32,
                    ValueFlags::NONE,
                    &[cur_off.raw(), step32.raw()],
                    0,
                )
                .1;
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[off_ptr.raw(), next_off.raw(), 4], 0);

            // Two-SSE-eightbyte aggregate: XMM save slots are 16B apart, so pack into a 16B temp.
            let chosen_reg_ptr = if is_fp && regs == 2 {
                let tmp = bx.alloca(Size::from_bytes(16), Align::EIGHT);
                let tmp_p = bx.materialize_ir(tmp);
                let c8 = bx.hoist_const_int(TypeId::I64, 8);
                let c16 = bx.hoist_const_int(TypeId::I64, 16);
                let lo = bx
                    .emit_val(Opcode::Load, InstFlags::NONE, TypeId::I64, ValueFlags::NONE, &[reg_arg_ptr.raw(), 8], 0)
                    .1;
                let hi_src = bx
                    .emit_val(
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[reg_arg_ptr.raw(), c16.raw()],
                        0,
                    )
                    .1;
                let hi = bx
                    .emit_val(Opcode::Load, InstFlags::NONE, TypeId::I64, ValueFlags::NONE, &[hi_src.raw(), 8], 0)
                    .1;
                let hi_dst = bx
                    .emit_val(
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[tmp_p.raw(), c8.raw()],
                        0,
                    )
                    .1;
                bx.emit_void(Opcode::Store, InstFlags::NONE, &[tmp_p.raw(), lo.raw(), 8], 0);
                bx.emit_void(Opcode::Store, InstFlags::NONE, &[hi_dst.raw(), hi.raw(), 8], 0);
                tmp_p
            } else {
                reg_arg_ptr
            };
            bx.store(bx.ssa(chosen_reg_ptr, TypeId::PTR), ptr_slot, Align::EIGHT);
            bx.br(merge_bb);

            bx.switch_to_block(ovf_bb);
            let ovf_ptr = sysv_take_overflow(bx, list_ptr, ovf_align, ovf_step);
            bx.store(bx.ssa(ovf_ptr, TypeId::PTR), ptr_slot, Align::EIGHT);
            bx.br(merge_bb);

            bx.switch_to_block(merge_bb);
            let chosen_ptr = bx.load(WzType::Ir(TypeId::PTR), ptr_slot, Align::EIGHT);
            bx.load(ty, chosen_ptr, load_align)
        }
        SysVVaPlan::Mixed { gp_first } => {
            let ptr_slot = bx.alloca(Size::from_bytes(8), Align::EIGHT);
            let c4 = bx.hoist_const_int(TypeId::I64, 4);
            let fp_off_ptr = bx
                .emit_val(
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    ValueFlags::NONE,
                    &[list_ptr.raw(), c4.raw()],
                    0,
                )
                .1;
            let gp_off = bx
                .emit_val(Opcode::Load, InstFlags::NONE, TypeId::I32, ValueFlags::NONE, &[list_ptr.raw(), 4], 0)
                .1;
            let fp_off = bx
                .emit_val(Opcode::Load, InstFlags::NONE, TypeId::I32, ValueFlags::NONE, &[fp_off_ptr.raw(), 4], 0)
                .1;
            let max_gp = bx.hoist_const_int(TypeId::I32, 40);
            let max_fp = bx.hoist_const_int(TypeId::I32, 160);
            let gp_ok = bx
                .emit_val(
                    Opcode::ICmp,
                    InstFlags::NONE,
                    TypeId::I1,
                    ValueFlags::NONE,
                    &[gp_off.raw(), max_gp.raw()],
                    ICmpPred::Ule as u16,
                )
                .1;
            let fp_ok = bx
                .emit_val(
                    Opcode::ICmp,
                    InstFlags::NONE,
                    TypeId::I1,
                    ValueFlags::NONE,
                    &[fp_off.raw(), max_fp.raw()],
                    ICmpPred::Ule as u16,
                )
                .1;
            let both_ok = bx
                .emit_val(Opcode::And, InstFlags::NONE, TypeId::I1, ValueFlags::NONE, &[gp_ok.raw(), fp_ok.raw()], 0)
                .1;

            let reg_bb = bx.append_sibling_block("va_sysv_mix_reg");
            let ovf_bb = bx.append_sibling_block("va_sysv_mix_ovf");
            let merge_bb = bx.append_sibling_block("va_sysv_mix_merge");
            bx.cond_br(bx.ssa(both_ok, TypeId::I1), reg_bb, ovf_bb);

            bx.switch_to_block(reg_bb);
            let c16 = bx.hoist_const_int(TypeId::I64, 16);
            let c8 = bx.hoist_const_int(TypeId::I64, 8);
            let rsa_field = bx
                .emit_val(
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    ValueFlags::NONE,
                    &[list_ptr.raw(), c16.raw()],
                    0,
                )
                .1;
            let rsa = bx
                .emit_val(Opcode::Load, InstFlags::NONE, TypeId::PTR, ValueFlags::NONE, &[rsa_field.raw(), 8], 0)
                .1;
            let gp64 = bx
                .emit_val(Opcode::ZExt, InstFlags::NONE, TypeId::I64, ValueFlags::NONE, &[gp_off.raw()], 0)
                .1;
            let fp64 = bx
                .emit_val(Opcode::ZExt, InstFlags::NONE, TypeId::I64, ValueFlags::NONE, &[fp_off.raw()], 0)
                .1;
            let gp_src = bx
                .emit_val(Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, ValueFlags::NONE, &[rsa.raw(), gp64.raw()], 0)
                .1;
            let fp_src = bx
                .emit_val(Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, ValueFlags::NONE, &[rsa.raw(), fp64.raw()], 0)
                .1;
            let gp_val = bx
                .emit_val(Opcode::Load, InstFlags::NONE, TypeId::I64, ValueFlags::NONE, &[gp_src.raw(), 8], 0)
                .1;
            let fp_val = bx
                .emit_val(Opcode::Load, InstFlags::NONE, TypeId::I64, ValueFlags::NONE, &[fp_src.raw(), 8], 0)
                .1;
            let tmp = bx.alloca(Size::from_bytes(16), Align::EIGHT);
            let tmp_p = bx.materialize_ir(tmp);
            let tmp_hi = bx
                .emit_val(Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR, ValueFlags::NONE, &[tmp_p.raw(), c8.raw()], 0)
                .1;
            let (first_v, second_v) = if gp_first { (gp_val, fp_val) } else { (fp_val, gp_val) };
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[tmp_p.raw(), first_v.raw(), 8], 0);
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[tmp_hi.raw(), second_v.raw(), 8], 0);
            let step8 = bx.hoist_const_int(TypeId::I32, 8);
            let step16 = bx.hoist_const_int(TypeId::I32, 16);
            let next_gp = bx
                .emit_val(Opcode::Add, InstFlags::NONE, TypeId::I32, ValueFlags::NONE, &[gp_off.raw(), step8.raw()], 0)
                .1;
            let next_fp = bx
                .emit_val(Opcode::Add, InstFlags::NONE, TypeId::I32, ValueFlags::NONE, &[fp_off.raw(), step16.raw()], 0)
                .1;
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[list_ptr.raw(), next_gp.raw(), 4], 0);
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[fp_off_ptr.raw(), next_fp.raw(), 4], 0);
            bx.store(bx.ssa(tmp_p, TypeId::PTR), ptr_slot, Align::EIGHT);
            bx.br(merge_bb);

            bx.switch_to_block(ovf_bb);
            let ovf_ptr = sysv_take_overflow(bx, list_ptr, al.max(8), 16);
            bx.store(bx.ssa(ovf_ptr, TypeId::PTR), ptr_slot, Align::EIGHT);
            bx.br(merge_bb);

            bx.switch_to_block(merge_bb);
            let chosen_ptr = bx.load(WzType::Ir(TypeId::PTR), ptr_slot, Align::EIGHT);
            bx.load(ty, chosen_ptr, load_align)
        }
    }
}

fn lower_linux_aapcs64_va_arg(
    bx: &mut WzBuilder<'_, '_>,
    list_ptr: ValueId,
    ty: WzType,
    sz: u64,
    al: u32,
) -> WzValue {
    let plan = {
        let st = bx.cx.state.borrow();
        plan_aapcs64_va(&st, ty, sz, al)
    };
    let load_align = Align::from_bytes(u64::from(al.max(1))).unwrap_or(Align::EIGHT);

    if matches!(plan, Aapcs64VaPlan::Indirect) {
        let ptr_val = lower_linux_aapcs64_va_arg(bx, list_ptr, WzType::Ir(TypeId::PTR), 8, 8);
        return bx.load(ty, ptr_val, load_align);
    }

    let (top_field_byte, offs_field_byte, reg_step, align_even, stk_align, stk_step, hfa_pack) =
        match plan {
            Aapcs64VaPlan::Gp { regs, align_even, stk_align, stk_step } => {
                (8u64, 24u64, u64::from(regs * 8), align_even, stk_align, stk_step, None)
            }
            Aapcs64VaPlan::Fp { count, elem_ty, stk_align, stk_step } => {
                let hfa = if count > 1 { Some((count, elem_ty)) } else { None };
                (16u64, 28u64, u64::from(count * 16), false, stk_align, stk_step, hfa)
            }
            Aapcs64VaPlan::Indirect => unreachable!(),
        };

    let ptr_slot = bx.alloca(Size::from_bytes(8), Align::EIGHT);
    let offs_off_c = bx.hoist_const_int(TypeId::I64, offs_field_byte);
    let offs_ptr = bx
        .emit_val(
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            ValueFlags::NONE,
            &[list_ptr.raw(), offs_off_c.raw()],
            0,
        )
        .1;
    let cur_offs = bx
        .emit_val(Opcode::Load, InstFlags::NONE, TypeId::I32, ValueFlags::NONE, &[offs_ptr.raw(), 4], 0)
        .1;
    let zero32 = bx.hoist_const_int(TypeId::I32, 0);
    let is_neg = bx
        .emit_val(
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            ValueFlags::NONE,
            &[cur_offs.raw(), zero32.raw()],
            ICmpPred::Slt as u16,
        )
        .1;
    // AAPCS64 even-register alignment for 16B-aligned GP types (`i128` / 16B-aligned structs):
    // round negative offset up toward 0 to a multiple of 16: `(cur_offs + 15) & !15`.
    let eff_offs = if align_even {
        let c15 = bx.hoist_const_int(TypeId::I32, 15);
        let mask_m16 = bx.hoist_const_int(TypeId::I32, u64::from(!15u32));
        let added = bx
            .emit_val(Opcode::Add, InstFlags::NONE, TypeId::I32, ValueFlags::NONE, &[cur_offs.raw(), c15.raw()], 0)
            .1;
        bx.emit_val(Opcode::And, InstFlags::NONE, TypeId::I32, ValueFlags::NONE, &[added.raw(), mask_m16.raw()], 0)
            .1
    } else {
        cur_offs
    };
    let step32 = bx.hoist_const_int(TypeId::I32, reg_step);
    let next_offs = bx
        .emit_val(Opcode::Add, InstFlags::NONE, TypeId::I32, ValueFlags::NONE, &[eff_offs.raw(), step32.raw()], 0)
        .1;
    let fits = bx
        .emit_val(
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            ValueFlags::NONE,
            &[next_offs.raw(), zero32.raw()],
            ICmpPred::Sle as u16,
        )
        .1;
    let in_regs = bx
        .emit_val(Opcode::And, InstFlags::NONE, TypeId::I1, ValueFlags::NONE, &[is_neg.raw(), fits.raw()], 0)
        .1;

    let reg_bb = bx.append_sibling_block("va_aapcs_reg");
    let stk_bb = bx.append_sibling_block("va_aapcs_stk");
    let merge_bb = bx.append_sibling_block("va_aapcs_merge");
    bx.cond_br(bx.ssa(in_regs, TypeId::I1), reg_bb, stk_bb);

    bx.switch_to_block(reg_bb);
    let top_off_c = bx.hoist_const_int(TypeId::I64, top_field_byte);
    let top_field = bx
        .emit_val(
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            ValueFlags::NONE,
            &[list_ptr.raw(), top_off_c.raw()],
            0,
        )
        .1;
    let top_ptr = bx
        .emit_val(Opcode::Load, InstFlags::NONE, TypeId::PTR, ValueFlags::NONE, &[top_field.raw(), 8], 0)
        .1;
    let eff_offs_64 = bx
        .emit_val(Opcode::SExt, InstFlags::NONE, TypeId::I64, ValueFlags::NONE, &[eff_offs.raw()], 0)
        .1;
    let reg_arg_ptr = bx
        .emit_val(
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            ValueFlags::NONE,
            &[top_ptr.raw(), eff_offs_64.raw()],
            0,
        )
        .1;
    bx.emit_void(Opcode::Store, InstFlags::NONE, &[offs_ptr.raw(), next_offs.raw(), 4], 0);
    let chosen_reg_ptr = if let Some((count, elem_ty)) = hfa_pack {
        let elem_sz = u64::from(elem_ty.byte_size(8).unwrap_or(8));
        let tmp = bx.alloca(Size::from_bytes(sz), load_align);
        let tmp_p = bx.materialize_ir(tmp);
        for k in 0..u64::from(count) {
            let src_off = bx.hoist_const_int(TypeId::I64, k * 16);
            let dst_off = bx.hoist_const_int(TypeId::I64, k * elem_sz);
            let sp = bx
                .emit_val(
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    ValueFlags::NONE,
                    &[reg_arg_ptr.raw(), src_off.raw()],
                    0,
                )
                .1;
            let dp = bx
                .emit_val(
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    ValueFlags::NONE,
                    &[tmp_p.raw(), dst_off.raw()],
                    0,
                )
                .1;
            let v = bx
                .emit_val(Opcode::Load, InstFlags::NONE, elem_ty, ValueFlags::NONE, &[sp.raw(), elem_sz as u32], 0)
                .1;
            bx.emit_void(Opcode::Store, InstFlags::NONE, &[dp.raw(), v.raw(), elem_sz as u32], 0);
        }
        tmp_p
    } else {
        reg_arg_ptr
    };
    bx.store(bx.ssa(chosen_reg_ptr, TypeId::PTR), ptr_slot, Align::EIGHT);
    bx.br(merge_bb);

    bx.switch_to_block(stk_bb);
    // AAPCS64 §B.3: if a composite/16B arg overflows the register save area, exhaust `__gr_offs`/`__vr_offs`.
    bx.emit_void(Opcode::Store, InstFlags::NONE, &[offs_ptr.raw(), zero32.raw(), 4], 0);
    let stk_ptr = bx
        .emit_val(Opcode::Load, InstFlags::NONE, TypeId::PTR, ValueFlags::NONE, &[list_ptr.raw(), 8], 0)
        .1;
    let aligned_stk = emit_align_ptr64(bx, stk_ptr, stk_align);
    let step_v = bx.hoist_const_int(TypeId::I64, stk_step);
    let next_stk = bx
        .emit_val(
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            ValueFlags::NONE,
            &[aligned_stk.raw(), step_v.raw()],
            0,
        )
        .1;
    bx.emit_void(Opcode::Store, InstFlags::NONE, &[list_ptr.raw(), next_stk.raw(), 8], 0);
    bx.store(bx.ssa(aligned_stk, TypeId::PTR), ptr_slot, Align::EIGHT);
    bx.br(merge_bb);

    bx.switch_to_block(merge_bb);
    let chosen_ptr = bx.load(WzType::Ir(TypeId::PTR), ptr_slot, Align::EIGHT);
    bx.load(ty, chosen_ptr, load_align)
}

fn lower_wasm32_va_arg(
    bx: &mut WzBuilder<'_, '_>,
    list_ptr: ValueId,
    ty: WzType,
    sz: u64,
    al: u32,
) -> WzValue {
    let cur_ptr = bx
        .emit_val(Opcode::Load, InstFlags::NONE, TypeId::PTR, ValueFlags::NONE, &[list_ptr.raw(), 4], 0)
        .1;
    let slot_align = u64::from(al.max(4));
    let aligned_ptr = if slot_align > 4 {
        let cur_int = bx
            .emit_val(Opcode::PtrToInt, InstFlags::NONE, TypeId::I32, ValueFlags::NONE, &[cur_ptr.raw()], 0)
            .1;
        let mask_m1 = bx.hoist_const_int(TypeId::I32, slot_align - 1);
        let mask_neg = bx.hoist_const_int(TypeId::I32, u64::from(!(slot_align as u32 - 1)));
        let added = bx
            .emit_val(Opcode::Add, InstFlags::NONE, TypeId::I32, ValueFlags::NONE, &[cur_int.raw(), mask_m1.raw()], 0)
            .1;
        let aligned_int = bx
            .emit_val(Opcode::And, InstFlags::NONE, TypeId::I32, ValueFlags::NONE, &[added.raw(), mask_neg.raw()], 0)
            .1;
        bx.emit_val(Opcode::IntToPtr, InstFlags::NONE, TypeId::PTR, ValueFlags::NONE, &[aligned_int.raw()], 0)
            .1
    } else {
        cur_ptr
    };
    let step = align_up(sz, 4);
    let step_v = bx.hoist_const_int(TypeId::I32, step);
    let next_ptr = bx
        .emit_val(
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            ValueFlags::NONE,
            &[aligned_ptr.raw(), step_v.raw()],
            0,
        )
        .1;
    bx.emit_void(Opcode::Store, InstFlags::NONE, &[list_ptr.raw(), next_ptr.raw(), 4], 0);
    let load_align = Align::from_bytes(u64::from(al.clamp(1, 8))).unwrap_or(Align::ONE);
    bx.load(ty, bx.ssa(aligned_ptr, TypeId::PTR), load_align)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_va_arg_consumes_inline_i128_only_on_arm64() {
        let wide = WzType::Ir(TypeId::I128);
        assert_eq!(windows_va_slot(Arch::AArch64, wide, 16), (16, false));
        assert_eq!(windows_va_slot(Arch::X86_64, wide, 16), (8, true));
        assert_eq!(windows_va_slot(Arch::AArch64, WzType::Ir(TypeId::I64), 8), (8, false));
    }
}
