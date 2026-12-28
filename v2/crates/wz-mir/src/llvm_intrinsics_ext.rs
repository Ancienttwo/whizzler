//! Extended generic `llvm.*` intrinsic lowering split out from
//! `llvm_intrinsics.rs` so every module stays comfortably below the 2,000-line cap.
//!
//! Covers:
//! - Checked overflow arithmetic: `llvm.{s,u}{add,sub,mul}.with.overflow.*`
//! - Bulk memory intrinsics: `llvm.memcpy.*`, `llvm.memmove.*`, `llvm.memset.*`
//! - Frame / return / thread-local address intrinsics:
//!   `llvm.frameaddress.*`, `llvm.returnaddress.*`, `llvm.threadlocal.address.*`
//! - Vector integer ops: `llvm.{smin,smax,umin,umax,abs,fshl,fshr,sadd.sat,uadd.sat,ssub.sat,usub.sat}.v*`
//! - Vector & scalar `f16` FP math:
//!   `llvm.{sqrt,fabs,floor,ceil,trunc,rint,nearbyint,roundeven,round,minnum,maxnum,minimum,maximum,copysign,fma,fmuladd}.*`
//! - Vector horizontal reductions:
//!   `llvm.vector.reduce.{add,mul,and,or,xor,smin,smax,umin,umax,fmin,fmax,fminimum,fmaximum,fadd,fmul}.*`

use wz_ir::{FCmpPred, ICmpPred, InstFlags, LaneType, Opcode, TypeId, ValueId};

use crate::builder::WzBuilder;
use crate::intrinsics::{emit_copysign, emit_ieee_min_max, emit_libm_call};
use crate::llvm_intrinsics::{CommonLlvmResult, const_int_val, matches_llvm_name};
use crate::repr::{WzType, WzValue};
use crate::vendor_intrinsics::aarch64::f16_round::{F16RoundKind, emit_scalar_f16_round_via_f32};

/// Recognized overflow-checking LLVM intrinsic kind.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct OverflowIntrinsic {
    pub op: Opcode,
    pub signed: bool,
}

/// Recognized bulk memory LLVM intrinsic kind.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum MemIntrinsic {
    Memcpy,
    Memmove,
    Memset,
}

/// Recognized `llvm.vector.reduce.*` horizontal reduction kind.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum VecReduceKind {
    Add,
    Mul,
    And,
    Or,
    Xor,
    SMin,
    SMax,
    UMin,
    UMax,
    FMin,
    FMax,
    FMinimum,
    FMaximum,
    FAdd,
    FMul,
}

/// Parses `llvm.{s,u}{add,sub,mul}.with.overflow.*`.
pub(crate) fn parse_overflow_intrinsic(sym_name: &str) -> Option<OverflowIntrinsic> {
    if matches_llvm_name(sym_name, "llvm.sadd.with.overflow") {
        Some(OverflowIntrinsic {
            op: Opcode::AddOverflow,
            signed: true,
        })
    } else if matches_llvm_name(sym_name, "llvm.uadd.with.overflow") {
        Some(OverflowIntrinsic {
            op: Opcode::AddOverflow,
            signed: false,
        })
    } else if matches_llvm_name(sym_name, "llvm.ssub.with.overflow") {
        Some(OverflowIntrinsic {
            op: Opcode::SubOverflow,
            signed: true,
        })
    } else if matches_llvm_name(sym_name, "llvm.usub.with.overflow") {
        Some(OverflowIntrinsic {
            op: Opcode::SubOverflow,
            signed: false,
        })
    } else if matches_llvm_name(sym_name, "llvm.smul.with.overflow") {
        Some(OverflowIntrinsic {
            op: Opcode::MulOverflow,
            signed: true,
        })
    } else if matches_llvm_name(sym_name, "llvm.umul.with.overflow") {
        Some(OverflowIntrinsic {
            op: Opcode::MulOverflow,
            signed: false,
        })
    } else {
        None
    }
}

/// Parses `llvm.memcpy.*`, `llvm.memmove.*`, or `llvm.memset.*`.
pub(crate) fn parse_mem_intrinsic(sym_name: &str) -> Option<MemIntrinsic> {
    if matches_llvm_name(sym_name, "llvm.memcpy") {
        Some(MemIntrinsic::Memcpy)
    } else if matches_llvm_name(sym_name, "llvm.memmove") {
        Some(MemIntrinsic::Memmove)
    } else if matches_llvm_name(sym_name, "llvm.memset") {
        Some(MemIntrinsic::Memset)
    } else {
        None
    }
}

/// Parses `llvm.vector.reduce.{add,mul,and,or,xor,smin,smax,umin,umax,fmin,fmax,fminimum,fmaximum,fadd,fmul}.*`.
pub(crate) fn parse_vec_reduce_intrinsic(sym_name: &str) -> Option<VecReduceKind> {
    let rest = sym_name.strip_prefix("llvm.vector.reduce.")?;
    let op = rest.split('.').next()?;
    match op {
        "add" => Some(VecReduceKind::Add),
        "mul" => Some(VecReduceKind::Mul),
        "and" => Some(VecReduceKind::And),
        "or" => Some(VecReduceKind::Or),
        "xor" => Some(VecReduceKind::Xor),
        "smin" => Some(VecReduceKind::SMin),
        "smax" => Some(VecReduceKind::SMax),
        "umin" => Some(VecReduceKind::UMin),
        "umax" => Some(VecReduceKind::UMax),
        "fmin" => Some(VecReduceKind::FMin),
        "fmax" => Some(VecReduceKind::FMax),
        "fminimum" => Some(VecReduceKind::FMinimum),
        "fmaximum" => Some(VecReduceKind::FMaximum),
        "fadd" => Some(VecReduceKind::FAdd),
        "fmul" => Some(VecReduceKind::FMul),
        _ => None,
    }
}

/// Lowers void and pointer-address generic `llvm.*` intrinsics that do not
/// require a non-void scalar/vector `ret_ty` (invoked before `let t = ret_ty?`
/// in `try_lower_common_llvm_intrinsic`).
pub(crate) fn try_lower_pre_typed(
    bx: &mut WzBuilder<'_, '_>,
    sym_name: &str,
    ir_args: &[ValueId],
    ret_ty: Option<TypeId>,
) -> Option<CommonLlvmResult> {
    // ---- Bulk memory ops: `llvm.memcpy.*`, `llvm.memmove.*`, `llvm.memset.*` ----
    if let Some(mem_kind) = parse_mem_intrinsic(sym_name)
        && matches!(ir_args.len(), 4 | 5)
    {
        let (align, is_volatile) = {
            let st = bx.cx.state.borrow();
            let f = st.module.defined_func(bx.func);
            let al = if ir_args.len() == 5 {
                f.and_then(|func| const_int_val(func, ir_args[3]))
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|&a| a != 0 && a.is_power_of_two())
                    .unwrap_or(1)
            } else {
                1u32
            };
            let vol_arg = *ir_args.last().unwrap();
            let vol = f
                .and_then(|func| const_int_val(func, vol_arg))
                .is_none_or(|v| v != 0);
            (al, vol)
        };
        let flags = if is_volatile {
            InstFlags::VOLATILE
        } else {
            InstFlags::NONE
        };
        let dst = bx.coerce_ir_value(ir_args[0], TypeId::PTR);
        let len_ty = bx.ir_value_type(ir_args[2]);
        let len = if len_ty == TypeId::I64 {
            ir_args[2]
        } else if len_ty.is_int() {
            bx.coerce_int_width(ir_args[2], len_ty, TypeId::I64, false)
        } else {
            bx.coerce_ir_value(ir_args[2], TypeId::I64)
        };

        match mem_kind {
            MemIntrinsic::Memcpy | MemIntrinsic::Memmove => {
                let src = bx.coerce_ir_value(ir_args[1], TypeId::PTR);
                let op = if mem_kind == MemIntrinsic::Memcpy {
                    Opcode::Memcpy
                } else {
                    Opcode::Memmove
                };
                bx.emit_void(op, flags, &[dst.raw(), src.raw(), len.raw(), align], 0);
            }
            MemIntrinsic::Memset => {
                let byte_ty = bx.ir_value_type(ir_args[1]);
                let byte = if byte_ty == TypeId::I8 {
                    ir_args[1]
                } else if byte_ty.is_int() {
                    bx.coerce_int_width(ir_args[1], byte_ty, TypeId::I8, false)
                } else {
                    bx.coerce_ir_value(ir_args[1], TypeId::I8)
                };
                bx.emit_void(
                    Opcode::Memset,
                    flags,
                    &[dst.raw(), byte.raw(), len.raw(), align],
                    0,
                );
            }
        }
        return Some(CommonLlvmResult::Value(WzValue::Zst));
    }

    // ---- `llvm.threadlocal.address.*`: LangRef identity passthrough of TLS pointer ----
    if matches_llvm_name(sym_name, "llvm.threadlocal.address") && ir_args.len() == 1 {
        let ptr_ty = ret_ty.unwrap_or(TypeId::PTR);
        let p = bx.coerce_ir_value(ir_args[0], ptr_ty);
        return Some(CommonLlvmResult::Value(bx.ssa(p, ptr_ty)));
    }

    // ---- `llvm.frameaddress.*` & `llvm.returnaddress.*` ----
    // `wz-ir` does not guarantee an active frame pointer across all leaf/optimized
    // functions, so returning null (`ConstZero(PTR)`) matches LLVM LangRef and
    // `core::intrinsics::return_address` without risking invalid frame dereferences.
    if (matches_llvm_name(sym_name, "llvm.frameaddress")
        || matches_llvm_name(sym_name, "llvm.returnaddress"))
        && ir_args.len() == 1
    {
        let ptr_ty = ret_ty.unwrap_or(TypeId::PTR);
        let null_ptr = bx.hoist_const_zero(ptr_ty);
        return Some(CommonLlvmResult::Value(bx.ssa(null_ptr, ptr_ty)));
    }

    None
}

/// Lowers typed generic `llvm.*` intrinsics:
/// - `llvm.{s,u}{add,sub,mul}.with.overflow.*`
/// - `llvm.vector.reduce.*`
/// - Vector integer `smin`/`smax`/`umin`/`umax`/`abs`/`fshl`/`fshr`/`{s,u}{add,sub}.sat`
/// - Vector & scalar `f16` FP math (`sqrt`, `fabs`, `floor`, `ceil`, `trunc`, `rint`,
///   `nearbyint`, `roundeven`, `round`, `minnum`, `maxnum`, `minimum`, `maximum`,
///   `copysign`, `fma`, `fmuladd`).
pub(crate) fn try_lower_typed(
    bx: &mut WzBuilder<'_, '_>,
    sym_name: &str,
    ir_args: &[ValueId],
    t: TypeId,
) -> Option<CommonLlvmResult> {
    // ---- Checked overflow arithmetic: `llvm.{s,u}{add,sub,mul}.with.overflow.*` ----
    if let Some(ovf) = parse_overflow_intrinsic(sym_name)
        && ir_args.len() == 2
        && let Some((vty, fty)) = t.pair_elements()
        && vty.is_int()
        && fty.is_int()
        && let Some(ir_pair_ty) = TypeId::pair(vty, TypeId::I1)
    {
        let a = bx.coerce_ir_value(ir_args[0], vty);
        let b = bx.coerce_ir_value(ir_args[1], vty);
        let flags = if ovf.signed {
            InstFlags::SIGNED
        } else {
            InstFlags::NONE
        };
        let pair = bx.emit_inst(ovf.op, ir_pair_ty, &[a.raw(), b.raw()], 0, flags);
        let res = bx.emit_inst(Opcode::ExtractResult, vty, &[pair.raw()], 0, InstFlags::NONE);
        let flag_i1 = bx.emit_inst(
            Opcode::ExtractResult,
            TypeId::I1,
            &[pair.raw()],
            1,
            InstFlags::NONE,
        );
        let flag_val = if fty == TypeId::I1 {
            flag_i1
        } else {
            bx.coerce_int_width(flag_i1, TypeId::I1, fty, false)
        };
        let agg = bx.cx.state.borrow_mut().intern_agg_val(
            WzType::Ir(t),
            vec![bx.ssa(res, vty), bx.ssa(flag_val, fty)],
        );
        return Some(CommonLlvmResult::Value(agg));
    }

    // ---- Vector horizontal reductions: `llvm.vector.reduce.*` ----
    if let Some(red) = parse_vec_reduce_intrinsic(sym_name) {
        return lower_vec_reduce(bx, red, ir_args, t).map(CommonLlvmResult::Value);
    }

    // ---- Vector integer intrinsics ----
    if let Some((_, lane, _)) = t.vec_info()
        && lane.is_int()
        && let Some(v) = try_lower_vec_int(bx, sym_name, ir_args, t, lane)
    {
        return Some(CommonLlvmResult::Value(v));
    }

    // ---- Vector FP math (`F16`/`F32`/`F64` lanes) ----
    if let Some((_, lane, lane_count)) = t.vec_info()
        && lane.is_float()
        && let Some(v) = try_lower_vec_fp(bx, sym_name, ir_args, t, lane, lane_count)
    {
        return Some(CommonLlvmResult::Value(v));
    }

    // ---- Scalar `f16` FP math ----
    if t == TypeId::F16
        && let Some(v) = try_lower_scalar_f16(bx, sym_name, ir_args)
    {
        return Some(CommonLlvmResult::Value(v));
    }

    None
}

fn try_lower_vec_int(
    bx: &mut WzBuilder<'_, '_>,
    sym_name: &str,
    ir_args: &[ValueId],
    vty: TypeId,
    lane: LaneType,
) -> Option<WzValue> {
    let mask_ty = vty.vec_mask_type()?;

    // `llvm.{smin,smax,umin,umax}.v*` -> vector `ICmp` + `VecSelect`.
    if ir_args.len() == 2
        && let Some(pred) = if matches_llvm_name(sym_name, "llvm.smin") {
            Some(ICmpPred::Slt)
        } else if matches_llvm_name(sym_name, "llvm.smax") {
            Some(ICmpPred::Sgt)
        } else if matches_llvm_name(sym_name, "llvm.umin") {
            Some(ICmpPred::Ult)
        } else if matches_llvm_name(sym_name, "llvm.umax") {
            Some(ICmpPred::Ugt)
        } else {
            None
        }
    {
        let a = bx.coerce_ir_value(ir_args[0], vty);
        let b = bx.coerce_ir_value(ir_args[1], vty);
        let cmp = bx.emit_inst(
            Opcode::ICmp,
            mask_ty,
            &[a.raw(), b.raw()],
            pred as u16,
            InstFlags::NONE,
        );
        let res = bx.emit_inst(
            Opcode::VecSelect,
            vty,
            &[cmp.raw(), a.raw(), b.raw()],
            0,
            InstFlags::NONE,
        );
        return Some(bx.ssa(res, vty));
    }

    // `llvm.abs.v*(x, is_int_min_poison)` -> `VecSelect(x < 0, -x, x)`.
    if matches_llvm_name(sym_name, "llvm.abs") && matches!(ir_args.len(), 1 | 2) {
        let x = bx.coerce_ir_value(ir_args[0], vty);
        let zero = bx.hoist_const_vec_zero(vty);
        let neg = bx.emit_inst(Opcode::Neg, vty, &[x.raw()], 0, InstFlags::NONE);
        let is_neg = bx.emit_inst(
            Opcode::ICmp,
            mask_ty,
            &[x.raw(), zero.raw()],
            ICmpPred::Slt as u16,
            InstFlags::NONE,
        );
        let res = bx.emit_inst(
            Opcode::VecSelect,
            vty,
            &[is_neg.raw(), neg.raw(), x.raw()],
            0,
            InstFlags::NONE,
        );
        return Some(bx.ssa(res, vty));
    }

    // `llvm.{fshl,fshr}.v*(a, b, c)`: native `Rotl`/`Rotr` when `a == b`, else pure SIMD funnel shift.
    if (matches_llvm_name(sym_name, "llvm.fshl") || matches_llvm_name(sym_name, "llvm.fshr"))
        && ir_args.len() == 3
    {
        let a = bx.coerce_ir_value(ir_args[0], vty);
        let b = bx.coerce_ir_value(ir_args[1], vty);
        let c = bx.coerce_ir_value(ir_args[2], vty);
        let is_left = matches_llvm_name(sym_name, "llvm.fshl");
        if a == b && bx.cx.target.arch == wz_target::Arch::AArch64 {
            let op = if is_left { Opcode::Rotl } else { Opcode::Rotr };
            let r = bx.emit_inst(op, vty, &[a.raw(), c.raw()], 0, InstFlags::NONE);
            return Some(bx.ssa(r, vty));
        }
        let elem_ty = lane.scalar_type();
        let mask_s = bx.hoist_const_int(elem_ty, u64::from(lane.bits() - 1));
        let one_s = bx.hoist_const_int(elem_ty, 1);
        let mask_v = bx.emit_inst(Opcode::VecSplat, vty, &[mask_s.raw()], 0, InstFlags::NONE);
        let one_v = bx.emit_inst(Opcode::VecSplat, vty, &[one_s.raw()], 0, InstFlags::NONE);
        let zero_v = bx.hoist_const_vec_zero(vty);
        let s = bx.emit_inst(Opcode::And, vty, &[c.raw(), mask_v.raw()], 0, InstFlags::NONE);
        let rem = bx.emit_inst(Opcode::Sub, vty, &[mask_v.raw(), s.raw()], 0, InstFlags::NONE);
        let is_zero = bx.emit_inst(
            Opcode::ICmp,
            mask_ty,
            &[s.raw(), zero_v.raw()],
            ICmpPred::Eq as u16,
            InstFlags::NONE,
        );
        let (comb, zero_val) = if is_left {
            let hi = bx.emit_inst(Opcode::Shl, vty, &[a.raw(), s.raw()], 0, InstFlags::NONE);
            let b1 = bx.emit_inst(Opcode::LShr, vty, &[b.raw(), one_v.raw()], 0, InstFlags::NONE);
            let lo = bx.emit_inst(Opcode::LShr, vty, &[b1.raw(), rem.raw()], 0, InstFlags::NONE);
            let or_v = bx.emit_inst(Opcode::Or, vty, &[hi.raw(), lo.raw()], 0, InstFlags::NONE);
            (or_v, a)
        } else {
            let lo = bx.emit_inst(Opcode::LShr, vty, &[b.raw(), s.raw()], 0, InstFlags::NONE);
            let a1 = bx.emit_inst(Opcode::Shl, vty, &[a.raw(), one_v.raw()], 0, InstFlags::NONE);
            let hi = bx.emit_inst(Opcode::Shl, vty, &[a1.raw(), rem.raw()], 0, InstFlags::NONE);
            let or_v = bx.emit_inst(Opcode::Or, vty, &[hi.raw(), lo.raw()], 0, InstFlags::NONE);
            (or_v, b)
        };
        let res = bx.emit_inst(
            Opcode::VecSelect,
            vty,
            &[is_zero.raw(), zero_val.raw(), comb.raw()],
            0,
            InstFlags::NONE,
        );
        return Some(bx.ssa(res, vty));
    }

    // `llvm.{sadd,uadd,ssub,usub}.sat.v*` -> native `VecAddSat*` / `VecSubSat*`.
    if ir_args.len() == 2
        && let Some(sat_op) = if matches_llvm_name(sym_name, "llvm.sadd.sat") {
            Some(Opcode::VecAddSatS)
        } else if matches_llvm_name(sym_name, "llvm.uadd.sat") {
            Some(Opcode::VecAddSatU)
        } else if matches_llvm_name(sym_name, "llvm.ssub.sat") {
            Some(Opcode::VecSubSatS)
        } else if matches_llvm_name(sym_name, "llvm.usub.sat") {
            Some(Opcode::VecSubSatU)
        } else {
            None
        }
    {
        let a = bx.coerce_ir_value(ir_args[0], vty);
        let b = bx.coerce_ir_value(ir_args[1], vty);
        let res = bx.emit_inst(sat_op, vty, &[a.raw(), b.raw()], 0, InstFlags::NONE);
        return Some(bx.ssa(res, vty));
    }

    None
}

/// Emits IEEE-754-2019 NaN-propagating vector `minimum` / `maximum` (`-0.0 < +0.0`).
fn emit_vec_ieee_min_max(
    bx: &mut WzBuilder<'_, '_>,
    a: ValueId,
    b: ValueId,
    vty: TypeId,
    mask_ty: TypeId,
    is_max: bool,
) -> ValueId {
    let a_i = bx.emit_inst(Opcode::Bitcast, mask_ty, &[a.raw()], 0, InstFlags::NONE);
    let b_i = bx.emit_inst(Opcode::Bitcast, mask_ty, &[b.raw()], 0, InstFlags::NONE);
    let eq_bits = bx.emit_inst(
        if is_max { Opcode::And } else { Opcode::Or },
        mask_ty,
        &[a_i.raw(), b_i.raw()],
        0,
        InstFlags::NONE,
    );
    let eq_fp = bx.emit_inst(Opcode::Bitcast, vty, &[eq_bits.raw()], 0, InstFlags::NONE);
    let cmp_pred = if is_max { FCmpPred::Ogt } else { FCmpPred::Olt };
    let is_nan = bx.emit_inst(
        Opcode::FCmp,
        mask_ty,
        &[a.raw(), b.raw()],
        FCmpPred::Uno as u16,
        InstFlags::NONE,
    );
    let a_wins = bx.emit_inst(
        Opcode::FCmp,
        mask_ty,
        &[a.raw(), b.raw()],
        cmp_pred as u16,
        InstFlags::NONE,
    );
    let b_wins = bx.emit_inst(
        Opcode::FCmp,
        mask_ty,
        &[b.raw(), a.raw()],
        cmp_pred as u16,
        InstFlags::NONE,
    );
    let nan_val = bx.emit_inst(Opcode::FAdd, vty, &[a.raw(), b.raw()], 0, InstFlags::NONE);
    let pick_b_or_eq = bx.emit_inst(
        Opcode::VecSelect,
        vty,
        &[b_wins.raw(), b.raw(), eq_fp.raw()],
        0,
        InstFlags::NONE,
    );
    let pick_ord = bx.emit_inst(
        Opcode::VecSelect,
        vty,
        &[a_wins.raw(), a.raw(), pick_b_or_eq.raw()],
        0,
        InstFlags::NONE,
    );
    bx.emit_inst(
        Opcode::VecSelect,
        vty,
        &[is_nan.raw(), nan_val.raw(), pick_ord.raw()],
        0,
        InstFlags::NONE,
    )
}

fn emit_scalar_roundeven_f32_f64(bx: &mut WzBuilder<'_, '_>, a: ValueId, fty: TypeId) -> ValueId {
    if bx.cx.target.arch == wz_target::Arch::AArch64 {
        let rm = if fty == TypeId::F32 { "s" } else { "d" };
        if let Some(res) = crate::simd::emit_aarch64_vreg_unop(
            bx,
            format!("frintn {{0:{rm}}}, {{1:{rm}}}"),
            a,
            fty,
        ) {
            return res;
        }
    }
    let c_sym = if fty == TypeId::F32 { "rintf" } else { "rint" };
    let r = emit_libm_call(bx, c_sym, &[fty], fty, &[a]);
    bx.ensure_scalar(r, fty)
}

/// Applies a single scalar `f16` operation by exact widening `f16 -> f32 -> op -> f16`
/// (or direct bit ops for `fabs`/`copysign`).
fn try_lower_scalar_f16_val(
    bx: &mut WzBuilder<'_, '_>,
    sym_name: &str,
    args: &[ValueId],
) -> Option<ValueId> {
    if args.len() == 1 {
        let a = args[0];
        if matches_llvm_name(sym_name, "llvm.fabs") {
            let bits = bx.emit_inst(Opcode::Bitcast, TypeId::I16, &[a.raw()], 0, InstFlags::NONE);
            let mask = bx.hoist_const_int(TypeId::I16, 0x7FFF);
            let cleared = bx.emit_inst(Opcode::And, TypeId::I16, &[bits.raw(), mask.raw()], 0, InstFlags::NONE);
            return Some(bx.emit_inst(Opcode::Bitcast, TypeId::F16, &[cleared.raw()], 0, InstFlags::NONE));
        }
        if matches_llvm_name(sym_name, "llvm.roundeven")
            || matches_llvm_name(sym_name, "llvm.rint")
            || matches_llvm_name(sym_name, "llvm.nearbyint")
        {
            return Some(emit_scalar_f16_round_via_f32(bx, a, F16RoundKind::NearestEven));
        }
        let op = if matches_llvm_name(sym_name, "llvm.sqrt") {
            Opcode::FSqrt
        } else if matches_llvm_name(sym_name, "llvm.floor") {
            Opcode::FFloor
        } else if matches_llvm_name(sym_name, "llvm.ceil") {
            Opcode::FCeil
        } else if matches_llvm_name(sym_name, "llvm.trunc") {
            Opcode::FTrunc
        } else if matches_llvm_name(sym_name, "llvm.round") {
            Opcode::FRound
        } else {
            return None;
        };
        let wide = bx.emit_inst(Opcode::FPExt, TypeId::F32, &[a.raw()], 0, InstFlags::NONE);
        let r32 = bx.emit_inst(op, TypeId::F32, &[wide.raw()], 0, InstFlags::NONE);
        return Some(bx.emit_inst(Opcode::FPTrunc, TypeId::F16, &[r32.raw()], 0, InstFlags::NONE));
    }
    if args.len() == 2 {
        let (a, b) = (args[0], args[1]);
        if matches_llvm_name(sym_name, "llvm.copysign") {
            return Some(emit_copysign(bx, a, b, TypeId::F16));
        }
        let aw = bx.emit_inst(Opcode::FPExt, TypeId::F32, &[a.raw()], 0, InstFlags::NONE);
        let bw = bx.emit_inst(Opcode::FPExt, TypeId::F32, &[b.raw()], 0, InstFlags::NONE);
        let r32 = if matches_llvm_name(sym_name, "llvm.minnum") {
            bx.emit_inst(Opcode::FMin, TypeId::F32, &[aw.raw(), bw.raw()], 0, InstFlags::NONE)
        } else if matches_llvm_name(sym_name, "llvm.maxnum") {
            bx.emit_inst(Opcode::FMax, TypeId::F32, &[aw.raw(), bw.raw()], 0, InstFlags::NONE)
        } else if matches_llvm_name(sym_name, "llvm.minimum") {
            emit_ieee_min_max(bx, aw, bw, TypeId::F32, TypeId::I32, false)
        } else if matches_llvm_name(sym_name, "llvm.maximum") {
            emit_ieee_min_max(bx, aw, bw, TypeId::F32, TypeId::I32, true)
        } else {
            return None;
        };
        return Some(bx.emit_inst(Opcode::FPTrunc, TypeId::F16, &[r32.raw()], 0, InstFlags::NONE));
    }
    if args.len() == 3
        && (matches_llvm_name(sym_name, "llvm.fma")
            || matches_llvm_name(sym_name, "llvm.fmuladd"))
    {
        let aw = bx.emit_inst(Opcode::FPExt, TypeId::F32, &[args[0].raw()], 0, InstFlags::NONE);
        let bw = bx.emit_inst(Opcode::FPExt, TypeId::F32, &[args[1].raw()], 0, InstFlags::NONE);
        let cw = bx.emit_inst(Opcode::FPExt, TypeId::F32, &[args[2].raw()], 0, InstFlags::NONE);
        let r32 = bx.emit_inst(
            Opcode::Fma,
            TypeId::F32,
            &[aw.raw(), bw.raw(), cw.raw()],
            0,
            InstFlags::NONE,
        );
        return Some(bx.emit_inst(Opcode::FPTrunc, TypeId::F16, &[r32.raw()], 0, InstFlags::NONE));
    }
    None
}

fn try_lower_scalar_f16(
    bx: &mut WzBuilder<'_, '_>,
    sym_name: &str,
    ir_args: &[ValueId],
) -> Option<WzValue> {
    let coerced: Vec<ValueId> = ir_args
        .iter()
        .map(|&v| bx.coerce_ir_value(v, TypeId::F16))
        .collect();
    let res = try_lower_scalar_f16_val(bx, sym_name, &coerced)?;
    Some(bx.ssa(res, TypeId::F16))
}

fn try_lower_vec_fp(
    bx: &mut WzBuilder<'_, '_>,
    sym_name: &str,
    ir_args: &[ValueId],
    vty: TypeId,
    lane: LaneType,
    lane_count: u8,
) -> Option<WzValue> {
    let lanes = usize::from(lane_count);
    // `wz-arm64` rejects `LaneType::F16` on vector FP arithmetic, so lower `F16` vectors
    // lane-wise via exact `f16 -> f32 -> op -> f16`.
    if lane == LaneType::F16 {
        let coerced: Vec<ValueId> = ir_args
            .iter()
            .map(|&v| bx.coerce_ir_value(v, vty))
            .collect();
        let mut out = bx.hoist_const_vec_zero(vty);
        for i in 0..lanes {
            let lane_args: Vec<ValueId> = coerced
                .iter()
                .map(|&v| {
                    bx.emit_inst(
                        Opcode::VecExtractLane,
                        TypeId::F16,
                        &[v.raw()],
                        i as u16,
                        InstFlags::NONE,
                    )
                })
                .collect();
            let lane_res = try_lower_scalar_f16_val(bx, sym_name, &lane_args)?;
            out = bx.emit_inst(
                Opcode::VecInsertLane,
                vty,
                &[out.raw(), lane_res.raw()],
                i as u16,
                InstFlags::NONE,
            );
        }
        return Some(bx.ssa(out, vty));
    }

    let elem_ty = lane.scalar_type();
    let mask_ty = vty.vec_mask_type()?;

    if ir_args.len() == 1 {
        let a = bx.coerce_ir_value(ir_args[0], vty);
        if let Some(op) = if matches_llvm_name(sym_name, "llvm.fabs") {
            Some(Opcode::FAbs)
        } else if matches_llvm_name(sym_name, "llvm.sqrt") {
            Some(Opcode::FSqrt)
        } else if matches_llvm_name(sym_name, "llvm.floor") {
            Some(Opcode::FFloor)
        } else if matches_llvm_name(sym_name, "llvm.ceil") {
            Some(Opcode::FCeil)
        } else if matches_llvm_name(sym_name, "llvm.trunc") {
            Some(Opcode::FTrunc)
        } else if matches_llvm_name(sym_name, "llvm.round") {
            Some(Opcode::FRound)
        } else {
            None
        } {
            let native_vec_ok = bx.cx.target.arch == wz_target::Arch::AArch64
                || matches!(op, Opcode::FAbs | Opcode::FSqrt);
            if native_vec_ok {
                let res = bx.emit_inst(op, vty, &[a.raw()], 0, InstFlags::NONE);
                return Some(bx.ssa(res, vty));
            }
            let mut out = bx.hoist_const_vec_zero(vty);
            for i in 0..lanes {
                let x = bx.emit_inst(
                    Opcode::VecExtractLane,
                    elem_ty,
                    &[a.raw()],
                    i as u16,
                    InstFlags::NONE,
                );
                let r = bx.emit_inst(op, elem_ty, &[x.raw()], 0, InstFlags::NONE);
                out = bx.emit_inst(
                    Opcode::VecInsertLane,
                    vty,
                    &[out.raw(), r.raw()],
                    i as u16,
                    InstFlags::NONE,
                );
            }
            return Some(bx.ssa(out, vty));
        }

        if matches_llvm_name(sym_name, "llvm.roundeven")
            || matches_llvm_name(sym_name, "llvm.rint")
            || matches_llvm_name(sym_name, "llvm.nearbyint")
        {
            if bx.cx.target.arch == wz_target::Arch::AArch64
                && matches!(vty, TypeId::V128_F32 | TypeId::V128_F64)
            {
                let arr = if vty == TypeId::V128_F32 { "4s" } else { "2d" };
                if let Some(res) = crate::simd::emit_aarch64_vreg_unop(
                    bx,
                    format!("frintn {{0:v}}.{arr}, {{1:v}}.{arr}"),
                    a,
                    vty,
                ) {
                    return Some(bx.ssa(res, vty));
                }
            }
            let mut out = bx.hoist_const_vec_zero(vty);
            for i in 0..lanes {
                let x = bx.emit_inst(
                    Opcode::VecExtractLane,
                    elem_ty,
                    &[a.raw()],
                    i as u16,
                    InstFlags::NONE,
                );
                let r = emit_scalar_roundeven_f32_f64(bx, x, elem_ty);
                out = bx.emit_inst(
                    Opcode::VecInsertLane,
                    vty,
                    &[out.raw(), r.raw()],
                    i as u16,
                    InstFlags::NONE,
                );
            }
            return Some(bx.ssa(out, vty));
        }
    }

    if ir_args.len() == 2 {
        let a = bx.coerce_ir_value(ir_args[0], vty);
        let b = bx.coerce_ir_value(ir_args[1], vty);
        if let Some(op) = if matches_llvm_name(sym_name, "llvm.minnum") {
            Some(Opcode::FMin)
        } else if matches_llvm_name(sym_name, "llvm.maxnum") {
            Some(Opcode::FMax)
        } else {
            None
        } {
            let res = bx.emit_inst(op, vty, &[a.raw(), b.raw()], 0, InstFlags::NONE);
            return Some(bx.ssa(res, vty));
        }
        if matches_llvm_name(sym_name, "llvm.copysign") {
            if bx.cx.target.arch == wz_target::Arch::AArch64 {
                let res = bx.emit_inst(Opcode::FCopySign, vty, &[a.raw(), b.raw()], 0, InstFlags::NONE);
                return Some(bx.ssa(res, vty));
            }
            let (int_lane, sign_bits, mag_bits) = if elem_ty == TypeId::F32 {
                (TypeId::I32, 0x8000_0000u64, 0x7FFF_FFFFu64)
            } else {
                (TypeId::I64, 0x8000_0000_0000_0000u64, 0x7FFF_FFFF_FFFF_FFFFu64)
            };
            let a_i = bx.emit_inst(Opcode::Bitcast, mask_ty, &[a.raw()], 0, InstFlags::NONE);
            let b_i = bx.emit_inst(Opcode::Bitcast, mask_ty, &[b.raw()], 0, InstFlags::NONE);
            let mag_s = bx.hoist_const_int(int_lane, mag_bits);
            let sign_s = bx.hoist_const_int(int_lane, sign_bits);
            let mag_v = bx.emit_inst(Opcode::VecSplat, mask_ty, &[mag_s.raw()], 0, InstFlags::NONE);
            let sign_v = bx.emit_inst(Opcode::VecSplat, mask_ty, &[sign_s.raw()], 0, InstFlags::NONE);
            let a_mag = bx.emit_inst(Opcode::And, mask_ty, &[a_i.raw(), mag_v.raw()], 0, InstFlags::NONE);
            let b_sgn = bx.emit_inst(Opcode::And, mask_ty, &[b_i.raw(), sign_v.raw()], 0, InstFlags::NONE);
            let merged = bx.emit_inst(Opcode::Or, mask_ty, &[a_mag.raw(), b_sgn.raw()], 0, InstFlags::NONE);
            let res = bx.emit_inst(Opcode::Bitcast, vty, &[merged.raw()], 0, InstFlags::NONE);
            return Some(bx.ssa(res, vty));
        }
        if matches_llvm_name(sym_name, "llvm.minimum")
            || matches_llvm_name(sym_name, "llvm.maximum")
        {
            let is_max = matches_llvm_name(sym_name, "llvm.maximum");
            let res = emit_vec_ieee_min_max(bx, a, b, vty, mask_ty, is_max);
            return Some(bx.ssa(res, vty));
        }
    }

    if ir_args.len() == 3
        && (matches_llvm_name(sym_name, "llvm.fma")
            || matches_llvm_name(sym_name, "llvm.fmuladd"))
    {
        let a = bx.coerce_ir_value(ir_args[0], vty);
        let b = bx.coerce_ir_value(ir_args[1], vty);
        let c = bx.coerce_ir_value(ir_args[2], vty);
        let has_hw_vec_fma = match bx.cx.target.arch {
            wz_target::Arch::AArch64 => true,
            wz_target::Arch::X86_64 => {
                let st = bx.cx.state.borrow();
                let feats = st
                    .module
                    .defined_func(bx.func)
                    .map_or(bx.cx.target.features, |f| f.meta.target_features);
                matches!(feats, wz_target::CpuFeatures::X86_64(f) if f.fma || f.supports_avx512())
            }
            _ => false,
        };
        if has_hw_vec_fma {
            let res = bx.emit_inst(
                Opcode::Fma,
                vty,
                &[a.raw(), b.raw(), c.raw()],
                0,
                InstFlags::NONE,
            );
            return Some(bx.ssa(res, vty));
        }
        if matches_llvm_name(sym_name, "llvm.fmuladd") {
            let prod = bx.emit_inst(Opcode::FMul, vty, &[a.raw(), b.raw()], 0, InstFlags::NONE);
            let res = bx.emit_inst(Opcode::FAdd, vty, &[prod.raw(), c.raw()], 0, InstFlags::NONE);
            return Some(bx.ssa(res, vty));
        }
        let mut out = bx.hoist_const_vec_zero(vty);
        for i in 0..lanes {
            let ax = bx.emit_inst(Opcode::VecExtractLane, elem_ty, &[a.raw()], i as u16, InstFlags::NONE);
            let bx_l = bx.emit_inst(Opcode::VecExtractLane, elem_ty, &[b.raw()], i as u16, InstFlags::NONE);
            let cx_l = bx.emit_inst(Opcode::VecExtractLane, elem_ty, &[c.raw()], i as u16, InstFlags::NONE);
            let r = bx.emit_inst(
                Opcode::Fma,
                elem_ty,
                &[ax.raw(), bx_l.raw(), cx_l.raw()],
                0,
                InstFlags::NONE,
            );
            out = bx.emit_inst(Opcode::VecInsertLane, vty, &[out.raw(), r.raw()], i as u16, InstFlags::NONE);
        }
        return Some(bx.ssa(out, vty));
    }

    None
}

fn lower_vec_reduce(
    bx: &mut WzBuilder<'_, '_>,
    kind: VecReduceKind,
    ir_args: &[ValueId],
    ret_ty: TypeId,
) -> Option<WzValue> {
    // `llvm.vector.reduce.{fadd,fmul}` take `(start_acc, vec)` per LLVM LangRef
    // (also accept 1-arg `(vec)` defensively).
    let (init_acc, vec_val) = match kind {
        VecReduceKind::FAdd | VecReduceKind::FMul => match ir_args {
            [acc, vec] => (Some(*acc), *vec),
            [vec] => (None, *vec),
            _ => return None,
        },
        _ => match ir_args {
            [vec] => (None, *vec),
            _ => return None,
        },
    };

    let vec_ty = bx.ir_value_type(vec_val);
    let (_, lane, lane_count) = vec_ty.vec_info()?;
    let elem_ty = lane.scalar_type();
    let lanes = usize::from(lane_count);

    // Direct 1-instruction `wz-ir` horizontal reductions for native integer and F32/F64 vectors.
    if lane.is_int() {
        let native_op = match kind {
            VecReduceKind::Add => Some(Opcode::VecReduceAdd),
            VecReduceKind::And => Some(Opcode::VecReduceAnd),
            VecReduceKind::Or => Some(Opcode::VecReduceOr),
            VecReduceKind::Xor => Some(Opcode::VecReduceXor),
            VecReduceKind::SMin => Some(Opcode::VecReduceMin),
            VecReduceKind::SMax => Some(Opcode::VecReduceMax),
            VecReduceKind::UMin => Some(Opcode::VecReduceUMin),
            VecReduceKind::UMax => Some(Opcode::VecReduceUMax),
            _ => None,
        };
        if let Some(op) = native_op {
            let r = bx.emit_inst(op, elem_ty, &[vec_val.raw()], 0, InstFlags::NONE);
            let final_v = bx.coerce_ir_value(r, ret_ty);
            return Some(bx.ssa(final_v, ret_ty));
        }
        if kind == VecReduceKind::Mul {
            let mut acc = bx.emit_inst(
                Opcode::VecExtractLane,
                elem_ty,
                &[vec_val.raw()],
                0,
                InstFlags::NONE,
            );
            for i in 1..lanes {
                let x = bx.emit_inst(
                    Opcode::VecExtractLane,
                    elem_ty,
                    &[vec_val.raw()],
                    i as u16,
                    InstFlags::NONE,
                );
                acc = bx.emit_inst(Opcode::Mul, elem_ty, &[acc.raw(), x.raw()], 0, InstFlags::NONE);
            }
            let final_v = bx.coerce_ir_value(acc, ret_ty);
            return Some(bx.ssa(final_v, ret_ty));
        }
        return None;
    }

    // Floating-point reductions (`fmin`, `fmax`, `fminimum`, `fmaximum`, `fadd`, `fmul`).
    if !lane.is_float() {
        return None;
    }

    if lane != LaneType::F16 {
        let native_fp = match kind {
            VecReduceKind::FMin => Some(Opcode::VecReduceMin),
            VecReduceKind::FMax => Some(Opcode::VecReduceMax),
            _ => None,
        };
        if let Some(op) = native_fp {
            let r = bx.emit_inst(op, elem_ty, &[vec_val.raw()], 0, InstFlags::NONE);
            let final_v = bx.coerce_ir_value(r, ret_ty);
            return Some(bx.ssa(final_v, ret_ty));
        }
    }

    // Sequential lane fold (exact ordered IEEE-754 for `fadd`/`fmul`, and NaN-propagating
    // IEEE-754-2019 for `fminimum`/`fmaximum`, plus `f16` widened via `f32`).
    let work_ty = if elem_ty == TypeId::F16 {
        TypeId::F32
    } else {
        elem_ty
    };
    let work_ity = if work_ty == TypeId::F32 {
        TypeId::I32
    } else {
        TypeId::I64
    };
    let extract_work = |bx: &mut WzBuilder<'_, '_>, idx: usize| -> ValueId {
        let raw = bx.emit_inst(
            Opcode::VecExtractLane,
            elem_ty,
            &[vec_val.raw()],
            idx as u16,
            InstFlags::NONE,
        );
        if elem_ty == TypeId::F16 {
            bx.emit_inst(Opcode::FPExt, TypeId::F32, &[raw.raw()], 0, InstFlags::NONE)
        } else {
            raw
        }
    };

    let (mut acc, start_idx) = if let Some(init) = init_acc {
        let init_c = bx.coerce_ir_value(init, elem_ty);
        let init_w = if elem_ty == TypeId::F16 {
            bx.emit_inst(Opcode::FPExt, TypeId::F32, &[init_c.raw()], 0, InstFlags::NONE)
        } else {
            init_c
        };
        (init_w, 0usize)
    } else {
        (extract_work(bx, 0), 1usize)
    };

    for i in start_idx..lanes {
        let x = extract_work(bx, i);
        acc = match kind {
            VecReduceKind::FAdd => {
                bx.emit_inst(Opcode::FAdd, work_ty, &[acc.raw(), x.raw()], 0, InstFlags::NONE)
            }
            VecReduceKind::FMul => {
                bx.emit_inst(Opcode::FMul, work_ty, &[acc.raw(), x.raw()], 0, InstFlags::NONE)
            }
            VecReduceKind::FMin => {
                bx.emit_inst(Opcode::FMin, work_ty, &[acc.raw(), x.raw()], 0, InstFlags::NONE)
            }
            VecReduceKind::FMax => {
                bx.emit_inst(Opcode::FMax, work_ty, &[acc.raw(), x.raw()], 0, InstFlags::NONE)
            }
            VecReduceKind::FMinimum => emit_ieee_min_max(bx, acc, x, work_ty, work_ity, false),
            VecReduceKind::FMaximum => emit_ieee_min_max(bx, acc, x, work_ty, work_ity, true),
            _ => return None,
        };
    }

    let res_elem = if elem_ty == TypeId::F16 {
        bx.emit_inst(Opcode::FPTrunc, TypeId::F16, &[acc.raw()], 0, InstFlags::NONE)
    } else {
        acc
    };
    let final_v = bx.coerce_ir_value(res_elem, ret_ty);
    Some(bx.ssa(final_v, ret_ty))
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{CallingConv, InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder, TargetSpec, verify_module};

    #[test]
    fn parses_overflow_mem_and_vector_reduce_intrinsics_without_collisions() {
        assert_eq!(
            parse_overflow_intrinsic("llvm.sadd.with.overflow.i64"),
            Some(OverflowIntrinsic {
                op: Opcode::AddOverflow,
                signed: true,
            })
        );
        assert_eq!(
            parse_overflow_intrinsic("llvm.uadd.with.overflow.i32"),
            Some(OverflowIntrinsic {
                op: Opcode::AddOverflow,
                signed: false,
            })
        );
        assert_eq!(
            parse_overflow_intrinsic("llvm.ssub.with.overflow.i16"),
            Some(OverflowIntrinsic {
                op: Opcode::SubOverflow,
                signed: true,
            })
        );
        assert_eq!(
            parse_overflow_intrinsic("llvm.usub.with.overflow.i8"),
            Some(OverflowIntrinsic {
                op: Opcode::SubOverflow,
                signed: false,
            })
        );
        assert_eq!(
            parse_overflow_intrinsic("llvm.smul.with.overflow.i128"),
            Some(OverflowIntrinsic {
                op: Opcode::MulOverflow,
                signed: true,
            })
        );
        assert_eq!(
            parse_overflow_intrinsic("llvm.umul.with.overflow.i64"),
            Some(OverflowIntrinsic {
                op: Opcode::MulOverflow,
                signed: false,
            })
        );
        assert_eq!(parse_overflow_intrinsic("llvm.sadd.sat.i64"), None);

        assert_eq!(
            parse_mem_intrinsic("llvm.memcpy.p0.p0.i64"),
            Some(MemIntrinsic::Memcpy)
        );
        assert_eq!(
            parse_mem_intrinsic("llvm.memmove.p0.p0.i32"),
            Some(MemIntrinsic::Memmove)
        );
        assert_eq!(
            parse_mem_intrinsic("llvm.memset.p0.i64"),
            Some(MemIntrinsic::Memset)
        );
        assert_eq!(parse_mem_intrinsic("llvm.memcpy.inline.p0.p0.i64"), Some(MemIntrinsic::Memcpy));

        let reduce_cases = [
            ("llvm.vector.reduce.add.v4i32", VecReduceKind::Add),
            ("llvm.vector.reduce.mul.v4i32", VecReduceKind::Mul),
            ("llvm.vector.reduce.and.v16i8", VecReduceKind::And),
            ("llvm.vector.reduce.or.v8i16", VecReduceKind::Or),
            ("llvm.vector.reduce.xor.v2i64", VecReduceKind::Xor),
            ("llvm.vector.reduce.smin.v4i32", VecReduceKind::SMin),
            ("llvm.vector.reduce.smax.v4i32", VecReduceKind::SMax),
            ("llvm.vector.reduce.umin.v4i32", VecReduceKind::UMin),
            ("llvm.vector.reduce.umax.v4i32", VecReduceKind::UMax),
            ("llvm.vector.reduce.fmin.v4f32", VecReduceKind::FMin),
            ("llvm.vector.reduce.fmax.v4f32", VecReduceKind::FMax),
            ("llvm.vector.reduce.fminimum.v4f32", VecReduceKind::FMinimum),
            ("llvm.vector.reduce.fmaximum.v2f64", VecReduceKind::FMaximum),
            ("llvm.vector.reduce.fadd.v4f32", VecReduceKind::FAdd),
            ("llvm.vector.reduce.fmul.v2f64", VecReduceKind::FMul),
        ];
        for (name, exp) in reduce_cases {
            assert_eq!(parse_vec_reduce_intrinsic(name), Some(exp), "mismatch for {name}");
        }
        assert_eq!(parse_vec_reduce_intrinsic("llvm.vector.reduce.unknown.v4i32"), None);
    }

    #[test]
    fn vector_smin_sat_and_reduce_ir_verify_and_evaluate() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "vec_ext_check",
            vec![],
            vec![TypeId::I32, TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);

            let mut a_bytes = [0u8; 16];
            let mut b_bytes = [0u8; 16];
            for (i, (&av, &bv)) in [-5i32, 10, i32::MAX, -100]
                .iter()
                .zip([3i32, -2, 50, -200].iter())
                .enumerate()
            {
                a_bytes[4 * i..4 * i + 4].copy_from_slice(&av.to_le_bytes());
                b_bytes[4 * i..4 * i + 4].copy_from_slice(&bv.to_le_bytes());
            }
            let va = fb.const_vec(TypeId::V128_I32, &a_bytes);
            let vb = fb.const_vec(TypeId::V128_I32, &b_bytes);

            // smin(va, vb) = [-5, -2, 50, -200] -> reduce_add = -157
            let cmp = fb.icmp(ICmpPred::Slt, va, vb);
            let vmin = fb.vec_select(cmp, va, vb, false);
            let sum_min = fb.vec_reduce(Opcode::VecReduceAdd, vmin);

            // sadd_sat(va, vb) = [-2, 8, i32::MAX, -300] -> reduce_min = -300
            let vsat = fb.binop(Opcode::VecAddSatS, InstFlags::NONE, va, vb);
            let min_sat = fb.vec_reduce(Opcode::VecReduceMin, vsat);

            fb.ret(&[sum_min, min_sat]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).expect("vector ext IR must verify");

        let mut interp = Interpreter::new(&module, InterpConfig::default());
        let out = interp.run(fid, &[]).expect("interpreter must succeed");
        let InterpStatus::Returned(vals) = out.status else {
            panic!("expected Returned, got {:?}", out.status);
        };
        assert_eq!(vals[0], InterpValue::i32(-157));
        assert_eq!(vals[1], InterpValue::i32(-300));
    }
}
