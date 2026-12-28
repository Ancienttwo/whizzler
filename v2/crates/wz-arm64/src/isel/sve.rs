//! AArch64 SVE & SVE2 instruction-selection lowering helpers for [`Opcode::SveOp`]
//! and scalable `Load`/`Store`/`Select`/`Bitcast`/`Phi` instructions.
//!
//! # Coordinator Wiring Hooks
//! Once `vcode.rs`, `frame.rs`, `isel/mod.rs`, and `emit.rs` are ready, wire:
//! 1. `isel/mod.rs`: `mod sve;` and dispatch `Opcode::SveOp`, scalable `Load`/`Store`,
//!    scalable `Select`, and scalable `Bitcast` to the helpers in this module.
//! 2. `vcode.rs`: add `MKind::Sve(crate::isel::sve::SveVInst)` (and handle
//!    `RegClass::ScalableVec` / `RegClass::Predicate` in `MKind::Copy` / `Phi`).
//! 3. `frame.rs`: store `sve: crate::emit_sve::SveFrameLayout` computed via
//!    `SveFrameLayout::compute(alloc)` and force framed prologue when `!sve.is_empty()`.
//! 4. `emit.rs`: call `crate::emit_sve::emit_sve_op`, `SveFrameLayout::emit_prologue/epilogue`,
//!    `emit_sve_str/ldr_{z,p}_offset` for scalable `Edit::{Spill,Reload}`, and
//!    `emit_sve_move_{z,p}` for scalable `Edit::Move`.

use wz_ir::sve::{SVE_FLAG_LANE, SVE_FLAG_SCALAR, SveData, SveOpCode};
use wz_ir::{Function, Inst, TypeId, ValueId};
use wz_regalloc::{Constraint, Operand, RegClass, VReg};
use wz_target::Os;

use super::Lower;
use crate::CodegenError;
use crate::abi::type_parts;
use crate::emit_sve::{SveEmitRegs, ensure_sve_target_allowed};
use crate::enc::sve::{PRegSve, PredPattern, SveSize, ZReg};
use crate::enc::{A64Inst, Gpr, Size};
use crate::vcode::{MKind, OpList};

/// Machine-level SVE pseudo-instruction payload stored inside `MKind::Sve`.
///
/// The accompanying `VInst.ops` slice holds the allocated virtual registers in
/// canonical order: `[dst?, inputs...]`, where [`SveOperandRoles`] records which
/// logical slot (`zd`/`zn`/`zm`/`zk`/`pd`/`pg`/`pn`/`pm`/`xd`/`xn`/`xm`) each
/// operand occupies so emission maps allocated [`wz_regalloc::PReg`]s directly
/// into [`SveEmitRegs`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SveVInst {
    /// Canonical `wz-ir` SVE operation descriptor.
    pub data: SveData,
    /// Primary lane element size (`.b`, `.h`, `.s`, `.d`).
    pub size: SveSize,
    /// Secondary/memory lane element size (for extending loads/truncating stores).
    pub mem_size: SveSize,
    /// Whether scalar GPR operands use 64-bit (`x`) width.
    pub scalar_64: bool,
    /// Operand role tags matching `VInst.ops[i]`.
    pub roles: Vec<SveOpRole>,
}

/// Role of one operand in `VInst.ops` for [`SveVInst`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SveOpRole {
    Zd,
    Zn,
    Zm,
    Zk,
    Pd,
    Pg,
    Pn,
    Pm,
    Xd,
    Xn,
    Xm,
    /// Operand participates in regalloc (e.g. tied accumulator or extra tuple lane)
    /// without overwriting `Zn`/`Zm`/`Zk` slots during emission.
    Ignored,
}

/// Returns `true` if `op` is a 3-vector accumulator-destructive SVE/SVE2 operation
/// where the first vector input (`Zda`/`Zdn`) is read and overwritten as `Zd`.
#[inline]
const fn is_acc_z3_op(op: SveOpCode) -> bool {
    matches!(
        op,
        SveOpCode::Mla
            | SveOpCode::Mls
            | SveOpCode::Mad
            | SveOpCode::Msb
            | SveOpCode::Sdot
            | SveOpCode::Udot
            | SveOpCode::Usdot
            | SveOpCode::Sudot
            | SveOpCode::Smmla
            | SveOpCode::Ummla
            | SveOpCode::Usmmla
            | SveOpCode::Fmla
            | SveOpCode::Fmls
            | SveOpCode::Fnmla
            | SveOpCode::Fnmls
            | SveOpCode::Fmad
            | SveOpCode::Fmsb
            | SveOpCode::Fnmad
            | SveOpCode::Fnmsb
            | SveOpCode::Fcmla
            | SveOpCode::Fmmla
            | SveOpCode::Bfdot
            | SveOpCode::Bfmmla
            | SveOpCode::Bfmlalb
            | SveOpCode::Bfmlalt
            | SveOpCode::Adcl
            | SveOpCode::Sbcl
            | SveOpCode::Aba
            | SveOpCode::Abal
            | SveOpCode::Mlal
            | SveOpCode::Mlsl
            | SveOpCode::Sqdmlal
            | SveOpCode::Sqdmlalbt
            | SveOpCode::Sqdmlsl
            | SveOpCode::Sqdmlslbt
            | SveOpCode::Sqrdmlah
            | SveOpCode::Sqrdmlsh
            | SveOpCode::Cdot
            | SveOpCode::Cmla
            | SveOpCode::Sqrdcmlah
            | SveOpCode::Tbx
    )
}

/// Returns `true` if `op` is a 2-vector accumulator/inactive-passthrough operation
/// where the first vector input (`Zda`/`inactive`) is tied to `Zd` and the second is `Zn`.
#[inline]
const fn is_acc_z2_op(op: SveOpCode) -> bool {
    matches!(
        op,
        SveOpCode::Adalp
            | SveOpCode::Sra
            | SveOpCode::Sli
            | SveOpCode::Sri
            | SveOpCode::Fcvt
            | SveOpCode::Fcvtzs
            | SveOpCode::Fcvtzu
            | SveOpCode::Scvtf
            | SveOpCode::Ucvtf
            | SveOpCode::Fcvtlt
            | SveOpCode::Fcvtnt
            | SveOpCode::Fcvtx
            | SveOpCode::Fcvtxnt
            | SveOpCode::Abs
            | SveOpCode::Neg
            | SveOpCode::Not
            | SveOpCode::Cnot
            | SveOpCode::Cls
            | SveOpCode::Clz
            | SveOpCode::Cnt
            | SveOpCode::Rbit
            | SveOpCode::Sxtb
            | SveOpCode::Sxth
            | SveOpCode::Sxtw
            | SveOpCode::Uxtb
            | SveOpCode::Uxth
            | SveOpCode::Uxtw
            | SveOpCode::Fabs
            | SveOpCode::Fneg
            | SveOpCode::Fsqrt
            | SveOpCode::Frecpx
            | SveOpCode::Frinta
            | SveOpCode::Frinti
            | SveOpCode::Frintm
            | SveOpCode::Frintn
            | SveOpCode::Frintp
            | SveOpCode::Frintx
            | SveOpCode::Frintz
            | SveOpCode::Flogb
            | SveOpCode::Revb
            | SveOpCode::Revh
            | SveOpCode::Revw
            | SveOpCode::Sqabs
            | SveOpCode::Sqneg
            | SveOpCode::Urecpe
            | SveOpCode::Ursqrte
    )
}

/// Returns `true` if `op` is a 3-input destructive bitwise op (`bsl*`/`nbsl`/`eor3`/`bcax`).
#[inline]
const fn is_destructive_z3_bitwise(op: SveOpCode) -> bool {
    matches!(
        op,
        SveOpCode::Bsl
            | SveOpCode::Bsl1n
            | SveOpCode::Bsl2n
            | SveOpCode::Nbsl
            | SveOpCode::Eor3
            | SveOpCode::Bcax
    )
}

/// Returns `true` if `op` takes a scalar base + single vector offset register (`Zm`).
#[inline]
const fn is_scalar_base_vec_offset_op(op: SveOpCode) -> bool {
    matches!(
        op,
        SveOpCode::Ld1Gather
            | SveOpCode::Ld1GatherIndex
            | SveOpCode::Ld1GatherSxtw
            | SveOpCode::Ld1GatherSxtwIndex
            | SveOpCode::Ld1GatherUxtw
            | SveOpCode::Ld1GatherUxtwIndex
            | SveOpCode::Ldff1Gather
            | SveOpCode::Ldff1GatherIndex
            | SveOpCode::Ldff1GatherSxtw
            | SveOpCode::Ldff1GatherSxtwIndex
            | SveOpCode::Ldff1GatherUxtw
            | SveOpCode::Ldff1GatherUxtwIndex
            | SveOpCode::Ldnt1Gather
            | SveOpCode::Ldnt1GatherIndex
            | SveOpCode::Ldnt1GatherUxtw
            | SveOpCode::PrfGatherIndex
            | SveOpCode::PrfGatherSxtwIndex
            | SveOpCode::PrfGatherUxtwIndex
    )
}

#[inline]
const fn is_convert_op(op: SveOpCode) -> bool {
    matches!(
        op,
        SveOpCode::Fcvt | SveOpCode::Fcvtzs | SveOpCode::Fcvtzu | SveOpCode::Scvtf | SveOpCode::Ucvtf
    )
}

#[inline]
const fn is_z_bank_type(ty: TypeId) -> bool {
    ty.is_scalable_vec() || ty.is_vec() || ty.is_float()
}

#[inline]
const fn same_reg_class(a: TypeId, b: TypeId) -> bool {
    (a.is_scalable_vec() && b.is_scalable_vec())
        || (a.is_pred() && b.is_pred())
        || ((a.is_vec() || a.is_float()) && (b.is_vec() || b.is_float()))
        || (!a.is_scalable()
            && !b.is_scalable()
            && !a.is_vec()
            && !b.is_vec()
            && !a.is_float()
            && !b.is_float())
}

/// Returns the [`RegClass`] required for a scalable `wz-ir` [`TypeId`], if scalable.
#[inline]
pub const fn reg_class_for_scalable(ty: TypeId) -> Option<RegClass> {
    if ty.is_scalable_vec() {
        Some(RegClass::ScalableVec)
    } else if ty.is_pred() {
        Some(RegClass::Predicate)
    } else {
        None
    }
}

/// Returns `true` if `func` uses any scalable SVE types or [`wz_ir::Opcode::SveOp`],
/// indicating the backend should select [`crate::regs::arm64_sve_env`] instead of the
/// zero-alias `env_for_os`.
pub fn function_uses_sve(func: &Function) -> bool {
    if !func.aux_sve.is_empty() {
        return true;
    }
    func.sig.params.iter().any(|t| t.is_scalable())
        || func.sig.returns.iter().any(|t| t.is_scalable())
        || func.values.iter().any(|v| v.ty.is_scalable())
        || func.slots.iter().any(|s| s.scalable)
}

/// Builds a [`SveVInst`] and its [`Operand`] list for one `wz-ir` [`wz_ir::Opcode::SveOp`].
///
/// `dst` is `Some((vreg, ty))` when the instruction produces a non-void result;
/// `args` are `(vreg, ty)` pairs for each SSA operand in IR order.
pub fn build_sve_vinst(
    os: Os,
    data: &SveData,
    dst: Option<(VReg, TypeId)>,
    args: &[(VReg, TypeId)],
) -> Result<(SveVInst, Vec<Operand>), CodegenError> {
    ensure_sve_target_allowed(os)?;
    let op = data
        .opcode()
        .ok_or_else(|| CodegenError::unsupported(&format!("unknown SveOpCode {}", data.op)))?;

    let primary_vec_ty = dst
        .filter(|&(_, ty)| ty.is_scalable_vec())
        .map(|(_, ty)| ty)
        .or_else(|| args.iter().find(|&&(_, ty)| ty.is_scalable_vec()).map(|&(_, ty)| ty));
    let permutes_predicates = matches!(
        op,
        SveOpCode::PZip1 | SveOpCode::PZip2 | SveOpCode::PUzp1 | SveOpCode::PUzp2
            | SveOpCode::PTrn1 | SveOpCode::PTrn2
    );
    // CNTP always returns i64. Its lane spacing comes from the input
    // predicate. Permutations on svbool_t instead carry spacing in imm.
    let predicate_size = || args.iter().find(|(_, ty)| ty.is_pred())
        .and_then(|&(_, ty)| SveSize::from_type(ty));
    let size = if op == SveOpCode::Cntp {
        predicate_size().ok_or_else(|| CodegenError::new("cntp needs predicate operands".into()))?
    } else if (permutes_predicates || op == SveOpCode::PRev) && data.imm != 0 {
        match data.imm {
            1 => SveSize::H,
            2 => SveSize::S,
            3 => SveSize::D,
            _ => return Err(CodegenError::new("invalid predicate element size".into())),
        }
    } else {
        primary_vec_ty.and_then(SveSize::from_type)
            .or_else(|| dst.and_then(|(_, ty)| SveSize::from_type(ty)))
            .or_else(predicate_size)
            .unwrap_or(SveSize::S)
    };
    let mem_size = if is_convert_op(op) {
        args.iter()
            .rev()
            .find(|&&(_, ty)| ty.is_scalable_vec())
            .and_then(|&(_, ty)| SveSize::from_type(ty))
            .unwrap_or(size)
    } else {
        primary_vec_ty
            .and_then(|ty| ty.scalable_info().and_then(|(elem, _)| SveSize::from_type(elem)))
            .unwrap_or(size)
    };
    let scalar_64 = args
        .iter()
        .find_map(|&(_, ty)| match ty {
            TypeId::I64 | TypeId::PTR => Some(true),
            TypeId::I32 => Some(false),
            _ => None,
        })
        .unwrap_or(true);

    let mut data_out = data.clone();
    // LLVM vector-base + scalar-byte-offset intrinsics take an SSA offset,
    // including negative and non-element-aligned values. Commute the sum:
    // [Xoffset, Zbases.d] or [Xoffset, Zbases.s, uxtw]. Keep the immediate
    // vector-base form for WZIR operations without a scalar operand.
    let op = if args.iter().any(|&(_, ty)| ty == TypeId::I64) {
        match (op, size) {
            (SveOpCode::Ld1GatherScalarOffset, SveSize::S) => SveOpCode::Ld1GatherUxtw,
            (SveOpCode::Ld1GatherScalarOffset, SveSize::D) => SveOpCode::Ld1Gather,
            (SveOpCode::Ldff1GatherScalarOffset, SveSize::S) => SveOpCode::Ldff1GatherUxtw,
            (SveOpCode::Ldff1GatherScalarOffset, SveSize::D) => SveOpCode::Ldff1Gather,
            (SveOpCode::St1ScatterScalarOffset, SveSize::S) => SveOpCode::St1ScatterUxtw,
            (SveOpCode::St1ScatterScalarOffset, SveSize::D) => SveOpCode::St1Scatter,
            _ => op,
        }
    } else {
        op
    };
    data_out.op = op as u16;
    // Auto-refine `SVE_FLAG_SCALAR` for `Insr`/`Lasta`/`Lastb`/`Clasta`/`Clastb` based on
    // whether the scalar operand/result is GPR integer vs FP/vector.
    if op == SveOpCode::Insr && args.iter().any(|&(_, ty)| !is_z_bank_type(ty) && !ty.is_pred()) {
        data_out.flags |= SVE_FLAG_SCALAR;
    } else if matches!(op, SveOpCode::Lasta | SveOpCode::Lastb)
        && let Some((_, dty)) = dst
        && !is_z_bank_type(dty)
        && !dty.is_pred()
    {
        data_out.flags |= SVE_FLAG_SCALAR;
    }

    let z_arg_count = args.iter().filter(|&&(_, ty)| is_z_bank_type(ty)).count();
    let tie_first_z_as_zda = dst.is_some()
        && ((is_acc_z3_op(op) && z_arg_count >= 3)
            || (is_acc_z2_op(op) && z_arg_count >= 2)
            || (op == SveOpCode::Fadda && z_arg_count >= 2));
    let tie_first_z_as_zn = dst.is_some() && is_destructive_z3_bitwise(op) && z_arg_count >= 3;
    let is_lane_indexed = (data_out.flags & SVE_FLAG_LANE) != 0 && op != SveOpCode::DupqLane;

    let mut ops = Vec::with_capacity(args.len() + usize::from(dst.is_some()));
    let mut roles = Vec::with_capacity(args.len() + usize::from(dst.is_some()));

    if let Some((dv, dty)) = dst {
        let role = if dty.is_scalable_vec() {
            SveOpRole::Zd
        } else if dty.is_pred() {
            SveOpRole::Pd
        } else if dty.is_float() {
            // Scalar FP reductions (`faddv`, `fadda`, `lasta_v`) land in low bits of Z/V reg.
            SveOpRole::Zd
        } else {
            SveOpRole::Xd
        };
        ops.push(Operand::Def(dv, Constraint::AnyReg));
        roles.push(role);
    }

    let mut tied_use_idx: Option<usize> = None;
    let mut z_seen = 0u8;
    let mut z_idx = 0u8;
    let mut p_idx = 0u8;
    let mut g_idx = 0u8;

    for &(av, aty) in args {
        let cur_op_idx = ops.len();
        if is_z_bank_type(aty) {
            let z_pos = z_seen;
            z_seen = z_seen.saturating_add(1);
            if z_pos == 0 && tie_first_z_as_zda {
                if let Some((_, dty)) = dst
                    && same_reg_class(dty, aty)
                {
                    tied_use_idx = Some(cur_op_idx);
                }
                ops.push(Operand::Use(av, Constraint::AnyReg));
                roles.push(SveOpRole::Ignored);
                continue;
            }
            if z_pos == 0
                && tie_first_z_as_zn
                && let Some((_, dty)) = dst
                && same_reg_class(dty, aty)
            {
                tied_use_idx = Some(cur_op_idx);
            }
            let role = if op == SveOpCode::Fadda
                || is_scalar_base_vec_offset_op(op)
                || (matches!(op, SveOpCode::Clasta | SveOpCode::Clastb)
                    && (data_out.flags & SVE_FLAG_SCALAR) != 0)
            {
                SveOpRole::Zm
            } else {
                match z_idx {
                    0 => SveOpRole::Zn,
                    1 => SveOpRole::Zm,
                    _ => SveOpRole::Zk,
                }
            };
            z_idx = z_idx.saturating_add(1);
            // Indexed-lane `Zm` operands encode in 3-bit (`z0..=z7`) or 4-bit (`z0..=z15`)
            // fields; pin `Zm` to caller-saved `z7` so it is always in range.
            let constraint = if is_lane_indexed && role == SveOpRole::Zm {
                Constraint::Fixed(crate::regs::pz(7))
            } else {
                Constraint::AnyReg
            };
            ops.push(Operand::Use(av, constraint));
            roles.push(role);
        } else if aty.is_pred() {
            let role = match p_idx {
                0 if permutes_predicates => SveOpRole::Pn,
                1 if permutes_predicates => SveOpRole::Pm,
                0 => {
                    if matches!(
                        op,
                        SveOpCode::Wrffr
                            | SveOpCode::Punpklo
                            | SveOpCode::Punpkhi
                            | SveOpCode::PRev
                            | SveOpCode::ConvertFromSvbool
                            | SveOpCode::ConvertToSvbool
                    ) {
                        SveOpRole::Pn
                    } else {
                        SveOpRole::Pg
                    }
                }
                1 => SveOpRole::Pn,
                _ => SveOpRole::Pm,
            };
            p_idx = p_idx.saturating_add(1);
            if let Some((_, dty)) = dst
                && dty.is_pred()
                && ((matches!(op, SveOpCode::Pfirst | SveOpCode::Pnext) && role == SveOpRole::Pn)
                    || (op == SveOpCode::Brkn && role == SveOpRole::Pm))
            {
                tied_use_idx = Some(cur_op_idx);
            }
            // Governing predicates (`Pg`) use a 3-bit encoding (`p0..=p7`) on A64 SVE,
            // so pin `Pg` to `p0` (caller-saved) to stay strictly in-range under pressure.
            let constraint = if role == SveOpRole::Pg
                && !matches!(op, SveOpCode::Sel | SveOpCode::Pfirst | SveOpCode::Pnext | SveOpCode::Brkn)
            {
                Constraint::Fixed(crate::regs::pp(0))
            } else {
                Constraint::AnyReg
            };
            ops.push(Operand::Use(av, constraint));
            roles.push(role);
        } else {
            let role = if g_idx == 0 { SveOpRole::Xn } else { SveOpRole::Xm };
            g_idx = g_idx.saturating_add(1);
            if role == SveOpRole::Xn
                && (data_out.flags & SVE_FLAG_SCALAR) != 0
                && matches!(
                    op,
                    SveOpCode::Sqinc
                        | SveOpCode::Sqdec
                        | SveOpCode::Uqinc
                        | SveOpCode::Uqdec
                        | SveOpCode::Sqincp
                        | SveOpCode::Sqdecp
                        | SveOpCode::Uqincp
                        | SveOpCode::Uqdecp
                        | SveOpCode::Clasta
                        | SveOpCode::Clastb
                )
                && let Some((_, dty)) = dst
                && same_reg_class(dty, aty)
            {
                tied_use_idx = Some(cur_op_idx);
            }
            ops.push(Operand::Use(av, Constraint::AnyReg));
            roles.push(role);
        }
    }

    if let Some(u_idx) = tied_use_idx
        && let Some(Operand::Def(dv, c)) = ops.first_mut()
    {
        let _ = dv;
        *c = Constraint::Tied(u_idx);
    }

    Ok((
        SveVInst {
            data: data_out,
            size,
            mem_size,
            scalar_64,
            roles,
        },
        ops,
    ))
}

/// Builds a [`SveVInst`] for a scalable `Load(ptr)` (`ld1{b,h,w,d}` under all-true predicate
/// or unpredicated `ldr zt, [xn]` via `SveOpCode::Ld1`).
pub fn build_scalable_load(
    os: Os,
    dst: VReg,
    dst_ty: TypeId,
    pg_all_true: VReg,
    ptr: VReg,
) -> Result<(SveVInst, Vec<Operand>), CodegenError> {
    let data = SveData::from_op(SveOpCode::Ld1, wz_ir::PRED_ZEROING, 0, 0);
    build_sve_vinst(
        os,
        &data,
        Some((dst, dst_ty)),
        &[(pg_all_true, TypeId::NXV16_I1), (ptr, TypeId::PTR)],
    )
}

/// Builds a [`SveVInst`] for a scalable `Store(val, ptr)` (`st1{b,h,w,d}` under all-true predicate).
pub fn build_scalable_store(
    os: Os,
    val: VReg,
    val_ty: TypeId,
    pg_all_true: VReg,
    ptr: VReg,
) -> Result<(SveVInst, Vec<Operand>), CodegenError> {
    let data = SveData::from_op(SveOpCode::St1, wz_ir::PRED_NONE, 0, 0);
    build_sve_vinst(
        os,
        &data,
        None,
        &[
            (val, val_ty),
            (pg_all_true, TypeId::NXV16_I1),
            (ptr, TypeId::PTR),
        ],
    )
}

/// Builds a [`SveVInst`] for a scalable `Select(pred, a, b)` -> `sel zd.<T>, pg, zn.<T>, zm.<T>`.
pub fn build_scalable_select(
    os: Os,
    dst: VReg,
    ty: TypeId,
    pred: VReg,
    pred_ty: TypeId,
    a: VReg,
    b: VReg,
) -> Result<(SveVInst, Vec<Operand>), CodegenError> {
    let data = SveData::from_op(SveOpCode::Sel, wz_ir::PRED_NONE, 0, 0);
    build_sve_vinst(os, &data, Some((dst, ty)), &[(pred, pred_ty), (a, ty), (b, ty)])
}

/// Resolves allocated physical registers from `alloc_pregs` into [`SveEmitRegs`]
/// ready to pass directly to [`crate::emit_sve::emit_sve_op`].
pub fn resolve_sve_emit_regs(
    inst: &SveVInst,
    alloc_pregs: &[wz_regalloc::PReg],
) -> SveEmitRegs {
    let mut r = SveEmitRegs {
        size: inst.size,
        mem_size: inst.mem_size,
        scalar_64: inst.scalar_64,
        ..SveEmitRegs::default()
    };
    for (&role, &preg) in inst.roles.iter().zip(alloc_pregs.iter()) {
        match role {
            SveOpRole::Zd => r.zd = to_zreg(preg),
            SveOpRole::Zn => r.zn = to_zreg(preg),
            SveOpRole::Zm => r.zm = to_zreg(preg),
            SveOpRole::Zk => r.zk = to_zreg(preg),
            SveOpRole::Pd => r.pd = to_preg(preg),
            SveOpRole::Pg => r.pg = to_preg(preg),
            SveOpRole::Pn => r.pn = to_preg(preg),
            SveOpRole::Pm => r.pm = to_preg(preg),
            SveOpRole::Xd => r.xd = crate::regs::gpr(preg),
            SveOpRole::Xn => r.xn = crate::regs::gpr(preg),
            SveOpRole::Xm => r.xm = crate::regs::gpr(preg),
            SveOpRole::Ignored => {}
        }
    }
    let _ = (SVE_FLAG_SCALAR, Gpr::new(0));
    r
}

#[inline]
fn to_zreg(p: wz_regalloc::PReg) -> ZReg {
    if crate::regs::is_sve_z(p) {
        crate::regs::zreg(p)
    } else if crate::regs::is_vec(p) {
        ZReg::new(p.0 - crate::regs::VEC_BASE)
    } else {
        ZReg::new(0)
    }
}

#[inline]
fn to_preg(p: wz_regalloc::PReg) -> PRegSve {
    if crate::regs::is_sve_p(p) {
        crate::regs::preg(p)
    } else {
        PRegSve::new(0)
    }
}

/// Helper signature reference for IR-level inspection of a `SveOp` instruction.
pub fn extract_sve_data<'a>(func: &'a Function, inst: &Inst) -> Option<&'a SveData> {
    func.aux_sve.get(inst.aux as usize)
}

/// Helper to read operand `ValueId`s from an IR `Inst`.
pub fn sve_operand_values(func: &Function, inst: &Inst) -> Vec<(ValueId, TypeId)> {
    func.inst_raw_operands(inst)
        .iter()
        .map(|&raw| {
            let vid = ValueId::new(raw);
            let ty = func.value_type(vid).unwrap_or(TypeId::INVALID);
            (vid, ty)
        })
        .collect()
}

impl Lower<'_> {
    fn emit_sve_vinst(&mut self, sve_inst: SveVInst, ops: Vec<Operand>) {
        let mut o = OpList::default();
        for op in ops {
            o.push_unbounded(op);
        }
        self.emit(MKind::Sve(Box::new(sve_inst)), o);
    }

    /// Emits `ptrue pd.<elem>, all` and returns its predicate `VReg`.
    fn emit_sve_ptrue_all(&mut self, ty: TypeId) -> Result<VReg, CodegenError> {
        let os = self.mi.m.target.os;
        let pred_ty = match SveSize::from_type(ty).unwrap_or(SveSize::B) {
            SveSize::B => TypeId::NXV16_I1,
            SveSize::H => TypeId::NXV8_I1,
            SveSize::S => TypeId::NXV4_I1,
            SveSize::D => TypeId::NXV2_I1,
        };
        let pg = self.vc.new_vreg(RegClass::Predicate);
        let data = SveData::from_op(SveOpCode::Ptrue, wz_ir::PRED_NONE, 0, PredPattern::All as i32);
        let (sve_inst, ops) = build_sve_vinst(os, &data, Some((pg, pred_ty)), &[])?;
        self.emit_sve_vinst(sve_inst, ops);
        Ok(pg)
    }

    /// Emits a coalescable SVE register-to-register move (`Z` or `P` bank).
    pub(crate) fn emit_sve_move(&mut self, dst: VReg, src: VReg, class: RegClass) {
        let (op, d_role, s_role) = if class == RegClass::ScalableVec {
            (SveOpCode::TupleGet, SveOpRole::Zd, SveOpRole::Zn)
        } else {
            (SveOpCode::ConvertToSvbool, SveOpRole::Pd, SveOpRole::Pn)
        };
        let sve_inst = SveVInst {
            data: SveData::from_op(op, wz_ir::PRED_NONE, 0, 0),
            size: SveSize::D,
            mem_size: SveSize::D,
            scalar_64: true,
            roles: vec![d_role, s_role],
        };
        let mut o = OpList::default();
        o.push_unbounded(Operand::Def(dst, Constraint::AnyReg));
        o.push_unbounded(Operand::Use(src, Constraint::AnyReg));
        self.emit(MKind::Sve(Box::new(sve_inst)), o);
        self.vc.insts.last_mut().unwrap().set_move(dst, src);
    }

    /// Materializes a zeroed scalable vector (`dup zd.d, xzr`) or all-false predicate (`pfalse`).
    pub(crate) fn emit_sve_zero(&mut self, class: RegClass) -> VReg {
        let dst = self.vc.new_vreg(class);
        if class == RegClass::Predicate {
            let sve_inst = SveVInst {
                data: SveData::from_op(SveOpCode::Pfalse, wz_ir::PRED_NONE, 0, 0),
                size: SveSize::B,
                mem_size: SveSize::B,
                scalar_64: true,
                roles: vec![SveOpRole::Pd],
            };
            let mut o = OpList::default();
            o.push_unbounded(Operand::Def(dst, Constraint::AnyReg));
            self.emit(MKind::Sve(Box::new(sve_inst)), o);
        } else {
            let zero_g = self.iconst(0);
            let sve_inst = SveVInst {
                data: SveData::from_op(SveOpCode::DupX, wz_ir::PRED_NONE, 0, 0),
                size: SveSize::D,
                mem_size: SveSize::D,
                scalar_64: true,
                roles: vec![SveOpRole::Zd, SveOpRole::Xn],
            };
            let mut o = OpList::default();
            o.push_unbounded(Operand::Def(dst, Constraint::AnyReg));
            o.push_unbounded(Operand::Use(zero_g, Constraint::AnyReg));
            self.emit(MKind::Sve(Box::new(sve_inst)), o);
        }
        dst
    }

    /// Lowers `Opcode::SveOp` (including multi-vector tuples `TupleCreate{2,3,4}` /
    /// `TupleGet` / `TupleSet` and interleaved structure loads/stores `Ld2..4` / `St2..4`).
    pub(crate) fn lower_sve_op(&mut self, inst: &Inst) -> Result<(), CodegenError> {
        let os = self.mi.m.target.os;
        let data = extract_sve_data(self.f, inst)
            .cloned()
            .ok_or_else(|| CodegenError::new("wz-arm64: invalid SveOp aux index".into()))?;
        let op = data
            .opcode()
            .ok_or_else(|| CodegenError::unsupported(&format!("unknown SveOpCode {}", data.op)))?;
        let raw_args = sve_operand_values(self.f, inst);

        // Multi-vector tuple pseudo-ops: zero machine instructions needed.
        match op {
            SveOpCode::TupleCreate2 | SveOpCode::TupleCreate3 | SveOpCode::TupleCreate4 => {
                ensure_sve_target_allowed(os)?;
                let mut parts = Vec::with_capacity(raw_args.len());
                for (vid, _) in raw_args {
                    parts.push(self.reg(vid)?);
                }
                if inst.result.is_valid() {
                    self.set(inst.result, parts);
                }
                return Ok(());
            }
            SveOpCode::TupleGet => {
                ensure_sve_target_allowed(os)?;
                let parts = self.regs(raw_args[0].0)?;
                let idx = (data.imm as usize).min(parts.len().saturating_sub(1));
                if inst.result.is_valid() {
                    self.set1(inst.result, parts[idx]);
                }
                return Ok(());
            }
            SveOpCode::TupleSet => {
                ensure_sve_target_allowed(os)?;
                let mut parts = self.regs(raw_args[0].0)?;
                let elem = self.reg(raw_args[1].0)?;
                let idx = data.imm as usize;
                if idx < parts.len() {
                    parts[idx] = elem;
                }
                if inst.result.is_valid() {
                    self.set(inst.result, parts);
                }
                return Ok(());
            }
            SveOpCode::Ld2 | SveOpCode::Ld3 | SveOpCode::Ld4 => {
                return self.lower_sve_ld_struct(op, &data, inst, &raw_args);
            }
            SveOpCode::St2 | SveOpCode::St3 | SveOpCode::St4 => {
                return self.lower_sve_st_struct(op, &data, &raw_args);
            }
            _ => {}
        }

        let mut args = Vec::with_capacity(raw_args.len());
        for (vid, ty) in raw_args {
            let v = self.reg(vid)?;
            args.push((v, ty));
        }
        let dst = if inst.result.is_valid() {
            let rty = self.ty(inst.result);
            let dv = if let Some(cls) = reg_class_for_scalable(rty) {
                self.vc.new_vreg(cls)
            } else {
                let parts = type_parts(rty)?;
                if parts.len() != 1 {
                    return Err(CodegenError::unsupported(&format!(
                        "multi-part SveOp result type {rty}"
                    )));
                }
                self.new_part(parts[0])
            };
            Some((dv, rty))
        } else {
            None
        };
        let (sve_inst, ops) = build_sve_vinst(os, &data, dst, &args)?;
        self.emit_sve_vinst(sve_inst, ops);
        if let Some((dv, _)) = dst {
            self.set1(inst.result, dv);
        }
        Ok(())
    }

    /// Lowers `Ld2`/`Ld3`/`Ld4` into contiguous caller-saved tuple registers `z24..z(24+k-1)`
    /// and binds the resulting multi-part value directly.
    fn lower_sve_ld_struct(
        &mut self,
        op: SveOpCode,
        data: &SveData,
        inst: &Inst,
        raw_args: &[(ValueId, TypeId)],
    ) -> Result<(), CodegenError> {
        let os = self.mi.m.target.os;
        ensure_sve_target_allowed(os)?;
        let count: usize = match op {
            SveOpCode::Ld2 => 2,
            SveOpCode::Ld3 => 3,
            SveOpCode::Ld4 => 4,
            _ => unreachable!(),
        };
        let rty = self.ty(inst.result);
        let elem_ty = rty
            .pair_elements()
            .map(|(a, _)| a)
            .or_else(|| rty.multi_elements().map(|(e, _)| e))
            .unwrap_or(rty);
        let size = SveSize::from_type(elem_ty).unwrap_or(SveSize::S);
        let mut dst_vregs = Vec::with_capacity(count);
        let mut ops = Vec::with_capacity(count + raw_args.len());
        let mut roles = Vec::with_capacity(count + raw_args.len());
        for i in 0..count {
            let dv = self.vc.new_vreg(RegClass::ScalableVec);
            dst_vregs.push(dv);
            ops.push(Operand::Def(dv, Constraint::Fixed(crate::regs::pz(24 + i as u8))));
            roles.push(if i == 0 { SveOpRole::Zd } else { SveOpRole::Ignored });
        }
        for &(vid, ty) in raw_args {
            let v = self.reg(vid)?;
            if ty.is_pred() {
                ops.push(Operand::Use(v, Constraint::Fixed(crate::regs::pp(0))));
                roles.push(SveOpRole::Pg);
            } else {
                ops.push(Operand::Use(v, Constraint::AnyReg));
                roles.push(SveOpRole::Xn);
            }
        }
        let sve_inst = SveVInst {
            data: data.clone(),
            size,
            mem_size: size,
            scalar_64: true,
            roles,
        };
        self.emit_sve_vinst(sve_inst, ops);
        if inst.result.is_valid() {
            self.set(inst.result, dst_vregs);
        }
        Ok(())
    }

    /// Lowers `St2`/`St3`/`St4` from either `k` separate vector operands or a multi-part
    /// tuple operand into contiguous caller-saved registers `z24..z(24+k-1)`.
    fn lower_sve_st_struct(
        &mut self,
        op: SveOpCode,
        data: &SveData,
        raw_args: &[(ValueId, TypeId)],
    ) -> Result<(), CodegenError> {
        let os = self.mi.m.target.os;
        ensure_sve_target_allowed(os)?;
        let expected: usize = match op {
            SveOpCode::St2 => 2,
            SveOpCode::St3 => 3,
            SveOpCode::St4 => 4,
            _ => unreachable!(),
        };
        let mut vec_vregs = Vec::with_capacity(expected);
        let mut elem_ty = TypeId::NXV4_I32;
        let mut pg_v = None;
        let mut ptr_v = None;
        for &(vid, ty) in raw_args {
            if ty.is_pred() {
                pg_v = Some(self.reg(vid)?);
            } else if ty.is_scalable_vec() {
                elem_ty = ty;
                vec_vregs.push(self.reg(vid)?);
            } else if let Some((a, _)) = ty.pair_elements() {
                elem_ty = a;
                vec_vregs.extend(self.regs(vid)?);
            } else if let Some((e, _)) = ty.multi_elements() {
                elem_ty = e;
                vec_vregs.extend(self.regs(vid)?);
            } else {
                ptr_v = Some(self.reg(vid)?);
            }
        }
        if vec_vregs.len() < expected {
            return Err(CodegenError::new(format!(
                "wz-arm64: {op:?} expected {expected} vector lanes, got {}",
                vec_vregs.len()
            )));
        }
        let size = SveSize::from_type(elem_ty).unwrap_or(SveSize::S);
        let mut ops = Vec::with_capacity(expected + 2);
        let mut roles = Vec::with_capacity(expected + 2);
        for (i, &dv) in vec_vregs.iter().take(expected).enumerate() {
            ops.push(Operand::Use(dv, Constraint::Fixed(crate::regs::pz(24 + i as u8))));
            roles.push(if i == 0 { SveOpRole::Zn } else { SveOpRole::Ignored });
        }
        if let Some(pg) = pg_v {
            ops.push(Operand::Use(pg, Constraint::Fixed(crate::regs::pp(0))));
            roles.push(SveOpRole::Pg);
        }
        if let Some(ptr) = ptr_v {
            ops.push(Operand::Use(ptr, Constraint::AnyReg));
            roles.push(SveOpRole::Xn);
        }
        let sve_inst = SveVInst {
            data: data.clone(),
            size,
            mem_size: size,
            scalar_64: true,
            roles,
        };
        self.emit_sve_vinst(sve_inst, ops);
        Ok(())
    }

    /// Lowers a scalable `Opcode::Load(ptr)` into `ptrue` + `ld1{b,h,w,d}`.
    pub(crate) fn lower_scalable_load(
        &mut self,
        ptr: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let os = self.mi.m.target.os;
        let ty = self.ty(res);
        if !ty.is_scalable_vec() {
            return Err(CodegenError::unsupported(&format!("scalable load of type {ty}")));
        }
        let ptr_v = self.reg(ptr)?;
        let pg = self.emit_sve_ptrue_all(ty)?;
        let dst = self.vc.new_vreg(RegClass::ScalableVec);
        let (sve_inst, ops) = build_scalable_load(os, dst, ty, pg, ptr_v)?;
        self.emit_sve_vinst(sve_inst, ops);
        self.set1(res, dst);
        Ok(())
    }

    /// Lowers a scalable `Opcode::Store(ptr, val)` into `ptrue` + `st1{b,h,w,d}`.
    pub(crate) fn lower_scalable_store(
        &mut self,
        ptr: ValueId,
        val: ValueId,
    ) -> Result<(), CodegenError> {
        let os = self.mi.m.target.os;
        let ty = self.ty(val);
        if !ty.is_scalable_vec() {
            return Err(CodegenError::unsupported(&format!("scalable store of type {ty}")));
        }
        let ptr_v = self.reg(ptr)?;
        let val_v = self.reg(val)?;
        let pg = self.emit_sve_ptrue_all(ty)?;
        let (sve_inst, ops) = build_scalable_store(os, val_v, ty, pg, ptr_v)?;
        self.emit_sve_vinst(sve_inst, ops);
        Ok(())
    }

    /// Lowers a scalable `Opcode::Select(c, t, f)`.
    pub(crate) fn lower_scalable_select(
        &mut self,
        c: ValueId,
        t: ValueId,
        f: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let os = self.mi.m.target.os;
        let ty = self.ty(res);
        if !ty.is_scalable_vec() {
            return Err(CodegenError::unsupported(&format!("scalable select of type {ty}")));
        }
        let a_v = self.reg(t)?;
        let b_v = self.reg(f)?;
        let c_ty = self.ty(c);
        let (pred_v, pred_ty) = if c_ty.is_pred() {
            (self.reg(c)?, c_ty)
        } else {
            // Scalar `i1` condition -> broadcast to all-true / all-false predicate via
            // `neg x_mask, x_cond; whilelo pg.b, xzr, x_mask`.
            let cv = self.reg(c)?;
            let mask = self.new_g();
            self.real(|o| A64Inst::neg(Size::X, o.dg(mask), o.ug(cv)));
            let zero = self.iconst(0);
            let pg = self.vc.new_vreg(RegClass::Predicate);
            let wl = SveData::from_op(SveOpCode::Whilelo, wz_ir::PRED_NONE, 0, 0);
            let (wl_inst, wl_ops) = build_sve_vinst(
                os,
                &wl,
                Some((pg, TypeId::NXV16_I1)),
                &[(zero, TypeId::I64), (mask, TypeId::I64)],
            )?;
            self.emit_sve_vinst(wl_inst, wl_ops);
            (pg, TypeId::NXV16_I1)
        };
        let dst = self.vc.new_vreg(RegClass::ScalableVec);
        let (sve_inst, ops) = build_scalable_select(os, dst, ty, pred_v, pred_ty, a_v, b_v)?;
        self.emit_sve_vinst(sve_inst, ops);
        self.set1(res, dst);
        Ok(())
    }

    /// Lowers scalable `Opcode::Bitcast` between same-bank scalable types.
    pub(crate) fn lower_scalable_bitcast(
        &mut self,
        a: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let st = self.ty(a);
        let dt = self.ty(res);
        if (st.is_scalable_vec() && dt.is_scalable_vec()) || (st.is_pred() && dt.is_pred()) {
            return self.alias(res, a);
        }
        Err(CodegenError::unsupported(&format!(
            "scalable bitcast from {st} to {dt}"
        )))
    }
}
