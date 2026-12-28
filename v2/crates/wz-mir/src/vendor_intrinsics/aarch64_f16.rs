//! AArch64 FP16 (`f16`, `v4f16`, `v8f16`) rounding intrinsic lowering for
//! `llvm.nearbyint.{f16,v4f16,v8f16}`, `llvm.roundeven.{f16,v4f16,v8f16}`,
//! `llvm.rint.{f16,v4f16,v8f16}`, and `llvm.aarch64.neon.frint*.{f16,v4f16,v8f16}`.
//!
//! Emits native single-instruction ARM64 FP16 `frinti`/`frintn`/`frint*`
//! when `FEAT_FP16` is enabled on AArch64, and exact `f16 -> f32 -> round -> f16`
//! widening fallback everywhere else (zero double-rounding since every `f16`
//! integer has `<= 11` significand bits).

use rustc_codegen_ssa::mir::operand::OperandRef;
use wz_ir::{AsmOperandKind, InstFlags, Opcode, TypeId, ValueId};
use wz_target::{Arch, CpuFeatures};

use crate::builder::WzBuilder;
use crate::repr::{WzType, WzValue};
use crate::simd::{SimdShape, pack_vec_lanes_for_ret, read_simd_val, unpack_lanes};

use super::{emit_fixed_asm, pure_opts, read_asm_val, wrap_asm_ret};

/// Parsed FP16 rounding intrinsic specification.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct F16RoundSpec {
    /// ARM64 hardware mnemonic (`frintn`, `frinti`, `frintx`, `frinta`, `frintm`, `frintp`, `frintz`).
    pub mnem: &'static str,
    /// Inline-asm template (`"{mnem} h0, h1"`, `"{mnem} v0.4h, v1.4h"`, `"{mnem} v0.8h, v1.8h"`).
    pub shape: F16Shape,
    /// Fallback `f32` rounding operation when native ARM64 FP16 isn't used.
    pub fallback: F16RoundKind,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum F16Shape {
    Scalar,
    V4F16,
    V8F16,
}

impl F16Shape {
    pub(crate) const fn asm_ty(self) -> TypeId {
        match self {
            Self::Scalar => TypeId::F16,
            Self::V4F16 => TypeId::I64,
            Self::V8F16 => TypeId::V128_I16,
        }
    }

    pub(crate) fn asm_template(self, mnem: &str) -> String {
        match self {
            Self::Scalar => format!("{mnem} h0, h1"),
            Self::V4F16 => format!("{mnem} v0.4h, v1.4h"),
            Self::V8F16 => format!("{mnem} v0.8h, v1.8h"),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum F16RoundKind {
    /// Round ties to even (`frintn`/`frinti`/`frintx` / `rintf`).
    NearestEven,
    /// Round ties away from zero (`frinta` / `Opcode::FRound`).
    NearestAway,
    /// Floor (`frintm` / `Opcode::FFloor`).
    Floor,
    /// Ceil (`frintp` / `Opcode::FCeil`).
    Ceil,
    /// Trunc (`frintz` / `Opcode::FTrunc`).
    Trunc,
}

/// Recognizes the 6 stdarch AArch64 `f16` `nearbyint`/`roundeven` intrinsics
/// (`vrndih_f16`, `vrndi_f16`, `vrndiq_f16`, `vrndnh_f16`, `vrndn_f16`, `vrndnq_f16`)
/// plus `llvm.rint.{f16,v4f16,v8f16}` and `llvm.aarch64.neon.frint*.{f16,v4f16,v8f16}`.
pub(crate) fn parse_f16_round_intrinsic(llvm_name: &str) -> Option<F16RoundSpec> {
    let (mnem, fallback, suffix) = if let Some(s) = llvm_name.strip_prefix("llvm.nearbyint.") {
        ("frinti", F16RoundKind::NearestEven, s)
    } else if let Some(s) = llvm_name.strip_prefix("llvm.roundeven.") {
        ("frintn", F16RoundKind::NearestEven, s)
    } else if let Some(s) = llvm_name.strip_prefix("llvm.rint.") {
        ("frintx", F16RoundKind::NearestEven, s)
    } else if let Some(rest) = llvm_name.strip_prefix("llvm.aarch64.neon.") {
        let (op, s) = rest.split_once('.')?;
        let (mnem, fb) = match op {
            "frintn" => ("frintn", F16RoundKind::NearestEven),
            "frinti" => ("frinti", F16RoundKind::NearestEven),
            "frintx" => ("frintx", F16RoundKind::NearestEven),
            "frinta" => ("frinta", F16RoundKind::NearestAway),
            "frintm" => ("frintm", F16RoundKind::Floor),
            "frintp" => ("frintp", F16RoundKind::Ceil),
            "frintz" => ("frintz", F16RoundKind::Trunc),
            _ => return None,
        };
        (mnem, fb, s)
    } else {
        return None;
    };

    let shape = match suffix {
        "f16" => F16Shape::Scalar,
        "v4f16" => F16Shape::V4F16,
        "v8f16" => F16Shape::V8F16,
        _ => return None,
    };
    Some(F16RoundSpec {
        mnem,
        shape,
        fallback,
    })
}

#[cfg(test)]
pub(super) fn matches(llvm_name: &str) -> bool {
    parse_f16_round_intrinsic(llvm_name).is_some()
}

fn cur_fn_has_arm64_fp16(bx: &WzBuilder<'_, '_>) -> bool {
    if bx.cx.target.arch != Arch::AArch64 {
        return false;
    }
    let st = bx.cx.state.borrow();
    let feats = st
        .module
        .defined_func(bx.func)
        .map_or(bx.cx.target.features, |f| f.meta.target_features);
    matches!(feats, CpuFeatures::AArch64(a) if a.fp16)
}

/// Exact scalar `f16` rounding via `f16 -> f32 -> round -> f16`.
///
/// Every IEEE-754 binary16 value converts losslessly to binary32, and every
/// rounded binary16 integer has `<= 11` significand bits, so converting back
/// to `f16` is bit-identical to native binary16 rounding (including `-0.0`,
/// subnormals, infinities, and NaN).
pub(crate) fn emit_scalar_f16_round_via_f32(
    bx: &mut WzBuilder<'_, '_>,
    val_f16: ValueId,
    kind: F16RoundKind,
) -> ValueId {
    let wide = bx.emit_inst(Opcode::FPExt, TypeId::F32, &[val_f16.raw()], 0, InstFlags::NONE);
    let rounded = match kind {
        F16RoundKind::NearestEven => {
            if bx.cx.target.arch == Arch::AArch64 {
                crate::simd::emit_aarch64_vreg_unop(
                    bx,
                    "frintn {0:s}, {1:s}".to_owned(),
                    wide,
                    TypeId::F32,
                )
                .unwrap_or_else(|| {
                    let r = crate::intrinsics::emit_libm_call(
                        bx,
                        "rintf",
                        &[TypeId::F32],
                        TypeId::F32,
                        &[wide],
                    );
                    bx.ensure_scalar(r, TypeId::F32)
                })
            } else {
                let r = crate::intrinsics::emit_libm_call(
                    bx,
                    "rintf",
                    &[TypeId::F32],
                    TypeId::F32,
                    &[wide],
                );
                bx.ensure_scalar(r, TypeId::F32)
            }
        }
        F16RoundKind::NearestAway => {
            bx.emit_inst(Opcode::FRound, TypeId::F32, &[wide.raw()], 0, InstFlags::NONE)
        }
        F16RoundKind::Floor => {
            bx.emit_inst(Opcode::FFloor, TypeId::F32, &[wide.raw()], 0, InstFlags::NONE)
        }
        F16RoundKind::Ceil => {
            bx.emit_inst(Opcode::FCeil, TypeId::F32, &[wide.raw()], 0, InstFlags::NONE)
        }
        F16RoundKind::Trunc => {
            bx.emit_inst(Opcode::FTrunc, TypeId::F32, &[wide.raw()], 0, InstFlags::NONE)
        }
    };
    bx.emit_inst(Opcode::FPTrunc, TypeId::F16, &[rounded.raw()], 0, InstFlags::NONE)
}

/// Lowers `llvm.nearbyint.{f16,v4f16,v8f16}`, `llvm.roundeven.{f16,v4f16,v8f16}`,
/// `llvm.rint.{f16,v4f16,v8f16}`, and `llvm.aarch64.neon.frint*.{f16,v4f16,v8f16}`.
pub(super) fn try_lower<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    if args.len() != 1 {
        return None;
    }
    let spec = parse_f16_round_intrinsic(llvm_name)?;

    // Fast path: native 1-instruction ARM64 FEAT_FP16 `frinti` / `frintn` / `frint*`.
    if cur_fn_has_arm64_fp16(bx) {
        let asm_ty = spec.shape.asm_ty();
        let a = read_asm_val(bx, args[0], asm_ty);
        let res = emit_fixed_asm(
            bx,
            spec.shape.asm_template(spec.mnem),
            vec![
                AsmOperandKind::LateOut {
                    constraint: "v0".to_owned(),
                    ty: asm_ty,
                },
                AsmOperandKind::In {
                    constraint: "v1".to_owned(),
                    value: a,
                },
            ],
            asm_ty,
            pure_opts(),
        )?;
        return Some(wrap_asm_ret(bx, res, asm_ty, ret_ty));
    }

    // Portable exact fallback (`f16 -> f32 -> round -> f16`) for non-FP16 AArch64 / x86-64 / Wasm.
    if spec.shape == F16Shape::Scalar {
        let a = bx.ensure_scalar(args[0].immediate(), TypeId::F16);
        let res = emit_scalar_f16_round_via_f32(bx, a, spec.fallback);
        return Some(bx.ssa(res, TypeId::F16));
    }

    let shape = SimdShape::from_layout(bx, args[0].layout)?;
    let raw = read_simd_val(bx, args[0], shape);
    let lanes = unpack_lanes(bx, raw, shape);
    let mut out = Vec::with_capacity(lanes.len());
    for lane in lanes {
        let f16_lane = if bx.ir_value_type(lane) == TypeId::F16 {
            lane
        } else {
            bx.emit_inst(Opcode::Bitcast, TypeId::F16, &[lane.raw()], 0, InstFlags::NONE)
        };
        let r = emit_scalar_f16_round_via_f32(bx, f16_lane, spec.fallback);
        let back = if shape.elem_ir == TypeId::F16 {
            r
        } else {
            bx.emit_inst(Opcode::Bitcast, shape.elem_ir, &[r.raw()], 0, InstFlags::NONE)
        };
        out.push(back);
    }
    Some(pack_vec_lanes_for_ret(bx, &out, shape.elem_ir, ret_ty))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_all_six_aarch64_f16_nearbyint_and_roundeven_intrinsics() {
        let cases = [
            ("llvm.nearbyint.f16", "frinti", F16Shape::Scalar, "frinti h0, h1", TypeId::F16),
            ("llvm.nearbyint.v4f16", "frinti", F16Shape::V4F16, "frinti v0.4h, v1.4h", TypeId::I64),
            ("llvm.nearbyint.v8f16", "frinti", F16Shape::V8F16, "frinti v0.8h, v1.8h", TypeId::V128_I16),
            ("llvm.roundeven.f16", "frintn", F16Shape::Scalar, "frintn h0, h1", TypeId::F16),
            ("llvm.roundeven.v4f16", "frintn", F16Shape::V4F16, "frintn v0.4h, v1.4h", TypeId::I64),
            ("llvm.roundeven.v8f16", "frintn", F16Shape::V8F16, "frintn v0.8h, v1.8h", TypeId::V128_I16),
            ("llvm.rint.f16", "frintx", F16Shape::Scalar, "frintx h0, h1", TypeId::F16),
            ("llvm.aarch64.neon.frintn.v8f16", "frintn", F16Shape::V8F16, "frintn v0.8h, v1.8h", TypeId::V128_I16),
            ("llvm.aarch64.neon.frinti.v4f16", "frinti", F16Shape::V4F16, "frinti v0.4h, v1.4h", TypeId::I64),
        ];

        for (name, exp_mnem, exp_shape, exp_tmpl, exp_ty) in cases {
            let spec = parse_f16_round_intrinsic(name)
                .unwrap_or_else(|| panic!("expected f16 round match for {name}"));
            assert_eq!(spec.mnem, exp_mnem, "mnemonic mismatch for {name}");
            assert_eq!(spec.shape, exp_shape, "shape mismatch for {name}");
            assert_eq!(spec.shape.asm_template(spec.mnem), exp_tmpl, "template for {name}");
            assert_eq!(spec.shape.asm_ty(), exp_ty, "asm_ty for {name}");
            assert_eq!(spec.fallback, F16RoundKind::NearestEven);
        }

        // Non-f16 intrinsics must not match this specialized table.
        assert!(parse_f16_round_intrinsic("llvm.roundeven.f32").is_none());
        assert!(parse_f16_round_intrinsic("llvm.nearbyint.v4f32").is_none());
        assert!(parse_f16_round_intrinsic("llvm.aarch64.sve.frintn.nxv8f16").is_none());
    }
}
