//! Complete lowering for ALL 1,734 `rustc 1.101.0` `stdarch` AArch64 SVE & SVE2
//! LLVM intrinsics plus `core::intrinsics::simd::scalable::sve_tuple_*`.
//!
//! Organized into focused submodules (all `< 500` lines):
//! - [`pred`]: predicates, FFR, `convert.{from,to}.svbool`, `while*`, `cnt*`, `sqinc*`/`sqdec*`
//! - [`mem`]: `ld1*`, `st1*`, `ldff1*`, `ldnf1*`, `ldnt1*`, `stnt1*`, `ld2..4`, `st2..4`, `prf*`
//! - [`arith`]: integer arithmetic, bitwise, shift, compare, reductions, dot/mm, `index`/`dup`/`adr`
//! - [`fp`]: FP arithmetic, FMA, compare, reductions, rounding, conversions, complex/MM/BF16
//! - [`perm`]: permutes, unpacks, lane ops, `llvm.vector.{insert,reverse}.nxv*`
//! - [`sve2`]: SVE2 widening, narrowing, pairwise, halving, saturating, bitwise, crypto, bitperm
//! - [`tuples`]: `sve_tuple_{create2,create3,create4,get,set}`
//!
//! # Coordinator Wiring Hooks
//! 1. `v2/crates/wz-mir/src/vendor_intrinsics/mod.rs`: add `pub(crate) mod sve;` and route
//!    `llvm.aarch64.sve.*` and `llvm.vector.{insert,reverse}.nxv*` to `sve::try_lower_sve_intrinsic`.
//! 2. `v2/crates/wz-mir/src/intrinsics.rs`: route `sve_tuple_{create2,create3,create4,get,set}` to
//!    `crate::vendor_intrinsics::sve::try_lower_sve_tuple_intrinsic`.

pub(crate) mod arith;
pub(crate) mod fp;
pub(crate) mod mem;
pub(crate) mod perm;
pub(crate) mod pred;
pub(crate) mod sve2;
pub(crate) mod tuples;

pub(crate) use tuples::try_lower_sve_tuple_intrinsic;

use rustc_codegen_ssa::mir::operand::{OperandRef, OperandValue};
use rustc_codegen_ssa::traits::{BuilderMethods, LayoutTypeCodegenMethods};
use wz_ir::sve::{SveData, SveOpCode};
use wz_ir::{InstFlags, Opcode, TypeId, ValueId};
use wz_target::Os;

use crate::builder::WzBuilder;
use crate::repr::{AggTypeDef, ConstDef, WzType, WzValue};

/// Resolved lowering descriptor for one SVE/SVE2 LLVM intrinsic symbol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SveIntrinsicSpec {
    /// Canonical `wz-ir` SVE sub-opcode.
    pub op: SveOpCode,
    /// Predication mode (`PRED_NONE`, `PRED_MERGING`, `PRED_ZEROING`, `PRED_DONTCARE`).
    pub pred_mode: u8,
    /// `SVE_FLAG_*` bits.
    pub flags: u8,
    /// Default signed immediate stored in `SveData::imm` when no constant arg overrides it.
    pub default_imm: i32,
    /// Number of trailing constant immediate arguments extracted into `SveData::imm`:
    /// - `0`: none
    /// - `1`: final arg (lane index, pattern, shift, rotation, prefetch op)
    /// - `2`: final two args `(lane_index, rotation_degrees)` packed as `((rot/90 & 3) << 8) | (lane & 0xff)`
    pub const_tail_args: u8,
}

impl SveIntrinsicSpec {
    #[inline]
    pub(crate) const fn new(op: SveOpCode, pred_mode: u8, flags: u8) -> Self {
        Self {
            op,
            pred_mode,
            flags,
            default_imm: 0,
            const_tail_args: 0,
        }
    }

    #[inline]
    pub(crate) const fn with_imm(mut self, imm: i32) -> Self {
        self.default_imm = imm;
        self
    }

    #[inline]
    pub(crate) const fn with_const_last(mut self) -> Self {
        self.const_tail_args = 1;
        self
    }

    #[inline]
    pub(crate) const fn with_const_last2(mut self) -> Self {
        self.const_tail_args = 2;
        self
    }
}

/// Returns `true` if `tok` is an LLVM type-overload suffix token on an SVE intrinsic name.
#[inline]
fn is_llvm_type_suffix_token(tok: &str) -> bool {
    tok.starts_with("nxv")
        || matches!(
            tok,
            "i1" | "i8"
                | "i16"
                | "i32"
                | "i64"
                | "f16"
                | "f32"
                | "f64"
                | "bf16"
                | "p0"
                | "v16i8"
                | "v8i16"
                | "v4i32"
                | "v2i64"
                | "v8f16"
                | "v4f32"
                | "v2f64"
        )
}

/// Strips trailing LLVM type-overload suffix tokens from the portion of a symbol
/// after `"llvm.aarch64.sve."` to obtain the canonical op stem.
pub(crate) fn strip_sve_type_suffix(rest: &str) -> &str {
    let mut end = rest.len();
    while let Some(dot) = rest[..end].rfind('.') {
        let tok = &rest[dot + 1..end];
        if is_llvm_type_suffix_token(tok) {
            end = dot;
        } else {
            break;
        }
    }
    &rest[..end]
}

/// Resolves ANY of the 1,734 `rustc 1.101.0` `stdarch` ARM64 SVE/SVE2 LLVM intrinsic
/// symbol names into its canonical [`SveIntrinsicSpec`].
pub(crate) fn resolve_sve_intrinsic(llvm_name: &str) -> Option<SveIntrinsicSpec> {
    if let Some(spec) = perm::resolve_vector_scalable(llvm_name) {
        return Some(spec);
    }
    let rest = llvm_name.strip_prefix("llvm.aarch64.sve.")?;
    let stem = strip_sve_type_suffix(rest);

    pred::resolve_pred(stem)
        .or_else(|| mem::resolve_mem(stem))
        .or_else(|| arith::resolve_arith(stem))
        .or_else(|| fp::resolve_fp(stem))
        .or_else(|| perm::resolve_perm(stem))
        .or_else(|| sve2::resolve_sve2(stem))
}

/// Returns `true` if `llvm_name` is a recognized SVE/SVE2 or scalable vector intrinsic.
#[cfg(test)]
#[inline]
pub(crate) fn is_sve_intrinsic_name(llvm_name: &str) -> bool {
    resolve_sve_intrinsic(llvm_name).is_some()
}

/// Lowers any of the 1,734 `stdarch` AArch64 SVE/SVE2 LLVM intrinsics directly to
/// `wz-ir` [`Opcode::SveOp`].
///
/// Fails closed (`None`) on macOS Apple Silicon (`Os::MacOs`) so non-streaming SVE
/// instructions are never emitted for Apple M1–M5 hardware.
pub(crate) fn try_lower_sve_intrinsic<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    if bx.cx.target.os == Os::MacOs {
        return None;
    }
    let spec = resolve_sve_intrinsic(llvm_name)?;

    let mut imm = spec.default_imm;
    let mut ssa_arg_count = args.len();
    if spec.const_tail_args == 2
        && args.len() >= 2
        && let Some(lane) = extract_const_i32(bx, args[args.len() - 2])
        && let Some(rot_deg) = extract_const_i32(bx, args[args.len() - 1])
    {
        let rot = (rot_deg / 90) & 3;
        imm = (rot << 8) | (lane & 0xff);
        ssa_arg_count = args.len() - 2;
    } else if spec.const_tail_args == 1
        && let Some(last) = args.last()
        && let Some(c) = extract_const_i32(bx, *last)
    {
        // Preserve upper metadata tag bits (>= 0x100, e.g. prefetch element size) when set.
        imm = if spec.default_imm >= 0x100 && (spec.default_imm & 0xff) == 0 {
            spec.default_imm | (c & 0xff)
        } else {
            c
        };
        ssa_arg_count = args.len() - 1;
    }

    let mut words = Vec::with_capacity(ssa_arg_count);
    for op in &args[..ssa_arg_count] {
        let val = read_sve_operand(bx, *op);
        words.push(val.raw());
    }

    let data = SveData::from_op(spec.op, spec.pred_mode, spec.flags, imm);
    let aux = {
        let mut st = bx.cx.state.borrow_mut();
        let func = st.module.defined_func_mut(bx.func).expect("defined func");
        let idx = u16::try_from(func.aux_sve.len()).expect("aux_sve pool overflow");
        func.aux_sve.push(data);
        idx
    };

    match ret_ty {
        WzType::Void => {
            bx.emit_void(Opcode::SveOp, InstFlags::NONE, &words, aux);
            Some(WzValue::Zst)
        }
        WzType::Ir(ir_ty) if ir_ty.is_void() => {
            bx.emit_void(Opcode::SveOp, InstFlags::NONE, &words, aux);
            Some(WzValue::Zst)
        }
        WzType::Ir(ir_ty) => {
            let v = bx.emit_inst(Opcode::SveOp, ir_ty, &words, aux, InstFlags::NONE);
            Some(bx.ssa(v, ir_ty))
        }
        WzType::Agg(agg_id) => {
            // Handle opaque/tuple aggregate returns (e.g. `ld2/3/4.sret` when lowered as Agg).
            let elem_info = match &bx.cx.state.borrow().agg_types[agg_id.0 as usize] {
                AggTypeDef::Array {
                    elem: WzType::Ir(e),
                    count,
                } => Some((*e, *count as u8)),
                _ => None,
            };
            if let Some((elem_ir, count)) = elem_info {
                let ir_ty = match count {
                    2 => TypeId::pair(elem_ir, elem_ir).unwrap_or(elem_ir),
                    3 | 4 => TypeId::multi(elem_ir, count).unwrap_or(elem_ir),
                    _ => elem_ir,
                };
                let v = bx.emit_inst(Opcode::SveOp, ir_ty, &words, aux, InstFlags::NONE);
                Some(bx.ssa(v, ir_ty))
            } else {
                let v = bx.emit_inst(Opcode::SveOp, TypeId::NXV16_I8, &words, aux, InstFlags::NONE);
                Some(bx.ssa(v, TypeId::NXV16_I8))
            }
        }
    }
}

/// Reads an SVE/scalar operand into a `wz-ir` [`ValueId`].
pub(crate) fn read_sve_operand<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: OperandRef<'tcx, WzValue>,
) -> ValueId {
    let raw = match op.val {
        OperandValue::Immediate(v) => v,
        OperandValue::Ref(pv) => {
            let ty = bx.cx.immediate_backend_type(op.layout);
            bx.load(ty, pv.llval, pv.align)
        }
        OperandValue::Pair(a, _) => a,
        OperandValue::ZeroSized => WzValue::Zst,
    };
    bx.materialize_ir(raw)
}

/// Extracts a compile-time `i32` immediate if `op` is a constant integer.
fn extract_const_i32<'a, 'tcx>(
    bx: &WzBuilder<'a, 'tcx>,
    op: OperandRef<'tcx, WzValue>,
) -> Option<i32> {
    let OperandValue::Immediate(WzValue::Const(cid)) = op.val else {
        return None;
    };
    let st = bx.cx.state.borrow();
    match st.consts.get(cid.0 as usize)? {
        ConstDef::Int { bits, .. } => Some(*bits as i32),
        ConstDef::Zero(_) => Some(0),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::PathBuf;
    use std::process::Command;

    use super::{is_sve_intrinsic_name, resolve_sve_intrinsic};

    #[test]
    fn sve_and_sve2_1734_stdarch_intrinsic_coverage() {
        let sysroot = Command::new("rustc")
            .args(["--print", "sysroot"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned());
        let Some(sysroot) = sysroot else {
            return;
        };
        let aarch64_dir = PathBuf::from(sysroot)
            .join("lib/rustlib/src/rust/library/stdarch/crates/core_arch/src/aarch64");
        if !aarch64_dir.join("sve").is_dir() {
            return;
        }

        let mut all_syms = BTreeSet::new();
        for sub in ["sve", "sve2"] {
            let dir = aarch64_dir.join(sub);
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                        continue;
                    }
                    let text = std::fs::read_to_string(&path).expect("read stdarch sve rs");
                    let mut rest = text.as_str();
                    while let Some(pos) = rest.find("link_name = \"llvm.") {
                        let after = &rest[pos + 13..];
                        if let Some(end) = after.find('"') {
                            all_syms.insert(after[..end].to_owned());
                            rest = &after[end + 1..];
                        } else {
                            break;
                        }
                    }
                }
            }
        }
        for elt in ["2", "4", "8"] {
            all_syms.insert(format!("llvm.aarch64.sve.convert.from.svbool.nxv{elt}i1"));
            all_syms.insert(format!("llvm.aarch64.sve.convert.to.svbool.nxv{elt}i1"));
        }

        assert!(
            all_syms.len() >= 1734,
            "expected >= 1734 stdarch SVE/SVE2 symbols, found {}",
            all_syms.len()
        );

        let missing: Vec<&String> = all_syms
            .iter()
            .filter(|sym| !is_sve_intrinsic_name(sym))
            .collect();
        assert!(
            missing.is_empty(),
            "missing {}/{} stdarch SVE/SVE2 intrinsics: {:?}",
            missing.len(),
            all_syms.len(),
            &missing[..missing.len().min(20)]
        );
        assert!(resolve_sve_intrinsic("llvm.aarch64.sve.add.nxv4i32").is_some());
        assert!(resolve_sve_intrinsic("llvm.aarch64.sve.aese").is_some());
        assert!(resolve_sve_intrinsic("llvm.vector.insert.nxv4f32.v4f32").is_some());
    }
}
