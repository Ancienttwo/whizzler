//! Software IEEE-754 `f16` conversions & ops, `f128` `compiler-builtins` TF
//! libcall lowering (matching `rustc 1.101.0` `wasm32` `2×i64` + leading `sret`
//! ABI), and C-variadic (`Opcode::VaStart` + `sig.variadic` shadow-stack
//! anonymous-argument packing) for `wz-wasm`.

use rustc_hash::FxHashSet;
use wz_ir::{FCmpPred, Function, Module, Opcode, TypeId, ValueId};
use wz_target::WasmFeatures;

use crate::WasmError;
use crate::encode::{MemArg, ValType, WasmOp};
use crate::encode_simd::SimdOp;

use super::calls::sret_layout;
use super::{FuncEmitter, lower_type};

/// Wasm32 `compiler-builtins` / libm helper signature specification.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SoftFloatHelperSpec {
    pub(super) params: Vec<ValType>,
    pub(super) results: Vec<ValType>,
    pub(super) uses_sret: bool,
}

/// Returns the Wasm32 ABI signature for a `compiler-builtins` / libm helper.
pub(super) fn float_helper_spec(name: &str) -> SoftFloatHelperSpec {
    use ValType::{F32, F64, I32, I64};
    match name {
        "fmaf" | "fma" => {
            let ty = if name == "fmaf" { F32 } else { F64 };
            SoftFloatHelperSpec { params: vec![ty; 3], results: vec![ty], uses_sret: false }
        }
        "__addtf3" | "__subtf3" | "__multf3" | "__divtf3" | "fmodf128" | "fminf128"
        | "fmaxf128" => SoftFloatHelperSpec {
            params: vec![I32, I64, I64, I64, I64],
            results: Vec::new(),
            uses_sret: true,
        },
        "sqrtf128" | "ceilf128" | "floorf128" | "truncf128" | "roundf128" | "__fixtfti"
        | "__fixunstfti" | "__floattitf" | "__floatuntitf" => SoftFloatHelperSpec {
            params: vec![I32, I64, I64],
            results: Vec::new(),
            uses_sret: true,
        },
        "fmaf128" => SoftFloatHelperSpec {
            params: vec![I32, I64, I64, I64, I64, I64, I64],
            results: Vec::new(),
            uses_sret: true,
        },
        "__eqtf2" | "__netf2" | "__lttf2" | "__letf2" | "__gttf2" | "__getf2" | "__unordtf2" => {
            SoftFloatHelperSpec {
                params: vec![I64, I64, I64, I64],
                results: vec![I32],
                uses_sret: false,
            }
        }
        "__floatsitf" | "__floatunsitf" | "__extendhftf2" => SoftFloatHelperSpec {
            params: vec![I32, I32],
            results: Vec::new(),
            uses_sret: true,
        },
        "__floatditf" | "__floatunditf" => SoftFloatHelperSpec {
            params: vec![I32, I64],
            results: Vec::new(),
            uses_sret: true,
        },
        "__extendsftf2" => SoftFloatHelperSpec {
            params: vec![I32, F32],
            results: Vec::new(),
            uses_sret: true,
        },
        "__extenddftf2" => SoftFloatHelperSpec {
            params: vec![I32, F64],
            results: Vec::new(),
            uses_sret: true,
        },
        "__trunctfhf2" | "__fixtfsi" | "__fixunstfsi" => SoftFloatHelperSpec {
            params: vec![I64, I64],
            results: vec![I32],
            uses_sret: false,
        },
        "__trunctfsf2" => SoftFloatHelperSpec {
            params: vec![I64, I64],
            results: vec![F32],
            uses_sret: false,
        },
        "__trunctfdf2" => SoftFloatHelperSpec {
            params: vec![I64, I64],
            results: vec![F64],
            uses_sret: false,
        },
        "__fixtfdi" | "__fixunstfdi" => SoftFloatHelperSpec {
            params: vec![I64, I64],
            results: vec![I64],
            uses_sret: false,
        },
        other => unreachable!("unknown floating-point helper `{other}`"),
    }
}

/// Scans `func` for instructions that require floating-point libcalls, pushing each
/// helper name into `out`. Returns `true` if `func` needs a 16-byte `sret`
/// scratch buffer for any `f128`- or `i128`-returning TF helper.
pub(super) fn collect_func_float_helpers(func: &Function, out: &mut Vec<&'static str>) -> bool {
    let mut needs_sret = false;
    let mut record = |name: &'static str| {
        if float_helper_spec(name).uses_sret {
            needs_sret = true;
        }
        out.push(name);
    };

    for inst in &func.insts {
        let res_ty = if inst.result.is_valid() {
            func.values[inst.result.index()].ty
        } else {
            TypeId::VOID
        };
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::FAdd if res_ty == TypeId::F128 => record("__addtf3"),
            Opcode::FSub if res_ty == TypeId::F128 => record("__subtf3"),
            Opcode::FMul if res_ty == TypeId::F128 => record("__multf3"),
            Opcode::FDiv if res_ty == TypeId::F128 => record("__divtf3"),
            Opcode::FRem if res_ty == TypeId::F128 => record("fmodf128"),
            Opcode::FMin if res_ty == TypeId::F128 => record("fminf128"),
            Opcode::FMax if res_ty == TypeId::F128 => record("fmaxf128"),
            Opcode::FSqrt if res_ty == TypeId::F128 => record("sqrtf128"),
            Opcode::FCeil if res_ty == TypeId::F128 => record("ceilf128"),
            Opcode::FFloor if res_ty == TypeId::F128 => record("floorf128"),
            Opcode::FTrunc if res_ty == TypeId::F128 => record("truncf128"),
            Opcode::FRound if res_ty == TypeId::F128 => record("roundf128"),
            Opcode::Fma if res_ty == TypeId::F128 => record("fmaf128"),
            Opcode::Fma if matches!(res_ty, TypeId::V128_F32 | TypeId::V256_F32) => record("fmaf"),
            Opcode::Fma if matches!(res_ty, TypeId::V128_F64 | TypeId::V256_F64) => record("fma"),
            Opcode::FCmp => {
                if let Some(&a_raw) = ops.first()
                    && func.values.get(a_raw as usize).map(|v| v.ty) == Some(TypeId::F128)
                {
                    match FCmpPred::from_u16(inst.aux) {
                        Some(FCmpPred::Oeq) => record("__eqtf2"),
                        Some(FCmpPred::Une) => record("__netf2"),
                        Some(FCmpPred::Olt | FCmpPred::Uge) => record("__lttf2"),
                        Some(FCmpPred::Ole | FCmpPred::Ugt) => record("__letf2"),
                        Some(FCmpPred::Ogt | FCmpPred::Ule) => record("__gttf2"),
                        Some(FCmpPred::Oge | FCmpPred::Ult) => record("__getf2"),
                        Some(FCmpPred::Ord | FCmpPred::Uno) => record("__unordtf2"),
                        Some(FCmpPred::One | FCmpPred::Ueq) => {
                            record("__unordtf2");
                            record("__eqtf2");
                        }
                        None => {}
                    }
                }
            }
            Opcode::FPExt if res_ty == TypeId::F128 => {
                if let Some(&src_raw) = ops.first()
                    && let Some(meta) = func.values.get(src_raw as usize)
                {
                    match meta.ty {
                        TypeId::F16 => record("__extendhftf2"),
                        TypeId::F32 => record("__extendsftf2"),
                        TypeId::F64 => record("__extenddftf2"),
                        _ => {}
                    }
                }
            }
            Opcode::FPTrunc => {
                if let Some(&src_raw) = ops.first()
                    && func.values.get(src_raw as usize).map(|v| v.ty) == Some(TypeId::F128)
                {
                    match res_ty {
                        TypeId::F16 => record("__trunctfhf2"),
                        TypeId::F32 => record("__trunctfsf2"),
                        TypeId::F64 => record("__trunctfdf2"),
                        _ => {}
                    }
                }
            }
            Opcode::SIToFP | Opcode::UIToFP if res_ty == TypeId::F128 => {
                let signed = inst.op == Opcode::SIToFP;
                if let Some(&src_raw) = ops.first()
                    && let Some(meta) = func.values.get(src_raw as usize)
                {
                    match meta.ty {
                        TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                            record(if signed { "__floatsitf" } else { "__floatunsitf" });
                        }
                        TypeId::I64 => {
                            record(if signed { "__floatditf" } else { "__floatunditf" });
                        }
                        TypeId::I128 => {
                            record(if signed { "__floattitf" } else { "__floatuntitf" });
                        }
                        _ => {}
                    }
                }
            }
            Opcode::FPToSI | Opcode::FPToUI | Opcode::FPToSISat | Opcode::FPToUISat => {
                let signed = matches!(inst.op, Opcode::FPToSI | Opcode::FPToSISat);
                if let Some(&src_raw) = ops.first()
                    && func.values.get(src_raw as usize).map(|v| v.ty) == Some(TypeId::F128)
                {
                    match res_ty {
                        TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                            record(if signed { "__fixtfsi" } else { "__fixunstfsi" });
                        }
                        TypeId::I64 => {
                            record(if signed { "__fixtfdi" } else { "__fixunstfdi" });
                        }
                        TypeId::I128 => {
                            record(if signed { "__fixtfti" } else { "__fixunstfti" });
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    needs_sret
}

/// Collects all unique floating-point helper names required across `module` in deterministic order.
pub(super) fn collect_module_float_helpers(module: &Module) -> Vec<&'static str> {
    let mut seen: FxHashSet<&'static str> = FxHashSet::default();
    let mut raw = Vec::new();
    let mut unique = Vec::new();
    for func in &module.functions {
        raw.clear();
        let _ = collect_func_float_helpers(func, &mut raw);
        for &name in &raw {
            if seen.insert(name) {
                unique.push(name);
            }
        }
    }
    unique
}

impl<'a> FuncEmitter<'a> {
    // =========================================================================
    // Pure-Wasm IEEE-754 binary16 (`f16`) <-> binary32 (`f32`) / binary64 (`f64`)
    // =========================================================================

    /// Converts an IEEE-754 binary16 bit pattern in `i32` (top of stack) to `f32`
    /// (bit-exact across all 65,536 inputs including ±0, subnormals, ±Inf, sNaN/qNaN).
    pub(super) fn emit_f16_to_f32(&mut self) {
        use WasmOp::*;
        let h = self.alloc_local(ValType::I32);
        let sign = self.alloc_local(ValType::I32);
        let exp = self.alloc_local(ValType::I32);
        let mant = self.alloc_local(ValType::I32);
        let clz = self.alloc_local(ValType::I32);
        let res = self.alloc_local(ValType::I32);

        self.ops.extend([
            I32Const(0xFFFF), I32And, LocalTee(h),
            I32Const(0x8000), I32And, I32Const(16), I32Shl, LocalSet(sign),
            LocalGet(h), I32Const(10), I32ShrU, I32Const(0x1F), I32And, LocalSet(exp),
            LocalGet(h), I32Const(0x03FF), I32And, LocalSet(mant),
            // if exp == 0
            LocalGet(exp), I32Eqz, IfEmpty,
            // if mant == 0 -> +-0.0
            LocalGet(mant), I32Eqz, IfEmpty,
            LocalGet(sign), LocalSet(res),
            Else,
            // subnormal: clz = i32.clz(mant); res = sign | (((133 - clz) << 23) + (mant << (clz - 8)))
            LocalGet(mant), I32Clz, LocalSet(clz),
            LocalGet(sign),
            I32Const(133), LocalGet(clz), I32Sub, I32Const(23), I32Shl,
            LocalGet(mant), LocalGet(clz), I32Const(8), I32Sub, I32Shl,
            I32Add, I32Or, LocalSet(res),
            End,
            Else,
            // if exp == 31 -> Inf / NaN
            LocalGet(exp), I32Const(31), I32Eq, IfEmpty,
            LocalGet(mant), I32Eqz, IfEmpty,
            LocalGet(sign), I32Const(0x7F80_0000), I32Or, LocalSet(res),
            Else,
            LocalGet(sign), I32Const(0x7FC0_0000), I32Or,
            LocalGet(mant), I32Const(13), I32Shl, I32Or, LocalSet(res),
            End,
            Else,
            // normal: sign | ((exp + 112) << 23) | (mant << 13)
            LocalGet(sign),
            LocalGet(exp), I32Const(112), I32Add, I32Const(23), I32Shl, I32Or,
            LocalGet(mant), I32Const(13), I32Shl, I32Or, LocalSet(res),
            End,
            End,
            LocalGet(res), F32ReinterpretI32,
        ]);
    }

    /// Converts `f32` (top of stack) to IEEE-754 binary16 bit pattern in `i32`
    /// using exact round-to-nearest-even (RNE) with zero external libcalls.
    pub(super) fn emit_f32_to_f16(&mut self) {
        use WasmOp::*;
        let bits = self.alloc_local(ValType::I32);
        let sign = self.alloc_local(ValType::I32);
        let exp = self.alloc_local(ValType::I32);
        let mant = self.alloc_local(ValType::I32);
        let hm = self.alloc_local(ValType::I32);
        let sig = self.alloc_local(ValType::I32);
        let shift = self.alloc_local(ValType::I32);
        let res = self.alloc_local(ValType::I32);

        self.ops.extend([
            I32ReinterpretF32, LocalTee(bits),
            I32Const(16), I32ShrU, I32Const(0x8000), I32And, LocalSet(sign),
            LocalGet(bits), I32Const(23), I32ShrU, I32Const(0xFF), I32And, LocalSet(exp),
            LocalGet(bits), I32Const(0x007F_FFFF), I32And, LocalSet(mant),
            // if exp == 255 -> Inf / NaN
            LocalGet(exp), I32Const(255), I32Eq, IfEmpty,
            LocalGet(mant), I32Eqz, IfEmpty,
            LocalGet(sign), I32Const(0x7C00), I32Or, LocalSet(res),
            Else,
            LocalGet(sign), I32Const(0x7E00), I32Or,
            LocalGet(mant), I32Const(13), I32ShrU, I32Or, LocalSet(res),
            End,
            Else,
            // if exp > 142 -> overflow to +-Inf
            LocalGet(exp), I32Const(142), I32GtU, IfEmpty,
            LocalGet(sign), I32Const(0x7C00), I32Or, LocalSet(res),
            Else,
            // if exp >= 113 -> normal f16
            LocalGet(exp), I32Const(113), I32GeU, IfEmpty,
            LocalGet(mant), I32Const(13), I32ShrU, LocalSet(hm),
            LocalGet(sign),
            LocalGet(exp), I32Const(112), I32Sub, I32Const(10), I32Shl,
            LocalGet(hm), I32Or,
            LocalGet(mant), I32Const(0x1FFF), I32And,
            LocalGet(hm), I32Const(1), I32And, I32Add,
            I32Const(0x1000), I32GtU, I32Add, I32Or, LocalSet(res),
            Else,
            // if exp >= 102 -> subnormal / rounding boundary
            LocalGet(exp), I32Const(102), I32GeU, IfEmpty,
            LocalGet(mant), I32Const(0x0080_0000), I32Or, LocalSet(sig),
            I32Const(126), LocalGet(exp), I32Sub, LocalSet(shift),
            LocalGet(sig), LocalGet(shift), I32ShrU, LocalSet(hm),
            LocalGet(sign), LocalGet(hm),
            LocalGet(sig), I32Const(1), LocalGet(shift), I32Shl, I32Const(1), I32Sub, I32And,
            LocalGet(hm), I32Const(1), I32And, I32Add,
            I32Const(1), LocalGet(shift), I32Const(1), I32Sub, I32Shl, I32GtU,
            I32Add, I32Or, LocalSet(res),
            Else,
            LocalGet(sign), LocalSet(res),
            End, End, End, End,
            LocalGet(res),
        ]);
    }

    /// Converts `f64` (top of stack) directly to IEEE-754 binary16 bit pattern in
    /// `i32` with single-rounded RNE (avoids double-rounding through `f32`).
    pub(super) fn emit_f64_to_f16(&mut self) {
        use WasmOp::*;
        let bits = self.alloc_local(ValType::I64);
        let mant = self.alloc_local(ValType::I64);
        let sig = self.alloc_local(ValType::I64);
        let shift64 = self.alloc_local(ValType::I64);
        let sign = self.alloc_local(ValType::I32);
        let exp = self.alloc_local(ValType::I32);
        let hm = self.alloc_local(ValType::I32);
        let res = self.alloc_local(ValType::I32);

        self.ops.extend([
            I64ReinterpretF64, LocalTee(bits),
            I64Const(48), I64ShrU, I32WrapI64, I32Const(0x8000), I32And, LocalSet(sign),
            LocalGet(bits), I64Const(52), I64ShrU, I32WrapI64, I32Const(0x7FF), I32And,
            LocalSet(exp),
            LocalGet(bits), I64Const(0x000F_FFFF_FFFF_FFFFi64), I64And, LocalSet(mant),
            // if exp == 2047 -> Inf / NaN
            LocalGet(exp), I32Const(2047), I32Eq, IfEmpty,
            LocalGet(mant), I64Eqz, IfEmpty,
            LocalGet(sign), I32Const(0x7C00), I32Or, LocalSet(res),
            Else,
            LocalGet(sign), I32Const(0x7E00), I32Or,
            LocalGet(mant), I64Const(42), I64ShrU, I32WrapI64, I32Or, LocalSet(res),
            End,
            Else,
            // if exp > 1038 -> overflow to +-Inf
            LocalGet(exp), I32Const(1038), I32GtU, IfEmpty,
            LocalGet(sign), I32Const(0x7C00), I32Or, LocalSet(res),
            Else,
            // if exp >= 1009 -> normal f16
            LocalGet(exp), I32Const(1009), I32GeU, IfEmpty,
            LocalGet(mant), I64Const(42), I64ShrU, I32WrapI64, LocalSet(hm),
            LocalGet(sign),
            LocalGet(exp), I32Const(1008), I32Sub, I32Const(10), I32Shl,
            LocalGet(hm), I32Or,
            LocalGet(mant), I64Const(0x0000_03FF_FFFF_FFFFi64), I64And,
            LocalGet(hm), I32Const(1), I32And, I64ExtendI32U, I64Add,
            I64Const(0x0000_0200_0000_0000i64), I64GtU, I32Add, I32Or, LocalSet(res),
            Else,
            // if exp >= 998 -> subnormal / rounding boundary
            LocalGet(exp), I32Const(998), I32GeU, IfEmpty,
            LocalGet(mant), I64Const(0x0010_0000_0000_0000i64), I64Or, LocalSet(sig),
            I32Const(1051), LocalGet(exp), I32Sub, I64ExtendI32U, LocalSet(shift64),
            LocalGet(sig), LocalGet(shift64), I64ShrU, I32WrapI64, LocalSet(hm),
            LocalGet(sign), LocalGet(hm),
            LocalGet(sig), I64Const(1), LocalGet(shift64), I64Shl, I64Const(1), I64Sub, I64And,
            LocalGet(hm), I32Const(1), I32And, I64ExtendI32U, I64Add,
            I64Const(1), LocalGet(shift64), I64Const(1), I64Sub, I64Shl, I64GtU,
            I32Add, I32Or, LocalSet(res),
            Else,
            LocalGet(sign), LocalSet(res),
            End, End, End, End,
            LocalGet(res),
        ]);
    }

    pub(super) fn emit_f16_binop(
        &mut self,
        op: Opcode,
        a: ValueId,
        b: ValueId,
        depth: usize,
    ) -> Result<(), WasmError> {
        if op == Opcode::FCopySign {
            self.emit_val(a, depth)?;
            self.ops.push(WasmOp::I32Const(0x7FFF));
            self.ops.push(WasmOp::I32And);
            self.emit_val(b, depth)?;
            self.ops.push(WasmOp::I32Const(0x8000));
            self.ops.push(WasmOp::I32And);
            self.ops.push(WasmOp::I32Or);
            return Ok(());
        }
        self.emit_val(a, depth)?;
        self.emit_f16_to_f32();
        self.emit_val(b, depth)?;
        self.emit_f16_to_f32();
        self.ops.push(match op {
            Opcode::FAdd => WasmOp::F32Add,
            Opcode::FSub => WasmOp::F32Sub,
            Opcode::FMul => WasmOp::F32Mul,
            Opcode::FDiv => WasmOp::F32Div,
            other => {
                return Err(WasmError::Unsupported(format!(
                    "f16 binop `{other}` unsupported on wasm32"
                )));
            }
        });
        self.emit_f32_to_f16();
        Ok(())
    }

    pub(super) fn emit_f16_unop(
        &mut self,
        op: Opcode,
        a: ValueId,
        depth: usize,
    ) -> Result<(), WasmError> {
        match op {
            Opcode::FNeg => {
                self.emit_val(a, depth)?;
                self.ops.push(WasmOp::I32Const(0x8000));
                self.ops.push(WasmOp::I32Xor);
                self.ops.push(WasmOp::I32Const(0xFFFF));
                self.ops.push(WasmOp::I32And);
            }
            Opcode::FAbs => {
                self.emit_val(a, depth)?;
                self.ops.push(WasmOp::I32Const(0x7FFF));
                self.ops.push(WasmOp::I32And);
            }
            Opcode::FSqrt | Opcode::FCeil | Opcode::FFloor | Opcode::FTrunc => {
                self.emit_val(a, depth)?;
                self.emit_f16_to_f32();
                self.ops.push(match op {
                    Opcode::FSqrt => WasmOp::F32Sqrt,
                    Opcode::FCeil => WasmOp::F32Ceil,
                    Opcode::FFloor => WasmOp::F32Floor,
                    Opcode::FTrunc => WasmOp::F32Trunc,
                    _ => unreachable!(),
                });
                self.emit_f32_to_f16();
            }
            other => {
                return Err(WasmError::Unsupported(format!(
                    "f16 unop `{other}` unsupported on wasm32"
                )));
            }
        }
        Ok(())
    }

    pub(super) fn emit_f16_fma(
        &mut self,
        a: ValueId,
        b: ValueId,
        c: ValueId,
        depth: usize,
    ) -> Result<(), WasmError> {
        self.emit_val(a, depth)?;
        self.emit_f16_to_f32();
        self.ops.push(WasmOp::F64PromoteF32);
        self.emit_val(b, depth)?;
        self.emit_f16_to_f32();
        self.ops.push(WasmOp::F64PromoteF32);
        self.ops.push(WasmOp::F64Mul);
        self.emit_val(c, depth)?;
        self.emit_f16_to_f32();
        self.ops.push(WasmOp::F64PromoteF32);
        self.ops.push(WasmOp::F64Add);
        self.emit_f64_to_f16();
        Ok(())
    }

    pub(super) fn emit_f16_fcmp(
        &mut self,
        pred: FCmpPred,
        a: ValueId,
        b: ValueId,
    ) -> Result<(), WasmError> {
        let al = self.alloc_local(ValType::F32);
        let bl = self.alloc_local(ValType::F32);
        self.emit_val(a, 0)?;
        self.emit_f16_to_f32();
        self.ops.push(WasmOp::LocalSet(al));
        self.emit_val(b, 0)?;
        self.emit_f16_to_f32();
        self.ops.push(WasmOp::LocalSet(bl));
        self.emit_f32_locals_fcmp(pred, al, bl);
        Ok(())
    }

    pub(super) fn emit_f16_fmin_fmax(
        &mut self,
        a: ValueId,
        b: ValueId,
        is_max: bool,
    ) -> Result<(), WasmError> {
        let al = self.alloc_local(ValType::F32);
        let bl = self.alloc_local(ValType::F32);
        self.emit_val(a, 0)?;
        self.emit_f16_to_f32();
        self.ops.push(WasmOp::LocalSet(al));
        self.emit_val(b, 0)?;
        self.emit_f16_to_f32();
        self.ops.push(WasmOp::LocalSet(bl));
        let mm = if is_max { WasmOp::F32Max } else { WasmOp::F32Min };
        self.ops.push(WasmOp::LocalGet(al));
        self.ops.push(WasmOp::LocalGet(bl));
        self.ops.push(WasmOp::LocalGet(al));
        self.ops.push(WasmOp::LocalGet(bl));
        self.ops.push(mm);
        self.ops.push(WasmOp::LocalGet(al));
        self.ops.push(WasmOp::LocalGet(al));
        self.ops.push(WasmOp::F32Ne);
        self.ops.push(WasmOp::Select);
        self.ops.push(WasmOp::LocalGet(bl));
        self.ops.push(WasmOp::LocalGet(bl));
        self.ops.push(WasmOp::F32Ne);
        self.ops.push(WasmOp::Select);
        self.emit_f32_to_f16();
        Ok(())
    }

    pub(super) fn emit_f16_fround(&mut self, a: ValueId) -> Result<(), WasmError> {
        let xl = self.alloc_local(ValType::F32);
        let tl = self.alloc_local(ValType::F32);
        self.emit_val(a, 0)?;
        self.emit_f16_to_f32();
        self.ops.push(WasmOp::LocalTee(xl));
        self.ops.push(WasmOp::F32Trunc);
        self.ops.push(WasmOp::LocalSet(tl));
        self.ops.push(WasmOp::LocalGet(tl));
        self.ops.push(WasmOp::F32Const(1.0f32.to_bits()));
        self.ops.push(WasmOp::LocalGet(xl));
        self.ops.push(WasmOp::F32Copysign);
        self.ops.push(WasmOp::F32Add);
        self.ops.push(WasmOp::LocalGet(tl));
        self.ops.push(WasmOp::LocalGet(xl));
        self.ops.push(WasmOp::LocalGet(tl));
        self.ops.push(WasmOp::F32Sub);
        self.ops.push(WasmOp::F32Abs);
        self.ops.push(WasmOp::F32Const(0.5f32.to_bits()));
        self.ops.push(WasmOp::F32Ge);
        self.ops.push(WasmOp::Select);
        self.emit_f32_to_f16();
        Ok(())
    }

    pub(super) fn emit_int_to_f16(
        &mut self,
        src: ValueId,
        src_ty: TypeId,
        signed: bool,
        depth: usize,
    ) -> Result<(), WasmError> {
        match src_ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                if signed {
                    self.emit_int_signed(src, src_ty, depth)?;
                    self.ops.push(WasmOp::F64ConvertI32S);
                } else {
                    self.emit_int_unsigned(src, src_ty, depth)?;
                    self.ops.push(WasmOp::F64ConvertI32U);
                }
            }
            TypeId::I64 => {
                self.emit_val(src, depth)?;
                self.ops.push(if signed {
                    WasmOp::F64ConvertI64S
                } else {
                    WasmOp::F64ConvertI64U
                });
            }
            _ => {
                return Err(WasmError::Unsupported(format!(
                    "int->f16 `{src_ty}` -> `f16`"
                )));
            }
        }
        self.emit_f64_to_f16();
        Ok(())
    }

    pub(super) fn emit_f16_to_int(
        &mut self,
        src: ValueId,
        dst_ty: TypeId,
        signed: bool,
        sat: bool,
        depth: usize,
    ) -> Result<(), WasmError> {
        let use_hw_sat = sat && self.env.features.nontrapping_fptoint;
        let use_sw_sat = sat && !self.env.features.nontrapping_fptoint;
        self.emit_val(src, depth)?;
        self.emit_f16_to_f32();
        match dst_ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                if use_sw_sat {
                    self.emit_sw_sat_fp_to_i32(false, signed);
                } else {
                    self.ops.push(match (use_hw_sat, signed) {
                        (true, true) => WasmOp::I32TruncSatF32S,
                        (true, false) => WasmOp::I32TruncSatF32U,
                        (false, true) => WasmOp::I32TruncF32S,
                        (false, false) => WasmOp::I32TruncF32U,
                    });
                }
                if sat && dst_ty != TypeId::I32 {
                    self.clamp_sat_subword_i32(dst_ty, signed);
                }
                self.mask_subword_i32(dst_ty);
            }
            TypeId::I64 => {
                if use_sw_sat {
                    self.emit_sw_sat_fp_to_i64(false, signed);
                } else {
                    self.ops.push(match (use_hw_sat, signed) {
                        (true, true) => WasmOp::I64TruncSatF32S,
                        (true, false) => WasmOp::I64TruncSatF32U,
                        (false, true) => WasmOp::I64TruncF32S,
                        (false, false) => WasmOp::I64TruncF32U,
                    });
                }
            }
            _ => {
                return Err(WasmError::Unsupported(format!(
                    "f16->int `f16` -> `{dst_ty}`"
                )));
            }
        }
        Ok(())
    }

    // =========================================================================
    // Soft-Float `f128` (`2×i64` + `compiler-builtins` TF libcalls with `sret`)
    // =========================================================================

    pub(super) fn emit_float_helper_call(&mut self, name: &'static str) -> Result<(), WasmError> {
        let &(func_idx, sym_idx) = self.env.softfloat_helpers.get(name).ok_or_else(|| {
            WasmError::InvalidIr(format!(
                "{}: missing pre-registered floating-point helper `{name}`",
                self.func.name
            ))
        })?;
        self.ops.push(WasmOp::Call { func_idx, sym_idx });
        Ok(())
    }

    fn emit_f128_sret_load(&mut self) -> Result<(), WasmError> {
        let sp = self.sp_local.ok_or_else(|| {
            WasmError::InvalidIr("missing sp_local for f128 sret helper".into())
        })?;
        let base = self.sret_scratch_offset.ok_or_else(|| {
            WasmError::InvalidIr("missing sret_scratch_offset for f128 helper".into())
        })?;
        self.ops.push(WasmOp::LocalGet(sp));
        self.ops.push(WasmOp::I64Load(MemArg {
            align_log2: 3,
            offset: base,
        }));
        self.ops.push(WasmOp::LocalGet(sp));
        self.ops.push(WasmOp::I64Load(MemArg {
            align_log2: 3,
            offset: base + 8,
        }));
        Ok(())
    }

    pub(super) fn emit_f128_unop(&mut self, op: Opcode, a: ValueId) -> Result<(), WasmError> {
        let (lo, hi) = self.emit_val_lo_hi(a)?;
        match op {
            Opcode::FNeg => {
                self.ops.push(WasmOp::LocalGet(lo));
                self.ops.push(WasmOp::LocalGet(hi));
                self.ops.push(WasmOp::I64Const(i64::MIN));
                self.ops.push(WasmOp::I64Xor);
                Ok(())
            }
            Opcode::FAbs => {
                self.ops.push(WasmOp::LocalGet(lo));
                self.ops.push(WasmOp::LocalGet(hi));
                self.ops.push(WasmOp::I64Const(i64::MAX));
                self.ops.push(WasmOp::I64And);
                Ok(())
            }
            Opcode::FSqrt | Opcode::FCeil | Opcode::FFloor | Opcode::FTrunc | Opcode::FRound => {
                let helper = match op {
                    Opcode::FSqrt => "sqrtf128",
                    Opcode::FCeil => "ceilf128",
                    Opcode::FFloor => "floorf128",
                    Opcode::FTrunc => "truncf128",
                    Opcode::FRound => "roundf128",
                    _ => unreachable!(),
                };
                let _ = self.emit_sret_scratch_addr()?;
                self.ops.push(WasmOp::LocalGet(lo));
                self.ops.push(WasmOp::LocalGet(hi));
                self.emit_float_helper_call(helper)?;
                self.emit_f128_sret_load()
            }
            other => Err(WasmError::Unsupported(format!(
                "f128 unop `{other}` unsupported on wasm32"
            ))),
        }
    }

    pub(super) fn emit_f128_binop(
        &mut self,
        op: Opcode,
        a: ValueId,
        b: ValueId,
    ) -> Result<(), WasmError> {
        let (a_lo, a_hi) = self.emit_val_lo_hi(a)?;
        let (b_lo, b_hi) = self.emit_val_lo_hi(b)?;
        if op == Opcode::FCopySign {
            self.ops.push(WasmOp::LocalGet(a_lo));
            self.ops.push(WasmOp::LocalGet(a_hi));
            self.ops.push(WasmOp::I64Const(i64::MAX));
            self.ops.push(WasmOp::I64And);
            self.ops.push(WasmOp::LocalGet(b_hi));
            self.ops.push(WasmOp::I64Const(i64::MIN));
            self.ops.push(WasmOp::I64And);
            self.ops.push(WasmOp::I64Or);
            return Ok(());
        }
        let helper = match op {
            Opcode::FAdd => "__addtf3",
            Opcode::FSub => "__subtf3",
            Opcode::FMul => "__multf3",
            Opcode::FDiv => "__divtf3",
            Opcode::FRem => "fmodf128",
            Opcode::FMin => "fminf128",
            Opcode::FMax => "fmaxf128",
            other => {
                return Err(WasmError::Unsupported(format!(
                    "f128 binop `{other}` unsupported on wasm32"
                )));
            }
        };
        let _ = self.emit_sret_scratch_addr()?;
        self.ops.push(WasmOp::LocalGet(a_lo));
        self.ops.push(WasmOp::LocalGet(a_hi));
        self.ops.push(WasmOp::LocalGet(b_lo));
        self.ops.push(WasmOp::LocalGet(b_hi));
        self.emit_float_helper_call(helper)?;
        self.emit_f128_sret_load()
    }

    pub(super) fn emit_f128_fma(
        &mut self,
        a: ValueId,
        b: ValueId,
        c: ValueId,
    ) -> Result<(), WasmError> {
        let (a_lo, a_hi) = self.emit_val_lo_hi(a)?;
        let (b_lo, b_hi) = self.emit_val_lo_hi(b)?;
        let (c_lo, c_hi) = self.emit_val_lo_hi(c)?;
        let _ = self.emit_sret_scratch_addr()?;
        self.ops.push(WasmOp::LocalGet(a_lo));
        self.ops.push(WasmOp::LocalGet(a_hi));
        self.ops.push(WasmOp::LocalGet(b_lo));
        self.ops.push(WasmOp::LocalGet(b_hi));
        self.ops.push(WasmOp::LocalGet(c_lo));
        self.ops.push(WasmOp::LocalGet(c_hi));
        self.emit_float_helper_call("fmaf128")?;
        self.emit_f128_sret_load()
    }

    pub(super) fn emit_f128_fcmp(
        &mut self,
        pred: FCmpPred,
        a: ValueId,
        b: ValueId,
    ) -> Result<(), WasmError> {
        let (a_lo, a_hi) = self.emit_val_lo_hi(a)?;
        let (b_lo, b_hi) = self.emit_val_lo_hi(b)?;
        let push_ab = |ops: &mut Vec<WasmOp>| {
            ops.push(WasmOp::LocalGet(a_lo));
            ops.push(WasmOp::LocalGet(a_hi));
            ops.push(WasmOp::LocalGet(b_lo));
            ops.push(WasmOp::LocalGet(b_hi));
        };

        match pred {
            FCmpPred::One => {
                push_ab(&mut self.ops);
                self.emit_float_helper_call("__unordtf2")?;
                self.ops.push(WasmOp::I32Eqz);
                push_ab(&mut self.ops);
                self.emit_float_helper_call("__eqtf2")?;
                self.ops.push(WasmOp::I32Const(0));
                self.ops.push(WasmOp::I32Ne);
                self.ops.push(WasmOp::I32And);
            }
            FCmpPred::Ueq => {
                push_ab(&mut self.ops);
                self.emit_float_helper_call("__unordtf2")?;
                self.ops.push(WasmOp::I32Const(0));
                self.ops.push(WasmOp::I32Ne);
                push_ab(&mut self.ops);
                self.emit_float_helper_call("__eqtf2")?;
                self.ops.push(WasmOp::I32Eqz);
                self.ops.push(WasmOp::I32Or);
            }
            other => {
                let helper = match other {
                    FCmpPred::Oeq => "__eqtf2",
                    FCmpPred::Une => "__netf2",
                    FCmpPred::Olt | FCmpPred::Uge => "__lttf2",
                    FCmpPred::Ole | FCmpPred::Ugt => "__letf2",
                    FCmpPred::Ogt | FCmpPred::Ule => "__gttf2",
                    FCmpPred::Oge | FCmpPred::Ult => "__getf2",
                    FCmpPred::Ord | FCmpPred::Uno => "__unordtf2",
                    FCmpPred::One | FCmpPred::Ueq => unreachable!(),
                };
                push_ab(&mut self.ops);
                self.emit_float_helper_call(helper)?;
                match other {
                    FCmpPred::Oeq | FCmpPred::Ord => self.ops.push(WasmOp::I32Eqz),
                    FCmpPred::Une | FCmpPred::Uno => {
                        self.ops.push(WasmOp::I32Const(0));
                        self.ops.push(WasmOp::I32Ne);
                    }
                    FCmpPred::Olt | FCmpPred::Ult => {
                        self.ops.push(WasmOp::I32Const(0));
                        self.ops.push(WasmOp::I32LtS);
                    }
                    FCmpPred::Ole | FCmpPred::Ule => {
                        self.ops.push(WasmOp::I32Const(0));
                        self.ops.push(WasmOp::I32LeS);
                    }
                    FCmpPred::Ogt | FCmpPred::Ugt => {
                        self.ops.push(WasmOp::I32Const(0));
                        self.ops.push(WasmOp::I32GtS);
                    }
                    FCmpPred::Oge | FCmpPred::Uge => {
                        self.ops.push(WasmOp::I32Const(0));
                        self.ops.push(WasmOp::I32GeS);
                    }
                    FCmpPred::One | FCmpPred::Ueq => unreachable!(),
                }
            }
        }
        Ok(())
    }

    pub(super) fn emit_fpext_to_f128(
        &mut self,
        src: ValueId,
        src_ty: TypeId,
        depth: usize,
    ) -> Result<(), WasmError> {
        let _ = self.emit_sret_scratch_addr()?;
        let helper = match src_ty {
            TypeId::F16 => {
                self.emit_val(src, depth)?;
                self.ops.push(WasmOp::I32Const(0xFFFF));
                self.ops.push(WasmOp::I32And);
                "__extendhftf2"
            }
            TypeId::F32 => {
                self.emit_val(src, depth)?;
                "__extendsftf2"
            }
            TypeId::F64 => {
                self.emit_val(src, depth)?;
                "__extenddftf2"
            }
            _ => {
                return Err(WasmError::Unsupported(format!(
                    "FPExt `{src_ty}` -> `f128`"
                )));
            }
        };
        self.emit_float_helper_call(helper)?;
        self.emit_f128_sret_load()
    }

    pub(super) fn emit_fptrunc_from_f128(
        &mut self,
        src: ValueId,
        dst_ty: TypeId,
    ) -> Result<(), WasmError> {
        let (lo, hi) = self.emit_val_lo_hi(src)?;
        self.ops.push(WasmOp::LocalGet(lo));
        self.ops.push(WasmOp::LocalGet(hi));
        match dst_ty {
            TypeId::F16 => {
                self.emit_float_helper_call("__trunctfhf2")?;
                self.ops.push(WasmOp::I32Const(0xFFFF));
                self.ops.push(WasmOp::I32And);
                Ok(())
            }
            TypeId::F32 => self.emit_float_helper_call("__trunctfsf2"),
            TypeId::F64 => self.emit_float_helper_call("__trunctfdf2"),
            _ => Err(WasmError::Unsupported(format!(
                "FPTrunc `f128` -> `{dst_ty}`"
            ))),
        }
    }

    pub(super) fn emit_int_to_f128(
        &mut self,
        src: ValueId,
        src_ty: TypeId,
        signed: bool,
        depth: usize,
    ) -> Result<(), WasmError> {
        let _ = self.emit_sret_scratch_addr()?;
        let helper = match src_ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                if signed {
                    self.emit_int_signed(src, src_ty, depth)?;
                    "__floatsitf"
                } else {
                    self.emit_int_unsigned(src, src_ty, depth)?;
                    "__floatunsitf"
                }
            }
            TypeId::I64 => {
                self.emit_val(src, depth)?;
                if signed {
                    "__floatditf"
                } else {
                    "__floatunditf"
                }
            }
            TypeId::I128 => {
                let (lo, hi) = self.emit_val_lo_hi(src)?;
                self.ops.push(WasmOp::LocalGet(lo));
                self.ops.push(WasmOp::LocalGet(hi));
                if signed {
                    "__floattitf"
                } else {
                    "__floatuntitf"
                }
            }
            _ => {
                return Err(WasmError::Unsupported(format!(
                    "int->f128 `{src_ty}` -> `f128`"
                )));
            }
        };
        self.emit_float_helper_call(helper)?;
        self.emit_f128_sret_load()
    }

    pub(super) fn emit_f128_to_int(
        &mut self,
        src: ValueId,
        dst_ty: TypeId,
        signed: bool,
        sat: bool,
    ) -> Result<(), WasmError> {
        let (lo, hi) = self.emit_val_lo_hi(src)?;
        match dst_ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                self.ops.push(WasmOp::LocalGet(lo));
                self.ops.push(WasmOp::LocalGet(hi));
                self.emit_float_helper_call(if signed { "__fixtfsi" } else { "__fixunstfsi" })?;
                if sat && dst_ty != TypeId::I32 {
                    self.clamp_sat_subword_i32(dst_ty, signed);
                }
                self.mask_subword_i32(dst_ty);
                Ok(())
            }
            TypeId::I64 => {
                self.ops.push(WasmOp::LocalGet(lo));
                self.ops.push(WasmOp::LocalGet(hi));
                self.emit_float_helper_call(if signed { "__fixtfdi" } else { "__fixunstfdi" })
            }
            TypeId::I128 => {
                let _ = self.emit_sret_scratch_addr()?;
                self.ops.push(WasmOp::LocalGet(lo));
                self.ops.push(WasmOp::LocalGet(hi));
                self.emit_float_helper_call(if signed { "__fixtfti" } else { "__fixunstfti" })?;
                self.emit_f128_sret_load()
            }
            _ => Err(WasmError::Unsupported(format!(
                "f128->int `f128` -> `{dst_ty}`"
            ))),
        }
    }

    // =========================================================================
    // C-Variadics (`Opcode::VaStart` & Caller-Side Shadow-Stack Vararg Packing)
    // =========================================================================

    /// Lowers `Opcode::VaStart(va_list_ptr)` by storing the callee's trailing
    /// `va_ptr` (`i32`) parameter into `*va_list_ptr`.
    pub(super) fn emit_va_start(&mut self, va_list_ptr: ValueId) -> Result<(), WasmError> {
        let va_ptr = self.va_ptr_param_local.ok_or_else(|| {
            WasmError::InvalidIr(format!(
                "{}: Opcode::VaStart used in non-variadic function",
                self.func.name
            ))
        })?;
        self.emit_val(va_list_ptr, 0)?;
        self.ops.push(WasmOp::LocalGet(va_ptr));
        self.ops.push(WasmOp::I32Store(MemArg {
            align_log2: 2,
            offset: 0,
        }));
        Ok(())
    }

    /// Allocates a 16-byte-aligned anonymous-argument buffer on the linear-memory
    /// shadow stack (`__stack_pointer`), stores each variadic argument in natural
    /// Wasm32 C ABI order/alignment, and returns `Some((va_buf_local, buf_size))`.
    /// Returns `None` when `var_args` is empty (caller passes `0` as `va_ptr`).
    pub(super) fn emit_vararg_buffer_setup(
        &mut self,
        var_args: &[u32],
        depth: usize,
    ) -> Result<Option<(u32, u32)>, WasmError> {
        if var_args.is_empty() {
            return Ok(None);
        }
        let sp_sym = self.env.stack_pointer_sym.ok_or_else(|| {
            WasmError::InvalidIr(format!(
                "{}: missing __stack_pointer for variadic call",
                self.func.name
            ))
        })?;

        let mut offsets = Vec::with_capacity(var_args.len());
        let mut cur = 0u32;
        for &raw in var_args {
            let ty = self.func.values[raw as usize].ty;
            let (sz, al) = vararg_slot_size_align(ty, self.env.features)?;
            cur = (cur + al - 1) & !(al - 1);
            offsets.push((cur, ty));
            cur = cur.checked_add(sz).ok_or_else(|| {
                WasmError::InvalidIr(format!("{}: variadic buffer overflow", self.func.name))
            })?;
        }
        let buf_size = (cur + 15) & !15;
        let va_buf = self.alloc_local(ValType::I32);

        // Decrement `$__stack_pointer` by `buf_size` (16-byte aligned).
        self.ops.push(WasmOp::GlobalGet {
            global_idx: 0,
            sym_idx: sp_sym,
        });
        self.ops.push(WasmOp::I32Const(buf_size as i32));
        self.ops.push(WasmOp::I32Sub);
        self.ops.push(WasmOp::LocalTee(va_buf));
        self.ops.push(WasmOp::GlobalSet {
            global_idx: 0,
            sym_idx: sp_sym,
        });

        // Store each anonymous argument into `[va_buf + off]`.
        for (&raw, &(off, ty)) in var_args.iter().zip(offsets.iter()) {
            let vid = ValueId::new(raw);
            self.emit_store_vararg(va_buf, off, vid, ty, depth)?;
        }

        Ok(Some((va_buf, buf_size)))
    }

    /// Restores `$__stack_pointer` after a variadic call without disturbing any
    /// return values already on the Wasm operand stack.
    pub(super) fn emit_vararg_buffer_teardown(&mut self, va_buf_info: Option<(u32, u32)>) {
        if let Some((va_buf, buf_size)) = va_buf_info {
            let sp_sym = self
                .env
                .stack_pointer_sym
                .expect("stack_pointer_sym imported for variadic call");
            self.ops.push(WasmOp::LocalGet(va_buf));
            self.ops.push(WasmOp::I32Const(buf_size as i32));
            self.ops.push(WasmOp::I32Add);
            self.ops.push(WasmOp::GlobalSet {
                global_idx: 0,
                sym_idx: sp_sym,
            });
        }
    }

    fn emit_store_vararg(
        &mut self,
        va_buf: u32,
        off: u32,
        vid: ValueId,
        ty: TypeId,
        depth: usize,
    ) -> Result<(), WasmError> {
        match ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 => {
                self.ops.push(WasmOp::LocalGet(va_buf));
                self.emit_int_unsigned(vid, ty, depth)?;
                self.ops.push(WasmOp::I32Store(MemArg {
                    align_log2: 2,
                    offset: off,
                }));
            }
            TypeId::F16 => {
                self.ops.push(WasmOp::LocalGet(va_buf));
                self.emit_val(vid, depth)?;
                self.ops.push(WasmOp::I32Const(0xFFFF));
                self.ops.push(WasmOp::I32And);
                self.ops.push(WasmOp::I32Store(MemArg {
                    align_log2: 2,
                    offset: off,
                }));
            }
            TypeId::I32 | TypeId::PTR => {
                self.ops.push(WasmOp::LocalGet(va_buf));
                self.emit_val(vid, depth)?;
                self.ops.push(WasmOp::I32Store(MemArg {
                    align_log2: 2,
                    offset: off,
                }));
            }
            TypeId::F32 => {
                self.ops.push(WasmOp::LocalGet(va_buf));
                self.emit_val(vid, depth)?;
                self.ops.push(WasmOp::F32Store(MemArg {
                    align_log2: 2,
                    offset: off,
                }));
            }
            TypeId::I64 => {
                self.ops.push(WasmOp::LocalGet(va_buf));
                self.emit_val(vid, depth)?;
                self.ops.push(WasmOp::I64Store(MemArg {
                    align_log2: 3,
                    offset: off,
                }));
            }
            TypeId::F64 => {
                self.ops.push(WasmOp::LocalGet(va_buf));
                self.emit_val(vid, depth)?;
                self.ops.push(WasmOp::F64Store(MemArg {
                    align_log2: 3,
                    offset: off,
                }));
            }
            TypeId::I128 | TypeId::F128 => {
                let (lo, hi) = self.emit_val_lo_hi(vid)?;
                self.ops.push(WasmOp::LocalGet(va_buf));
                self.ops.push(WasmOp::LocalGet(lo));
                self.ops.push(WasmOp::I64Store(MemArg {
                    align_log2: 3,
                    offset: off,
                }));
                self.ops.push(WasmOp::LocalGet(va_buf));
                self.ops.push(WasmOp::LocalGet(hi));
                self.ops.push(WasmOp::I64Store(MemArg {
                    align_log2: 3,
                    offset: off + 8,
                }));
            }
            other if other.is_vec() => {
                let vts = lower_type(other, self.env.features)?;
                if vts.len() == 1 {
                    self.ops.push(WasmOp::LocalGet(va_buf));
                    self.emit_val(vid, depth)?;
                    self.ops.push(WasmOp::Simd(SimdOp::V128Store(MemArg {
                        align_log2: 4,
                        offset: off,
                    })));
                } else {
                    let (lo, hi) = self.emit_val_lo_hi(vid)?;
                    self.ops.push(WasmOp::LocalGet(va_buf));
                    self.ops.push(WasmOp::LocalGet(lo));
                    self.ops.push(WasmOp::Simd(SimdOp::V128Store(MemArg {
                        align_log2: 4,
                        offset: off,
                    })));
                    self.ops.push(WasmOp::LocalGet(va_buf));
                    self.ops.push(WasmOp::LocalGet(hi));
                    self.ops.push(WasmOp::Simd(SimdOp::V128Store(MemArg {
                        align_log2: 4,
                        offset: off + 16,
                    })));
                }
            }
            other => {
                let vts = lower_type(other, self.env.features)?;
                let (sub_offs, _) = sret_layout(&vts);
                let mut temps = Vec::with_capacity(vts.len());
                for &vt in &vts {
                    temps.push(self.alloc_local(vt));
                }
                self.emit_val(vid, depth)?;
                for &t in temps.iter().rev() {
                    self.ops.push(WasmOp::LocalSet(t));
                }
                for ((&vt, &so), &t) in vts.iter().zip(sub_offs.iter()).zip(temps.iter()) {
                    self.ops.push(WasmOp::LocalGet(va_buf));
                    self.ops.push(WasmOp::LocalGet(t));
                    self.emit_sret_store_valtype(vt, off + so);
                }
            }
        }
        Ok(())
    }
}

/// Returns `(slot_size, slot_align)` for an anonymous argument packed into the
/// Wasm32 C-variadic shadow-stack buffer.
pub(super) fn vararg_slot_size_align(
    ty: TypeId,
    features: WasmFeatures,
) -> Result<(u32, u32), WasmError> {
    match ty {
        TypeId::I1
        | TypeId::I8
        | TypeId::I16
        | TypeId::I32
        | TypeId::PTR
        | TypeId::F16
        | TypeId::F32 => Ok((4, 4)),
        TypeId::I64 | TypeId::F64 => Ok((8, 8)),
        TypeId::I128 | TypeId::F128 => Ok((16, 16)),
        other if other.is_vec() => {
            let vts = lower_type(other, features)?;
            Ok(((vts.len() as u32) * 16, 16))
        }
        other => {
            let vts = lower_type(other, features)?;
            let (_, total) = sret_layout(&vts);
            let max_al = vts
                .iter()
                .map(|vt| match vt {
                    ValType::I32 | ValType::F32 | ValType::ExnRef => 4u32,
                    ValType::I64 | ValType::F64 => 8u32,
                    ValType::V128 => 16u32,
                })
                .max()
                .unwrap_or(4);
            Ok((total.max(4), max_al))
        }
    }
}
