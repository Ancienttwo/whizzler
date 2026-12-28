//! Vector casts, horizontal reductions, masked lane loads/stores, and
//! direct SIMD128 opcode lookup tables for `wz-wasm`.

use wz_ir::{ICmpPred, Inst, LaneType, Opcode, TypeId, ValueId, VecWidth};

use crate::WasmError;
use crate::encode::{MemArg, ValType, WasmOp};
use crate::encode_simd::SimdOp;

use super::FuncEmitter;

impl<'a> FuncEmitter<'a> {
    /// Vector `Trunc` / `ZExt` / `SExt` / `FPTrunc` / `FPExt` / `SIToFP` / `UIToFP` / `FPToSI*` / `FPToUI*`.
    pub(super) fn emit_vec_cast(
        &mut self,
        op: Opcode,
        src: ValueId,
        src_ty: TypeId,
        dst_ty: TypeId,
    ) -> Result<(), WasmError> {
        self.require_simd128(&format!("vector {op}"))?;
        match (op, src_ty, dst_ty) {
            // --- Integer widenings: V128 -> V256 ---
            (Opcode::SExt, TypeId::V128_I8, TypeId::V256_I16) => self.emit_v128_widen(
                src,
                SimdOp::I16x8ExtendLowI8x16S,
                SimdOp::I16x8ExtendHighI8x16S,
            ),
            (Opcode::ZExt, TypeId::V128_I8, TypeId::V256_I16) => self.emit_v128_widen(
                src,
                SimdOp::I16x8ExtendLowI8x16U,
                SimdOp::I16x8ExtendHighI8x16U,
            ),
            (Opcode::SExt, TypeId::V128_I16, TypeId::V256_I32) => self.emit_v128_widen(
                src,
                SimdOp::I32x4ExtendLowI16x8S,
                SimdOp::I32x4ExtendHighI16x8S,
            ),
            (Opcode::ZExt, TypeId::V128_I16, TypeId::V256_I32) => self.emit_v128_widen(
                src,
                SimdOp::I32x4ExtendLowI16x8U,
                SimdOp::I32x4ExtendHighI16x8U,
            ),
            (Opcode::SExt, TypeId::V128_I32, TypeId::V256_I64) => self.emit_v128_widen(
                src,
                SimdOp::I64x2ExtendLowI32x4S,
                SimdOp::I64x2ExtendHighI32x4S,
            ),
            (Opcode::ZExt, TypeId::V128_I32, TypeId::V256_I64) => self.emit_v128_widen(
                src,
                SimdOp::I64x2ExtendLowI32x4U,
                SimdOp::I64x2ExtendHighI32x4U,
            ),

            // --- Integer truncations: V256 -> V128 ---
            (Opcode::Trunc, TypeId::V256_I16, TypeId::V128_I8) => {
                self.emit_val(src, 0)?;
                self.ops.push(WasmOp::Simd(SimdOp::I8x16Shuffle([
                    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
                ])));
                Ok(())
            }
            (Opcode::Trunc, TypeId::V256_I32, TypeId::V128_I16) => {
                self.emit_val(src, 0)?;
                self.ops.push(WasmOp::Simd(SimdOp::I8x16Shuffle([
                    0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29,
                ])));
                Ok(())
            }
            (Opcode::Trunc, TypeId::V256_I64, TypeId::V128_I32) => {
                self.emit_val(src, 0)?;
                self.ops.push(WasmOp::Simd(SimdOp::I8x16Shuffle([
                    0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27,
                ])));
                Ok(())
            }

            // --- Float widen / narrow ---
            (Opcode::FPExt, TypeId::V128_F32, TypeId::V256_F64) => {
                let v = self.alloc_local(ValType::V128);
                self.emit_val(src, 0)?;
                self.ops.push(WasmOp::LocalTee(v));
                self.ops.push(WasmOp::Simd(SimdOp::F64x2PromoteLowF32x4));
                self.ops.push(WasmOp::LocalGet(v));
                self.ops.push(WasmOp::LocalGet(v));
                self.ops.push(WasmOp::Simd(SimdOp::I8x16Shuffle([
                    8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7,
                ])));
                self.ops.push(WasmOp::Simd(SimdOp::F64x2PromoteLowF32x4));
                Ok(())
            }
            (Opcode::FPTrunc, TypeId::V256_F64, TypeId::V128_F32) => {
                let h = self.materialize_vec_halves(src, src_ty)?;
                self.ops.push(WasmOp::LocalGet(h[0]));
                self.ops.push(WasmOp::Simd(SimdOp::F32x4DemoteF64x2Zero));
                self.ops.push(WasmOp::LocalGet(h[1]));
                self.ops.push(WasmOp::Simd(SimdOp::F32x4DemoteF64x2Zero));
                self.ops.push(WasmOp::Simd(SimdOp::I8x16Shuffle([
                    0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23,
                ])));
                Ok(())
            }

            // --- Int <-> Float ---
            (Opcode::SIToFP, TypeId::V128_I32, TypeId::V128_F32) => {
                self.emit_val(src, 0)?;
                self.ops.push(WasmOp::Simd(SimdOp::F32x4ConvertI32x4S));
                Ok(())
            }
            (Opcode::UIToFP, TypeId::V128_I32, TypeId::V128_F32) => {
                self.emit_val(src, 0)?;
                self.ops.push(WasmOp::Simd(SimdOp::F32x4ConvertI32x4U));
                Ok(())
            }
            (Opcode::FPToSI | Opcode::FPToSISat, TypeId::V128_F32, TypeId::V128_I32) => {
                self.emit_val(src, 0)?;
                self.ops.push(WasmOp::Simd(SimdOp::I32x4TruncSatF32x4S));
                Ok(())
            }
            (Opcode::FPToUI | Opcode::FPToUISat, TypeId::V128_F32, TypeId::V128_I32) => {
                self.emit_val(src, 0)?;
                self.ops.push(WasmOp::Simd(SimdOp::I32x4TruncSatF32x4U));
                Ok(())
            }
            (Opcode::SIToFP | Opcode::UIToFP, TypeId::V128_I32, TypeId::V256_F64) => {
                let cvt = if op == Opcode::SIToFP {
                    SimdOp::F64x2ConvertLowI32x4S
                } else {
                    SimdOp::F64x2ConvertLowI32x4U
                };
                let v = self.alloc_local(ValType::V128);
                self.emit_val(src, 0)?;
                self.ops.push(WasmOp::LocalTee(v));
                self.ops.push(WasmOp::Simd(cvt.clone()));
                self.ops.push(WasmOp::LocalGet(v));
                self.ops.push(WasmOp::LocalGet(v));
                self.ops.push(WasmOp::Simd(SimdOp::I8x16Shuffle([
                    8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7,
                ])));
                self.ops.push(WasmOp::Simd(cvt));
                Ok(())
            }
            (
                Opcode::FPToSI | Opcode::FPToSISat | Opcode::FPToUI | Opcode::FPToUISat,
                TypeId::V256_F64,
                TypeId::V128_I32,
            ) => {
                let cvt = if matches!(op, Opcode::FPToSI | Opcode::FPToSISat) {
                    SimdOp::I32x4TruncSatF64x2SZero
                } else {
                    SimdOp::I32x4TruncSatF64x2UZero
                };
                let h = self.materialize_vec_halves(src, src_ty)?;
                self.ops.push(WasmOp::LocalGet(h[0]));
                self.ops.push(WasmOp::Simd(cvt.clone()));
                self.ops.push(WasmOp::LocalGet(h[1]));
                self.ops.push(WasmOp::Simd(cvt));
                self.ops.push(WasmOp::Simd(SimdOp::I8x16Shuffle([
                    0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23,
                ])));
                Ok(())
            }

            _ => self.emit_vec_cast_lane_wise(op, src, src_ty, dst_ty),
        }
    }

    fn emit_v128_widen(
        &mut self,
        src: ValueId,
        lo_op: SimdOp,
        hi_op: SimdOp,
    ) -> Result<(), WasmError> {
        let v = self.alloc_local(ValType::V128);
        self.emit_val(src, 0)?;
        self.ops.push(WasmOp::LocalTee(v));
        self.ops.push(WasmOp::Simd(lo_op));
        self.ops.push(WasmOp::LocalGet(v));
        self.ops.push(WasmOp::Simd(hi_op));
        Ok(())
    }

    fn emit_vec_cast_lane_wise(
        &mut self,
        op: Opcode,
        src: ValueId,
        src_ty: TypeId,
        dst_ty: TypeId,
    ) -> Result<(), WasmError> {
        let (sw, sl) = Self::vec_parts(src_ty)?;
        let (dw, dl) = Self::vec_parts(dst_ty)?;
        let src_lanes = (sw.bytes() / sl.bytes()) as usize;
        let dst_lanes = (dw.bytes() / dl.bytes()) as usize;
        if src_lanes != dst_lanes {
            return Err(WasmError::Unsupported(format!(
                "vector {op} `{src_ty}` -> `{dst_ty}`"
            )));
        }
        let sh = self.materialize_vec_halves(src, src_ty)?;
        let src_per_128 = (16 / sl.bytes()) as usize;
        let dst_per_128 = (16 / dl.bytes()) as usize;
        let dst_halves = if dw == VecWidth::V256 { 2 } else { 1 };
        let signed_src = matches!(op, Opcode::SExt | Opcode::SIToFP);

        for dh in 0..dst_halves {
            self.ops.push(WasmOp::Simd(SimdOp::V128Const([0u8; 16])));
            for sub in 0..dst_per_128 {
                let g = dh * dst_per_128 + sub;
                let s_half = g / src_per_128;
                let s_sub = (g % src_per_128) as u8;
                self.ops.push(WasmOp::LocalGet(sh[s_half]));
                self.ops
                    .push(WasmOp::Simd(extract_lane_op(sl, s_sub, signed_src)));
                self.emit_scalar_cast_on_stack(op, sl.scalar_type(), dl.scalar_type())?;
                self.ops.push(WasmOp::Simd(replace_lane_op(dl, sub as u8)));
            }
        }
        Ok(())
    }

    fn emit_scalar_cast_on_stack(
        &mut self,
        op: Opcode,
        s: TypeId,
        d: TypeId,
    ) -> Result<(), WasmError> {
        match (op, s, d) {
            (Opcode::Trunc, TypeId::I64, TypeId::I32 | TypeId::I16 | TypeId::I8) => {
                self.ops.push(WasmOp::I32WrapI64);
            }
            (Opcode::Trunc, _, _) => {}
            (Opcode::ZExt, TypeId::I8 | TypeId::I16 | TypeId::I32, TypeId::I64) => {
                self.ops.push(WasmOp::I64ExtendI32U);
            }
            (Opcode::ZExt, _, _) => {}
            (Opcode::SExt, TypeId::I8 | TypeId::I16 | TypeId::I32, TypeId::I64) => {
                self.ops.push(WasmOp::I64ExtendI32S);
            }
            (Opcode::SExt, _, _) => {}
            (Opcode::FPTrunc, TypeId::F64, TypeId::F32) => self.ops.push(WasmOp::F32DemoteF64),
            (Opcode::FPExt, TypeId::F32, TypeId::F64) => self.ops.push(WasmOp::F64PromoteF32),
            (Opcode::SIToFP, TypeId::I8 | TypeId::I16 | TypeId::I32, TypeId::F32) => {
                self.ops.push(WasmOp::F32ConvertI32S);
            }
            (Opcode::SIToFP, TypeId::I8 | TypeId::I16 | TypeId::I32, TypeId::F64) => {
                self.ops.push(WasmOp::F64ConvertI32S);
            }
            (Opcode::SIToFP, TypeId::I64, TypeId::F32) => self.ops.push(WasmOp::F32ConvertI64S),
            (Opcode::SIToFP, TypeId::I64, TypeId::F64) => self.ops.push(WasmOp::F64ConvertI64S),
            (Opcode::UIToFP, TypeId::I8 | TypeId::I16 | TypeId::I32, TypeId::F32) => {
                self.ops.push(WasmOp::F32ConvertI32U);
            }
            (Opcode::UIToFP, TypeId::I8 | TypeId::I16 | TypeId::I32, TypeId::F64) => {
                self.ops.push(WasmOp::F64ConvertI32U);
            }
            (Opcode::UIToFP, TypeId::I64, TypeId::F32) => self.ops.push(WasmOp::F32ConvertI64U),
            (Opcode::UIToFP, TypeId::I64, TypeId::F64) => self.ops.push(WasmOp::F64ConvertI64U),
            (
                Opcode::FPToSI | Opcode::FPToSISat,
                TypeId::F32,
                TypeId::I8 | TypeId::I16 | TypeId::I32,
            ) => self.ops.push(WasmOp::I32TruncSatF32S),
            (
                Opcode::FPToSI | Opcode::FPToSISat,
                TypeId::F64,
                TypeId::I8 | TypeId::I16 | TypeId::I32,
            ) => self.ops.push(WasmOp::I32TruncSatF64S),
            (Opcode::FPToSI | Opcode::FPToSISat, TypeId::F32, TypeId::I64) => {
                self.ops.push(WasmOp::I64TruncSatF32S);
            }
            (Opcode::FPToSI | Opcode::FPToSISat, TypeId::F64, TypeId::I64) => {
                self.ops.push(WasmOp::I64TruncSatF64S);
            }
            (
                Opcode::FPToUI | Opcode::FPToUISat,
                TypeId::F32,
                TypeId::I8 | TypeId::I16 | TypeId::I32,
            ) => self.ops.push(WasmOp::I32TruncSatF32U),
            (
                Opcode::FPToUI | Opcode::FPToUISat,
                TypeId::F64,
                TypeId::I8 | TypeId::I16 | TypeId::I32,
            ) => self.ops.push(WasmOp::I32TruncSatF64U),
            (Opcode::FPToUI | Opcode::FPToUISat, TypeId::F32, TypeId::I64) => {
                self.ops.push(WasmOp::I64TruncSatF32U);
            }
            (Opcode::FPToUI | Opcode::FPToUISat, TypeId::F64, TypeId::I64) => {
                self.ops.push(WasmOp::I64TruncSatF64U);
            }
            _ => {
                return Err(WasmError::Unsupported(format!(
                    "scalar lane cast `{op}` `{s}` -> `{d}`"
                )));
            }
        }
        Ok(())
    }

    pub(super) fn emit_vec_reduce(&mut self, inst: &Inst, res_ty: TypeId) -> Result<(), WasmError> {
        self.require_simd128(&format!("{}", inst.op))?;
        let src = ValueId::new(self.func.inst_raw_operands(inst)[0]);
        let src_ty = self.func.values[src.index()].ty;
        let (w, lane) = Self::vec_parts(src_ty)?;
        let halves = self.materialize_vec_halves(src, src_ty)?;
        let per_128 = (16 / lane.bytes()) as usize;
        let total = if w == VecWidth::V256 {
            per_128 * 2
        } else {
            per_128
        };
        let signed = matches!(inst.op, Opcode::VecReduceMin | Opcode::VecReduceMax);

        let acc_vt = match res_ty {
            TypeId::I64 => ValType::I64,
            TypeId::F32 => ValType::F32,
            TypeId::F64 => ValType::F64,
            _ => ValType::I32,
        };
        let acc = self.alloc_local(acc_vt);
        let cur = self.alloc_local(acc_vt);

        self.ops.push(WasmOp::LocalGet(halves[0]));
        self.ops
            .push(WasmOp::Simd(extract_lane_op(lane, 0, signed)));
        self.ops.push(WasmOp::LocalSet(acc));

        for g in 1..total {
            let h = halves[g / per_128];
            let sub = (g % per_128) as u8;
            self.ops.push(WasmOp::LocalGet(h));
            self.ops
                .push(WasmOp::Simd(extract_lane_op(lane, sub, signed)));
            self.ops.push(WasmOp::LocalSet(cur));

            match (inst.op, acc_vt) {
                (Opcode::VecReduceAdd, ValType::I32) => {
                    self.ops.push(WasmOp::LocalGet(acc));
                    self.ops.push(WasmOp::LocalGet(cur));
                    self.ops.push(WasmOp::I32Add);
                }
                (Opcode::VecReduceAdd, ValType::I64) => {
                    self.ops.push(WasmOp::LocalGet(acc));
                    self.ops.push(WasmOp::LocalGet(cur));
                    self.ops.push(WasmOp::I64Add);
                }
                (Opcode::VecReduceAdd, ValType::F32) => {
                    self.ops.push(WasmOp::LocalGet(acc));
                    self.ops.push(WasmOp::LocalGet(cur));
                    self.ops.push(WasmOp::F32Add);
                }
                (Opcode::VecReduceAdd, ValType::F64) => {
                    self.ops.push(WasmOp::LocalGet(acc));
                    self.ops.push(WasmOp::LocalGet(cur));
                    self.ops.push(WasmOp::F64Add);
                }
                (Opcode::VecReduceAnd, ValType::I32) => {
                    self.ops.push(WasmOp::LocalGet(acc));
                    self.ops.push(WasmOp::LocalGet(cur));
                    self.ops.push(WasmOp::I32And);
                }
                (Opcode::VecReduceAnd, ValType::I64) => {
                    self.ops.push(WasmOp::LocalGet(acc));
                    self.ops.push(WasmOp::LocalGet(cur));
                    self.ops.push(WasmOp::I64And);
                }
                (Opcode::VecReduceOr, ValType::I32) => {
                    self.ops.push(WasmOp::LocalGet(acc));
                    self.ops.push(WasmOp::LocalGet(cur));
                    self.ops.push(WasmOp::I32Or);
                }
                (Opcode::VecReduceOr, ValType::I64) => {
                    self.ops.push(WasmOp::LocalGet(acc));
                    self.ops.push(WasmOp::LocalGet(cur));
                    self.ops.push(WasmOp::I64Or);
                }
                (Opcode::VecReduceXor, ValType::I32) => {
                    self.ops.push(WasmOp::LocalGet(acc));
                    self.ops.push(WasmOp::LocalGet(cur));
                    self.ops.push(WasmOp::I32Xor);
                }
                (Opcode::VecReduceXor, ValType::I64) => {
                    self.ops.push(WasmOp::LocalGet(acc));
                    self.ops.push(WasmOp::LocalGet(cur));
                    self.ops.push(WasmOp::I64Xor);
                }
                (
                    Opcode::VecReduceMin
                    | Opcode::VecReduceMax
                    | Opcode::VecReduceUMin
                    | Opcode::VecReduceUMax,
                    ValType::I32 | ValType::I64,
                ) => {
                    let cmp = match (inst.op, acc_vt) {
                        (Opcode::VecReduceMin, ValType::I32) => WasmOp::I32LtS,
                        (Opcode::VecReduceMax, ValType::I32) => WasmOp::I32GtS,
                        (Opcode::VecReduceUMin, ValType::I32) => WasmOp::I32LtU,
                        (Opcode::VecReduceUMax, ValType::I32) => WasmOp::I32GtU,
                        (Opcode::VecReduceMin, ValType::I64) => WasmOp::I64LtS,
                        (Opcode::VecReduceMax, ValType::I64) => WasmOp::I64GtS,
                        (Opcode::VecReduceUMin, ValType::I64) => WasmOp::I64LtU,
                        (Opcode::VecReduceUMax, ValType::I64) => WasmOp::I64GtU,
                        _ => unreachable!(),
                    };
                    self.ops.push(WasmOp::LocalGet(acc));
                    self.ops.push(WasmOp::LocalGet(cur));
                    self.ops.push(WasmOp::LocalGet(acc));
                    self.ops.push(WasmOp::LocalGet(cur));
                    self.ops.push(cmp);
                    self.ops.push(WasmOp::Select);
                }
                (Opcode::VecReduceMin | Opcode::VecReduceMax, ValType::F32 | ValType::F64) => {
                    self.ops.push(WasmOp::LocalGet(acc));
                    self.ops.push(WasmOp::LocalGet(cur));
                    self.ops.push(match (inst.op, acc_vt) {
                        (Opcode::VecReduceMin, ValType::F32) => WasmOp::F32Min,
                        (Opcode::VecReduceMax, ValType::F32) => WasmOp::F32Max,
                        (Opcode::VecReduceMin, ValType::F64) => WasmOp::F64Min,
                        (Opcode::VecReduceMax, ValType::F64) => WasmOp::F64Max,
                        _ => unreachable!(),
                    });
                }
                _ => {
                    return Err(WasmError::Unsupported(format!(
                        "{} on `{src_ty}`",
                        inst.op
                    )));
                }
            }
            self.ops.push(WasmOp::LocalSet(acc));
        }
        self.ops.push(WasmOp::LocalGet(acc));
        if matches!(res_ty, TypeId::I8 | TypeId::I16) {
            self.mask_subword_i32(res_ty);
        }
        Ok(())
    }

    pub(super) fn emit_vec_masked_load(
        &mut self,
        inst: &Inst,
        res_ty: TypeId,
    ) -> Result<(), WasmError> {
        self.require_simd128("VecMaskedLoad")?;
        let ops = self.func.inst_raw_operands(inst);
        let ptr = ValueId::new(ops[0]);
        let mask = ValueId::new(ops[1]);
        let pass = ValueId::new(ops[2]);
        let (w, lane) = Self::vec_parts(res_ty)?;
        let mask_ty = self.func.values[mask.index()].ty;
        let mh = self.materialize_vec_halves(mask, mask_ty)?;
        let ph = self.materialize_vec_halves(pass, res_ty)?;
        let pl = self.alloc_local(ValType::I32);
        self.emit_val(ptr, 0)?;
        self.ops.push(WasmOp::LocalSet(pl));

        let per_128 = (16 / lane.bytes()) as usize;
        let lb = lane.bytes();
        let halves = if w == VecWidth::V256 { 2 } else { 1 };
        for hi in 0..halves {
            let res = self.alloc_local(ValType::V128);
            self.ops.push(WasmOp::LocalGet(ph[hi]));
            self.ops.push(WasmOp::LocalSet(res));
            for sub in 0..per_128 {
                let off = (hi * per_128 + sub) as u32 * lb;
                self.ops.push(WasmOp::LocalGet(mh[hi]));
                self.ops.push(WasmOp::Simd(extract_lane_op(
                    lane.mask_lane(),
                    sub as u8,
                    true,
                )));
                if lane.mask_lane() == LaneType::I64 {
                    self.ops.push(WasmOp::I64Const(0));
                    self.ops.push(WasmOp::I64LtS);
                } else {
                    self.ops.push(WasmOp::I32Const(0));
                    self.ops.push(WasmOp::I32LtS);
                }
                self.ops.push(WasmOp::IfEmpty);
                self.ops.push(WasmOp::LocalGet(pl));
                self.ops.push(WasmOp::LocalGet(res));
                let ma = MemArg {
                    align_log2: 0,
                    offset: off,
                };
                self.ops.push(WasmOp::Simd(match lb {
                    1 => SimdOp::V128Load8Lane(ma, sub as u8),
                    2 => SimdOp::V128Load16Lane(ma, sub as u8),
                    4 => SimdOp::V128Load32Lane(ma, sub as u8),
                    8 => SimdOp::V128Load64Lane(ma, sub as u8),
                    _ => unreachable!(),
                }));
                self.ops.push(WasmOp::LocalSet(res));
                self.ops.push(WasmOp::End);
            }
            self.ops.push(WasmOp::LocalGet(res));
        }
        Ok(())
    }

    pub(super) fn emit_vec_masked_store(&mut self, inst: &Inst) -> Result<(), WasmError> {
        self.require_simd128("VecMaskedStore")?;
        let ops = self.func.inst_raw_operands(inst);
        let ptr = ValueId::new(ops[0]);
        let mask = ValueId::new(ops[1]);
        let val = ValueId::new(ops[2]);
        let val_ty = self.func.values[val.index()].ty;
        let mask_ty = self.func.values[mask.index()].ty;
        let (w, lane) = Self::vec_parts(val_ty)?;
        let mh = self.materialize_vec_halves(mask, mask_ty)?;
        let vh = self.materialize_vec_halves(val, val_ty)?;
        let pl = self.alloc_local(ValType::I32);
        self.emit_val(ptr, 0)?;
        self.ops.push(WasmOp::LocalSet(pl));

        let per_128 = (16 / lane.bytes()) as usize;
        let lb = lane.bytes();
        let halves = if w == VecWidth::V256 { 2 } else { 1 };
        for hi in 0..halves {
            for sub in 0..per_128 {
                let off = (hi * per_128 + sub) as u32 * lb;
                self.ops.push(WasmOp::LocalGet(mh[hi]));
                self.ops.push(WasmOp::Simd(extract_lane_op(
                    lane.mask_lane(),
                    sub as u8,
                    true,
                )));
                if lane.mask_lane() == LaneType::I64 {
                    self.ops.push(WasmOp::I64Const(0));
                    self.ops.push(WasmOp::I64LtS);
                } else {
                    self.ops.push(WasmOp::I32Const(0));
                    self.ops.push(WasmOp::I32LtS);
                }
                self.ops.push(WasmOp::IfEmpty);
                self.ops.push(WasmOp::LocalGet(pl));
                self.ops.push(WasmOp::LocalGet(vh[hi]));
                let ma = MemArg {
                    align_log2: 0,
                    offset: off,
                };
                self.ops.push(WasmOp::Simd(match lb {
                    1 => SimdOp::V128Store8Lane(ma, sub as u8),
                    2 => SimdOp::V128Store16Lane(ma, sub as u8),
                    4 => SimdOp::V128Store32Lane(ma, sub as u8),
                    8 => SimdOp::V128Store64Lane(ma, sub as u8),
                    _ => unreachable!(),
                }));
                self.ops.push(WasmOp::End);
            }
        }
        Ok(())
    }
}

pub(super) fn direct_v128_binop(op: Opcode, lane: LaneType) -> Option<SimdOp> {
    match (op, lane) {
        (Opcode::Add, LaneType::I8) => Some(SimdOp::I8x16Add),
        (Opcode::Add, LaneType::I16) => Some(SimdOp::I16x8Add),
        (Opcode::Add, LaneType::I32) => Some(SimdOp::I32x4Add),
        (Opcode::Add, LaneType::I64) => Some(SimdOp::I64x2Add),
        (Opcode::Sub, LaneType::I8) => Some(SimdOp::I8x16Sub),
        (Opcode::Sub, LaneType::I16) => Some(SimdOp::I16x8Sub),
        (Opcode::Sub, LaneType::I32) => Some(SimdOp::I32x4Sub),
        (Opcode::Sub, LaneType::I64) => Some(SimdOp::I64x2Sub),
        (Opcode::Mul, LaneType::I16) => Some(SimdOp::I16x8Mul),
        (Opcode::Mul, LaneType::I32) => Some(SimdOp::I32x4Mul),
        (Opcode::Mul, LaneType::I64) => Some(SimdOp::I64x2Mul),
        (Opcode::And, _) => Some(SimdOp::V128And),
        (Opcode::Or, _) => Some(SimdOp::V128Or),
        (Opcode::Xor, _) => Some(SimdOp::V128Xor),
        (Opcode::VecAddSatS, LaneType::I8) => Some(SimdOp::I8x16AddSatS),
        (Opcode::VecAddSatS, LaneType::I16) => Some(SimdOp::I16x8AddSatS),
        (Opcode::VecAddSatU, LaneType::I8) => Some(SimdOp::I8x16AddSatU),
        (Opcode::VecAddSatU, LaneType::I16) => Some(SimdOp::I16x8AddSatU),
        (Opcode::VecSubSatS, LaneType::I8) => Some(SimdOp::I8x16SubSatS),
        (Opcode::VecSubSatS, LaneType::I16) => Some(SimdOp::I16x8SubSatS),
        (Opcode::VecSubSatU, LaneType::I8) => Some(SimdOp::I8x16SubSatU),
        (Opcode::VecSubSatU, LaneType::I16) => Some(SimdOp::I16x8SubSatU),
        (Opcode::FAdd, LaneType::F32) => Some(SimdOp::F32x4Add),
        (Opcode::FAdd, LaneType::F64) => Some(SimdOp::F64x2Add),
        (Opcode::FSub, LaneType::F32) => Some(SimdOp::F32x4Sub),
        (Opcode::FSub, LaneType::F64) => Some(SimdOp::F64x2Sub),
        (Opcode::FMul, LaneType::F32) => Some(SimdOp::F32x4Mul),
        (Opcode::FMul, LaneType::F64) => Some(SimdOp::F64x2Mul),
        (Opcode::FDiv, LaneType::F32) => Some(SimdOp::F32x4Div),
        (Opcode::FDiv, LaneType::F64) => Some(SimdOp::F64x2Div),
        _ => None,
    }
}

pub(super) fn direct_v128_shift(op: Opcode, lane: LaneType) -> Option<SimdOp> {
    match (op, lane) {
        (Opcode::Shl, LaneType::I8) => Some(SimdOp::I8x16Shl),
        (Opcode::Shl, LaneType::I16) => Some(SimdOp::I16x8Shl),
        (Opcode::Shl, LaneType::I32) => Some(SimdOp::I32x4Shl),
        (Opcode::Shl, LaneType::I64) => Some(SimdOp::I64x2Shl),
        (Opcode::LShr, LaneType::I8) => Some(SimdOp::I8x16ShrU),
        (Opcode::LShr, LaneType::I16) => Some(SimdOp::I16x8ShrU),
        (Opcode::LShr, LaneType::I32) => Some(SimdOp::I32x4ShrU),
        (Opcode::LShr, LaneType::I64) => Some(SimdOp::I64x2ShrU),
        (Opcode::AShr, LaneType::I8) => Some(SimdOp::I8x16ShrS),
        (Opcode::AShr, LaneType::I16) => Some(SimdOp::I16x8ShrS),
        (Opcode::AShr, LaneType::I32) => Some(SimdOp::I32x4ShrS),
        (Opcode::AShr, LaneType::I64) => Some(SimdOp::I64x2ShrS),
        _ => None,
    }
}

pub(super) fn direct_v128_unop(op: Opcode, lane: LaneType) -> Option<SimdOp> {
    match (op, lane) {
        (Opcode::Neg, LaneType::I8) => Some(SimdOp::I8x16Neg),
        (Opcode::Neg, LaneType::I16) => Some(SimdOp::I16x8Neg),
        (Opcode::Neg, LaneType::I32) => Some(SimdOp::I32x4Neg),
        (Opcode::Neg, LaneType::I64) => Some(SimdOp::I64x2Neg),
        (Opcode::Not, _) => Some(SimdOp::V128Not),
        (Opcode::Popcnt | Opcode::VecPopcnt, LaneType::I8) => Some(SimdOp::I8x16Popcnt),
        (Opcode::FNeg, LaneType::F32) => Some(SimdOp::F32x4Neg),
        (Opcode::FNeg, LaneType::F64) => Some(SimdOp::F64x2Neg),
        (Opcode::FAbs, LaneType::F32) => Some(SimdOp::F32x4Abs),
        (Opcode::FAbs, LaneType::F64) => Some(SimdOp::F64x2Abs),
        (Opcode::FSqrt, LaneType::F32) => Some(SimdOp::F32x4Sqrt),
        (Opcode::FSqrt, LaneType::F64) => Some(SimdOp::F64x2Sqrt),
        (Opcode::FCeil, LaneType::F32) => Some(SimdOp::F32x4Ceil),
        (Opcode::FCeil, LaneType::F64) => Some(SimdOp::F64x2Ceil),
        (Opcode::FFloor, LaneType::F32) => Some(SimdOp::F32x4Floor),
        (Opcode::FFloor, LaneType::F64) => Some(SimdOp::F64x2Floor),
        (Opcode::FTrunc, LaneType::F32) => Some(SimdOp::F32x4Trunc),
        (Opcode::FTrunc, LaneType::F64) => Some(SimdOp::F64x2Trunc),
        _ => None,
    }
}

pub(super) fn direct_v128_icmp(pred: ICmpPred, lane: LaneType) -> Result<SimdOp, WasmError> {
    let op = match (lane, pred) {
        (LaneType::I8, ICmpPred::Eq) => SimdOp::I8x16Eq,
        (LaneType::I8, ICmpPred::Ne) => SimdOp::I8x16Ne,
        (LaneType::I8, ICmpPred::Slt) => SimdOp::I8x16LtS,
        (LaneType::I8, ICmpPred::Ult) => SimdOp::I8x16LtU,
        (LaneType::I8, ICmpPred::Sgt) => SimdOp::I8x16GtS,
        (LaneType::I8, ICmpPred::Ugt) => SimdOp::I8x16GtU,
        (LaneType::I8, ICmpPred::Sle) => SimdOp::I8x16LeS,
        (LaneType::I8, ICmpPred::Ule) => SimdOp::I8x16LeU,
        (LaneType::I8, ICmpPred::Sge) => SimdOp::I8x16GeS,
        (LaneType::I8, ICmpPred::Uge) => SimdOp::I8x16GeU,

        (LaneType::I16, ICmpPred::Eq) => SimdOp::I16x8Eq,
        (LaneType::I16, ICmpPred::Ne) => SimdOp::I16x8Ne,
        (LaneType::I16, ICmpPred::Slt) => SimdOp::I16x8LtS,
        (LaneType::I16, ICmpPred::Ult) => SimdOp::I16x8LtU,
        (LaneType::I16, ICmpPred::Sgt) => SimdOp::I16x8GtS,
        (LaneType::I16, ICmpPred::Ugt) => SimdOp::I16x8GtU,
        (LaneType::I16, ICmpPred::Sle) => SimdOp::I16x8LeS,
        (LaneType::I16, ICmpPred::Ule) => SimdOp::I16x8LeU,
        (LaneType::I16, ICmpPred::Sge) => SimdOp::I16x8GeS,
        (LaneType::I16, ICmpPred::Uge) => SimdOp::I16x8GeU,

        (LaneType::I32, ICmpPred::Eq) => SimdOp::I32x4Eq,
        (LaneType::I32, ICmpPred::Ne) => SimdOp::I32x4Ne,
        (LaneType::I32, ICmpPred::Slt) => SimdOp::I32x4LtS,
        (LaneType::I32, ICmpPred::Ult) => SimdOp::I32x4LtU,
        (LaneType::I32, ICmpPred::Sgt) => SimdOp::I32x4GtS,
        (LaneType::I32, ICmpPred::Ugt) => SimdOp::I32x4GtU,
        (LaneType::I32, ICmpPred::Sle) => SimdOp::I32x4LeS,
        (LaneType::I32, ICmpPred::Ule) => SimdOp::I32x4LeU,
        (LaneType::I32, ICmpPred::Sge) => SimdOp::I32x4GeS,
        (LaneType::I32, ICmpPred::Uge) => SimdOp::I32x4GeU,

        (LaneType::I64, ICmpPred::Eq) => SimdOp::I64x2Eq,
        (LaneType::I64, ICmpPred::Ne) => SimdOp::I64x2Ne,
        (LaneType::I64, ICmpPred::Slt) => SimdOp::I64x2LtS,
        (LaneType::I64, ICmpPred::Sgt) => SimdOp::I64x2GtS,
        (LaneType::I64, ICmpPred::Sle) => SimdOp::I64x2LeS,
        (LaneType::I64, ICmpPred::Sge) => SimdOp::I64x2GeS,

        _ => {
            return Err(WasmError::Unsupported(format!(
                "vector ICmp {pred:?} on lane `{lane}`"
            )));
        }
    };
    Ok(op)
}

pub(super) fn extract_lane_op(lane: LaneType, idx: u8, signed: bool) -> SimdOp {
    match lane {
        LaneType::I8 => {
            if signed {
                SimdOp::I8x16ExtractLaneS(idx)
            } else {
                SimdOp::I8x16ExtractLaneU(idx)
            }
        }
        LaneType::I16 => {
            if signed {
                SimdOp::I16x8ExtractLaneS(idx)
            } else {
                SimdOp::I16x8ExtractLaneU(idx)
            }
        }
        LaneType::I32 => SimdOp::I32x4ExtractLane(idx),
        LaneType::I64 => SimdOp::I64x2ExtractLane(idx),
        LaneType::F32 => SimdOp::F32x4ExtractLane(idx),
        LaneType::F64 => SimdOp::F64x2ExtractLane(idx),
        LaneType::F16 => unreachable!(),
    }
}

pub(super) fn replace_lane_op(lane: LaneType, idx: u8) -> SimdOp {
    match lane {
        LaneType::I8 => SimdOp::I8x16ReplaceLane(idx),
        LaneType::I16 => SimdOp::I16x8ReplaceLane(idx),
        LaneType::I32 => SimdOp::I32x4ReplaceLane(idx),
        LaneType::I64 => SimdOp::I64x2ReplaceLane(idx),
        LaneType::F32 => SimdOp::F32x4ReplaceLane(idx),
        LaneType::F64 => SimdOp::F64x2ReplaceLane(idx),
        LaneType::F16 => unreachable!(),
    }
}

pub(super) fn splat_u32_bytes(v: u32) -> [u8; 16] {
    let b = v.to_le_bytes();
    [
        b[0], b[1], b[2], b[3], b[0], b[1], b[2], b[3], b[0], b[1], b[2], b[3], b[0], b[1], b[2],
        b[3],
    ]
}

pub(super) fn splat_u64_bytes(v: u64) -> [u8; 16] {
    let b = v.to_le_bytes();
    [
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[0], b[1], b[2], b[3], b[4], b[5], b[6],
        b[7],
    ]
}

pub(super) fn splat_f32_bytes(v: f32) -> [u8; 16] {
    splat_u32_bytes(v.to_bits())
}

pub(super) fn splat_f64_bytes(v: f64) -> [u8; 16] {
    splat_u64_bytes(v.to_bits())
}
