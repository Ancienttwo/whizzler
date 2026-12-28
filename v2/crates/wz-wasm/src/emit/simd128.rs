//! WebAssembly fixed-width SIMD128 (`0xFD`) and Relaxed SIMD (`0xFD 0x100..=0x113`)
//! lowering for 128-bit (`V128_*`) and split 256-bit (`V256_*` -> `(V128, V128)`)
//! `wz-ir` vector operations and [`Opcode::WasmSimd`].

use wz_ir::{
    ConstData, FCmpPred, ICmpPred, Inst, InstFlags, LaneType, Opcode, TypeId, ValueId, VecWidth,
    WasmSimdOp,
};

use crate::WasmError;
use crate::encode::{ValType, WasmOp};
use crate::encode_simd::SimdOp;

use super::FuncEmitter;
use super::simd128_ext::{
    direct_v128_binop, direct_v128_icmp, direct_v128_shift, direct_v128_unop, extract_lane_op,
    replace_lane_op, splat_f32_bytes, splat_f64_bytes, splat_u32_bytes, splat_u64_bytes,
};

impl<'a> FuncEmitter<'a> {
    pub(super) fn require_simd128(&self, what: &str) -> Result<(), WasmError> {
        if self.env.features.simd128 {
            Ok(())
        } else {
            Err(WasmError::Unsupported(format!(
                "{}: {what} requires `+simd128` target feature",
                self.func.name
            )))
        }
    }

    fn require_relaxed_simd(&self, what: &str) -> Result<(), WasmError> {
        if self.env.features.simd128 && self.env.features.relaxed_simd {
            Ok(())
        } else {
            Err(WasmError::Unsupported(format!(
                "{}: {what} requires `+simd128,+relaxed-simd` target features",
                self.func.name
            )))
        }
    }

    /// Returns `(VecWidth, LaneType)` for a supported SIMD vector type.
    pub(super) fn vec_parts(ty: TypeId) -> Result<(VecWidth, LaneType), WasmError> {
        match ty.vec_info() {
            Some((w @ (VecWidth::V128 | VecWidth::V256), l, _)) if l != LaneType::F16 => Ok((w, l)),
            _ => Err(WasmError::Unsupported(format!(
                "unsupported wasm32 SIMD vector type `{ty}`"
            ))),
        }
    }

    /// Evaluates a `V128` or `V256` operand into 1 or 2 `ValType::V128` local indices.
    pub(super) fn materialize_vec_halves(
        &mut self,
        vid: ValueId,
        ty: TypeId,
    ) -> Result<Vec<u32>, WasmError> {
        let (w, _) = Self::vec_parts(ty)?;
        match w {
            VecWidth::V128 => {
                let l = self.alloc_local(ValType::V128);
                self.emit_val(vid, 0)?;
                self.ops.push(WasmOp::LocalSet(l));
                Ok(vec![l])
            }
            VecWidth::V256 => {
                let l0 = self.alloc_local(ValType::V128);
                let l1 = self.alloc_local(ValType::V128);
                self.emit_val(vid, 0)?;
                self.ops.push(WasmOp::LocalSet(l1));
                self.ops.push(WasmOp::LocalSet(l0));
                Ok(vec![l0, l1])
            }
            VecWidth::V512 => Err(WasmError::Unsupported(format!("V512 `{ty}`"))),
        }
    }

    pub(super) fn emit_const_vec(&mut self, inst: &Inst, res_ty: TypeId) -> Result<(), WasmError> {
        self.require_simd128("ConstVec")?;
        let cd = self
            .func
            .aux_consts
            .get(inst.ops_start as usize)
            .ok_or_else(|| WasmError::InvalidIr("ConstVec aux out of bounds".into()))?;
        let ConstData::Vec { bytes, len } = *cd else {
            return Err(WasmError::InvalidIr("ConstVec expected ConstData::Vec".into()));
        };
        let slice = &bytes[..(len as usize).min(bytes.len())];
        let (w, _) = Self::vec_parts(res_ty)?;
        match w {
            VecWidth::V128 => {
                let mut arr = [0u8; 16];
                let n = slice.len().min(16);
                arr[..n].copy_from_slice(&slice[..n]);
                self.ops.push(WasmOp::Simd(SimdOp::V128Const(arr)));
            }
            VecWidth::V256 => {
                let mut lo = [0u8; 16];
                let mut hi = [0u8; 16];
                let n0 = slice.len().min(16);
                lo[..n0].copy_from_slice(&slice[..n0]);
                if slice.len() > 16 {
                    let n1 = (slice.len() - 16).min(16);
                    hi[..n1].copy_from_slice(&slice[16..16 + n1]);
                }
                self.ops.push(WasmOp::Simd(SimdOp::V128Const(lo)));
                self.ops.push(WasmOp::Simd(SimdOp::V128Const(hi)));
            }
            VecWidth::V512 => return Err(WasmError::Unsupported("ConstVec V512".into())),
        }
        Ok(())
    }

    pub(super) fn emit_vec_load(
        &mut self,
        ptr: ValueId,
        ty: TypeId,
        align: u32,
        depth: usize,
    ) -> Result<(), WasmError> {
        self.require_simd128("vector Load")?;
        let (w, _) = Self::vec_parts(ty)?;
        match w {
            VecWidth::V128 => {
                self.emit_val(ptr, depth)?;
                self.ops
                    .push(WasmOp::Simd(SimdOp::V128Load(Self::memarg(align, 4, 0))));
            }
            VecWidth::V256 => {
                let pl = self.alloc_local(ValType::I32);
                self.emit_val(ptr, depth)?;
                self.ops.push(WasmOp::LocalTee(pl));
                self.ops
                    .push(WasmOp::Simd(SimdOp::V128Load(Self::memarg(align, 4, 0))));
                self.ops.push(WasmOp::LocalGet(pl));
                self.ops
                    .push(WasmOp::Simd(SimdOp::V128Load(Self::memarg(align, 4, 16))));
            }
            VecWidth::V512 => return Err(WasmError::Unsupported(format!("Load `{ty}`"))),
        }
        Ok(())
    }

    pub(super) fn emit_vec_store(
        &mut self,
        ptr: ValueId,
        val: ValueId,
        ty: TypeId,
        align: u32,
    ) -> Result<(), WasmError> {
        self.require_simd128("vector Store")?;
        let (w, _) = Self::vec_parts(ty)?;
        match w {
            VecWidth::V128 => {
                self.emit_val(ptr, 0)?;
                self.emit_val(val, 0)?;
                self.ops
                    .push(WasmOp::Simd(SimdOp::V128Store(Self::memarg(align, 4, 0))));
            }
            VecWidth::V256 => {
                let pl = self.alloc_local(ValType::I32);
                let halves = self.materialize_vec_halves(val, ty)?;
                self.emit_val(ptr, 0)?;
                self.ops.push(WasmOp::LocalTee(pl));
                self.ops.push(WasmOp::LocalGet(halves[0]));
                self.ops
                    .push(WasmOp::Simd(SimdOp::V128Store(Self::memarg(align, 4, 0))));
                self.ops.push(WasmOp::LocalGet(pl));
                self.ops.push(WasmOp::LocalGet(halves[1]));
                self.ops
                    .push(WasmOp::Simd(SimdOp::V128Store(Self::memarg(align, 4, 16))));
            }
            VecWidth::V512 => return Err(WasmError::Unsupported(format!("Store `{ty}`"))),
        }
        Ok(())
    }

    pub(super) fn emit_vec_bitcast(
        &mut self,
        src: ValueId,
        src_ty: TypeId,
        dst_ty: TypeId,
        depth: usize,
    ) -> Result<(), WasmError> {
        self.require_simd128("vector Bitcast")?;
        let src_w = src_ty.vec_info().map(|(w, _, _)| w);
        let dst_w = dst_ty.vec_info().map(|(w, _, _)| w);
        if src_w.is_some() && src_w == dst_w {
            self.emit_val(src, depth)?;
            return Ok(());
        }
        match (src_ty, dst_ty) {
            (TypeId::I128, _) if dst_w == Some(VecWidth::V128) => {
                let (lo, hi) = self.emit_val_lo_hi(src)?;
                self.ops.push(WasmOp::LocalGet(lo));
                self.ops.push(WasmOp::Simd(SimdOp::I64x2Splat));
                self.ops.push(WasmOp::LocalGet(hi));
                self.ops.push(WasmOp::Simd(SimdOp::I64x2ReplaceLane(1)));
                Ok(())
            }
            (_, TypeId::I128) if src_w == Some(VecWidth::V128) => {
                let v = self.alloc_local(ValType::V128);
                self.emit_val(src, depth)?;
                self.ops.push(WasmOp::LocalTee(v));
                self.ops.push(WasmOp::Simd(SimdOp::I64x2ExtractLane(0)));
                self.ops.push(WasmOp::LocalGet(v));
                self.ops.push(WasmOp::Simd(SimdOp::I64x2ExtractLane(1)));
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!(
                "Bitcast `{src_ty}` -> `{dst_ty}`"
            ))),
        }
    }

    pub(super) fn emit_vec_scalar_select(
        &mut self,
        cond: ValueId,
        tval: ValueId,
        fval: ValueId,
        res_ty: TypeId,
        depth: usize,
    ) -> Result<(), WasmError> {
        self.require_simd128("vector Select")?;
        let (w, _) = Self::vec_parts(res_ty)?;
        match w {
            VecWidth::V128 => {
                self.emit_val(tval, depth)?;
                self.emit_val(fval, depth)?;
                self.emit_int_unsigned(cond, TypeId::I1, depth)?;
                self.ops.push(WasmOp::Select);
            }
            VecWidth::V256 => {
                let th = self.materialize_vec_halves(tval, res_ty)?;
                let fh = self.materialize_vec_halves(fval, res_ty)?;
                let cl = self.alloc_local(ValType::I32);
                self.emit_int_unsigned(cond, TypeId::I1, depth)?;
                self.ops.push(WasmOp::LocalSet(cl));
                for i in 0..2 {
                    self.ops.push(WasmOp::LocalGet(th[i]));
                    self.ops.push(WasmOp::LocalGet(fh[i]));
                    self.ops.push(WasmOp::LocalGet(cl));
                    self.ops.push(WasmOp::Select);
                }
            }
            VecWidth::V512 => return Err(WasmError::Unsupported("V512 Select".into())),
        }
        Ok(())
    }

    pub(super) fn emit_vec_splat(
        &mut self,
        inst: &Inst,
        res_ty: TypeId,
        depth: usize,
    ) -> Result<(), WasmError> {
        self.require_simd128("VecSplat")?;
        let (w, lane) = Self::vec_parts(res_ty)?;
        let scalar = ValueId::new(self.func.inst_raw_operands(inst)[0]);
        let splat_op = match lane {
            LaneType::I8 => SimdOp::I8x16Splat,
            LaneType::I16 => SimdOp::I16x8Splat,
            LaneType::I32 => SimdOp::I32x4Splat,
            LaneType::I64 => SimdOp::I64x2Splat,
            LaneType::F32 => SimdOp::F32x4Splat,
            LaneType::F64 => SimdOp::F64x2Splat,
            LaneType::F16 => return Err(WasmError::Unsupported("F16 VecSplat".into())),
        };
        match w {
            VecWidth::V128 => {
                self.emit_val(scalar, depth)?;
                self.ops.push(WasmOp::Simd(splat_op));
            }
            VecWidth::V256 => {
                let v = self.alloc_local(ValType::V128);
                self.emit_val(scalar, depth)?;
                self.ops.push(WasmOp::Simd(splat_op));
                self.ops.push(WasmOp::LocalTee(v));
                self.ops.push(WasmOp::LocalGet(v));
            }
            VecWidth::V512 => return Err(WasmError::Unsupported("V512 VecSplat".into())),
        }
        Ok(())
    }

    pub(super) fn emit_vec_extract_lane(&mut self, inst: &Inst) -> Result<(), WasmError> {
        self.require_simd128("VecExtractLane")?;
        let vec = ValueId::new(self.func.inst_raw_operands(inst)[0]);
        let vec_ty = self.func.values[vec.index()].ty;
        let (w, lane) = Self::vec_parts(vec_ty)?;
        let lanes_per_128 = (16 / lane.bytes()) as u8;
        let idx = inst.aux as u8;
        let (half_idx, sub_lane) = if w == VecWidth::V256 && idx >= lanes_per_128 {
            (1usize, idx - lanes_per_128)
        } else {
            (0usize, idx)
        };
        if w == VecWidth::V128 {
            self.emit_val(vec, 0)?;
        } else {
            let halves = self.materialize_vec_halves(vec, vec_ty)?;
            self.ops.push(WasmOp::LocalGet(halves[half_idx]));
        }
        self.ops.push(WasmOp::Simd(match lane {
            LaneType::I8 => SimdOp::I8x16ExtractLaneU(sub_lane),
            LaneType::I16 => SimdOp::I16x8ExtractLaneU(sub_lane),
            LaneType::I32 => SimdOp::I32x4ExtractLane(sub_lane),
            LaneType::I64 => SimdOp::I64x2ExtractLane(sub_lane),
            LaneType::F32 => SimdOp::F32x4ExtractLane(sub_lane),
            LaneType::F64 => SimdOp::F64x2ExtractLane(sub_lane),
            LaneType::F16 => return Err(WasmError::Unsupported("F16 VecExtractLane".into())),
        }));
        Ok(())
    }

    pub(super) fn emit_vec_insert_lane(
        &mut self,
        inst: &Inst,
        res_ty: TypeId,
    ) -> Result<(), WasmError> {
        self.require_simd128("VecInsertLane")?;
        let ops = self.func.inst_raw_operands(inst);
        let vec = ValueId::new(ops[0]);
        let scalar = ValueId::new(ops[1]);
        let (w, lane) = Self::vec_parts(res_ty)?;
        let lanes_per_128 = (16 / lane.bytes()) as u8;
        let idx = inst.aux as u8;
        let replace = |sub: u8| match lane {
            LaneType::I8 => SimdOp::I8x16ReplaceLane(sub),
            LaneType::I16 => SimdOp::I16x8ReplaceLane(sub),
            LaneType::I32 => SimdOp::I32x4ReplaceLane(sub),
            LaneType::I64 => SimdOp::I64x2ReplaceLane(sub),
            LaneType::F32 => SimdOp::F32x4ReplaceLane(sub),
            LaneType::F64 => SimdOp::F64x2ReplaceLane(sub),
            LaneType::F16 => unreachable!(),
        };
        if w == VecWidth::V128 {
            self.emit_val(vec, 0)?;
            self.emit_val(scalar, 0)?;
            self.ops.push(WasmOp::Simd(replace(idx)));
        } else {
            let halves = self.materialize_vec_halves(vec, res_ty)?;
            if idx < lanes_per_128 {
                self.ops.push(WasmOp::LocalGet(halves[0]));
                self.emit_val(scalar, 0)?;
                self.ops.push(WasmOp::Simd(replace(idx)));
                self.ops.push(WasmOp::LocalGet(halves[1]));
            } else {
                self.ops.push(WasmOp::LocalGet(halves[0]));
                self.ops.push(WasmOp::LocalGet(halves[1]));
                self.emit_val(scalar, 0)?;
                self.ops.push(WasmOp::Simd(replace(idx - lanes_per_128)));
            }
        }
        Ok(())
    }

    pub(super) fn emit_vec_shuffle(
        &mut self,
        inst: &Inst,
        res_ty: TypeId,
    ) -> Result<(), WasmError> {
        self.require_simd128("VecShuffle")?;
        let ops = self.func.inst_raw_operands(inst);
        let a = ValueId::new(ops[0]);
        let b = ValueId::new(ops[1]);
        let src_ty = self.func.values[a.index()].ty;
        let (src_w, src_lane) = Self::vec_parts(src_ty)?;
        let (dst_w, dst_lane) = Self::vec_parts(res_ty)?;
        if src_lane != dst_lane {
            return Err(WasmError::InvalidIr(format!(
                "VecShuffle lane mismatch `{src_ty}` -> `{res_ty}`"
            )));
        }
        let lane_bytes = src_lane.bytes() as usize;
        let mask = *self
            .func
            .aux_shuffles
            .get(inst.aux as usize)
            .ok_or_else(|| WasmError::InvalidIr("VecShuffle aux out of bounds".into()))?;

        if src_w == VecWidth::V128 && dst_w == VecWidth::V128 {
            let mut byte_mask = [0u8; 16];
            for (out_lane, &src_idx) in mask.lanes.iter().enumerate() {
                let base_out = out_lane * lane_bytes;
                let s = if (src_idx as usize) * lane_bytes + lane_bytes <= 32 {
                    (src_idx as usize) * lane_bytes
                } else {
                    0
                };
                for k in 0..lane_bytes {
                    if base_out + k < 16 {
                        byte_mask[base_out + k] = (s + k) as u8;
                    }
                }
            }
            self.emit_val(a, 0)?;
            self.emit_val(b, 0)?;
            self.ops.push(WasmOp::Simd(SimdOp::I8x16Shuffle(byte_mask)));
            return Ok(());
        }

        // General multi-half shuffle (`V128`/`V256` sources -> `V128`/`V256` dest).
        let ah = self.materialize_vec_halves(a, src_ty)?;
        let bh = self.materialize_vec_halves(b, src_ty)?;
        let mut src_halves = Vec::with_capacity(4);
        src_halves.extend_from_slice(&ah);
        src_halves.extend_from_slice(&bh);

        let dst_halves = if dst_w == VecWidth::V256 { 2 } else { 1 };
        let lanes_per_128 = 16 / lane_bytes;

        for dh in 0..dst_halves {
            // Map each of the 16 output bytes to `(src_half_idx, byte_in_half)`.
            let mut targets = [(0usize, 0u8); 16];
            for l in 0..lanes_per_128 {
                let global_l = dh * lanes_per_128 + l;
                let src_l = mask.lanes.get(global_l).copied().unwrap_or(0) as usize;
                let global_byte = src_l * lane_bytes;
                let (sh, sb) = if global_byte / 16 < src_halves.len() {
                    (global_byte / 16, (global_byte % 16) as u8)
                } else {
                    (0, 0)
                };
                for k in 0..lane_bytes {
                    targets[l * lane_bytes + k] = (sh, sb + k as u8);
                }
            }
            self.emit_shuffle_from_halves(&src_halves, &targets);
        }
        Ok(())
    }

    /// Emits a single `v128` result selecting 16 bytes from up to 4 source `v128` locals.
    fn emit_shuffle_from_halves(&mut self, src_halves: &[u32], targets: &[(usize, u8); 16]) {
        // Fast path when all bytes come from at most 2 distinct source halves.
        let mut used: Vec<usize> = Vec::new();
        for &(sh, _) in targets {
            if !used.contains(&sh) {
                used.push(sh);
            }
        }
        if used.len() <= 2 {
            let h0 = used[0];
            let h1 = if used.len() == 2 { used[1] } else { h0 };
            let mut byte_mask = [0u8; 16];
            for (i, &(sh, sb)) in targets.iter().enumerate() {
                byte_mask[i] = if sh == h0 { sb } else { 16 + sb };
            }
            self.ops.push(WasmOp::LocalGet(src_halves[h0]));
            self.ops.push(WasmOp::LocalGet(src_halves[h1]));
            self.ops.push(WasmOp::Simd(SimdOp::I8x16Shuffle(byte_mask)));
            return;
        }
        // General path (3 or 4 source halves): merge pairs (0,1) and (2,3), then merge results.
        let mut mask01 = [0u8; 16];
        let mut mask23 = [0u8; 16];
        let mut mask_final = [0u8; 16];
        for (i, &(sh, sb)) in targets.iter().enumerate() {
            if sh < 2 {
                mask01[i] = (sh as u8) * 16 + sb;
                mask_final[i] = i as u8;
            } else {
                mask23[i] = ((sh - 2) as u8) * 16 + sb;
                mask_final[i] = 16 + (i as u8);
            }
        }
        self.ops.push(WasmOp::LocalGet(src_halves[0]));
        self.ops.push(WasmOp::LocalGet(src_halves[1]));
        self.ops.push(WasmOp::Simd(SimdOp::I8x16Shuffle(mask01)));
        self.ops.push(WasmOp::LocalGet(src_halves[2]));
        self.ops
            .push(WasmOp::LocalGet(*src_halves.get(3).unwrap_or(&src_halves[2])));
        self.ops.push(WasmOp::Simd(SimdOp::I8x16Shuffle(mask23)));
        self.ops
            .push(WasmOp::Simd(SimdOp::I8x16Shuffle(mask_final)));
    }

    pub(super) fn emit_vec_swizzle(
        &mut self,
        inst: &Inst,
        res_ty: TypeId,
    ) -> Result<(), WasmError> {
        self.require_simd128("VecSwizzle")?;
        let ops = self.func.inst_raw_operands(inst);
        let table = ValueId::new(ops[0]);
        let idx = ValueId::new(ops[1]);
        if res_ty == TypeId::V128_I8 {
            self.emit_val(table, 0)?;
            self.emit_val(idx, 0)?;
            self.ops.push(WasmOp::Simd(SimdOp::I8x16Swizzle));
            return Ok(());
        }
        Err(WasmError::Unsupported(format!("VecSwizzle on `{res_ty}`")))
    }

    /// Emits `WasmSimd` (`WasmSimdOp` 0..=21).
    pub(super) fn emit_wasm_simd(&mut self, inst: &Inst, res_ty: TypeId) -> Result<(), WasmError> {
        let sub = WasmSimdOp::from_u16(inst.aux)
            .ok_or_else(|| WasmError::InvalidIr(format!("invalid WasmSimdOp {}", inst.aux)))?;
        let ops = self.func.inst_raw_operands(inst);
        let arg0_ty = self.func.values[ops[0] as usize].ty;

        let is_relaxed = matches!(
            sub,
            WasmSimdOp::RelaxedSwizzle
                | WasmSimdOp::RelaxedTruncS
                | WasmSimdOp::RelaxedTruncU
                | WasmSimdOp::RelaxedMadd
                | WasmSimdOp::RelaxedNmadd
                | WasmSimdOp::RelaxedLaneselect
                | WasmSimdOp::RelaxedMin
                | WasmSimdOp::RelaxedMax
                | WasmSimdOp::RelaxedQ15MulrS
                | WasmSimdOp::RelaxedDot
        );
        if is_relaxed {
            self.require_relaxed_simd(&format!("WasmSimd({sub})"))?;
        } else {
            self.require_simd128(&format!("WasmSimd({sub})"))?;
        }

        for &raw in ops {
            self.emit_val(ValueId::new(raw), 0)?;
        }

        let sop = match sub {
            WasmSimdOp::Swizzle => SimdOp::I8x16Swizzle,
            WasmSimdOp::AnyTrue => SimdOp::V128AnyTrue,
            WasmSimdOp::AllTrue => match arg0_ty {
                TypeId::V128_I8 => SimdOp::I8x16AllTrue,
                TypeId::V128_I16 => SimdOp::I16x8AllTrue,
                TypeId::V128_I32 => SimdOp::I32x4AllTrue,
                TypeId::V128_I64 => SimdOp::I64x2AllTrue,
                _ => {
                    return Err(WasmError::Unsupported(format!(
                        "WasmSimd.AllTrue on `{arg0_ty}`"
                    )));
                }
            },
            WasmSimdOp::Bitmask => match arg0_ty {
                TypeId::V128_I8 => SimdOp::I8x16Bitmask,
                TypeId::V128_I16 => SimdOp::I16x8Bitmask,
                TypeId::V128_I32 => SimdOp::I32x4Bitmask,
                TypeId::V128_I64 => SimdOp::I64x2Bitmask,
                _ => {
                    return Err(WasmError::Unsupported(format!(
                        "WasmSimd.Bitmask on `{arg0_ty}`"
                    )));
                }
            },
            WasmSimdOp::ExtAddPairwiseS => match res_ty {
                TypeId::V128_I16 => SimdOp::I16x8ExtaddPairwiseI8x16S,
                TypeId::V128_I32 => SimdOp::I32x4ExtaddPairwiseI16x8S,
                _ => {
                    return Err(WasmError::Unsupported(format!(
                        "WasmSimd.ExtAddPairwiseS -> `{res_ty}`"
                    )));
                }
            },
            WasmSimdOp::ExtAddPairwiseU => match res_ty {
                TypeId::V128_I16 => SimdOp::I16x8ExtaddPairwiseI8x16U,
                TypeId::V128_I32 => SimdOp::I32x4ExtaddPairwiseI16x8U,
                _ => {
                    return Err(WasmError::Unsupported(format!(
                        "WasmSimd.ExtAddPairwiseU -> `{res_ty}`"
                    )));
                }
            },
            WasmSimdOp::DotI32I16 => SimdOp::I32x4DotI16x8S,
            WasmSimdOp::Q15MulrSatS => SimdOp::I16x8Q15mulrSatS,
            WasmSimdOp::ExtMulLowS => match res_ty {
                TypeId::V128_I16 => SimdOp::I16x8ExtmulLowI8x16S,
                TypeId::V128_I32 => SimdOp::I32x4ExtmulLowI16x8S,
                TypeId::V128_I64 => SimdOp::I64x2ExtmulLowI32x4S,
                _ => return Err(WasmError::Unsupported(format!("ExtMulLowS -> `{res_ty}`"))),
            },
            WasmSimdOp::ExtMulHighS => match res_ty {
                TypeId::V128_I16 => SimdOp::I16x8ExtmulHighI8x16S,
                TypeId::V128_I32 => SimdOp::I32x4ExtmulHighI16x8S,
                TypeId::V128_I64 => SimdOp::I64x2ExtmulHighI32x4S,
                _ => {
                    return Err(WasmError::Unsupported(format!(
                        "ExtMulHighS -> `{res_ty}`"
                    )));
                }
            },
            WasmSimdOp::ExtMulLowU => match res_ty {
                TypeId::V128_I16 => SimdOp::I16x8ExtmulLowI8x16U,
                TypeId::V128_I32 => SimdOp::I32x4ExtmulLowI16x8U,
                TypeId::V128_I64 => SimdOp::I64x2ExtmulLowI32x4U,
                _ => return Err(WasmError::Unsupported(format!("ExtMulLowU -> `{res_ty}`"))),
            },
            WasmSimdOp::ExtMulHighU => match res_ty {
                TypeId::V128_I16 => SimdOp::I16x8ExtmulHighI8x16U,
                TypeId::V128_I32 => SimdOp::I32x4ExtmulHighI16x8U,
                TypeId::V128_I64 => SimdOp::I64x2ExtmulHighI32x4U,
                _ => {
                    return Err(WasmError::Unsupported(format!(
                        "ExtMulHighU -> `{res_ty}`"
                    )));
                }
            },
            WasmSimdOp::RelaxedSwizzle => SimdOp::I8x16RelaxedSwizzle,
            WasmSimdOp::RelaxedTruncS => match arg0_ty {
                TypeId::V128_F32 => SimdOp::I32x4RelaxedTruncF32x4S,
                TypeId::V128_F64 => SimdOp::I32x4RelaxedTruncF64x2SZero,
                _ => {
                    return Err(WasmError::Unsupported(format!(
                        "RelaxedTruncS from `{arg0_ty}`"
                    )));
                }
            },
            WasmSimdOp::RelaxedTruncU => match arg0_ty {
                TypeId::V128_F32 => SimdOp::I32x4RelaxedTruncF32x4U,
                TypeId::V128_F64 => SimdOp::I32x4RelaxedTruncF64x2UZero,
                _ => {
                    return Err(WasmError::Unsupported(format!(
                        "RelaxedTruncU from `{arg0_ty}`"
                    )));
                }
            },
            WasmSimdOp::RelaxedMadd => match res_ty {
                TypeId::V128_F32 => SimdOp::F32x4RelaxedMadd,
                TypeId::V128_F64 => SimdOp::F64x2RelaxedMadd,
                _ => return Err(WasmError::Unsupported(format!("RelaxedMadd `{res_ty}`"))),
            },
            WasmSimdOp::RelaxedNmadd => match res_ty {
                TypeId::V128_F32 => SimdOp::F32x4RelaxedNmadd,
                TypeId::V128_F64 => SimdOp::F64x2RelaxedNmadd,
                _ => return Err(WasmError::Unsupported(format!("RelaxedNmadd `{res_ty}`"))),
            },
            WasmSimdOp::RelaxedLaneselect => match res_ty {
                TypeId::V128_I8 => SimdOp::I8x16RelaxedLaneselect,
                TypeId::V128_I16 => SimdOp::I16x8RelaxedLaneselect,
                TypeId::V128_I32 => SimdOp::I32x4RelaxedLaneselect,
                TypeId::V128_I64 => SimdOp::I64x2RelaxedLaneselect,
                _ => {
                    return Err(WasmError::Unsupported(format!(
                        "RelaxedLaneselect `{res_ty}`"
                    )));
                }
            },
            WasmSimdOp::RelaxedMin => match res_ty {
                TypeId::V128_F32 => SimdOp::F32x4RelaxedMin,
                TypeId::V128_F64 => SimdOp::F64x2RelaxedMin,
                _ => return Err(WasmError::Unsupported(format!("RelaxedMin `{res_ty}`"))),
            },
            WasmSimdOp::RelaxedMax => match res_ty {
                TypeId::V128_F32 => SimdOp::F32x4RelaxedMax,
                TypeId::V128_F64 => SimdOp::F64x2RelaxedMax,
                _ => return Err(WasmError::Unsupported(format!("RelaxedMax `{res_ty}`"))),
            },
            WasmSimdOp::RelaxedQ15MulrS => SimdOp::I16x8RelaxedQ15mulrS,
            WasmSimdOp::RelaxedDot => {
                if ops.len() == 2 {
                    SimdOp::I16x8RelaxedDotI8x16I7x16S
                } else {
                    SimdOp::I32x4RelaxedDotI8x16I7x16AddS
                }
            }
        };
        self.ops.push(WasmOp::Simd(sop));
        Ok(())
    }

    /// Emits vector binary integer/bitwise/saturating operations (`V128` or `V256`).
    pub(super) fn emit_vec_binop(&mut self, inst: &Inst, res_ty: TypeId) -> Result<(), WasmError> {
        self.require_simd128(&format!("vector {}", inst.op))?;
        let (w, lane) = Self::vec_parts(res_ty)?;
        let ops = self.func.inst_raw_operands(inst);
        let a = ValueId::new(ops[0]);
        let b = ValueId::new(ops[1]);

        if w == VecWidth::V128 {
            self.emit_v128_binop_values(inst.op, lane, a, b)
        } else {
            let ah = self.materialize_vec_halves(a, res_ty)?;
            let bh = self.materialize_vec_halves(b, res_ty)?;
            for i in 0..2 {
                self.emit_v128_binop_locals(inst.op, lane, ah[i], bh[i])?;
            }
            Ok(())
        }
    }

    fn emit_v128_binop_values(
        &mut self,
        op: Opcode,
        lane: LaneType,
        a: ValueId,
        b: ValueId,
    ) -> Result<(), WasmError> {
        // Fast path for single-instruction Wasm ops that consume (a, b) directly.
        if let Some(sop) = direct_v128_binop(op, lane) {
            self.emit_val(a, 0)?;
            self.emit_val(b, 0)?;
            self.ops.push(WasmOp::Simd(sop));
            return Ok(());
        }
        // Check uniform shift fast path (`Shl`/`LShr`/`AShr` where `b` is `VecSplat` or uniform `ConstVec`).
        if matches!(op, Opcode::Shl | Opcode::LShr | Opcode::AShr)
            && let Some(shift_op) = direct_v128_shift(op, lane)
            && let Some(uniform) = self.try_extract_uniform_shift(b, lane)
        {
            self.emit_val(a, 0)?;
            match uniform {
                UniformShift::Imm(k) => self.ops.push(WasmOp::I32Const(k)),
                UniformShift::Val(sv) => {
                    let st = self.func.values[sv.index()].ty;
                    self.emit_val(sv, 0)?;
                    if st == TypeId::I64 {
                        self.ops.push(WasmOp::I32WrapI64);
                    }
                }
            }
            self.ops.push(WasmOp::Simd(shift_op));
            return Ok(());
        }
        let al = self.alloc_local(ValType::V128);
        let bl = self.alloc_local(ValType::V128);
        self.emit_val(a, 0)?;
        self.ops.push(WasmOp::LocalSet(al));
        self.emit_val(b, 0)?;
        self.ops.push(WasmOp::LocalSet(bl));
        self.emit_v128_binop_locals(op, lane, al, bl)
    }

    fn emit_v128_binop_locals(
        &mut self,
        op: Opcode,
        lane: LaneType,
        al: u32,
        bl: u32,
    ) -> Result<(), WasmError> {
        if let Some(sop) = direct_v128_binop(op, lane) {
            self.ops.push(WasmOp::LocalGet(al));
            self.ops.push(WasmOp::LocalGet(bl));
            self.ops.push(WasmOp::Simd(sop));
            return Ok(());
        }
        match (op, lane) {
            // i8x16.mul via extmul_low/high + shuffle low bytes
            (Opcode::Mul, LaneType::I8) => {
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(WasmOp::Simd(SimdOp::I16x8ExtmulLowI8x16U));
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(WasmOp::Simd(SimdOp::I16x8ExtmulHighI8x16U));
                self.ops.push(WasmOp::Simd(SimdOp::I8x16Shuffle([
                    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
                ])));
                Ok(())
            }
            // Vector IEEE-754 minNum / maxNum (`FMin`/`FMax`): preserve non-NaN when one side is NaN.
            (Opcode::FMin | Opcode::FMax, LaneType::F32 | LaneType::F64) => {
                let is_max = op == Opcode::FMax;
                let (ne_op, mm_op) = if lane == LaneType::F64 {
                    (
                        SimdOp::F64x2Ne,
                        if is_max {
                            SimdOp::F64x2Max
                        } else {
                            SimdOp::F64x2Min
                        },
                    )
                } else {
                    (
                        SimdOp::F32x4Ne,
                        if is_max {
                            SimdOp::F32x4Max
                        } else {
                            SimdOp::F32x4Min
                        },
                    )
                };
                // bitselect(a, bitselect(b, wasm_mm(a, b), a != a), b != b)
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(WasmOp::Simd(mm_op));
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::Simd(ne_op.clone()));
                self.ops.push(WasmOp::Simd(SimdOp::V128Bitselect));
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(WasmOp::Simd(ne_op));
                self.ops.push(WasmOp::Simd(SimdOp::V128Bitselect));
                Ok(())
            }
            // Vector FCopySign(mag, sign): bitselect(sign, mag, sign_mask)
            (Opcode::FCopySign, LaneType::F32 | LaneType::F64) => {
                let sign_bytes = if lane == LaneType::F64 {
                    let b = (1u64 << 63).to_le_bytes();
                    [
                        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[0], b[1], b[2], b[3],
                        b[4], b[5], b[6], b[7],
                    ]
                } else {
                    let b = (1u32 << 31).to_le_bytes();
                    [
                        b[0], b[1], b[2], b[3], b[0], b[1], b[2], b[3], b[0], b[1], b[2], b[3],
                        b[0], b[1], b[2], b[3],
                    ]
                };
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::Simd(SimdOp::V128Const(sign_bytes)));
                self.ops.push(WasmOp::Simd(SimdOp::V128Bitselect));
                Ok(())
            }
            // Per-lane scalarized fallback for variable shifts, int div/rem, saturating i32/i64, etc.
            _ => self.emit_v128_binop_lane_wise(op, lane, al, bl),
        }
    }

    fn try_extract_uniform_shift(&self, vid: ValueId, lane: LaneType) -> Option<UniformShift> {
        let meta = self.func.values.get(vid.index())?;
        if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = self.func.insts.get(meta.def as usize)?;
        match inst.op {
            Opcode::VecSplat => {
                let raw = self.func.inst_raw_operands(inst);
                Some(UniformShift::Val(ValueId::new(raw[0])))
            }
            Opcode::ConstVec => {
                let ConstData::Vec { bytes, len } = *self.func.aux_consts.get(inst.ops_start as usize)?
                else {
                    return None;
                };
                let slice = &bytes[..(len as usize).min(bytes.len())];
                let lb = lane.bytes() as usize;
                if slice.len() < 16 {
                    return None;
                }
                let first = &slice[..lb];
                if slice[..16].chunks_exact(lb).all(|c| c == first) {
                    let mut buf = [0u8; 8];
                    buf[..lb].copy_from_slice(first);
                    let v = u64::from_le_bytes(buf);
                    return Some(UniformShift::Imm(v as i32));
                }
                None
            }
            Opcode::ConstZero => Some(UniformShift::Imm(0)),
            _ => None,
        }
    }

    fn emit_v128_binop_lane_wise(
        &mut self,
        op: Opcode,
        lane: LaneType,
        al: u32,
        bl: u32,
    ) -> Result<(), WasmError> {
        let count = (16 / lane.bytes()) as u8;
        let signed_extract = matches!(op, Opcode::SDiv | Opcode::SRem | Opcode::AShr);
        self.ops.push(WasmOp::Simd(SimdOp::V128Const([0u8; 16])));
        for i in 0..count {
            self.ops.push(WasmOp::LocalGet(al));
            self.ops.push(WasmOp::Simd(extract_lane_op(lane, i, signed_extract)));
            self.ops.push(WasmOp::LocalGet(bl));
            self.ops.push(WasmOp::Simd(extract_lane_op(lane, i, signed_extract)));
            match (op, lane) {
                (Opcode::Shl, LaneType::I8 | LaneType::I16 | LaneType::I32) => {
                    self.ops.push(WasmOp::I32Shl);
                }
                (Opcode::Shl, LaneType::I64) => self.ops.push(WasmOp::I64Shl),
                (Opcode::LShr, LaneType::I8 | LaneType::I16 | LaneType::I32) => {
                    self.ops.push(WasmOp::I32ShrU);
                }
                (Opcode::LShr, LaneType::I64) => self.ops.push(WasmOp::I64ShrU),
                (Opcode::AShr, LaneType::I8 | LaneType::I16 | LaneType::I32) => {
                    self.ops.push(WasmOp::I32ShrS);
                }
                (Opcode::AShr, LaneType::I64) => self.ops.push(WasmOp::I64ShrS),
                (Opcode::SDiv, LaneType::I8 | LaneType::I16 | LaneType::I32) => {
                    self.ops.push(WasmOp::I32DivS);
                }
                (Opcode::SDiv, LaneType::I64) => self.ops.push(WasmOp::I64DivS),
                (Opcode::UDiv, LaneType::I8 | LaneType::I16 | LaneType::I32) => {
                    self.ops.push(WasmOp::I32DivU);
                }
                (Opcode::UDiv, LaneType::I64) => self.ops.push(WasmOp::I64DivU),
                (Opcode::SRem, LaneType::I8 | LaneType::I16 | LaneType::I32) => {
                    self.ops.push(WasmOp::I32RemS);
                }
                (Opcode::SRem, LaneType::I64) => self.ops.push(WasmOp::I64RemS),
                (Opcode::URem, LaneType::I8 | LaneType::I16 | LaneType::I32) => {
                    self.ops.push(WasmOp::I32RemU);
                }
                (Opcode::URem, LaneType::I64) => self.ops.push(WasmOp::I64RemU),
                (Opcode::Rotl, LaneType::I32) => self.ops.push(WasmOp::I32Rotl),
                (Opcode::Rotl, LaneType::I64) => self.ops.push(WasmOp::I64Rotl),
                (Opcode::Rotr, LaneType::I32) => self.ops.push(WasmOp::I32Rotr),
                (Opcode::Rotr, LaneType::I64) => self.ops.push(WasmOp::I64Rotr),
                _ => {
                    return Err(WasmError::Unsupported(format!(
                        "vector `{op}` on lane `{lane}`"
                    )));
                }
            }
            self.ops.push(WasmOp::Simd(replace_lane_op(lane, i)));
        }
        Ok(())
    }

    /// Emits vector unary operations (`Neg`, `Not`, `Popcnt`/`VecPopcnt`, `FNeg`, `FAbs`,
    /// `FSqrt`, `FCeil`, `FFloor`, `FTrunc`, `FRound`).
    pub(super) fn emit_vec_unop(&mut self, inst: &Inst, res_ty: TypeId) -> Result<(), WasmError> {
        self.require_simd128(&format!("vector {}", inst.op))?;
        let (w, lane) = Self::vec_parts(res_ty)?;
        let src = ValueId::new(self.func.inst_raw_operands(inst)[0]);
        if w == VecWidth::V128 {
            let l = self.alloc_local(ValType::V128);
            self.emit_val(src, 0)?;
            self.ops.push(WasmOp::LocalSet(l));
            self.emit_v128_unop_local(inst.op, lane, l)
        } else {
            let halves = self.materialize_vec_halves(src, res_ty)?;
            for h in halves {
                self.emit_v128_unop_local(inst.op, lane, h)?;
            }
            Ok(())
        }
    }

    fn emit_v128_unop_local(&mut self, op: Opcode, lane: LaneType, l: u32) -> Result<(), WasmError> {
        if let Some(sop) = direct_v128_unop(op, lane) {
            self.ops.push(WasmOp::LocalGet(l));
            self.ops.push(WasmOp::Simd(sop));
            return Ok(());
        }
        match (op, lane) {
            (Opcode::FRound, LaneType::F32 | LaneType::F64) => {
                // Vectorized ties-away-from-zero: t = trunc(x); select(t + copysign(1, x), t, |x - t| >= 0.5)
                let tl = self.alloc_local(ValType::V128);
                let (trunc_op, sub_op, abs_op, add_op, ge_op, one_bytes, half_bytes, sign_bytes) =
                    if lane == LaneType::F64 {
                        (
                            SimdOp::F64x2Trunc,
                            SimdOp::F64x2Sub,
                            SimdOp::F64x2Abs,
                            SimdOp::F64x2Add,
                            SimdOp::F64x2Ge,
                            splat_f64_bytes(1.0),
                            splat_f64_bytes(0.5),
                            splat_u64_bytes(1u64 << 63),
                        )
                    } else {
                        (
                            SimdOp::F32x4Trunc,
                            SimdOp::F32x4Sub,
                            SimdOp::F32x4Abs,
                            SimdOp::F32x4Add,
                            SimdOp::F32x4Ge,
                            splat_f32_bytes(1.0),
                            splat_f32_bytes(0.5),
                            splat_u32_bytes(1u32 << 31),
                        )
                    };
                self.ops.push(WasmOp::LocalGet(l));
                self.ops.push(WasmOp::Simd(trunc_op));
                self.ops.push(WasmOp::LocalTee(tl));
                // t + copysign(1.0, x) = t + bitselect(x, 1.0, sign_mask)
                self.ops.push(WasmOp::LocalGet(l));
                self.ops.push(WasmOp::Simd(SimdOp::V128Const(one_bytes)));
                self.ops.push(WasmOp::Simd(SimdOp::V128Const(sign_bytes)));
                self.ops.push(WasmOp::Simd(SimdOp::V128Bitselect));
                self.ops.push(WasmOp::Simd(add_op));
                // else t
                self.ops.push(WasmOp::LocalGet(tl));
                // mask: abs(x - t) >= 0.5
                self.ops.push(WasmOp::LocalGet(l));
                self.ops.push(WasmOp::LocalGet(tl));
                self.ops.push(WasmOp::Simd(sub_op));
                self.ops.push(WasmOp::Simd(abs_op));
                self.ops.push(WasmOp::Simd(SimdOp::V128Const(half_bytes)));
                self.ops.push(WasmOp::Simd(ge_op));
                self.ops.push(WasmOp::Simd(SimdOp::V128Bitselect));
                Ok(())
            }
            (Opcode::Popcnt | Opcode::VecPopcnt, LaneType::I16) => {
                self.ops.push(WasmOp::LocalGet(l));
                self.ops.push(WasmOp::Simd(SimdOp::I8x16Popcnt));
                self.ops
                    .push(WasmOp::Simd(SimdOp::I16x8ExtaddPairwiseI8x16U));
                Ok(())
            }
            (Opcode::Popcnt | Opcode::VecPopcnt, LaneType::I32) => {
                self.ops.push(WasmOp::LocalGet(l));
                self.ops.push(WasmOp::Simd(SimdOp::I8x16Popcnt));
                self.ops
                    .push(WasmOp::Simd(SimdOp::I16x8ExtaddPairwiseI8x16U));
                self.ops
                    .push(WasmOp::Simd(SimdOp::I32x4ExtaddPairwiseI16x8U));
                Ok(())
            }
            (Opcode::Popcnt | Opcode::VecPopcnt, LaneType::I64) => {
                let c = self.alloc_local(ValType::V128);
                self.ops.push(WasmOp::LocalGet(l));
                self.ops.push(WasmOp::Simd(SimdOp::I8x16Popcnt));
                self.ops
                    .push(WasmOp::Simd(SimdOp::I16x8ExtaddPairwiseI8x16U));
                self.ops
                    .push(WasmOp::Simd(SimdOp::I32x4ExtaddPairwiseI16x8U));
                self.ops.push(WasmOp::LocalSet(c));
                // Sum adjacent i32 pairs into i64 lanes
                self.ops.push(WasmOp::Simd(SimdOp::V128Const([0u8; 16])));
                for i in 0..2u8 {
                    self.ops.push(WasmOp::LocalGet(c));
                    self.ops.push(WasmOp::Simd(SimdOp::I32x4ExtractLane(i * 2)));
                    self.ops.push(WasmOp::LocalGet(c));
                    self.ops
                        .push(WasmOp::Simd(SimdOp::I32x4ExtractLane(i * 2 + 1)));
                    self.ops.push(WasmOp::I32Add);
                    self.ops.push(WasmOp::I64ExtendI32U);
                    self.ops.push(WasmOp::Simd(SimdOp::I64x2ReplaceLane(i)));
                }
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!(
                "vector unop `{op}` on lane `{lane}`"
            ))),
        }
    }

    pub(super) fn emit_vec_fma(&mut self, inst: &Inst, res_ty: TypeId) -> Result<(), WasmError> {
        self.require_simd128("vector Fma")?;
        let (_, lane) = Self::vec_parts(res_ty)?;
        // Wasm relaxed madd permits double rounding, even on a target
        // with relaxed SIMD enabled. Only WasmSimdOp::RelaxedMadd uses it.
        let helper = match lane {
            LaneType::F32 => "fmaf",
            LaneType::F64 => "fma",
            _ => return Err(WasmError::Unsupported(format!("Fma on `{res_ty}`"))),
        };
        let ops = self.func.inst_raw_operands(inst);
        let ah = self.materialize_vec_halves(ValueId::new(ops[0]), res_ty)?;
        let bh = self.materialize_vec_halves(ValueId::new(ops[1]), res_ty)?;
        let ch = self.materialize_vec_halves(ValueId::new(ops[2]), res_ty)?;
        for ((a, b), c) in ah.into_iter().zip(bh).zip(ch) {
            self.ops.push(WasmOp::Simd(SimdOp::V128Const([0; 16])));
            for i in 0..(16 / lane.bytes()) as u8 {
                for arg in [a, b, c] {
                    self.ops.push(WasmOp::LocalGet(arg));
                    self.ops.push(WasmOp::Simd(extract_lane_op(lane, i, false)));
                }
                self.emit_float_helper_call(helper)?;
                self.ops.push(WasmOp::Simd(replace_lane_op(lane, i)));
            }
        }
        Ok(())
    }

    pub(super) fn emit_vec_icmp(
        &mut self,
        pred: ICmpPred,
        op_ty: TypeId,
        a: ValueId,
        b: ValueId,
    ) -> Result<(), WasmError> {
        self.require_simd128("vector ICmp")?;
        let (w, lane) = Self::vec_parts(op_ty)?;
        let ah = self.materialize_vec_halves(a, op_ty)?;
        let bh = self.materialize_vec_halves(b, op_ty)?;
        let n = if w == VecWidth::V256 { 2 } else { 1 };
        for i in 0..n {
            if lane == LaneType::I64
                && matches!(
                    pred,
                    ICmpPred::Ult | ICmpPred::Ugt | ICmpPred::Ule | ICmpPred::Uge
                )
            {
                let bias = splat_u64_bytes(1u64 << 63);
                self.ops.push(WasmOp::LocalGet(ah[i]));
                self.ops.push(WasmOp::Simd(SimdOp::V128Const(bias)));
                self.ops.push(WasmOp::Simd(SimdOp::V128Xor));
                self.ops.push(WasmOp::LocalGet(bh[i]));
                self.ops.push(WasmOp::Simd(SimdOp::V128Const(bias)));
                self.ops.push(WasmOp::Simd(SimdOp::V128Xor));
                self.ops.push(WasmOp::Simd(match pred {
                    ICmpPred::Ult => SimdOp::I64x2LtS,
                    ICmpPred::Ugt => SimdOp::I64x2GtS,
                    ICmpPred::Ule => SimdOp::I64x2LeS,
                    ICmpPred::Uge => SimdOp::I64x2GeS,
                    _ => unreachable!(),
                }));
            } else {
                self.ops.push(WasmOp::LocalGet(ah[i]));
                self.ops.push(WasmOp::LocalGet(bh[i]));
                self.ops.push(WasmOp::Simd(direct_v128_icmp(pred, lane)?));
            }
        }
        Ok(())
    }

    pub(super) fn emit_vec_fcmp(
        &mut self,
        pred: FCmpPred,
        op_ty: TypeId,
        a: ValueId,
        b: ValueId,
    ) -> Result<(), WasmError> {
        self.require_simd128("vector FCmp")?;
        let (w, lane) = Self::vec_parts(op_ty)?;
        let ah = self.materialize_vec_halves(a, op_ty)?;
        let bh = self.materialize_vec_halves(b, op_ty)?;
        let is_f64 = lane == LaneType::F64;
        let (eq, ne, lt, gt, le, ge) = if is_f64 {
            (
                SimdOp::F64x2Eq,
                SimdOp::F64x2Ne,
                SimdOp::F64x2Lt,
                SimdOp::F64x2Gt,
                SimdOp::F64x2Le,
                SimdOp::F64x2Ge,
            )
        } else {
            (
                SimdOp::F32x4Eq,
                SimdOp::F32x4Ne,
                SimdOp::F32x4Lt,
                SimdOp::F32x4Gt,
                SimdOp::F32x4Le,
                SimdOp::F32x4Ge,
            )
        };
        let n = if w == VecWidth::V256 { 2 } else { 1 };
        for i in 0..n {
            match pred {
                FCmpPred::Oeq
                | FCmpPred::Une
                | FCmpPred::Olt
                | FCmpPred::Ogt
                | FCmpPred::Ole
                | FCmpPred::Oge => {
                    self.ops.push(WasmOp::LocalGet(ah[i]));
                    self.ops.push(WasmOp::LocalGet(bh[i]));
                    self.ops.push(WasmOp::Simd(match pred {
                        FCmpPred::Oeq => eq.clone(),
                        FCmpPred::Une => ne.clone(),
                        FCmpPred::Olt => lt.clone(),
                        FCmpPred::Ogt => gt.clone(),
                        FCmpPred::Ole => le.clone(),
                        FCmpPred::Oge => ge.clone(),
                        _ => unreachable!(),
                    }));
                }
                FCmpPred::Ult | FCmpPred::Ule | FCmpPred::Ugt | FCmpPred::Uge => {
                    self.ops.push(WasmOp::LocalGet(ah[i]));
                    self.ops.push(WasmOp::LocalGet(bh[i]));
                    self.ops.push(WasmOp::Simd(match pred {
                        FCmpPred::Ult => ge.clone(),
                        FCmpPred::Ule => gt.clone(),
                        FCmpPred::Ugt => le.clone(),
                        FCmpPred::Uge => lt.clone(),
                        _ => unreachable!(),
                    }));
                    self.ops.push(WasmOp::Simd(SimdOp::V128Not));
                }
                FCmpPred::One | FCmpPred::Ueq => {
                    self.ops.push(WasmOp::LocalGet(ah[i]));
                    self.ops.push(WasmOp::LocalGet(bh[i]));
                    self.ops.push(WasmOp::Simd(lt.clone()));
                    self.ops.push(WasmOp::LocalGet(ah[i]));
                    self.ops.push(WasmOp::LocalGet(bh[i]));
                    self.ops.push(WasmOp::Simd(gt.clone()));
                    self.ops.push(WasmOp::Simd(SimdOp::V128Or));
                    if pred == FCmpPred::Ueq {
                        self.ops.push(WasmOp::Simd(SimdOp::V128Not));
                    }
                }
                FCmpPred::Ord => {
                    self.ops.push(WasmOp::LocalGet(ah[i]));
                    self.ops.push(WasmOp::LocalGet(ah[i]));
                    self.ops.push(WasmOp::Simd(eq.clone()));
                    self.ops.push(WasmOp::LocalGet(bh[i]));
                    self.ops.push(WasmOp::LocalGet(bh[i]));
                    self.ops.push(WasmOp::Simd(eq.clone()));
                    self.ops.push(WasmOp::Simd(SimdOp::V128And));
                }
                FCmpPred::Uno => {
                    self.ops.push(WasmOp::LocalGet(ah[i]));
                    self.ops.push(WasmOp::LocalGet(ah[i]));
                    self.ops.push(WasmOp::Simd(ne.clone()));
                    self.ops.push(WasmOp::LocalGet(bh[i]));
                    self.ops.push(WasmOp::LocalGet(bh[i]));
                    self.ops.push(WasmOp::Simd(ne.clone()));
                    self.ops.push(WasmOp::Simd(SimdOp::V128Or));
                }
            }
        }
        Ok(())
    }

    pub(super) fn emit_vec_select(&mut self, inst: &Inst, res_ty: TypeId) -> Result<(), WasmError> {
        self.require_simd128("VecSelect")?;
        let (w, lane) = Self::vec_parts(res_ty)?;
        let ops = self.func.inst_raw_operands(inst);
        let mask_v = ValueId::new(ops[0]);
        let true_v = ValueId::new(ops[1]);
        let false_v = ValueId::new(ops[2]);
        let mask_ty = self.func.values[mask_v.index()].ty;
        let msb = inst.flags.contains(InstFlags::MSB_SELECT);

        let mh = self.materialize_vec_halves(mask_v, mask_ty)?;
        let th = self.materialize_vec_halves(true_v, res_ty)?;
        let fh = self.materialize_vec_halves(false_v, res_ty)?;
        let n = if w == VecWidth::V256 { 2 } else { 1 };

        for i in 0..n {
            self.ops.push(WasmOp::LocalGet(th[i]));
            self.ops.push(WasmOp::LocalGet(fh[i]));
            self.ops.push(WasmOp::LocalGet(mh[i]));
            if msb {
                let (shift_bits, shr_op) = match lane.mask_lane() {
                    LaneType::I8 => (7, SimdOp::I8x16ShrS),
                    LaneType::I16 => (15, SimdOp::I16x8ShrS),
                    LaneType::I32 => (31, SimdOp::I32x4ShrS),
                    LaneType::I64 => (63, SimdOp::I64x2ShrS),
                    _ => unreachable!(),
                };
                self.ops.push(WasmOp::I32Const(shift_bits));
                self.ops.push(WasmOp::Simd(shr_op));
            }
            self.ops.push(WasmOp::Simd(SimdOp::V128Bitselect));
        }
        Ok(())
    }

    pub(super) fn emit_vec_movemask(
        &mut self,
        inst: &Inst,
        res_ty: TypeId,
    ) -> Result<(), WasmError> {
        self.require_simd128("VecMovemask")?;
        let src = ValueId::new(self.func.inst_raw_operands(inst)[0]);
        let src_ty = self.func.values[src.index()].ty;
        let (w, lane) = Self::vec_parts(src_ty)?;
        let bm_op = match lane.mask_lane() {
            LaneType::I8 => SimdOp::I8x16Bitmask,
            LaneType::I16 => SimdOp::I16x8Bitmask,
            LaneType::I32 => SimdOp::I32x4Bitmask,
            LaneType::I64 => SimdOp::I64x2Bitmask,
            _ => return Err(WasmError::Unsupported(format!("VecMovemask `{src_ty}`"))),
        };
        let lanes_per_128 = (16 / lane.bytes()) as i32;
        if w == VecWidth::V128 {
            self.emit_val(src, 0)?;
            self.ops.push(WasmOp::Simd(bm_op));
        } else {
            let halves = self.materialize_vec_halves(src, src_ty)?;
            self.ops.push(WasmOp::LocalGet(halves[0]));
            self.ops.push(WasmOp::Simd(bm_op.clone()));
            self.ops.push(WasmOp::LocalGet(halves[1]));
            self.ops.push(WasmOp::Simd(bm_op));
            self.ops.push(WasmOp::I32Const(lanes_per_128));
            self.ops.push(WasmOp::I32Shl);
            self.ops.push(WasmOp::I32Or);
        }
        if res_ty == TypeId::I64 {
            self.ops.push(WasmOp::I64ExtendI32U);
        }
        Ok(())
    }
}

enum UniformShift {
    Imm(i32),
    Val(ValueId),
}
