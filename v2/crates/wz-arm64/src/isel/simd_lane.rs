//! Direct FP/SIMD load promotion for integer loads consumed exclusively by NEON splats
//! (`VecSplat` and 64-bit `VecInsertLane(zero, 0, splat_2x32)`) plus 64-bit inline-asm
//! upper-64-zero tracking.
//!
//! When a non-volatile `i16`/`i32`/`i64` load (and its pure `Trunc`/`And`/`LShr`/`ZExt`/`Shl`/`Or`
//! lane-extraction chain) has zero GPR consumers outside NEON splats (e.g. `zmij::to_bcd_4x4`
//! loading packed 32-bit/16-bit NEON multipliers from a read-only table), emitting `ldr h/s/d`
//! directly into an FP/SIMD register at the original `Load` position and broadcasting lanes via
//! `dup vD.<arr>, vN.<e>[idx]` eliminates GPR→NEON domain-crossing stalls while preserving exact
//! memory ordering.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, Inst, InstFlags, LaneType, Opcode, TypeId, ValueId, VecWidth};

use crate::CodegenError;
use crate::enc::{A64Inst, FpMemSize, VArr};

use crate::vcode::MemOp;
use super::simd::vec_storage_info;
use super::{Lower, for_each_value_operand};

fn fp_mem_size_for_int_load(ty: TypeId) -> Option<(FpMemSize, u32)> {
    match ty {
        TypeId::I16 => Some((FpMemSize::H, 2)),
        TypeId::I32 => Some((FpMemSize::S, 4)),
        TypeId::I64 => Some((FpMemSize::D, 8)),
        _ => None,
    }
}

fn lane_mask(lane_bytes: u32) -> u128 {
    match lane_bytes {
        1 => 0xff,
        2 => 0xffff,
        4 => 0xffff_ffff,
        8 => u64::MAX as u128,
        _ => 0,
    }
}

impl<'a> Lower<'a> {
    /// Peels outer `Trunc` / mask `And` and an optional byte-aligned `LShr` back to a
    /// non-volatile `i16`/`i32`/`i64` `Opcode::Load`, returning `(load_val, byte_off)`.
    fn extract_load_lane(
        &self,
        start: ValueId,
        lane_bytes: u32,
        intermediates: &mut Vec<ValueId>,
    ) -> Option<(ValueId, u32)> {
        if !matches!(lane_bytes, 1 | 2 | 4 | 8) {
            return None;
        }
        let mask = lane_mask(lane_bytes);
        let mut cur = start;
        let mut seen_lshr = false;
        let mut byte_off = 0u32;

        for _ in 0..4 {
            let def = self.def_inst(cur)?;
            let ops = self.f.inst_raw_operands(def);
            match def.op {
                Opcode::Load => {
                    if def.flags.contains(InstFlags::VOLATILE) {
                        return None;
                    }
                    let (_, load_bytes) = fp_mem_size_for_int_load(self.ty(cur))?;
                    if byte_off.is_multiple_of(lane_bytes) && byte_off + lane_bytes <= load_bytes {
                        return Some((cur, byte_off));
                    }
                    return None;
                }
                Opcode::Trunc if !seen_lshr && ops.len() == 1 => {
                    let src = ValueId::new(ops[0]);
                    let dst_bytes = self.ty(cur).byte_size(8)?;
                    if dst_bytes < lane_bytes {
                        return None;
                    }
                    intermediates.push(cur);
                    cur = src;
                }
                Opcode::And if !seen_lshr && ops.len() == 2 => {
                    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    let src = if self.ir_const_int(b).is_some_and(|c| (c & mask) == mask) {
                        a
                    } else if self.ir_const_int(a).is_some_and(|c| (c & mask) == mask) {
                        b
                    } else {
                        return None;
                    };
                    intermediates.push(cur);
                    cur = src;
                }
                Opcode::LShr if !seen_lshr && ops.len() == 2 => {
                    let src = ValueId::new(ops[0]);
                    let shift = self.ir_const_int(ValueId::new(ops[1]))?;
                    let src_bits = self.ty(src).int_bits()? as u128;
                    if shift >= src_bits || !shift.is_multiple_of(8) {
                        return None;
                    }
                    byte_off = (shift / 8) as u32;
                    seen_lshr = true;
                    intermediates.push(cur);
                    cur = src;
                }
                _ => return None,
            }
        }
        None
    }

    /// Matches a zero-extended 32-bit half inside a 64-bit `i32x2` splat (`zext(x: i32)`,
    /// `and(x: i64, 0xffff_ffff)`, or `lshr(x: i64, 32)`), returning `(load_val, byte_off)`.
    fn match_u32_in_i64(
        &self,
        val: ValueId,
        require_high_zero: bool,
        intermediates: &mut Vec<ValueId>,
    ) -> Option<(ValueId, u32)> {
        let def = self.def_inst(val)?;
        let ops = self.f.inst_raw_operands(def);
        match def.op {
            Opcode::ZExt if ops.len() == 1 => {
                let src = ValueId::new(ops[0]);
                if self.ty(src) != TypeId::I32 {
                    return None;
                }
                intermediates.push(val);
                self.extract_load_lane(src, 4, intermediates)
            }
            Opcode::And if ops.len() == 2 => {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let mask32 = 0xffff_ffffu128;
                let src = if self.ir_const_int(b) == Some(mask32) {
                    a
                } else if self.ir_const_int(a) == Some(mask32) {
                    b
                } else {
                    return None;
                };
                intermediates.push(val);
                self.extract_load_lane(src, 4, intermediates)
            }
            Opcode::LShr if ops.len() == 2 => {
                let src = ValueId::new(ops[0]);
                if self.ty(src) != TypeId::I64 || self.ir_const_int(ValueId::new(ops[1])) != Some(32)
                {
                    return None;
                }
                self.extract_load_lane(val, 4, intermediates)
            }
            _ if !require_high_zero => self.extract_load_lane(val, 4, intermediates),
            _ => None,
        }
    }

    /// Matches `Or(lo, Shl(hi_src, 32))` where both 32-bit halves denote the exact same
    /// 32-bit lane of an `i32`/`i64` load (the canonical lowering of `int32x2_t::splat`).
    fn match_splat2s_i64(
        &self,
        scalar: ValueId,
        intermediates: &mut Vec<ValueId>,
    ) -> Option<(ValueId, u32)> {
        if self.ty(scalar) != TypeId::I64 {
            return None;
        }
        let def = self.def_inst(scalar)?;
        if def.op != Opcode::Or {
            return None;
        }
        let ops = self.f.inst_raw_operands(def);
        if ops.len() != 2 {
            return None;
        }
        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        for (lo, shl_cand) in [(a, b), (b, a)] {
            let Some(shl_def) = self.def_inst(shl_cand) else {
                continue;
            };
            if shl_def.op != Opcode::Shl {
                continue;
            }
            let sops = self.f.inst_raw_operands(shl_def);
            if sops.len() != 2 || self.ir_const_int(ValueId::new(sops[1])) != Some(32) {
                continue;
            }
            let hi_src = ValueId::new(sops[0]);
            let mut local_inter = vec![scalar, shl_cand];
            let Some((ld_lo, off_lo)) = self.match_u32_in_i64(lo, true, &mut local_inter) else {
                continue;
            };
            let (ld_hi, off_hi) = if hi_src == lo {
                (ld_lo, off_lo)
            } else {
                let Some(pair) = self.match_u32_in_i64(hi_src, false, &mut local_inter) else {
                    continue;
                };
                pair
            };
            if ld_lo == ld_hi && off_lo == off_hi {
                intermediates.extend(local_inter);
                return Some((ld_lo, off_lo));
            }
        }
        None
    }

    /// Scans reachable blocks for `i16`/`i32`/`i64` loads whose every live use feeds NEON
    /// splats (`VecSplat` or `VecInsertLane(zero, 0, splat_2x32)`), promoting those loads into
    /// `self.vec_load_fp` and fusing their intermediate GPR shift/mask/pack ops.
    pub(super) fn plan_vec_load_splats(&mut self) {
        let f = self.f;
        let mut by_load: FxHashMap<ValueId, Vec<(ValueId, Vec<ValueId>)>> = FxHashMap::default();

        for b in 0..f.blocks.len() {
            if self.cfg.ir_to_m[b].is_none() {
                continue;
            }
            for iid in f.block_insts(BlockId::from_usize(b)) {
                let inst = &f.insts[iid.index()];
                let res = inst.result;
                if !res.is_valid() || self.fused[res.index()] {
                    continue;
                }
                let ops = f.inst_raw_operands(inst);
                match inst.op {
                    Opcode::VecSplat if ops.len() == 1 => {
                        let Ok((_, lane, _, _, _)) = vec_storage_info(self.ty(res)) else {
                            continue;
                        };
                        if !lane.is_int() {
                            continue;
                        }
                        let scalar = ValueId::new(ops[0]);
                        let mut inter = Vec::new();
                        if let Some((ld, _)) =
                            self.extract_load_lane(scalar, lane.bytes(), &mut inter)
                        {
                            by_load.entry(ld).or_default().push((scalar, inter));
                        }
                    }
                    Opcode::VecInsertLane if inst.aux == 0 && ops.len() == 2 => {
                        let vec = ValueId::new(ops[0]);
                        let scalar = ValueId::new(ops[1]);
                        if self.ty(vec) != TypeId::V128_I64 || !self.is_vec_const_zero(vec) {
                            continue;
                        }
                        let mut inter = Vec::new();
                        if let Some((ld, _)) = self.match_splat2s_i64(scalar, &mut inter) {
                            by_load.entry(ld).or_default().push((scalar, inter));
                        }
                    }
                    _ => {}
                }
            }
        }

        for (ld, consumers) in by_load {
            let Some((fp_sz, _)) = fp_mem_size_for_int_load(self.ty(ld)) else {
                continue;
            };
            if self.fused[ld.index()] || self.uses[ld.index()] == 0 {
                continue;
            }
            let mut all_inter: FxHashSet<ValueId> = FxHashSet::default();
            for (_, inter) in &consumers {
                for &iv in inter {
                    if iv != ld {
                        all_inter.insert(iv);
                    }
                }
            }
            if all_inter.iter().any(|&iv| self.fused[iv.index()]) {
                continue;
            }
            let mut accounted: FxHashMap<ValueId, u32> = FxHashMap::default();
            for (direct_arg, _) in &consumers {
                *accounted.entry(*direct_arg).or_default() += 1;
            }
            for &iv in &all_inter {
                if let Some(def) = self.def_inst(iv) {
                    for_each_value_operand(f, def, |op| {
                        if op == ld || all_inter.contains(&op) {
                            *accounted.entry(op).or_default() += 1;
                        }
                    });
                }
            }
            let ld_ok = accounted.get(&ld).copied().unwrap_or(0) == self.uses[ld.index()];
            let inter_ok = all_inter
                .iter()
                .all(|&iv| accounted.get(&iv).copied().unwrap_or(0) == self.uses[iv.index()]);
            if ld_ok && inter_ok {
                self.vec_load_fp.insert(ld, fp_sz);
                for iv in all_inter {
                    self.fused[iv.index()] = true;
                }
            }
        }
    }

    /// Lowers a promoted integer `Load` directly into an FP/SIMD register (`ldr h/s/d`) at its
    /// original program point.
    pub(super) fn try_lower_vec_load(
        &mut self,
        ptr: ValueId,
        res: ValueId,
        volatile: bool,
    ) -> Result<bool, CodegenError> {
        let Some(&fp_sz) = self.vec_load_fp.get(&res) else {
            return Ok(false);
        };
        let op = MemOp::Fp(fp_sz);
        let d = self.new_f();
        if !volatile
            && let Some((base, idx, extend, shifted)) = self.try_reg_offset_addr(ptr, op.bytes())?
        {
            self.emit_reg_offset_mem(true, op, d, base, idx, extend, shifted);
        } else {
            let addr = self.addr_of(ptr)?;
            self.mem_with_volatile(true, op, d, &addr, 0, volatile);
        }
        self.set1(res, d);
        Ok(true)
    }

    /// Lowers `VecSplat(scalar)` via `VecDupElement` when `scalar` traces to a promoted FP load.
    pub(super) fn try_lower_splat_from_vec_load(
        &mut self,
        arr: VArr,
        lane: LaneType,
        chunks: usize,
        scalar: ValueId,
        res: ValueId,
    ) -> Result<bool, CodegenError> {
        if self.vec_load_fp.is_empty() || !lane.is_int() {
            return Ok(false);
        }
        let mut inter = Vec::new();
        let Some((ld, byte_off)) =
            self.extract_load_lane(scalar, lane.bytes(), &mut inter)
        else {
            return Ok(false);
        };
        if !self.vec_load_fp.contains_key(&ld) {
            return Ok(false);
        }
        let rv = self.regs(ld)?[0];
        let idx = (byte_off / lane.bytes()) as u8;
        let d = self.new_f();
        self.real(|o| A64Inst::VecDupElement {
            arr,
            rd: o.dv(d),
            rn: o.uv(rv),
            index: idx,
        });
        self.set(res, vec![d; chunks]);
        Ok(true)
    }

    /// Lowers `VecInsertLane(zero: v128<i64>, 0, splat_2x32)` via `dup vD.2s, vN.s[idx]` when
    /// the 32-bit lane traces to a promoted FP load (`dup.2s` zeros bits 64..127 automatically).
    pub(super) fn try_lower_insert_from_vec_load(
        &mut self,
        lane: LaneType,
        chunks: usize,
        scalar: ValueId,
        res: ValueId,
    ) -> Result<bool, CodegenError> {
        if self.vec_load_fp.is_empty() || lane != LaneType::I64 || chunks != 1 {
            return Ok(false);
        }
        let mut inter = Vec::new();
        let Some((ld, byte_off)) = self.match_splat2s_i64(scalar, &mut inter) else {
            return Ok(false);
        };
        if !self.vec_load_fp.contains_key(&ld) {
            return Ok(false);
        }
        let rv = self.regs(ld)?[0];
        let idx = (byte_off / 4) as u8;
        let d = self.new_f();
        self.real(|o| A64Inst::VecDupElement {
            arr: VArr::S2,
            rd: o.dv(d),
            rn: o.uv(rv),
            index: idx,
        });
        self.set1(res, d);
        Ok(true)
    }

    /// Returns `true` when `def` is a single 64-bit AArch64 Advanced SIMD inline-asm
    /// instruction (`.2s`/`.4h`/`.8b` destination), which architecturally zeros bits `64..127`.
    pub(super) fn inline_asm_zeros_upper_64(&self, def: &Inst) -> bool {
        let Some(asm) = self.f.aux_asm.get(def.aux as usize) else {
            return false;
        };
        if !matches!(
            self.ty(def.result).vec_info(),
            Some((VecWidth::V128, _, _))
        ) {
            return false;
        }
        let tpl = asm.template.trim();
        if tpl.contains(';') || tpl.contains('\n') {
            return false;
        }
        let Some((mnem, rest)) = tpl.split_once(char::is_whitespace) else {
            return false;
        };
        let is_64b_simd_mnem = matches!(
            mnem,
            "sqdmulh"
                | "sqrdmulh"
                | "mla"
                | "mls"
                | "mul"
                | "add"
                | "sub"
                | "and"
                | "orr"
                | "eor"
                | "ushr"
                | "sshr"
                | "shl"
                | "cmgt"
                | "cmeq"
                | "cmge"
                | "cmhi"
                | "cmhs"
                | "shrn"
                | "xtn"
                | "rev64"
                | "rev32"
                | "rev16"
                | "dup"
        );
        if !is_64b_simd_mnem {
            return false;
        }
        let rest = rest.trim_start();
        rest.starts_with("{0:v}.2s,")
            || rest.starts_with("{0:v}.4h,")
            || rest.starts_with("{0:v}.8b,")
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, InstFlags, ModuleBuilder, Opcode, TypeId};
    use wz_target::{OptLevel, TargetSpec};

    use crate::enc::{A64Inst, VArr};
    use crate::isel::tests::compile_and_lower_with_opt;
    use crate::vcode::MKind;

    #[test]
    fn promotes_splat_only_scalar_loads_to_fp_load_and_dup_element() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "splat_lanes",
            vec![TypeId::PTR, TypeId::V128_I32],
            vec![TypeId::V128_I32],
            CallingConv::AppleAapcs64,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let ptr = fb.param(0);
            let vec_in = fb.param(1);
            let packed = fb.load(ptr, TypeId::I64, 8);
            let lo = fb.cast(Opcode::Trunc, packed, TypeId::I32);
            let c32 = fb.const_int(TypeId::I64, 32);
            let hi64 = fb.binop(Opcode::LShr, InstFlags::NONE, packed, c32);
            let hi = fb.cast(Opcode::Trunc, hi64, TypeId::I32);
            let v_lo = fb.vec_splat(lo, TypeId::V128_I32);
            let v_hi = fb.vec_splat(hi, TypeId::V128_I32);
            let p1 = fb.binop(Opcode::Mul, InstFlags::NONE, vec_in, v_lo);
            let out = fb.binop(Opcode::Add, InstFlags::NONE, p1, v_hi);
            fb.ret(&[out]);
            fb.finish();
        }
        let m = mb.finish();
        let (lowered, _, _) = compile_and_lower_with_opt(&m, OptLevel::Aggressive);
        let has_dup_gpr = lowered
            .vcode
            .insts
            .iter()
            .any(|vi| matches!(vi.kind, MKind::Real(A64Inst::VecDupGpr { .. })));
        let dup_elems: Vec<u8> = lowered
            .vcode
            .insts
            .iter()
            .filter_map(|vi| match vi.kind {
                MKind::Real(A64Inst::VecDupElement {
                    arr: VArr::S4,
                    index,
                    ..
                }) => Some(index),
                _ => None,
            })
            .collect();
        assert!(!has_dup_gpr, "splat-only i64 load must not emit VecDupGpr");
        assert_eq!(dup_elems, vec![0, 1], "expected dup.4s[0] and dup.4s[1]");
    }

    #[test]
    fn promotes_packed_2s_splat_insert_lane_to_fp_load_and_dup_2s() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "splat_2s_pair",
            vec![TypeId::PTR],
            vec![TypeId::V128_I64],
            CallingConv::AppleAapcs64,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let ptr = fb.param(0);
            let packed = fb.load(ptr, TypeId::I64, 8);
            let c32 = fb.const_int(TypeId::I64, 32);
            let m32 = fb.const_int(TypeId::I64, 0xffff_ffff);
            let lo = fb.binop(Opcode::And, InstFlags::NONE, packed, m32);
            let lo_hi = fb.binop(Opcode::Shl, InstFlags::NONE, lo, c32);
            let splat0 = fb.binop(Opcode::Or, InstFlags::NONE, lo, lo_hi);
            let hi = fb.binop(Opcode::LShr, InstFlags::NONE, packed, c32);
            let hi_hi = fb.binop(Opcode::Shl, InstFlags::NONE, hi, c32);
            let splat1 = fb.binop(Opcode::Or, InstFlags::NONE, hi, hi_hi);
            let zero = fb.const_zero(TypeId::V128_I64);
            let v0 = fb.vec_insert_lane(zero, 0, splat0);
            let v1 = fb.vec_insert_lane(zero, 0, splat1);
            let out = fb.binop(Opcode::Add, InstFlags::NONE, v0, v1);
            fb.ret(&[out]);
            fb.finish();
        }
        let m = mb.finish();
        let (lowered, _, _) = compile_and_lower_with_opt(&m, OptLevel::Aggressive);
        let has_fmov_gpr = lowered
            .vcode
            .insts
            .iter()
            .any(|vi| matches!(vi.kind, MKind::Real(A64Inst::FmovFromGpr { .. })));
        let dup2s: Vec<u8> = lowered
            .vcode
            .insts
            .iter()
            .filter_map(|vi| match vi.kind {
                MKind::Real(A64Inst::VecDupElement {
                    arr: VArr::S2,
                    index,
                    ..
                }) => Some(index),
                _ => None,
            })
            .collect();
        assert!(!has_fmov_gpr, "2s-splat load must not round-trip via FmovFromGpr");
        assert_eq!(dup2s, vec![0, 1], "expected dup.2s[0] and dup.2s[1]");
    }
}
