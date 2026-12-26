//! General-purpose ARM64 instruction-selection peepholes:
//! - `SExt(Load(I8|I16|I32))` -> sign-extending load (`ldrsb`/`ldrsh`/`ldrsw`),
//!   including register-offset scaled addressing (`ldrsw x0, [x26, x0, lsl #2]`).
//! - Recent `Sub(a, b)` / `Sub(a, #imm)` / `Add(a, #imm)` + `ICmp(a, b)` ->
//!   in-place upgrade to flag-setting `subs` / `adds`, eliding redundant `cmp`/`cmn`.

use wz_ir::{BlockId, InstFlags, Opcode, TypeId, ValueId};
use wz_regalloc::{Constraint, Operand, VReg};

use super::Lower;
use crate::enc::{A64Inst, AddSubOp, BitfieldOp, CarryOp, LdStOp, Shift, Size};
use crate::vcode::MKind;

/// Maps `(load_ty, sext_dst_ty)` to the exact AArch64 sign-extending load opcode.
#[inline]
pub(crate) fn sext_load_op(src_ty: TypeId, dst_ty: TypeId) -> Option<LdStOp> {
    match (src_ty, dst_ty) {
        (TypeId::I8, TypeId::I32) => Some(LdStOp::LdrsbW),
        (TypeId::I8, TypeId::I64) => Some(LdStOp::LdrsbX),
        (TypeId::I16, TypeId::I32) => Some(LdStOp::LdrshW),
        (TypeId::I16, TypeId::I64) => Some(LdStOp::LdrshX),
        (TypeId::I32, TypeId::I64) => Some(LdStOp::Ldrsw),
        _ => None,
    }
}

/// Returns `true` if `kind` may read PSTATE.NZCV flags.
/// Note: callers also require `mkind_preserves_nzcv(kind)`, which already filters out
/// calls, inline asm, `ccmp`, `adds`/`subs`, `ands`, and memory bulk pseudos.
#[inline]
pub(crate) fn mkind_reads_nzcv(kind: &MKind) -> bool {
    match kind {
        MKind::Real(inst) => matches!(
            inst,
            A64Inst::BCond { .. }
                | A64Inst::CondSelect { .. }
                | A64Inst::FpCsel { .. }
                | A64Inst::AddSubCarry {
                    op: CarryOp::Adc | CarryOp::Adcs | CarryOp::Sbc | CarryOp::Sbcs,
                    ..
                }
        ),
        MKind::BrFlags { .. } => true,
        _ => false,
    }
}

impl<'a> Lower<'a> {
    /// Marks single-use non-volatile `Load(I8|I16|I32)` instructions whose sole consumer
    /// is a `SExt` to `I32`/`I64`, so `lower_load` directly emits `ldrsb`/`ldrsh`/`ldrsw`
    /// and `lower_cast` becomes a zero-cost alias.
    pub(crate) fn compute_sext_loads(&mut self) {
        let f = self.f;
        for (b, _) in f.blocks.iter().enumerate() {
            if self.cfg.ir_to_m[b].is_none() {
                continue;
            }
            for iid in f.block_insts(BlockId::from_usize(b)) {
                let inst = &f.insts[iid.index()];
                if inst.op != Opcode::SExt || !inst.result.is_valid() {
                    continue;
                }
                if self.uses[inst.result.index()] == 0 || self.is_fused(inst.result) {
                    continue;
                }
                let ops = f.inst_raw_operands(inst);
                if ops.len() != 1 {
                    continue;
                }
                let src = ValueId::new(ops[0]);
                if self.uses[src.index()] != 1 || self.is_fused(src) {
                    continue;
                }
                let Some(def) = self.def_inst(src) else {
                    continue;
                };
                if def.op != Opcode::Load || def.flags.contains(InstFlags::VOLATILE) {
                    continue;
                }
                let src_ty = self.ty(src);
                let dst_ty = self.ty(inst.result);
                if sext_load_op(src_ty, dst_ty).is_some() {
                    self.sext_load_dst[src.index()] = Some(dst_ty);
                }
            }
        }
    }

    /// Scans backwards within the current machine block (up to 6 flag-independent instructions)
    /// for `sub rd, ra, rb` (unshifted `AddSubShifted`) and upgrades it in place to `subs rd, ra, rb`.
    /// Sound for ALL signed and unsigned `ICmp` predicates because `cmp ra, rb` is architecturally
    /// `subs xzr, ra, rb`.
    pub(crate) fn try_upgrade_recent_sub_to_subs(&mut self, size: Size, ra: VReg, rb: VReg) -> bool {
        let block_start = self.vc.blocks[self.cur as usize].start as usize;
        let end = self.vc.insts.len();
        let min_idx = end.saturating_sub(6).max(block_start);
        for idx in (min_idx..end).rev() {
            let vi = &self.vc.insts[idx];
            if let MKind::Real(A64Inst::AddSubShifted {
                op: AddSubOp::Sub,
                size: s,
                rd,
                rn,
                rm,
                shift: Shift::Lsl,
                amount: 0,
            }) = vi.kind
                && s == size
                && !rd.is_sp()
                && !rd.is_zr()
                && rd.index() == 0
                && rn.index() == 1
                && rm.index() == 2
                && vi.ops_len == 3
            {
                let s0 = vi.ops_start as usize;
                if matches!(self.vc.ops[s0], Operand::Def(_, Constraint::AnyReg))
                    && self.vc.ops[s0 + 1] == Operand::Use(ra, Constraint::AnyReg)
                    && self.vc.ops[s0 + 2] == Operand::Use(rb, Constraint::AnyReg)
                {
                    if let MKind::Real(A64Inst::AddSubShifted { op, .. }) =
                        &mut self.vc.insts[idx].kind
                    {
                        *op = AddSubOp::Subs;
                    }
                    return true;
                }
            }
            if !super::mkind_preserves_nzcv(&vi.kind) || mkind_reads_nzcv(&vi.kind) {
                return false;
            }
            let s0 = vi.ops_start as usize;
            let s1 = s0 + vi.ops_len as usize;
            for op in &self.vc.ops[s0..s1] {
                if let Operand::Def(d, _) | Operand::EarlyClobber(d, _) = *op
                    && (d == ra || d == rb)
                {
                    return false;
                }
            }
        }
        false
    }

    /// Scans backwards within the current machine block for `sub rd, ra, #imm12` (or `add` for `cmn`)
    /// and upgrades it in place to `subs` (or `adds`), eliding a redundant `cmp`/`cmn` immediate.
    pub(crate) fn try_upgrade_recent_sub_imm_to_subs(
        &mut self,
        size: Size,
        ra: VReg,
        imm12: u16,
        is_add: bool,
    ) -> bool {
        let block_start = self.vc.blocks[self.cur as usize].start as usize;
        let end = self.vc.insts.len();
        let min_idx = end.saturating_sub(6).max(block_start);
        let match_op = if is_add { AddSubOp::Add } else { AddSubOp::Sub };
        let new_op = if is_add { AddSubOp::Adds } else { AddSubOp::Subs };
        for idx in (min_idx..end).rev() {
            let vi = &self.vc.insts[idx];
            if let MKind::Real(A64Inst::AddSubImm {
                op,
                size: s,
                rd,
                imm12: im,
                lsl12: false,
                ..
            }) = vi.kind
                && op == match_op
                && s == size
                && im == imm12
                && !rd.is_sp()
                && !rd.is_zr()
                && vi.ops_len == 2
            {
                let s0 = vi.ops_start as usize;
                if matches!(self.vc.ops[s0], Operand::Def(_, Constraint::AnyReg))
                    && self.vc.ops[s0 + 1] == Operand::Use(ra, Constraint::AnyReg)
                {
                    if let MKind::Real(A64Inst::AddSubImm { op, .. }) =
                        &mut self.vc.insts[idx].kind
                    {
                        *op = new_op;
                    }
                    return true;
                }
            }
            if !super::mkind_preserves_nzcv(&vi.kind) || mkind_reads_nzcv(&vi.kind) {
                return false;
            }
            let s0 = vi.ops_start as usize;
            let s1 = s0 + vi.ops_len as usize;
            for op in &self.vc.ops[s0..s1] {
                if let Operand::Def(d, _) | Operand::EarlyClobber(d, _) = *op
                    && d == ra
                {
                    return false;
                }
            }
        }
        false
    }

    /// If the immediately preceding `VInst` in the current machine block is a 64-bit
    /// `lsl ro, rn, #k` (`ubfm x, x, #(64-k), #(63-k)` with `1 <= k <= 63`) defining `ro`,
    /// pops it and returns `Some((rn, k))` so a single-use consumer (`PtrOffset`) can fold
    /// it into `add rd, base, rn, lsl #k` (e.g. `Mul(u, 24)` -> `add + add lsl #3`).
    pub(crate) fn try_take_last_lsl64(&mut self, off: ValueId, ro: VReg) -> Option<(VReg, u8)> {
        let meta = self.f.values.get(off.index())?;
        if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) || meta.def == u32::MAX {
            return None;
        }
        let block_start = self.vc.blocks[self.cur as usize].start as usize;
        if self.vc.insts.len() <= block_start {
            return None;
        }
        let last = self.vc.insts.last()?;
        if last.ir_inst != Some(meta.def) {
            return None;
        }
        let MKind::Real(A64Inst::Bitfield {
            op: BitfieldOp::Ubfm,
            size: Size::X,
            immr,
            imms,
            ..
        }) = last.kind
        else {
            return None;
        };
        if immr == 0 || immr >= 64 || imms + 1 != immr || last.ops_len != 2 {
            return None;
        }
        let s0 = last.ops_start as usize;
        if s0 + 2 != self.vc.ops.len() {
            return None;
        }
        if self.vc.ops[s0] != Operand::Def(ro, Constraint::AnyReg) {
            return None;
        }
        let Operand::Use(rn_vreg, Constraint::AnyReg) = self.vc.ops[s0 + 1] else {
            return None;
        };
        let k = 64 - immr;
        self.vc.insts.pop();
        self.vc.ops.truncate(s0);
        self.fused[off.index()] = true;
        self.vals[off.index()] = super::ValState::Unset;
        Some((rn_vreg, k))
    }

    /// If `v` is a `ConstVec` or `VecSplat(const)` whose 16-byte chunk(s) were hoisted into
    /// a dominating clobber-free loop preheader for `self.cur`, returns those hoisted `VReg`s.
    pub(crate) fn try_hoisted_vec_const_for_val(&self, v: ValueId) -> Option<Vec<VReg>> {
        let def = self.def_inst(v)?;
        match def.op {
            Opcode::ConstVec => {
                let wz_ir::ConstData::Vec { bytes, len } =
                    self.f.aux_consts.get(def.ops_start as usize)?
                else {
                    return None;
                };
                let nbytes = usize::from(*len);
                if !matches!(nbytes, 16 | 32 | 64) {
                    return None;
                }
                let mut out = Vec::with_capacity(nbytes / 16);
                for &chunk in bytes[..nbytes].as_chunks::<16>().0 {
                    out.push(self.lookup_hoisted_vconst(chunk)?);
                }
                Some(out)
            }
            Opcode::VecSplat => {
                let s_raw = *self.f.inst_raw_operands(def).first()?;
                let c = self.ir_const_int(ValueId::new(s_raw))?;
                let (_, lane, _, _, chunks) = super::simd::vec_neon_info(self.ty(v)).ok()?;
                let bytes = super::simd::vec_splat_const_bytes(lane, c as u64)?;
                let r = self.lookup_hoisted_vconst(bytes)?;
                Some(vec![r; chunks])
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, FunctionBuilder, ICmpPred, Module, Opcode, Signature, TypeId};
    use wz_target::{OptLevel, TargetSpec};

    use crate::enc::{A64Inst, AddSubOp, LdStOp, Shift, Size};
    use crate::isel::{ModuleInfo, lower_function_with_opt};
    use crate::vcode::MKind;
    use crate::{ModuleCtx, compile_module};

    fn arm64_target() -> TargetSpec {
        TargetSpec::parse("aarch64-apple-darwin").unwrap()
    }

    #[test]
    fn fuses_sub_icmp_to_subs_sext_load_to_ldrsw_and_mul24_ptr_offset() {
        let target = arm64_target();
        let mut m = Module::new(target);
        // (base_i32: ptr, idx: i64, cap: i64, out_i32: ptr, vec_base: ptr) -> i64
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function("arm64_peepholes", sig, None);
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let (base_i32, idx, cap, out_i32, vec_base) =
                (f.params[0], f.params[1], f.params[2], f.params[3], f.params[4]);
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(bb);

            // 1. Sub(idx, cap) + ICmp(Uge, idx, cap) -> Select (must fuse into `subs`, no `cmp`)
            let wrapped = b.sub(idx, cap);
            let ge = b.icmp(ICmpPred::Uge, idx, cap);
            let ring = b.select(ge, wrapped, idx);

            // 2. Trunc(ring: i64 -> i32) + Store(i32) (elides redundant `mov w, w`)
            let trunc = b.cast(Opcode::Trunc, ring, TypeId::I32);
            b.store(out_i32, trunc, 4);

            // 3. SExt(Load(i32, base + idx*4), i64) -> `ldrsw x, [base, idx, lsl #2]`
            let sh2 = b.const_int(TypeId::I64, 2);
            let off4 = b.binop(Opcode::Shl, wz_ir::InstFlags::NONE, ring, sh2);
            let elem_ptr = b.ptr_offset(base_i32, off4);
            let w = b.load(elem_ptr, TypeId::I32, 4);
            let sx = b.cast(Opcode::SExt, w, TypeId::I64);

            // 4. Mul(sx, 24) + PtrOffset(vec_base, mul24) -> `add x, vec_base, x3, lsl #3`
            let c24 = b.const_int(TypeId::I64, 24);
            let off24 = b.mul(sx, c24);
            let vp = b.ptr_offset(vec_base, off24);
            let v = b.load(vp, TypeId::I64, 8);
            b.ret(&[v]);
        }

        let func_syms = [crate::enc::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&m, &ctx);
        let l = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Aggressive).unwrap();

        let has_subs_reg = l.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::AddSubShifted {
                    op: AddSubOp::Subs,
                    size: Size::X,
                    rd,
                    ..
                }) if !rd.is_zr()
            )
        });
        let has_cmp_reg = l.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::AddSubShifted {
                    op: AddSubOp::Subs,
                    size: Size::X,
                    rd,
                    ..
                }) if rd.is_zr()
            )
        });
        let has_ldrsw = l.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::LoadStore {
                    op: LdStOp::Ldrsw,
                    ..
                })
            )
        });
        let has_add_lsl3 = l.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::AddSubShifted {
                    op: AddSubOp::Add,
                    size: Size::X,
                    shift: Shift::Lsl,
                    amount: 3,
                    ..
                })
            )
        });
        assert!(has_subs_reg, "expected Sub+ICmp to fuse into flag-setting Subs");
        assert!(!has_cmp_reg, "expected redundant cmp to be elided after Subs fusion");
        assert!(has_ldrsw, "expected SExt(Load(i32)) to fuse into ldrsw");
        assert!(has_add_lsl3, "expected Mul(x, 24)+PtrOffset to fuse into add ..., lsl #3");

        // Full compilation + regalloc verification must succeed cleanly.
        compile_module(&m, &ctx).expect("module must compile and verify regalloc");
    }
}
