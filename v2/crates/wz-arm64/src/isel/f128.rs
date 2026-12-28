//! IEEE-754 binary128 (`f128`) soft-float instruction selection for `wz-arm64`.
//!
//! Passes and returns `TypeId::F128` in 128-bit `q` registers (`v0`/`v1` -> `v0`)
//! per AAPCS64 (both Linux & Darwin), lowers sign-bit operations (`FNeg`, `FAbs`,
//! `FCopySign`) and `Bitcast(F128 <-> I128)` directly with NEON instructions, and
//! lowers arithmetic, comparisons, and conversions to compiler-rt / libgcc TF helpers.

use wz_ir::{ConstData, FCmpPred, Function, Inst, Opcode, TypeId, ValueId};
use wz_regalloc::VReg;

use super::{HelperId, Lower};
use crate::CodegenError;
use crate::enc::{
    A64Inst, AddSubOp, Cond, CondSelOp, ElemSize, FpSize, Gpr, LogicOp, Size, VArr, VecBinOp,
};
use crate::regs::{pv, px};
use crate::vcode::{MKind, OpList};

/// Returns `true` if `inst` is a scalar `TypeId::F128` instruction handled here.
pub(super) fn is_f128_inst(f: &Function, inst: &Inst) -> bool {
    let res_f128 = inst.result.is_valid() && f.value_type(inst.result) == Some(TypeId::F128);
    let ops = f.inst_raw_operands(inst);
    let op0_f128 = !ops.is_empty()
        && matches!(
            inst.op,
            Opcode::FAdd
                | Opcode::FSub
                | Opcode::FMul
                | Opcode::FDiv
                | Opcode::FRem
                | Opcode::FMin
                | Opcode::FMax
                | Opcode::FSqrt
                | Opcode::FNeg
                | Opcode::FAbs
                | Opcode::FCeil
                | Opcode::FFloor
                | Opcode::FTrunc
                | Opcode::FRound
                | Opcode::Fma
                | Opcode::FCopySign
                | Opcode::FCmp
                | Opcode::FPExt
                | Opcode::FPTrunc
                | Opcode::FPToSI
                | Opcode::FPToUI
                | Opcode::FPToSISat
                | Opcode::FPToUISat
                | Opcode::Bitcast
        )
        && f.value_type(ValueId::new(ops[0])) == Some(TypeId::F128);

    match inst.op {
        Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::SIToFP
        | Opcode::UIToFP => res_f128,
        Opcode::FAdd
        | Opcode::FSub
        | Opcode::FMul
        | Opcode::FDiv
        | Opcode::FRem
        | Opcode::FMin
        | Opcode::FMax
        | Opcode::FSqrt
        | Opcode::FNeg
        | Opcode::FAbs
        | Opcode::FCeil
        | Opcode::FFloor
        | Opcode::FTrunc
        | Opcode::FRound
        | Opcode::Fma
        | Opcode::FCopySign
        | Opcode::FCmp
        | Opcode::FPExt
        | Opcode::FPTrunc
        | Opcode::FPToSI
        | Opcode::FPToUI
        | Opcode::FPToSISat
        | Opcode::FPToUISat
        | Opcode::Bitcast => res_f128 || op0_f128,
        _ => false,
    }
}

impl Lower<'_> {
    fn emit_f128_vconst(&mut self, bits: u128) -> VReg {
        if bits == 0 {
            return self.vzero();
        }
        let d = self.new_f();
        let mut o = OpList::default();
        o.dv(d);
        let idx = self.vc.push_vconst(bits.to_le_bytes());
        self.emit(MKind::VConst { idx }, o);
        d
    }

    pub(super) fn lower_f128_inst(&mut self, inst: &Inst) -> Result<(), CodegenError> {
        let ops = self.f.inst_raw_operands(inst);
        let res = inst.result;
        match inst.op {
            Opcode::ConstFloat => {
                let ConstData::Float(bits) = self.f.aux_consts[inst.ops_start as usize] else {
                    return Err(CodegenError::new("wz-arm64: malformed f128 ConstFloat".into()));
                };
                let d = self.emit_f128_vconst(bits);
                self.set1(res, d);
                Ok(())
            }
            Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison => {
                let d = self.vzero();
                self.set1(res, d);
                Ok(())
            }
            Opcode::FNeg => {
                let a = self.reg(ValueId::new(ops[0]))?;
                let mask = self.emit_f128_vconst(1u128 << 127);
                let d = self.new_f();
                self.real(|o| A64Inst::vec(VecBinOp::Eor, VArr::B16, o.dv(d), o.uv(a), o.uv(mask)));
                self.set1(res, d);
                Ok(())
            }
            Opcode::FAbs => {
                let a = self.reg(ValueId::new(ops[0]))?;
                let mask = self.emit_f128_vconst(1u128 << 127);
                let d = self.new_f();
                self.real(|o| A64Inst::vec(VecBinOp::Bic, VArr::B16, o.dv(d), o.uv(a), o.uv(mask)));
                self.set1(res, d);
                Ok(())
            }
            Opcode::FCopySign => {
                let a = self.reg(ValueId::new(ops[0]))?;
                let b = self.reg(ValueId::new(ops[1]))?;
                let mask = self.emit_f128_vconst(1u128 << 127);
                let mag = self.new_f();
                let sgn = self.new_f();
                let d = self.new_f();
                self.real(|o| A64Inst::vec(VecBinOp::Bic, VArr::B16, o.dv(mag), o.uv(a), o.uv(mask)));
                self.real(|o| A64Inst::vec(VecBinOp::And, VArr::B16, o.dv(sgn), o.uv(b), o.uv(mask)));
                self.real(|o| A64Inst::vec(VecBinOp::Orr, VArr::B16, o.dv(d), o.uv(mag), o.uv(sgn)));
                self.set1(res, d);
                Ok(())
            }
            Opcode::Bitcast => {
                let src_v = ValueId::new(ops[0]);
                let src_ty = self.ty(src_v);
                let dst_ty = self.ty(res);
                if src_ty == TypeId::I128 && dst_ty == TypeId::F128 {
                    let pair = self.regs(src_v)?;
                    let tmp = self.new_f();
                    self.real(|o| A64Inst::FmovFromGpr {
                        size: FpSize::D,
                        int_size: Size::X,
                        rd: o.dv(tmp),
                        rn: o.ug(pair[0]),
                    });
                    let d = self.new_f();
                    let mut o = OpList::default();
                    let rd = crate::enc::VReg::new(
                        o.raw(wz_regalloc::Operand::Def(d, wz_regalloc::Constraint::Tied(1))),
                    );
                    let _src = o.uv(tmp);
                    let rn = o.ug(pair[1]);
                    self.emit(
                        MKind::Real(A64Inst::VecInsGpr {
                            elem: ElemSize::D,
                            rd,
                            index: 1,
                            rn,
                        }),
                        o,
                    );
                    self.set1(res, d);
                    return Ok(());
                }
                if src_ty == TypeId::F128 && dst_ty == TypeId::I128 {
                    let src = self.reg(src_v)?;
                    let lo = self.new_g();
                    let hi = self.new_g();
                    self.real(|o| A64Inst::VecUmov {
                        elem: ElemSize::D,
                        rd: o.dg(lo),
                        rn: o.uv(src),
                        index: 0,
                    });
                    self.real(|o| A64Inst::VecUmov {
                        elem: ElemSize::D,
                        rd: o.dg(hi),
                        rn: o.uv(src),
                        index: 1,
                    });
                    self.set(res, vec![lo, hi]);
                    return Ok(());
                }
                let src = self.reg(src_v)?;
                let d = self.new_f();
                self.real(|o| A64Inst::vmov(o.dv(d), o.uv(src)));
                self.set1(res, d);
                Ok(())
            }
            Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv | Opcode::FRem
            | Opcode::FMin | Opcode::FMax => {
                let h = match inst.op {
                    Opcode::FAdd => HelperId::Addtf3,
                    Opcode::FSub => HelperId::Subtf3,
                    Opcode::FMul => HelperId::Multf3,
                    Opcode::FDiv => HelperId::Divtf3,
                    Opcode::FRem => HelperId::Fmodf128,
                    Opcode::FMin => HelperId::Fminf128,
                    Opcode::FMax => HelperId::Fmaxf128,
                    _ => unreachable!(),
                };
                let a = self.reg(ValueId::new(ops[0]))?;
                let b = self.reg(ValueId::new(ops[1]))?;
                let sym = self.mi.helper(h);
                let out = self.call_helper(sym, vec![(a, pv(0)), (b, pv(1))], &[pv(0)])[0];
                self.set1(res, out);
                Ok(())
            }
            Opcode::FSqrt | Opcode::FCeil | Opcode::FFloor | Opcode::FTrunc | Opcode::FRound => {
                let h = match inst.op {
                    Opcode::FSqrt => HelperId::Sqrtf128,
                    Opcode::FCeil => HelperId::Ceilf128,
                    Opcode::FFloor => HelperId::Floorf128,
                    Opcode::FTrunc => HelperId::Truncf128,
                    Opcode::FRound => HelperId::Roundf128,
                    _ => unreachable!(),
                };
                let a = self.reg(ValueId::new(ops[0]))?;
                let sym = self.mi.helper(h);
                let out = self.call_helper(sym, vec![(a, pv(0))], &[pv(0)])[0];
                self.set1(res, out);
                Ok(())
            }
            Opcode::Fma => {
                let a = self.reg(ValueId::new(ops[0]))?;
                let b = self.reg(ValueId::new(ops[1]))?;
                let c = self.reg(ValueId::new(ops[2]))?;
                let sym = self.mi.helper(HelperId::Fmaf128);
                let out = self.call_helper(sym, vec![(a, pv(0)), (b, pv(1)), (c, pv(2))], &[pv(0)])[0];
                self.set1(res, out);
                Ok(())
            }
            Opcode::FCmp => self.lower_f128_fcmp(inst),
            Opcode::FPExt => {
                let src_v = ValueId::new(ops[0]);
                let src = self.reg(src_v)?;
                let h = match self.ty(src_v) {
                    TypeId::F16 => HelperId::Extendhftf2,
                    TypeId::F32 => HelperId::Extendsftf2,
                    TypeId::F64 => HelperId::Extenddftf2,
                    other => {
                        return Err(CodegenError::unsupported(&format!("fpext {other} -> f128")));
                    }
                };
                let sym = self.mi.helper(h);
                let out = self.call_helper(sym, vec![(src, pv(0))], &[pv(0)])[0];
                self.set1(res, out);
                Ok(())
            }
            Opcode::FPTrunc => {
                let src = self.reg(ValueId::new(ops[0]))?;
                let h = match self.ty(res) {
                    TypeId::F16 => HelperId::Trunctfhf2,
                    TypeId::F32 => HelperId::Trunctfsf2,
                    TypeId::F64 => HelperId::Trunctfdf2,
                    other => {
                        return Err(CodegenError::unsupported(&format!("fptrunc f128 -> {other}")));
                    }
                };
                let sym = self.mi.helper(h);
                let out = self.call_helper(sym, vec![(src, pv(0))], &[pv(0)])[0];
                self.set1(res, out);
                Ok(())
            }
            Opcode::SIToFP | Opcode::UIToFP => self.lower_int_to_f128(inst),
            Opcode::FPToSI | Opcode::FPToUI | Opcode::FPToSISat | Opcode::FPToUISat => {
                self.lower_f128_to_int(inst)
            }
            other => Err(CodegenError::unsupported(&format!("f128 {}", other.as_str()))),
        }
    }

    fn lower_f128_fcmp(&mut self, inst: &Inst) -> Result<(), CodegenError> {
        let ops = self.f.inst_raw_operands(inst);
        let a = self.reg(ValueId::new(ops[0]))?;
        let b = self.reg(ValueId::new(ops[1]))?;
        let pred = FCmpPred::from_u16(inst.aux).unwrap_or(FCmpPred::Oeq);

        let single = match pred {
            FCmpPred::Oeq => Some((HelperId::Eqtf2, Cond::Eq)),
            FCmpPred::Une => Some((HelperId::Netf2, Cond::Ne)),
            FCmpPred::Olt => Some((HelperId::Lttf2, Cond::Lt)),
            FCmpPred::Ole => Some((HelperId::Letf2, Cond::Le)),
            FCmpPred::Ogt => Some((HelperId::Gttf2, Cond::Gt)),
            FCmpPred::Oge => Some((HelperId::Getf2, Cond::Ge)),
            FCmpPred::Ord => Some((HelperId::Unordtf2, Cond::Eq)),
            FCmpPred::Uno => Some((HelperId::Unordtf2, Cond::Ne)),
            FCmpPred::Ult => Some((HelperId::Getf2, Cond::Lt)),
            FCmpPred::Ule => Some((HelperId::Gttf2, Cond::Le)),
            FCmpPred::Ugt => Some((HelperId::Letf2, Cond::Gt)),
            FCmpPred::Uge => Some((HelperId::Lttf2, Cond::Ge)),
            FCmpPred::One | FCmpPred::Ueq => None,
        };

        if let Some((h, cond)) = single {
            let sym = self.mi.helper(h);
            let r = self.call_helper(sym, vec![(a, pv(0)), (b, pv(1))], &[px(0)])[0];
            self.real(|o| A64Inst::add_imm(AddSubOp::Subs, Size::W, crate::enc::Gpr::ZR, o.ug(r), 0));
            let d = self.cset(cond);
            self.set1(inst.result, d);
            return Ok(());
        }

        let u_sym = self.mi.helper(HelperId::Unordtf2);
        let u_res = self.call_helper(u_sym, vec![(a, pv(0)), (b, pv(1))], &[px(0)])[0];
        let e_sym = self.mi.helper(HelperId::Eqtf2);
        let e_res = self.call_helper(e_sym, vec![(a, pv(0)), (b, pv(1))], &[px(0)])[0];

        let (c1, c2, lop) = if pred == FCmpPred::One {
            (Cond::Eq, Cond::Ne, LogicOp::And)
        } else {
            (Cond::Ne, Cond::Eq, LogicOp::Orr)
        };
        self.real(|o| A64Inst::add_imm(AddSubOp::Subs, Size::W, crate::enc::Gpr::ZR, o.ug(u_res), 0));
        let b1 = self.cset(c1);
        self.real(|o| A64Inst::add_imm(AddSubOp::Subs, Size::W, crate::enc::Gpr::ZR, o.ug(e_res), 0));
        let b2 = self.cset(c2);
        let d = self.new_g();
        self.real(|o| A64Inst::logic(lop, Size::W, o.dg(d), o.ug(b1), o.ug(b2)));
        self.set1(inst.result, d);
        Ok(())
    }

    fn lower_int_to_f128(&mut self, inst: &Inst) -> Result<(), CodegenError> {
        let src_v = ValueId::new(self.f.inst_raw_operands(inst)[0]);
        let src_ty = self.ty(src_v);
        let signed = inst.op == Opcode::SIToFP;

        if src_ty == TypeId::I128 {
            let pair = self.regs(src_v)?;
            let h = if signed { HelperId::Floattitf } else { HelperId::Floatuntitf };
            let sym = self.mi.helper(h);
            let out = self.call_helper(sym, vec![(pair[0], px(0)), (pair[1], px(1))], &[pv(0)])[0];
            self.set1(inst.result, out);
            return Ok(());
        }

        let mut raw = self.reg(src_v)?;
        let h = match src_ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 => {
                if signed {
                    let b = super::int_bits(src_ty).unwrap_or(8);
                    raw = self.sext_from(raw, b);
                }
                if signed { HelperId::Floatsitf } else { HelperId::Floatunsitf }
            }
            TypeId::I32 => {
                if signed { HelperId::Floatsitf } else { HelperId::Floatunsitf }
            }
            TypeId::I64 => {
                if signed { HelperId::Floatditf } else { HelperId::Floatunditf }
            }
            other => {
                return Err(CodegenError::unsupported(&format!("int_to_f128 from {other}")));
            }
        };
        let sym = self.mi.helper(h);
        let out = self.call_helper(sym, vec![(raw, px(0))], &[pv(0)])[0];
        self.set1(inst.result, out);
        Ok(())
    }

    fn lower_f128_to_int(&mut self, inst: &Inst) -> Result<(), CodegenError> {
        let src = self.reg(ValueId::new(self.f.inst_raw_operands(inst)[0]))?;
        let dst_ty = self.ty(inst.result);
        let signed = matches!(inst.op, Opcode::FPToSI | Opcode::FPToSISat);
        if matches!(inst.op, Opcode::FPToSISat | Opcode::FPToUISat) {
            return self.lower_f128_to_int_sat(src, dst_ty, signed, inst.result);
        }

        if dst_ty == TypeId::I128 {
            let h = if signed { HelperId::Fixtfti } else { HelperId::Fixunstfti };
            let sym = self.mi.helper(h);
            let out = self.call_helper(sym, vec![(src, pv(0))], &[px(0), px(1)]);
            self.set(inst.result, out);
            return Ok(());
        }

        let h = match dst_ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                if signed { HelperId::Fixtfsi } else { HelperId::Fixunstfsi }
            }
            TypeId::I64 => {
                if signed { HelperId::Fixtfdi } else { HelperId::Fixunstfdi }
            }
            other => {
                return Err(CodegenError::unsupported(&format!("f128_to_int to {other}")));
            }
        };
        let sym = self.mi.helper(h);
        let mut r = self.call_helper(sym, vec![(src, pv(0))], &[px(0)])[0];
        if let Some(b) = super::int_bits(dst_ty)
            && b < 64
        {
            r = self.zext_from(r, b);
        }
        self.set1(inst.result, r);
        Ok(())
    }

    fn csel_if_nz(&mut self, flag: VReg, if_nz: u64, fallback: VReg) -> VReg {
        let kv = (if_nz != 0).then(|| self.iconst(if_nz));
        self.real(|o| A64Inst::add_imm(AddSubOp::Subs, Size::W, Gpr::ZR, o.ug(flag), 0));
        let d = self.new_g();
        self.real(|o| {
            let rn = kv.map_or(Gpr::ZR, |v| o.ug(v));
            A64Inst::csel(CondSelOp::Csel, Size::X, o.dg(d), rn, o.ug(fallback), Cond::Ne)
        });
        d
    }

    /// Saturating `f128 -> int` (`FPToSISat` / `FPToUISat`) with Rust `as` semantics:
    /// - NaN (`__unordtf2(x, x) != 0`) -> `0`
    /// - `x <= lo_bound` (`__letf2(x, lo_bound) <= 0`) -> `MIN` (`0` for unsigned)
    /// - `x >= hi_bound` (`__getf2(x, hi_bound) >= 0`) -> `MAX`
    /// - Sanitizes out-of-range/NaN inputs to `0.0` before calling `__fix*tf*` so the
    ///   libcall only ever observes strictly in-range finite values.
    fn lower_f128_to_int_sat(
        &mut self,
        src: VReg,
        dst_ty: TypeId,
        signed: bool,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let bits = super::int_bits(dst_ty)
            .ok_or_else(|| CodegenError::unsupported(&format!("f128_to_int_sat to {dst_ty}")))?;
        let (lo_bits, hi_bits) = f128_sat_bounds(signed, bits);

        // 1. Check NaN: `__unordtf2(src, src) != 0`.
        let u_sym = self.mi.helper(HelperId::Unordtf2);
        let u_res = self.call_helper(u_sym, vec![(src, pv(0)), (src, pv(1))], &[px(0)])[0];
        self.real(|o| A64Inst::add_imm(AddSubOp::Subs, Size::W, Gpr::ZR, o.ug(u_res), 0));
        let is_nan = self.cset(Cond::Ne);

        // 2. Check lower bound: `__letf2(src, lo_bound) <= 0`.
        let lo_v = self.emit_f128_vconst(lo_bits);
        let le_sym = self.mi.helper(HelperId::Letf2);
        let le_res = self.call_helper(le_sym, vec![(src, pv(0)), (lo_v, pv(1))], &[px(0)])[0];
        self.real(|o| A64Inst::add_imm(AddSubOp::Subs, Size::W, Gpr::ZR, o.ug(le_res), 0));
        let is_lo = self.cset(Cond::Le);

        // 3. Check upper bound: `__getf2(src, hi_bound) >= 0`.
        let hi_v = self.emit_f128_vconst(hi_bits);
        let ge_sym = self.mi.helper(HelperId::Getf2);
        let ge_res = self.call_helper(ge_sym, vec![(src, pv(0)), (hi_v, pv(1))], &[px(0)])[0];
        self.real(|o| A64Inst::add_imm(AddSubOp::Subs, Size::W, Gpr::ZR, o.ug(ge_res), 0));
        let is_hi = self.cset(Cond::Ge);

        // 4. Sanitize `src` to `0.0` whenever `is_nan | is_lo | is_hi` is non-zero.
        let t_clamped = self.new_g();
        self.real(|o| A64Inst::logic(LogicOp::Orr, Size::W, o.dg(t_clamped), o.ug(is_nan), o.ug(is_lo)));
        let clamped = self.new_g();
        self.real(|o| A64Inst::logic(LogicOp::Orr, Size::W, o.dg(clamped), o.ug(t_clamped), o.ug(is_hi)));
        let x_mask = self.new_g();
        self.real(|o| A64Inst::add_reg(AddSubOp::Sub, Size::X, o.dg(x_mask), Gpr::ZR, o.ug(clamped)));
        let v_mask = self.new_f();
        self.real(|o| A64Inst::VecDupGpr {
            arr: VArr::D2,
            rd: o.dv(v_mask),
            rn: o.ug(x_mask),
        });
        let safe_src = self.new_f();
        self.real(|o| {
            A64Inst::vec(VecBinOp::Bic, VArr::B16, o.dv(safe_src), o.uv(src), o.uv(v_mask))
        });

        // 5. Convert sanitized in-range `f128` via `__fix*tf*`, then select clamped result.
        if dst_ty == TypeId::I128 {
            let h = if signed { HelperId::Fixtfti } else { HelperId::Fixunstfti };
            let sym = self.mi.helper(h);
            let out = self.call_helper(sym, vec![(safe_src, pv(0))], &[px(0), px(1)]);
            let (mut lo, mut hi) = (out[0], out[1]);
            let (min_lo, min_hi) = if signed { (0u64, 1u64 << 63) } else { (0u64, 0u64) };
            let (max_lo, max_hi) = if signed {
                (u64::MAX, i64::MAX as u64)
            } else {
                (u64::MAX, u64::MAX)
            };
            lo = self.csel_if_nz(is_lo, min_lo, lo);
            hi = self.csel_if_nz(is_lo, min_hi, hi);
            lo = self.csel_if_nz(is_hi, max_lo, lo);
            hi = self.csel_if_nz(is_hi, max_hi, hi);
            lo = self.csel_if_nz(is_nan, 0, lo);
            hi = self.csel_if_nz(is_nan, 0, hi);
            self.set(res, vec![lo, hi]);
            return Ok(());
        }

        let h = match dst_ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                if signed { HelperId::Fixtfsi } else { HelperId::Fixunstfsi }
            }
            TypeId::I64 => {
                if signed { HelperId::Fixtfdi } else { HelperId::Fixunstfdi }
            }
            other => {
                return Err(CodegenError::unsupported(&format!("f128_to_int_sat to {other}")));
            }
        };
        let sym = self.mi.helper(h);
        let mut r = self.call_helper(sym, vec![(safe_src, pv(0))], &[px(0)])[0];
        if bits < 64 {
            r = self.zext_from(r, bits);
        }
        let (min_val, max_val) = if signed {
            (1u64 << (bits - 1), (1u64 << (bits - 1)) - 1)
        } else {
            (0u64, if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 })
        };
        r = self.csel_if_nz(is_lo, min_val, r);
        r = self.csel_if_nz(is_hi, max_val, r);
        r = self.csel_if_nz(is_nan, 0, r);
        self.set1(res, r);
        Ok(())
    }
}

/// IEEE-754 binary128 bit pattern for `±2^exp` (`exp >= 0`).
const fn f128_pow2(neg: bool, exp: u32) -> u128 {
    let sign = if neg { 1u128 << 127 } else { 0 };
    let biased = ((16383u128 + exp as u128) & 0x7FFF) << 112;
    sign | biased
}

/// IEEE-754 binary128 bit pattern for exact integer `2^m - 1` (`1 <= m <= 112`).
const fn f128_pow2_minus_1(m: u32) -> u128 {
    let exp = m - 1;
    let biased = ((16383u128 + exp as u128) & 0x7FFF) << 112;
    let frac = if exp == 0 {
        0
    } else {
        ((1u128 << exp) - 1) << (112 - exp)
    };
    biased | frac
}

/// Exact `(lo_bound, hi_bound)` `f128` bit patterns for saturating conversion to an integer of
/// `bits` width (`1, 8, 16, 32, 64, 128`).
const fn f128_sat_bounds(signed: bool, bits: u8) -> (u128, u128) {
    if signed {
        let lo = f128_pow2(true, (bits - 1) as u32);
        let hi = match bits {
            1 => 0u128,
            128 => f128_pow2(false, 127),
            b => f128_pow2_minus_1((b - 1) as u32),
        };
        (lo, hi)
    } else {
        let lo = 0u128;
        let hi = if bits == 128 {
            f128_pow2(false, 128)
        } else {
            f128_pow2_minus_1(bits as u32)
        };
        (lo, hi)
    }
}
