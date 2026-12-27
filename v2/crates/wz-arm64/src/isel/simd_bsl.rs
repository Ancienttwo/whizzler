//! NEON `bsl.16b` and `bic.16b` pattern matching for integer vector bitwise ops.
//!
//! Rust's `core::arch::aarch64::vbslq_*` lowers through `stdarch` as
//! `(mask & t) | ((mask ^ -1) & f)` (or `(mask & t) | (~mask & f)`). Recognizing
//! that idiom directly during ARM64 instruction selection collapses 4 NEON ops
//! (`and` + `eor` + `and` + `orr` plus an all-ones constant register) into a
//! single `bsl.16b` instruction, and collapses `(~mask) & x` into `bic.16b`.

use wz_ir::{BlockId, Inst, Opcode, ValueId};

use super::{Lower, simd};
use crate::CodegenError;
use crate::enc::{VArr, VecBinOp};

pub(super) struct VecBslMatch {
    pub(super) mask: ValueId,
    pub(super) t: ValueId,
    pub(super) f: ValueId,
    pub(super) fused: [Option<ValueId>; 3],
}

pub(super) struct VecBicMatch {
    pub(super) lhs: ValueId,
    pub(super) mask: ValueId,
    pub(super) fused_not: Option<ValueId>,
}

impl Lower<'_> {
    /// Returns `true` iff `v` is an all-ones constant integer vector (`0xff` in every byte).
    fn is_vec_all_ones(&self, v: ValueId) -> bool {
        let Some(def) = self.def_inst(v) else {
            return false;
        };
        match def.op {
            Opcode::ConstVec => {
                if let Some(wz_ir::ConstData::Vec { bytes, len }) =
                    self.f.aux_consts.get(def.ops_start as usize)
                {
                    let n = usize::from(*len);
                    n > 0 && bytes[..n].iter().all(|&b| b == 0xff)
                } else {
                    false
                }
            }
            Opcode::VecSplat => {
                let ops = self.f.inst_raw_operands(def);
                let Some(&s_raw) = ops.first() else {
                    return false;
                };
                let Some(c) = self.ir_const_int(ValueId::new(s_raw)) else {
                    return false;
                };
                let Ok((_, lane, _, _, _)) = simd::vec_neon_info(self.ty(v)) else {
                    return false;
                };
                let mask = if lane.bits() >= 64 {
                    u128::from(u64::MAX)
                } else {
                    (1u128 << lane.bits()) - 1
                };
                (c & mask) == mask
            }
            _ => false,
        }
    }

    /// If `v` computes `~x` (`Not(x)` or `Xor(x, all_ones)`), returns `Some(x)`.
    fn match_vec_not(&self, v: ValueId) -> Option<ValueId> {
        let def = self.def_inst(v)?;
        let ops = self.f.inst_raw_operands(def);
        match def.op {
            Opcode::Not if ops.len() == 1 => Some(ValueId::new(ops[0])),
            Opcode::Xor if ops.len() >= 2 => {
                let x = ValueId::new(ops[0]);
                let y = ValueId::new(ops[1]);
                if self.is_vec_all_ones(y) {
                    Some(x)
                } else if self.is_vec_all_ones(x) {
                    Some(y)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Matches `Or(And(m, t), And(~m, f))` (in any operand order) on integer vectors.
    pub(super) fn match_vec_bsl(&self, bb: Option<BlockId>, a: ValueId, b: ValueId) -> Option<VecBslMatch> {
        let da = self.def_inst(a)?;
        let db = self.def_inst(b)?;
        if da.op != Opcode::And || db.op != Opcode::And {
            return None;
        }
        let a_ops = self.f.inst_raw_operands(da);
        let b_ops = self.f.inst_raw_operands(db);
        if a_ops.len() < 2 || b_ops.len() < 2 {
            return None;
        }
        let (a0, a1) = (ValueId::new(a_ops[0]), ValueId::new(a_ops[1]));
        let (b0, b1) = (ValueId::new(b_ops[0]), ValueId::new(b_ops[1]));

        let can_fuse = |v: ValueId| -> Option<ValueId> {
            let ok_bb = bb.is_none_or(|b_id| self.in_block(v, b_id));
            if ok_bb && self.uses.get(v.index()).copied().unwrap_or(2) == 1 {
                Some(v)
            } else {
                None
            }
        };

        // Helper: try `pos_and` = `And(m, t)` and `neg_and` = `And(~m, f)`.
        let try_pair = |p0: ValueId,
                        p1: ValueId,
                        n0: ValueId,
                        n1: ValueId|
         -> Option<(ValueId, ValueId, ValueId, ValueId)> {
            // Check if `n0 == ~m` and `m` is `p0` or `p1`.
            if let Some(m) = self.match_vec_not(n0) {
                if m == p0 {
                    return Some((m, p1, n1, n0));
                }
                if m == p1 {
                    return Some((m, p0, n1, n0));
                }
            }
            if let Some(m) = self.match_vec_not(n1) {
                if m == p0 {
                    return Some((m, p1, n0, n1));
                }
                if m == p1 {
                    return Some((m, p0, n0, n1));
                }
            }
            None
        };

        let (mask, t, f, not_m) = try_pair(a0, a1, b0, b1)
            .or_else(|| try_pair(b0, b1, a0, a1))?;

        // Ensure `a` and `b` live in the same block when called during fusion planning;
        // if either `And` is in another block with multiple uses we still save the `bsl`
        // only when at least the `And`s are fused (avoiding duplicate work).
        if bb.is_some() && !(self.in_block(a, bb.unwrap()) && self.in_block(b, bb.unwrap())) {
            return None;
        }
        Some(VecBslMatch {
            mask,
            t,
            f,
            fused: [can_fuse(a), can_fuse(b), can_fuse(not_m)],
        })
    }

    /// Matches `And(x, ~m)` or `And(~m, x)` on integer vectors for ARM64 `bic.16b`.
    pub(super) fn match_vec_bic(&self, bb: Option<BlockId>, a: ValueId, b: ValueId) -> Option<VecBicMatch> {
        let check = |cand_not: ValueId, other: ValueId| -> Option<VecBicMatch> {
            let m = self.match_vec_not(cand_not)?;
            if let Some(b_id) = bb
                && !self.in_block(cand_not, b_id)
            {
                return None;
            }
            let fused_not = if bb.is_none_or(|b_id| self.in_block(cand_not, b_id))
                && self.uses.get(cand_not.index()).copied().unwrap_or(2) == 1
            {
                Some(cand_not)
            } else {
                None
            };
            Some(VecBicMatch {
                lhs: other,
                mask: m,
                fused_not,
            })
        };
        check(b, a).or_else(|| check(a, b))
    }

    /// Marks single-use child instructions fused into NEON `bsl.16b` or `bic.16b`.
    pub(super) fn mark_vec_bsl_bic_fused(&mut self, bb: BlockId, inst: &Inst) -> bool {
        let res = inst.result;
        if !res.is_valid() || !self.ty(res).is_vec() {
            return false;
        }
        let ops = self.f.inst_raw_operands(inst);
        if ops.len() < 2 {
            return false;
        }
        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        match inst.op {
            Opcode::Or => {
                if let Some(m) = self.match_vec_bsl(Some(bb), a, b) {
                    for fv in m.fused.into_iter().flatten() {
                        self.fused[fv.index()] = true;
                    }
                    return true;
                }
                false
            }
            Opcode::And => {
                if let Some(m) = self.match_vec_bic(Some(bb), a, b) {
                    if let Some(fv) = m.fused_not {
                        self.fused[fv.index()] = true;
                    }
                    return true;
                }
                false
            }
            _ => false,
        }
    }

    /// Lowers `(m & t) | (~m & f)` to `bsl.16b` and `x & ~m` to `bic.16b`.
    pub(super) fn try_lower_vec_bsl_or_bic(
        &mut self,
        op: Opcode,
        a: ValueId,
        b: ValueId,
        res: ValueId,
        chunks: usize,
    ) -> Result<bool, CodegenError> {
        match op {
            Opcode::Or => {
                if !(self.is_fused(a) || self.is_fused(b)) {
                    return Ok(false);
                }
                let Some(m) = self.match_vec_bsl(None, a, b) else {
                    return Ok(false);
                };
                let rms = self.regs(m.mask)?;
                let rts = self.regs(m.t)?;
                let rfs = self.regs(m.f)?;
                let mut out = Vec::with_capacity(chunks);
                for c in 0..chunks {
                    out.push(self.vbsl(rms[c], rts[c], rfs[c]));
                }
                self.set(res, out);
                Ok(true)
            }
            Opcode::And => {
                let Some(m) = self.match_vec_bic(None, a, b) else {
                    return Ok(false);
                };
                if !m.fused_not.is_some_and(|fv| self.is_fused(fv)) {
                    return Ok(false);
                }
                let rl = self.regs(m.lhs)?;
                let rm = self.regs(m.mask)?;
                let mut out = Vec::with_capacity(chunks);
                for c in 0..chunks {
                    out.push(self.vbin(VecBinOp::Bic, VArr::B16, rl[c], rm[c]));
                }
                self.set(res, out);
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}
