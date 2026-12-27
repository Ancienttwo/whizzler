//! Recombine scalar saturating casts on both halves of an f64x2.
//! Keep both conversions. Truncation alone would change NaN, overflow
//! and negative zero, whereas the vector conversions match each lane.
use super::*;

struct Pair {
    source: ValueId,
    into_int: VecUnOp,
    into_float: VecUnOp,
    folded: [ValueId; 7],
}

impl Lower<'_> {
    fn cast_pair(&self, bb: BlockId, inst: &Inst) -> Option<Pair> {
        use Opcode::*;
        if inst.aux != 1 || self.ty(inst.result) != TypeId::V128_F64 {
            return None;
        }
        let unary = |v, ty| {
            if self.ty(v) != ty || !self.in_block(v, bb) || self.use_count(v) != 1 {
                return None;
            }
            let op = self.def_inst(v)?;
            let &[x] = self.f.inst_raw_operands(op) else {
                return None;
            };
            (op.flags == InstFlags::NONE).then_some((op.op, op.aux, ValueId::new(x)))
        };
        let &[base, hi] = self.f.inst_raw_operands(inst) else {
            return None;
        };
        let (base, hi) = (ValueId::new(base), ValueId::new(hi));
        let (VecSplat, _, lo) = unary(base, TypeId::V128_F64)? else {
            return None;
        };
        let lane = |v, idx| {
            let (back, _, int) = unary(v, TypeId::F64)?;
            let (cast, _, x) = unary(int, TypeId::I64)?;
            let (VecExtractLane, k, src) = unary(x, TypeId::F64)? else {
                return None;
            };
            (k == idx && self.ty(src) == TypeId::V128_F64).then_some(((src, cast, back), int, x))
        };
        let (a, i0, x0) = lane(lo, 0)?;
        let (b, i1, x1) = lane(hi, 1)?;
        if a != b {
            return None;
        }
        let (source, cast, back) = a;
        let into_int = match cast {
            FPToSISat => VecUnOp::Fcvtzs,
            FPToUISat => VecUnOp::Fcvtzu,
            _ => return None,
        };
        let into_float = match back {
            SIToFP => VecUnOp::Scvtf,
            UIToFP => VecUnOp::Ucvtf,
            _ => return None,
        };
        Some(Pair {
            source,
            into_int,
            into_float,
            folded: [base, lo, hi, i0, i1, x0, x1],
        })
    }

    pub(crate) fn fuse_cast_pair(&mut self, bb: BlockId, inst: &Inst) {
        if let Some(pair) = self.cast_pair(bb, inst) {
            for v in pair.folded {
                self.fused[v.index()] = true;
            }
        }
    }

    pub(crate) fn lower_insert_or_cast_pair(
        &mut self,
        id: InstId,
        inst: &Inst,
    ) -> Result<(), CodegenError> {
        let args = self.f.inst_raw_operands(inst);
        let base = ValueId::new(args[0]);
        if self.is_fused(base)
            && let Some(pair) = self.cast_pair(self.f.inst_links[id.index()].block, inst)
        {
            let src = self.reg(pair.source)?;
            let ints = self.vun(pair.into_int, VArr::D2, src);
            let result = self.vun(pair.into_float, VArr::D2, ints);
            self.set(inst.result, vec![result]);
            return Ok(());
        }
        self.lower_vec_insert_lane(base, inst.aux, ValueId::new(args[1]), inst.result)
    }
}
