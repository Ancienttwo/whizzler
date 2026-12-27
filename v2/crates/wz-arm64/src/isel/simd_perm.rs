//! NEON select/abd, shuffle/swizzle, horizontal reductions, DotProd, Movemask,
//! and interleaving `ld3`/`ld4`/`st3`/`st4` structure ops for `Lower`.

use super::*;

impl Lower<'_> {
    pub(crate) fn plan_vec_select(&mut self, bb: BlockId, inst: &Inst) {
        if let Some((_, fvs)) = self.match_vec_abs(bb, inst) {
            for fv in fvs.into_iter().flatten() {
                self.fused[fv.index()] = true;
            }
        } else if let Some((_, _, _, fvs)) = self.match_vec_select_abd(bb, inst) {
            for fv in fvs.into_iter().flatten() {
                self.fused[fv.index()] = true;
            }
        } else if let Some((mask, _, _, _)) = self.match_vec_minmax(bb, inst)
            && self.uses[mask.index()] == 1
            && self.in_block(mask, bb)
        {
            self.fused[mask.index()] = true;
        }
    }

    // Adding the even and odd lanes of two packed pairs is exactly FADDP.
    // The two source shuffles must agree on both input order and lane order.
    pub(crate) fn pairwise_add_inputs(
        &self,
        bb: BlockId,
        inst: &Inst,
    ) -> Option<(ValueId, ValueId, ValueId, ValueId)> {
        let &[a, b] = self.f.inst_raw_operands(inst) else {
            return None;
        };
        let (a, b) = (ValueId::new(a), ValueId::new(b));
        let shuffle = |v: ValueId, expected: [u8; 2]| {
            if self.use_count(v) != 1 || !self.in_block(v, bb) {
                return None;
            }
            let s = self.def_inst(v)?;
            if s.op != Opcode::VecShuffle
                || self.f.aux_shuffles.get(s.aux as usize)?.as_slice() != expected
            {
                return None;
            }
            let &[x, y] = self.f.inst_raw_operands(s) else {
                return None;
            };
            Some((ValueId::new(x), ValueId::new(y)))
        };
        let (x, y) = shuffle(a, [0, 2])?;
        (shuffle(b, [1, 3])? == (x, y)).then_some((x, y, a, b))
    }

    pub(crate) fn lower_pairwise_add(&mut self, res: ValueId) -> Result<bool, CodegenError> {
        let Some((x, y, _, _)) = self
            .def_inst(res)
            .and_then(|i| self.pairwise_add_inputs(self.cur_ir(), i))
        else {
            return Ok(false);
        };
        let (a, b) = (self.reg(x)?, self.reg(y)?);
        let out = self.vbin(VecBinOp::Faddp, VArr::D2, a, b);
        self.set(res, vec![out]);
        Ok(true)
    }

    /// Matches `VecSelect(ICmp(Ugt|Uge|Ult|Ule|Sgt|Sge|Slt|Sle, x, y), Sub(x, y), Sub(y, x))`
    /// -> NEON `uabd`/`sabd`.
    pub(crate) fn match_vec_select_abd(
        &self,
        bb: BlockId,
        inst: &Inst,
    ) -> Option<(VecBinOp, ValueId, ValueId, [Option<ValueId>; 3])> {
        if inst.op != Opcode::VecSelect || inst.flags.contains(InstFlags::MSB_SELECT) {
            return None;
        }
        let ops = self.f.inst_raw_operands(inst);
        if ops.len() < 3 {
            return None;
        }
        let (mask, t, f) = (ValueId::new(ops[0]), ValueId::new(ops[1]), ValueId::new(ops[2]));
        let (arr, lane, _, _, _) = vec_neon_info(self.ty(inst.result)).ok()?;
        if !lane.is_int() || arr == VArr::D2 {
            return None;
        }
        let mdef = self.def_inst(mask)?;
        if mdef.op != Opcode::ICmp {
            return None;
        }
        let pred = ICmpPred::from_u16(mdef.aux)?;
        let mops = self.f.inst_raw_operands(mdef);
        if mops.len() < 2 {
            return None;
        }
        let (ca, cb) = (ValueId::new(mops[0]), ValueId::new(mops[1]));
        let dt = self.def_inst(t)?;
        let df = self.def_inst(f)?;
        if dt.op != Opcode::Sub || df.op != Opcode::Sub {
            return None;
        }
        let ot = self.f.inst_raw_operands(dt);
        let of = self.f.inst_raw_operands(df);
        if ot.len() < 2 || of.len() < 2 {
            return None;
        }
        let (t0, t1) = (ValueId::new(ot[0]), ValueId::new(ot[1]));
        let (f0, f1) = (ValueId::new(of[0]), ValueId::new(of[1]));
        if t0 != f1 || t1 != f0 || self.is_fused(t0) || self.is_fused(t1) {
            return None;
        }
        let abd_op = if ca == t0 && cb == t1 {
            match pred {
                ICmpPred::Ugt | ICmpPred::Uge => VecBinOp::Uabd,
                ICmpPred::Sgt | ICmpPred::Sge => VecBinOp::Sabd,
                _ => return None,
            }
        } else if ca == t1 && cb == t0 {
            match pred {
                ICmpPred::Ult | ICmpPred::Ule => VecBinOp::Uabd,
                ICmpPred::Slt | ICmpPred::Sle => VecBinOp::Sabd,
                _ => return None,
            }
        } else {
            return None;
        };
        let fm = (self.use_count(mask) == 1 && self.in_block(mask, bb)).then_some(mask);
        let ft = (self.use_count(t) == 1 && self.in_block(t, bb)).then_some(t);
        let ff = (self.use_count(f) == 1 && self.in_block(f, bb)).then_some(f);
        Some((abd_op, t0, t1, [fm, ft, ff]))
    }

    pub(crate) fn lower_vec_select(
        &mut self,
        inst: &Inst,
        mask: ValueId,
        t: ValueId,
        f: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, lane, _, _, chunks) = vec_neon_info(self.ty(res))?;
        let bb = self.cur_ir();
        if let Some((x, _)) = self.match_vec_abs(bb, inst) {
            let rxs = self.regs(x)?;
            let out: Vec<VReg> = rxs
                .into_iter()
                .take(chunks)
                .map(|rx| self.vun(VecUnOp::Abs, arr, rx))
                .collect();
            self.set(res, out);
            return Ok(());
        }
        if let Some((abd_op, x, y, _)) = self.match_vec_select_abd(bb, inst) {
            let rxs = self.regs(x)?;
            let rys = self.regs(y)?;
            let out: Vec<VReg> = (0..chunks)
                .map(|c| self.vbin(abd_op, arr, rxs[c], rys[c]))
                .collect();
            self.set(res, out);
            return Ok(());
        }
        if let Some((_, mm_op, a, b)) = self.match_vec_minmax(bb, inst) {
            let ras = self.regs(a)?;
            let rbs = self.regs(b)?;
            let out: Vec<VReg> = (0..chunks)
                .map(|c| self.vbin(mm_op, arr, ras[c], rbs[c]))
                .collect();
            self.set(res, out);
            return Ok(());
        }
        let rms = self.regs(mask)?;
        let rts = self.regs(t)?;
        let rfs = self.regs(f)?;
        let msb = inst.flags.contains(InstFlags::MSB_SELECT);
        let shift = (lane.bits() - 1) as u8;
        let use_bit = !msb && self.use_count(mask) > 1 && self.use_count(f) == 1;
        let use_bif = !msb && !use_bit && self.use_count(mask) > 1 && self.use_count(t) == 1;
        let mut out = Vec::with_capacity(chunks);
        for c in 0..chunks {
            let rm = if msb {
                self.vshift_imm(VecShiftOp::Sshr, arr, rms[c], shift)
            } else {
                rms[c]
            };
            if use_bit {
                out.push(self.vbit(rfs[c], rts[c], rm));
            } else if use_bif {
                out.push(self.vbif(rts[c], rfs[c], rm));
            } else {
                out.push(self.vbsl(rm, rts[c], rfs[c]));
            }
        }
        self.set(res, out);
        Ok(())
    }

    /// Scalar `Select(cond: i1, t: V128/V256/V512, f: V128/V256/V512)`.
    pub(crate) fn lower_vec_scalar_select(
        &mut self,
        cond: ValueId,
        t: ValueId,
        f: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (_, _, _, _, chunks) = vec_storage_info(self.ty(res))?;
        if let Some(k) = self.const_int(cond) {
            return self.alias(res, if k & 1 != 0 { t } else { f });
        }
        // Materialize `t` and `f` BEFORE emitting flags so nothing can clobber NZCV.
        let rts = self.regs(t)?;
        let rfs = self.regs(f)?;
        let cc = self.select_cond_flags(cond)?;
        let mask_g = self.new_g();
        self.real(|o| A64Inst::csetm(Size::X, o.dg(mask_g), cc));
        let mask_v = self.new_f();
        self.real(|o| A64Inst::VecDupGpr {
            arr: VArr::D2,
            rd: o.dv(mask_v),
            rn: o.ug(mask_g),
        });
        let out: Vec<VReg> = if chunks > 1 {
            (0..chunks)
                .map(|c| self.vbit(rfs[c], rts[c], mask_v))
                .collect()
        } else {
            vec![self.vbsl(mask_v, rts[0], rfs[0])]
        };
        self.set(res, out);
        Ok(())
    }

    /// Bitcast involving NEON vectors (`V128/V256/V512` same width, or `V128 <-> I128`).
    pub(crate) fn lower_vec_bitcast(
        &mut self,
        a: ValueId,
        res: ValueId,
        st: TypeId,
        dt: TypeId,
    ) -> Result<(), CodegenError> {
        let s_chunks = if st.is_vec() {
            Some(vec_storage_info(st)?.4)
        } else {
            None
        };
        let d_chunks = if dt.is_vec() {
            Some(vec_storage_info(dt)?.4)
        } else {
            None
        };
        if let (Some(sc), Some(dc)) = (s_chunks, d_chunks)
            && sc == dc
        {
            return self.alias(res, a);
        }
        if st == TypeId::I128 && d_chunks == Some(1) {
            let ra = self.regs(a)?;
            let d = self.pack_i64_pair_to_v128(ra[0], ra[1]);
            self.set1(res, d);
            return Ok(());
        }
        if s_chunks == Some(1) && dt == TypeId::I128 {
            let rv = self.reg(a)?;
            let lo = self.vumov(ElemSize::D, rv, 0);
            let hi = self.vumov(ElemSize::D, rv, 1);
            self.set(res, vec![lo, hi]);
            return Ok(());
        }
        Err(CodegenError::unsupported(&format!(
            "SIMD bitcast {st} -> {dt}"
        )))
    }

    pub(super) fn pack_i64_pair_to_v128(&mut self, lo: VReg, hi: VReg) -> VReg {
        let v0 = self.new_f();
        self.real(|o| A64Inst::FmovFromGpr {
            size: FpSize::D,
            int_size: Size::X,
            rd: o.dv(v0),
            rn: o.ug(lo),
        });
        let v1 = self.new_f();
        let mut o = OpList::default();
        let kv = o.raw(Operand::Use(v0, Constraint::AnyReg));
        let kd = o.raw(Operand::Def(v1, Constraint::Tied(usize::from(kv))));
        let rn = o.ug(hi);
        self.emit(
            MKind::Real(A64Inst::VecInsGpr {
                elem: ElemSize::D,
                rd: PhysVReg::new(kd),
                index: 1,
                rn,
            }),
            o,
        );
        v1
    }

    // --------------------------------------------------- shuffle & swizzle

    /// Emits native single-register NEON permutes (`rev64`, `rev32`, `rev16`,
    /// cyclic `ext` including 64-bit half swaps, and full 128-bit `rev64 + ext #8`)
    /// before falling back to `tbl` + literal-pool mask indices.
    #[allow(clippy::too_many_arguments)]
    fn try_emit_single_reg_perm(
        &mut self,
        arr: VArr,
        cl: usize,
        slice: &[u8],
        base: usize,
        src_len: usize,
        same_ab: bool,
        src: VReg,
    ) -> Option<VReg> {
        if slice.len() != cl || cl == 0 || cl > 16 {
            return None;
        }
        let mut norm = [0usize; 16];
        for (i, &m) in slice.iter().enumerate() {
            let raw = usize::from(m);
            norm[i] = if same_ab {
                if raw >= 2 * src_len {
                    return None;
                }
                raw % src_len
            } else {
                if raw < base || raw >= base + src_len {
                    return None;
                }
                raw - base
            };
        }
        let ns = &norm[..cl];
        if (0..cl).all(|i| ns[i] == i) {
            return Some(src);
        }
        let lane_bytes = 16 / cl;
        let is_rev_group = |g: usize| -> bool {
            cl >= g
                && cl.is_multiple_of(g)
                && ns
                    .iter()
                    .enumerate()
                    .all(|(i, &s)| s == (i / g) * g + (g - 1 - (i % g)))
        };
        if lane_bytes < 8 && is_rev_group(8 / lane_bytes) {
            return Some(self.vun(VecUnOp::Rev64, arr, src));
        }
        if lane_bytes < 4 && is_rev_group(4 / lane_bytes) {
            return Some(self.vun(VecUnOp::Rev32, arr, src));
        }
        if lane_bytes == 1 && is_rev_group(2) {
            return Some(self.vun(VecUnOp::Rev16, arr, src));
        }
        let rot = ns[0];
        if rot > 0 && rot < cl && (0..cl).all(|i| ns[i] == (rot + i) % cl) {
            return Some(self.vext(src, src, (rot * lane_bytes) as u8));
        }
        if lane_bytes < 8 && (0..cl).all(|i| ns[i] == cl - 1 - i) {
            let r = self.vun(VecUnOp::Rev64, arr, src);
            return Some(self.vext(r, r, 8));
        }
        None
    }

    pub(crate) fn lower_vec_shuffle(
        &mut self,
        inst: &Inst,
        a: ValueId,
        b: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, _, lanes, chunk_lanes, chunks) = vec_storage_info(self.ty(res))?;
        let sm = self
            .f
            .aux_shuffles
            .get(inst.aux as usize)
            .copied()
            .ok_or_else(|| CodegenError::new("wz-arm64: invalid shuffle mask index".into()))?;
        let mask = sm.as_slice();
        let n = usize::from(lanes);
        if mask.len() != n {
            return Err(CodegenError::new(format!(
                "wz-arm64: shuffle mask len {} != {n}",
                mask.len()
            )));
        }

        // Identity checks.
        if (0..n).all(|i| usize::from(mask[i]) == i) {
            return self.alias(res, a);
        }
        if (0..n).all(|i| usize::from(mask[i]) == n + i) {
            return self.alias(res, b);
        }

        let cl = usize::from(chunk_lanes);

        // Single-lane broadcast (`dup vd.<arr>, vn.<e>[idx]`).
        if mask.iter().all(|&m| m == mask[0]) && usize::from(mask[0]) < 2 * n {
            let idx = usize::from(mask[0]);
            let (src, lane_idx) = if idx < n {
                (self.regs(a)?[idx / cl], (idx % cl) as u8)
            } else {
                let bi = idx - n;
                (self.regs(b)?[bi / cl], (bi % cl) as u8)
            };
            let d = self.new_f();
            self.real(|o| A64Inst::VecDupElement {
                arr,
                rd: o.dv(d),
                rn: o.uv(src),
                index: lane_idx,
            });
            self.set(res, vec![d; chunks]);
            return Ok(());
        }

        if chunks > 1 {
            let lane_bytes = 16 / cl;
            let ras = self.regs(a)?;
            let rbs = self.regs(b)?;
            let mut srcs = Vec::with_capacity(chunks * 2);
            srcs.extend_from_slice(&ras[..chunks]);
            srcs.extend_from_slice(&rbs[..chunks]);
            let mut out = Vec::with_capacity(chunks);
            for oc in 0..chunks {
                let slice = &mask[oc * cl..(oc + 1) * cl];
                let first_src = usize::from(slice[0]);
                if first_src < 2 * n
                    && first_src % cl == 0
                    && (0..cl).all(|i| usize::from(slice[i]) == first_src + i)
                {
                    out.push(srcs[first_src / cl]);
                    continue;
                }
                if first_src < 2 * n {
                    let sc = first_src / cl;
                    if let Some(perm) =
                        self.try_emit_single_reg_perm(arr, cl, slice, sc * cl, cl, false, srcs[sc])
                    {
                        out.push(perm);
                        continue;
                    }
                }
                let mut acc: Option<VReg> = None;
                for (sc, &src_reg) in srcs.iter().enumerate() {
                    let lo_lane = sc * cl;
                    let hi_lane = lo_lane + cl;
                    let mut idx_bytes = [0xFFu8; 16];
                    let mut any = false;
                    for (i, &m) in slice.iter().enumerate() {
                        let s = usize::from(m);
                        if s >= lo_lane && s < hi_lane {
                            let local = s - lo_lane;
                            for j in 0..lane_bytes {
                                idx_bytes[i * lane_bytes + j] = (local * lane_bytes + j) as u8;
                            }
                            any = true;
                        }
                    }
                    if any {
                        let idx_v = self.vconst(idx_bytes);
                        let part = self.vtbl1(src_reg, idx_v);
                        acc = Some(match acc {
                            None => part,
                            Some(prev) => self.vbin(VecBinOp::Orr, VArr::B16, prev, part),
                        });
                    }
                }
                out.push(acc.unwrap_or_else(|| self.vzero()));
            }
            self.set(res, out);
            return Ok(());
        }

        // Special-case NEON permutes: zip1/2, uzp1/2, trn1/2.
        let is_zip1 = (0..n).all(|i| {
            let want = if i % 2 == 0 { i / 2 } else { n + i / 2 };
            usize::from(mask[i]) == want
        });
        let is_zip2 = (0..n).all(|i| {
            let want = if i % 2 == 0 {
                n / 2 + i / 2
            } else {
                n + n / 2 + i / 2
            };
            usize::from(mask[i]) == want
        });
        let is_uzp1 = (0..n).all(|i| {
            let want = if i < n / 2 { 2 * i } else { n + 2 * (i - n / 2) };
            usize::from(mask[i]) == want
        });
        let is_uzp2 = (0..n).all(|i| {
            let want = if i < n / 2 {
                2 * i + 1
            } else {
                n + 2 * (i - n / 2) + 1
            };
            usize::from(mask[i]) == want
        });
        let is_trn1 = (0..n).all(|i| {
            let want = if i % 2 == 0 { i } else { n + i - 1 };
            usize::from(mask[i]) == want
        });
        let is_trn2 = (0..n).all(|i| {
            let want = if i % 2 == 0 { i + 1 } else { n + i };
            usize::from(mask[i]) == want
        });

        let perm_op = if is_zip1 {
            Some(VecBinOp::Zip1)
        } else if is_zip2 {
            Some(VecBinOp::Zip2)
        } else if is_uzp1 {
            Some(VecBinOp::Uzp1)
        } else if is_uzp2 {
            Some(VecBinOp::Uzp2)
        } else if is_trn1 {
            Some(VecBinOp::Trn1)
        } else if is_trn2 {
            Some(VecBinOp::Trn2)
        } else {
            None
        };
        if let Some(op) = perm_op {
            let ra = self.reg(a)?;
            let rb = self.reg(b)?;
            let d = self.vbin(op, arr, ra, rb);
            self.set1(res, d);
            return Ok(());
        }

        // Special-case `ext` (`a:b` or `b:a` rotated by constant lane count).
        let lane_bytes = 16 / n;
        let first = usize::from(mask[0]);
        if first > 0 && first < n && (0..n).all(|i| usize::from(mask[i]) == first + i) {
            let ra = self.reg(a)?;
            let rb = self.reg(b)?;
            let d = self.vext(ra, rb, (first * lane_bytes) as u8);
            self.set1(res, d);
            return Ok(());
        }
        if first > n
            && first < 2 * n
            && (0..n).all(|i| usize::from(mask[i]) == (first + i) % (2 * n))
        {
            let ra = self.reg(a)?;
            let rb = self.reg(b)?;
            let d = self.vext(rb, ra, ((first - n) * lane_bytes) as u8);
            self.set1(res, d);
            return Ok(());
        }

        // General fallback: native single-register `rev`/`ext`, else 1- or 2-register `tbl`.
        let uses_a = mask.iter().any(|&m| usize::from(m) < n);
        let uses_b = mask.iter().any(|&m| usize::from(m) >= n && usize::from(m) < 2 * n);
        let mut idx_bytes = [0xFFu8; 16];
        let d = if uses_a && !uses_b {
            let ra = self.reg(a)?;
            if let Some(perm) = self.try_emit_single_reg_perm(arr, n, mask, 0, n, false, ra) {
                self.set1(res, perm);
                return Ok(());
            }
            for (i, &m) in mask.iter().enumerate() {
                let src = usize::from(m);
                if src < n {
                    for j in 0..lane_bytes {
                        idx_bytes[i * lane_bytes + j] = (src * lane_bytes + j) as u8;
                    }
                }
            }
            let idx = self.vconst(idx_bytes);
            self.vtbl1(ra, idx)
        } else if uses_b && !uses_a {
            let rb = self.reg(b)?;
            if let Some(perm) = self.try_emit_single_reg_perm(arr, n, mask, n, n, false, rb) {
                self.set1(res, perm);
                return Ok(());
            }
            for (i, &m) in mask.iter().enumerate() {
                let src = usize::from(m);
                if src >= n && src < 2 * n {
                    let s = src - n;
                    for j in 0..lane_bytes {
                        idx_bytes[i * lane_bytes + j] = (s * lane_bytes + j) as u8;
                    }
                }
            }
            let idx = self.vconst(idx_bytes);
            self.vtbl1(rb, idx)
        } else if a == b {
            // Same input value for both halves -> native permute or single-reg `tbl`!
            let ra = self.reg(a)?;
            if let Some(perm) = self.try_emit_single_reg_perm(arr, n, mask, 0, n, true, ra) {
                self.set1(res, perm);
                return Ok(());
            }
            for (i, &m) in mask.iter().enumerate() {
                let src = usize::from(m);
                if src < 2 * n {
                    let s = src % n;
                    for j in 0..lane_bytes {
                        idx_bytes[i * lane_bytes + j] = (s * lane_bytes + j) as u8;
                    }
                }
            }
            let idx = self.vconst(idx_bytes);
            self.vtbl1(ra, idx)
        } else {
            for (i, &m) in mask.iter().enumerate() {
                let src = usize::from(m);
                if src < 2 * n {
                    for j in 0..lane_bytes {
                        idx_bytes[i * lane_bytes + j] = (src * lane_bytes + j) as u8;
                    }
                }
            }
            let ra = self.reg(a)?;
            let rb = self.reg(b)?;
            let idx = self.vconst(idx_bytes);
            self.vtbl2(ra, rb, idx)
        };
        self.set1(res, d);
        Ok(())
    }

    fn swizzle_v128_chunk(&mut self, arr: VArr, chunk_lanes: u8, rt: VReg, ri: VReg) -> VReg {
        if arr == VArr::B16 {
            return self.vtbl1(rt, ri);
        }
        let lb = 16 / usize::from(chunk_lanes);
        let shift = lb.trailing_zeros() as u8;
        let limit = {
            let mut b = [0u8; 16];
            for lane in 0..usize::from(chunk_lanes) {
                b[lane * lb] = chunk_lanes;
            }
            self.vconst(b)
        };
        let oob = self.vbin(VecBinOp::Cmhs, arr, ri, limit);
        let scaled = self.vshift_imm(VecShiftOp::Shl, arr, ri, shift);
        let masked = self.vbin(VecBinOp::Orr, VArr::B16, scaled, oob);
        let mut rep = [0u8; 16];
        let mut add_off = [0u8; 16];
        for lane in 0..usize::from(chunk_lanes) {
            for j in 0..lb {
                rep[lane * lb + j] = (lane * lb) as u8;
                add_off[lane * lb + j] = j as u8;
            }
        }
        let rep_v = self.vconst(rep);
        let add_v = self.vconst(add_off);
        let byte_base = self.vtbl1(masked, rep_v);
        let byte_idx = self.vbin(VecBinOp::Add, VArr::B16, byte_base, add_v);
        let final_idx = self.vbin(VecBinOp::Orr, VArr::B16, byte_idx, oob);
        self.vtbl1(rt, final_idx)
    }

    pub(crate) fn lower_vec_swizzle(
        &mut self,
        table: ValueId,
        indices: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, lane, _, chunk_lanes, chunks) = vec_neon_info(self.ty(res))?;
        let rts = self.regs(table)?;
        let ris = self.regs(indices)?;
        if chunks == 1 {
            let d = self.swizzle_v128_chunk(arr, chunk_lanes, rts[0], ris[0]);
            self.set1(res, d);
            return Ok(());
        }
        let lb = lane.bytes() as usize;
        let mut out = Vec::with_capacity(chunks);
        for &ri in ris.iter().take(chunks) {
            let mut acc = self.swizzle_v128_chunk(arr, chunk_lanes, rts[0], ri);
            for (tc, &rt) in rts.iter().enumerate().take(chunks).skip(1) {
                let base_lane = (tc as u64) * u64::from(chunk_lanes);
                let mut sub_b = [0u8; 16];
                let le = base_lane.to_le_bytes();
                for l in 0..usize::from(chunk_lanes) {
                    sub_b[l * lb..(l + 1) * lb].copy_from_slice(&le[..lb]);
                }
                let sub_v = self.vconst(sub_b);
                let adj = self.vbin(VecBinOp::Sub, arr, ri, sub_v);
                let part = self.swizzle_v128_chunk(arr, chunk_lanes, rt, adj);
                acc = self.vbin(VecBinOp::Orr, VArr::B16, acc, part);
            }
            out.push(acc);
        }
        self.set(res, out);
        Ok(())
    }

    // --------------------------------------------------- horizontal reductions

    pub(crate) fn lower_vec_reduce(
        &mut self,
        op: Opcode,
        vec: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, lane, _, _, chunks) = vec_neon_info(self.ty(vec))?;
        let rvs = self.regs(vec)?;
        let elem = elem_size(lane);
        if chunks > 1
            && arr == VArr::D2
            && !lane.is_float()
            && matches!(
                op,
                Opcode::VecReduceMin
                    | Opcode::VecReduceMax
                    | Opcode::VecReduceUMin
                    | Opcode::VecReduceUMax
            )
        {
            let cond = match op {
                Opcode::VecReduceMin => Cond::Lt,
                Opcode::VecReduceMax => Cond::Gt,
                Opcode::VecReduceUMin => Cond::Lo,
                _ => Cond::Hi,
            };
            let mut best = self.vumov(ElemSize::D, rvs[0], 0);
            for (c, &rv) in rvs.iter().take(chunks).enumerate() {
                let start = usize::from(c == 0);
                for lane_i in start..2 {
                    let cand = self.vumov(ElemSize::D, rv, lane_i as u8);
                    self.real(|o| A64Inst::cmp(Size::X, o.ug(cand), o.ug(best)));
                    let next = self.new_g();
                    self.real(|o| {
                        A64Inst::csel(
                            crate::enc::CondSelOp::Csel,
                            Size::X,
                            o.dg(next),
                            o.ug(cand),
                            o.ug(best),
                            cond,
                        )
                    });
                    best = next;
                }
            }
            self.set1(res, best);
            return Ok(());
        }
        let mut rv = rvs[0];
        if chunks > 1 {
            let (fold_op, fold_arr) = match op {
                Opcode::VecReduceAdd if lane.is_float() => (VecBinOp::Fadd, arr),
                Opcode::VecReduceAdd => (VecBinOp::Add, arr),
                Opcode::VecReduceMin if lane.is_float() => (VecBinOp::Fminnm, arr),
                Opcode::VecReduceMax if lane.is_float() => (VecBinOp::Fmaxnm, arr),
                Opcode::VecReduceMin => (VecBinOp::Smin, arr),
                Opcode::VecReduceMax => (VecBinOp::Smax, arr),
                Opcode::VecReduceUMin => (VecBinOp::Umin, arr),
                Opcode::VecReduceUMax => (VecBinOp::Umax, arr),
                Opcode::VecReduceAnd => (VecBinOp::And, VArr::B16),
                Opcode::VecReduceOr => (VecBinOp::Orr, VArr::B16),
                Opcode::VecReduceXor => (VecBinOp::Eor, VArr::B16),
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "SIMD {}",
                        op.as_str()
                    )));
                }
            };
            for &next in &rvs[1..chunks] {
                rv = self.vbin(fold_op, fold_arr, rv, next);
            }
        }
        let d = match op {
            Opcode::VecReduceAdd => {
                if lane.is_float() {
                    let s1 = self.vbin(VecBinOp::Faddp, arr, rv, rv);
                    if arr == VArr::S4 {
                        self.vbin(VecBinOp::Faddp, arr, s1, s1)
                    } else {
                        s1
                    }
                } else if arr == VArr::D2 {
                    let p = self.vbin(VecBinOp::Addp, VArr::D2, rv, rv);
                    self.vumov(ElemSize::D, p, 0)
                } else {
                    let s = self.vacross(VecAcrossOp::Addv, arr, rv);
                    self.vumov(elem, s, 0)
                }
            }
            Opcode::VecReduceMin | Opcode::VecReduceMax => {
                if lane.is_float() {
                    let fop = if op == Opcode::VecReduceMin {
                        VecBinOp::Fminnm
                    } else {
                        VecBinOp::Fmaxnm
                    };
                    let hi = self.vext(rv, rv, 8);
                    let m1 = self.vbin(fop, arr, rv, hi);
                    if arr == VArr::S4 {
                        let hi2 = self.vext(m1, m1, 4);
                        self.vbin(fop, arr, m1, hi2)
                    } else {
                        m1
                    }
                } else if arr == VArr::D2 {
                    let l0 = self.vumov(ElemSize::D, rv, 0);
                    let l1 = self.vumov(ElemSize::D, rv, 1);
                    self.real(|o| A64Inst::cmp(Size::X, o.ug(l0), o.ug(l1)));
                    let cond = if op == Opcode::VecReduceMin {
                        Cond::Lt
                    } else {
                        Cond::Gt
                    };
                    let out = self.new_g();
                    self.real(|o| {
                        A64Inst::csel(
                            crate::enc::CondSelOp::Csel,
                            Size::X,
                            o.dg(out),
                            o.ug(l0),
                            o.ug(l1),
                            cond,
                        )
                    });
                    out
                } else {
                    let aop = if op == Opcode::VecReduceMin {
                        VecAcrossOp::Sminv
                    } else {
                        VecAcrossOp::Smaxv
                    };
                    let s = self.vacross(aop, arr, rv);
                    self.vumov(elem, s, 0)
                }
            }
            Opcode::VecReduceUMin | Opcode::VecReduceUMax => {
                if arr == VArr::D2 {
                    let l0 = self.vumov(ElemSize::D, rv, 0);
                    let l1 = self.vumov(ElemSize::D, rv, 1);
                    self.real(|o| A64Inst::cmp(Size::X, o.ug(l0), o.ug(l1)));
                    let cond = if op == Opcode::VecReduceUMin {
                        Cond::Lo
                    } else {
                        Cond::Hi
                    };
                    let out = self.new_g();
                    self.real(|o| {
                        A64Inst::csel(
                            crate::enc::CondSelOp::Csel,
                            Size::X,
                            o.dg(out),
                            o.ug(l0),
                            o.ug(l1),
                            cond,
                        )
                    });
                    out
                } else {
                    let aop = if op == Opcode::VecReduceUMin {
                        VecAcrossOp::Uminv
                    } else {
                        VecAcrossOp::Umaxv
                    };
                    let s = self.vacross(aop, arr, rv);
                    self.vumov(elem, s, 0)
                }
            }
            Opcode::VecReduceAnd | Opcode::VecReduceOr | Opcode::VecReduceXor => {
                let bop = match op {
                    Opcode::VecReduceAnd => VecBinOp::And,
                    Opcode::VecReduceOr => VecBinOp::Orr,
                    _ => VecBinOp::Eor,
                };
                let mut cur = rv;
                let hi8 = self.vext(cur, cur, 8);
                cur = self.vbin(bop, VArr::B16, cur, hi8);
                if matches!(arr, VArr::S4 | VArr::H8 | VArr::B16) {
                    let hi4 = self.vext(cur, cur, 4);
                    cur = self.vbin(bop, VArr::B16, cur, hi4);
                }
                if matches!(arr, VArr::H8 | VArr::B16) {
                    let hi2 = self.vext(cur, cur, 2);
                    cur = self.vbin(bop, VArr::B16, cur, hi2);
                }
                if arr == VArr::B16 {
                    let hi1 = self.vext(cur, cur, 1);
                    cur = self.vbin(bop, VArr::B16, cur, hi1);
                }
                self.vumov(elem, cur, 0)
            }
            _ => {
                return Err(CodegenError::unsupported(&format!(
                    "SIMD {}",
                    op.as_str()
                )));
            }
        };
        self.set1(res, d);
        Ok(())
    }

    // --------------------------------------------------- DotProd (sdot/udot)

    pub(crate) fn lower_vec_dot(
        &mut self,
        signed: bool,
        ops: &[u32],
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (_, _, _, _, chunks) = vec_neon_info(self.ty(res))?;
        let (acc_opt, a, b) = match ops {
            [a, b] => (None, ValueId::new(*a), ValueId::new(*b)),
            [acc, a, b] => (
                Some(ValueId::new(*acc)),
                ValueId::new(*a),
                ValueId::new(*b),
            ),
            _ => {
                return Err(CodegenError::new(
                    "wz-arm64: malformed VecSDot/VecUDot operand count".into(),
                ));
            }
        };
        let _ = vec_neon_info(self.ty(a))?;
        let ras = self.regs(a)?;
        let rbs = self.regs(b)?;
        let raccs = match acc_opt {
            Some(acc) => Some(self.regs(acc)?),
            None => None,
        };
        let mut outs = Vec::with_capacity(chunks);
        for c in 0..chunks {
            let ra = ras[c];
            let rb = rbs[c];
            if self.features.dotprod {
                let racc = match &raccs {
                    Some(v) => v[c],
                    None => self.vzero(),
                };
                let d = self.new_f();
                let mut o = OpList::default();
                let kacc = o.raw(Operand::Use(racc, Constraint::AnyReg));
                let kd = o.raw(Operand::Def(d, Constraint::Tied(usize::from(kacc))));
                let rn = o.uv(ra);
                let rm = o.uv(rb);
                self.emit(
                    MKind::Real(A64Inst::vec(
                        if signed {
                            VecBinOp::Sdot
                        } else {
                            VecBinOp::Udot
                        },
                        VArr::S4,
                        PhysVReg::new(kd),
                        rn,
                        rm,
                    )),
                    o,
                );
                outs.push(d);
                continue;
            }

            let widen = if signed {
                VecShiftOp::Sshll
            } else {
                VecShiftOp::Ushll
            };
            let a_lo = self.vshift_imm(widen, VArr::B8, ra, 0);
            let a_hi = self.vshift_imm(widen, VArr::B16, ra, 0);
            let b_lo = self.vshift_imm(widen, VArr::B8, rb, 0);
            let b_hi = self.vshift_imm(widen, VArr::B16, rb, 0);

            let p_lo = self.vbin(VecBinOp::Mul, VArr::H8, a_lo, b_lo);
            let p_hi = self.vbin(VecBinOp::Mul, VArr::H8, a_hi, b_hi);

            let w0 = self.vshift_imm(widen, VArr::H4, p_lo, 0);
            let w1 = self.vshift_imm(widen, VArr::H8, p_lo, 0);
            let w2 = self.vshift_imm(widen, VArr::H4, p_hi, 0);
            let w3 = self.vshift_imm(widen, VArr::H8, p_hi, 0);

            let s01 = self.vbin(VecBinOp::Addp, VArr::S4, w0, w1);
            let s23 = self.vbin(VecBinOp::Addp, VArr::S4, w2, w3);
            let dot = self.vbin(VecBinOp::Addp, VArr::S4, s01, s23);

            let out = match &raccs {
                Some(v) => self.vbin(VecBinOp::Add, VArr::S4, v[c], dot),
                None => dot,
            };
            outs.push(out);
        }
        self.set(res, outs);
        Ok(())
    }

    pub(crate) fn lower_vec_sad_zero(
        &mut self,
        ops: &[u32],
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (_, _, _, _, chunks) = vec_neon_info(self.ty(res))?;
        let (acc_opt, x) = match ops {
            [x] => (None, ValueId::new(*x)),
            [acc, x] => (Some(ValueId::new(*acc)), ValueId::new(*x)),
            _ => {
                return Err(CodegenError::new(
                    "wz-arm64: malformed VecSadZero operand count".into(),
                ));
            }
        };
        let _ = vec_neon_info(self.ty(x))?;
        let rxs = self.regs(x)?;
        let raccs = match acc_opt {
            Some(acc) => Some(self.regs(acc)?),
            None => None,
        };
        let mut outs = Vec::with_capacity(chunks);
        for c in 0..chunks {
            let rx = rxs[c];
            // Widen 16×u8 -> 8×u16 -> pairwise add to 8×u16 -> 4×u32 -> 2×u64.
            let lo_h = self.vshift_imm(VecShiftOp::Ushll, VArr::B8, rx, 0);
            let hi_h = self.vshift_imm(VecShiftOp::Ushll, VArr::B16, rx, 0);
            let s_h = self.vbin(VecBinOp::Addp, VArr::H8, lo_h, hi_h);
            let w0 = self.vshift_imm(VecShiftOp::Ushll, VArr::H4, s_h, 0);
            let w1 = self.vshift_imm(VecShiftOp::Ushll, VArr::H8, s_h, 0);
            let s_s = self.vbin(VecBinOp::Addp, VArr::S4, w0, w1);
            let q0 = self.vshift_imm(VecShiftOp::Ushll, VArr::S2, s_s, 0);
            let q1 = self.vshift_imm(VecShiftOp::Ushll, VArr::S4, s_s, 0);
            let sad = self.vbin(VecBinOp::Addp, VArr::D2, q0, q1);
            let out = match &raccs {
                Some(v) => self.vbin(VecBinOp::Add, VArr::D2, v[c], sad),
                None => sad,
            };
            outs.push(out);
        }
        self.set(res, outs);
        Ok(())
    }

    // --------------------------------------------------- Movemask (exact + shrn)

    /// Emits the fast 4-bit-per-lane `shrn` nibble extraction for a `v16i8`
    /// `0x00`/`0xFF` comparison mask:
    /// `shrn vT.8b, vMask.8h, #4; fmov xD, dT`.
    pub(crate) fn emit_shrn_movemask_x(&mut self, vmask: ValueId) -> Result<VReg, CodegenError> {
        let rm = self.reg(vmask)?;
        let t = self.vshift_imm(VecShiftOp::Shrn, VArr::B8, rm, 4);
        let x = self.new_g();
        self.real(|o| A64Inst::FmovToGpr {
            size: FpSize::D,
            int_size: Size::X,
            rd: o.dg(x),
            rn: o.uv(t),
        });
        Ok(x)
    }

    fn emit_v128_movemask_chunk(
        &mut self,
        arr: VArr,
        lane: LaneType,
        rv: VReg,
        already_full_mask: bool,
    ) -> VReg {
        let sign_filled = if already_full_mask {
            rv
        } else {
            let shift = (lane.bits() - 1) as u8;
            self.vshift_imm(VecShiftOp::Sshr, arr, rv, shift)
        };
        match arr {
            VArr::B16 => {
                let weights = self.vconst([
                    1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
                ]);
                let masked = self.vbin(VecBinOp::And, VArr::B16, sign_filled, weights);
                let p1 = self.vbin(VecBinOp::Addp, VArr::B16, masked, masked);
                let p2 = self.vbin(VecBinOp::Addp, VArr::B16, p1, p1);
                let p3 = self.vbin(VecBinOp::Addp, VArr::B16, p2, p2);
                self.vumov(ElemSize::H, p3, 0)
            }
            VArr::H8 => {
                let mut wb = [0u8; 16];
                for i in 0..8usize {
                    let w = (1u16 << i).to_le_bytes();
                    wb[i * 2..i * 2 + 2].copy_from_slice(&w);
                }
                let weights = self.vconst(wb);
                let masked = self.vbin(VecBinOp::And, VArr::B16, sign_filled, weights);
                let sum = self.vacross(VecAcrossOp::Addv, VArr::H8, masked);
                self.vumov(ElemSize::H, sum, 0)
            }
            VArr::S4 => {
                let mut wb = [0u8; 16];
                for i in 0..4usize {
                    let w = (1u32 << i).to_le_bytes();
                    wb[i * 4..i * 4 + 4].copy_from_slice(&w);
                }
                let weights = self.vconst(wb);
                let masked = self.vbin(VecBinOp::And, VArr::B16, sign_filled, weights);
                let sum = self.vacross(VecAcrossOp::Addv, VArr::S4, masked);
                self.vumov(ElemSize::S, sum, 0)
            }
            VArr::D2 => {
                let mut wb = [0u8; 16];
                wb[0..8].copy_from_slice(&1u64.to_le_bytes());
                wb[8..16].copy_from_slice(&2u64.to_le_bytes());
                let weights = self.vconst(wb);
                let masked = self.vbin(VecBinOp::And, VArr::B16, sign_filled, weights);
                let sum = self.vbin(VecBinOp::Addp, VArr::D2, masked, masked);
                self.vumov(ElemSize::D, sum, 0)
            }
            _ => unreachable!("vec_neon_info only returns B16/H8/S4/D2"),
        }
    }

    pub(crate) fn lower_vec_movemask(
        &mut self,
        vec: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        if self.is_shrn_movemask_val(res) {
            let x = self.emit_shrn_movemask_x(vec)?;
            self.set1(res, x);
            return Ok(());
        }
        let (arr, lane, total_lanes, chunk_lanes, chunks) = vec_neon_info(self.ty(vec))?;
        let rvs = self.regs(vec)?;
        let already_full_mask = is_vec_cmp_mask(self, vec);
        // Pairwise NEON `addp` bitmask join for `V256_I8` (32-bit mask) and `V512_I8` (64-bit mask):
        // collapses all chunks in NEON registers into a single cross-bank `fmov` instead of
        // per-chunk `umov` + GPR `orr lsl`.
        if arr == VArr::B16 && (chunks == 2 || chunks == 4) {
            let weights = self.vconst([
                1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
            ]);
            let mut masked = [rvs[0]; 4];
            for (c, &rv) in rvs.iter().take(chunks).enumerate() {
                let sf = if already_full_mask {
                    rv
                } else {
                    self.vshift_imm(VecShiftOp::Sshr, VArr::B16, rv, 7)
                };
                masked[c] = self.vbin(VecBinOp::And, VArr::B16, sf, weights);
            }
            let acc = if chunks == 2 {
                let p1 = self.vbin(VecBinOp::Addp, VArr::B16, masked[0], masked[1]);
                let p2 = self.vbin(VecBinOp::Addp, VArr::B16, p1, p1);
                let p3 = self.vbin(VecBinOp::Addp, VArr::B16, p2, p2);
                self.vumov(ElemSize::S, p3, 0)
            } else {
                let p1_lo = self.vbin(VecBinOp::Addp, VArr::B16, masked[0], masked[1]);
                let p1_hi = self.vbin(VecBinOp::Addp, VArr::B16, masked[2], masked[3]);
                let p2 = self.vbin(VecBinOp::Addp, VArr::B16, p1_lo, p1_hi);
                let p3 = self.vbin(VecBinOp::Addp, VArr::B16, p2, p2);
                self.vumov(ElemSize::D, p3, 0)
            };
            let dst_bits = super::super::int_bits(self.ty(res)).unwrap_or(64);
            let out = if dst_bits >= total_lanes {
                acc
            } else {
                self.zext_from(acc, dst_bits)
            };
            self.set1(res, out);
            return Ok(());
        }
        let mut acc = self.emit_v128_movemask_chunk(arr, lane, rvs[0], already_full_mask);
        for (c, &rv) in rvs.iter().take(chunks).enumerate().skip(1) {
            let cm = self.emit_v128_movemask_chunk(arr, lane, rv, already_full_mask);
            let next = self.new_g();
            let shift = (c as u8) * chunk_lanes;
            self.real(|o| A64Inst::LogicalShifted {
                op: LogicOp::Orr,
                size: Size::X,
                rd: o.dg(next),
                rn: o.ug(acc),
                rm: o.ug(cm),
                shift: Shift::Lsl,
                amount: shift,
            });
            acc = next;
        }
        let dst_bits = super::super::int_bits(self.ty(res)).unwrap_or(64);
        // Each chunk's `umov`/`fmov` already zero-extends into all 64 bits and multi-chunk
        // `orr x` shifts preserve upper zeros above `total_lanes`.
        let out = if dst_bits >= total_lanes {
            acc
        } else {
            self.zext_from(acc, dst_bits)
        };
        self.set1(res, out);
        Ok(())
    }

    // --------------------------------------------------- Ld3/Ld4/St3/St4 struct ops

    /// Decomposes a pointer value into `(base_ptr, const_byte_offset)`.
    fn ptr_base_and_off(&self, p: ValueId) -> (ValueId, i64) {
        if let Some(def) = self.def_inst(p)
            && def.op == Opcode::PtrOffset
        {
            let ops = self.f.inst_raw_operands(def);
            if ops.len() >= 2
                && let Some(c) = self.const_offset(ValueId::new(ops[1]))
            {
                return (ValueId::new(ops[0]), c);
            }
        }
        (p, 0)
    }

    /// Scans each basic block for contiguous 3- or 4-vector `V128` load+deinterleave
    /// shuffle groups -> `ld3`/`ld4` and interleave shuffle+store groups -> `st3`/`st4`.
    pub(crate) fn plan_vec_struct_ops(&mut self) {
        if self.is_o0 {
            return;
        }
        let f = self.f;
        let mut iids: Vec<InstId> = Vec::new();
        for (b, _) in f.blocks.iter().enumerate() {
            if self.cfg.ir_to_m[b].is_none() {
                continue;
            }
            let bb = BlockId::from_usize(b);
            iids.clear();
            iids.extend(f.block_insts(bb));
            self.plan_block_struct_loads(bb, &iids);
            self.plan_block_struct_stores(bb, &iids);
        }
    }

    fn plan_block_struct_loads(&mut self, bb: BlockId, iids: &[InstId]) {
        struct MemCand {
            pos: usize,
            iid: InstId,
            val: ValueId,
            ty: TypeId,
            arr: VArr,
            cl: u8,
            base: ValueId,
            off: i64,
        }
        let f = self.f;
        // Collect candidate V128 non-volatile loads in this block.
        let mut loads: Vec<MemCand> = Vec::new();
        for (pos, &iid) in iids.iter().enumerate() {
            let inst = &f.insts[iid.index()];
            if inst.op != Opcode::Load || inst.flags.contains(InstFlags::VOLATILE) {
                continue;
            }
            let res = inst.result;
            if !res.is_valid() || self.is_fused(res) || self.use_count(res) == 0 {
                continue;
            }
            let ty = self.ty(res);
            let Ok((arr, _, lanes, cl, chunks)) = vec_storage_info(ty) else {
                continue;
            };
            if chunks != 1 || arr == VArr::D1 || lanes != cl {
                continue;
            }
            let ptr = ValueId::new(f.inst_raw_operands(inst)[0]);
            let (base, off) = self.ptr_base_and_off(ptr);
            loads.push(MemCand { pos, iid, val: res, ty, arr, cl, base, off });
        }
        if loads.len() < 3 {
            return;
        }
        let mut used_load = vec![false; loads.len()];
        for i in 0..loads.len() {
            if used_load[i] {
                continue;
            }
            let MemCand { pos: pos0, iid: iid0, val: v0, ty, arr, cl, base, off: off0 } = loads[i];
            if off0 != 0 {
                continue;
            }
            // Look for contiguous loads at `off0 + 16*k` for `n = 4` then `n = 3`.
            let mut group: [Option<usize>; 4] = [Some(i), None, None, None];
            for (j, cand) in loads.iter().enumerate() {
                if j == i || used_load[j] || cand.ty != ty || cand.base != base {
                    continue;
                }
                if cand.off == 16 && group[1].is_none() {
                    group[1] = Some(j);
                } else if cand.off == 32 && group[2].is_none() {
                    group[2] = Some(j);
                } else if cand.off == 48 && group[3].is_none() {
                    group[3] = Some(j);
                }
            }
            let n = if group[1].is_some() && group[2].is_some() && group[3].is_some() {
                4usize
            } else if group[1].is_some() && group[2].is_some() {
                3usize
            } else {
                continue;
            };
            let g_idx: Vec<usize> = (0..n).map(|k| group[k].unwrap()).collect();
            // Ensure loads are ordered with no intervening memory clobber.
            let min_pos = g_idx.iter().map(|&idx| loads[idx].pos).min().unwrap();
            let last_load = g_idx.iter().copied().max_by_key(|&idx| loads[idx].pos).unwrap();
            if min_pos != pos0 || !self.no_mem_clobber_between(iid0, loads[last_load].iid) {
                continue;
            }
            // Symbolically trace `VecShuffle` trees rooted ONLY in `{load_vals[0..n]}`.
            let cl_u = usize::from(cl);
            let mut sym: crate::FxHashMap<ValueId, Vec<u8>> = crate::FxHashMap::default();
            let mut tree_vals: Vec<ValueId> = Vec::new();
            for (k, &idx) in g_idx.iter().enumerate() {
                let lv = loads[idx].val;
                let lanes_k: Vec<u8> = (0..cl_u).map(|l| (k * cl_u + l) as u8).collect();
                sym.insert(lv, lanes_k);
            }
            // Scan forward from `pos0` for shuffles whose operands are both in `sym`.
            let mut fields: [Option<ValueId>; 4] = [None; 4];
            let mut matched_fields = 0usize;
            for &iid in &iids[pos0..] {
                let inst = &f.insts[iid.index()];
                if inst.op != Opcode::VecShuffle {
                    continue;
                }
                let sres = inst.result;
                if !sres.is_valid() || self.is_fused(sres) || self.ty(sres) != ty {
                    continue;
                }
                let ops = f.inst_raw_operands(inst);
                if ops.len() < 2 {
                    continue;
                }
                let (sa, sb) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let (Some(la), Some(lb)) = (sym.get(&sa), sym.get(&sb)) else {
                    continue;
                };
                let Some(sm) = f.aux_shuffles.get(inst.aux as usize) else {
                    continue;
                };
                let mask = sm.as_slice();
                if mask.len() != cl_u {
                    continue;
                }
                let mut out_lanes = Vec::with_capacity(cl_u);
                let mut ok = true;
                for &m in mask {
                    let mi = usize::from(m);
                    if mi < cl_u {
                        out_lanes.push(la[mi]);
                    } else if mi < 2 * cl_u {
                        out_lanes.push(lb[mi - cl_u]);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                // Check if `out_lanes` matches field `fld` = `[fld, fld + n, fld + 2*n, ...]`.
                for (fld, slot) in fields.iter_mut().enumerate().take(n) {
                    if slot.is_none()
                        && (0..cl_u).all(|l| usize::from(out_lanes[l]) == l * n + fld)
                    {
                        *slot = Some(sres);
                        matched_fields += 1;
                    }
                }
                sym.insert(sres, out_lanes);
                tree_vals.push(sres);
            }
            // Require at least 2 deinterleaved fields matched (covers full ld3/ld4 and
            // consumer-driven partial-field ld4) and verify all intermediate loads/shuffles
            // have NO external users outside the matched field outputs and internal tree!
            if matched_fields < 2 {
                continue;
            }
            let mut internal_uses: crate::FxHashMap<ValueId, u32> = crate::FxHashMap::default();
            for &sv in &tree_vals {
                if let Some(sdef) = self.def_inst(sv) {
                    let ops = f.inst_raw_operands(sdef);
                    *internal_uses.entry(ValueId::new(ops[0])).or_default() += 1;
                    *internal_uses.entry(ValueId::new(ops[1])).or_default() += 1;
                }
            }
            let loads_clean = g_idx.iter().all(|&idx| {
                let lv = loads[idx].val;
                let iu = internal_uses.get(&lv).copied().unwrap_or(0);
                iu == self.use_count(lv) && self.in_block(lv, bb)
            });
            let intermediates_clean = tree_vals.iter().all(|&sv| {
                if fields.contains(&Some(sv)) {
                    true
                } else {
                    let iu = internal_uses.get(&sv).copied().unwrap_or(0);
                    iu == self.use_count(sv) && self.in_block(sv, bb)
                }
            });
            if !loads_clean || !intermediates_clean {
                continue;
            }
            // Commit `ld3`/`ld4` plan: fuse all `n` loads and all intermediate/field shuffles
            // (the first load `iid0` will emit `VecLdStruct` and bind all `fields[0..n]`).
            for &idx in &g_idx {
                used_load[idx] = true;
                let lv = loads[idx].val;
                if lv != v0 {
                    self.fused[lv.index()] = true;
                }
            }
            for &sv in &tree_vals {
                self.fused[sv.index()] = true;
            }
            self.vec_struct_loads.insert(
                iid0,
                VecStructLoadPlan {
                    arr,
                    n: n as u8,
                    base_ptr: base,
                    fields,
                },
            );
        }
    }

    fn plan_block_struct_stores(&mut self, bb: BlockId, iids: &[InstId]) {
        struct StCand {
            pos: usize,
            iid: InstId,
            val: ValueId,
            ty: TypeId,
            arr: VArr,
            cl: u8,
            base: ValueId,
            off: i64,
        }
        let f = self.f;
        let mut stores: Vec<StCand> = Vec::new();
        for (pos, &iid) in iids.iter().enumerate() {
            let inst = &f.insts[iid.index()];
            if inst.op != Opcode::Store || inst.flags.contains(InstFlags::VOLATILE) {
                continue;
            }
            let ops = f.inst_raw_operands(inst);
            if ops.len() < 2 {
                continue;
            }
            let ptr = ValueId::new(ops[0]);
            let val = ValueId::new(ops[1]);
            let ty = self.ty(val);
            let Ok((arr, _, lanes, cl, chunks)) = vec_storage_info(ty) else {
                continue;
            };
            if chunks != 1 || arr == VArr::D1 || lanes != cl {
                continue;
            }
            let (base, off) = self.ptr_base_and_off(ptr);
            stores.push(StCand { pos, iid, val, ty, arr, cl, base, off });
        }
        if stores.len() < 3 {
            return;
        }
        let mut used_st = vec![false; stores.len()];
        for i in 0..stores.len() {
            if used_st[i] {
                continue;
            }
            let StCand { ty, arr, cl, base, off: off0, .. } = stores[i];
            if off0 != 0 {
                continue;
            }
            let mut group: [Option<usize>; 4] = [Some(i), None, None, None];
            for (j, cand) in stores.iter().enumerate() {
                if j == i || used_st[j] || cand.ty != ty || cand.base != base {
                    continue;
                }
                if cand.off == 16 && group[1].is_none() {
                    group[1] = Some(j);
                } else if cand.off == 32 && group[2].is_none() {
                    group[2] = Some(j);
                } else if cand.off == 48 && group[3].is_none() {
                    group[3] = Some(j);
                }
            }
            let n = if group[1].is_some() && group[2].is_some() && group[3].is_some() {
                4usize
            } else if group[1].is_some() && group[2].is_some() {
                3usize
            } else {
                continue;
            };
            let g_idx: Vec<usize> = (0..n).map(|k| group[k].unwrap()).collect();
            let first_pos = g_idx.iter().map(|&idx| stores[idx].pos).min().unwrap();
            let last_idx = *g_idx.iter().max_by_key(|&&idx| stores[idx].pos).unwrap();
            let last_pos = stores[last_idx].pos;
            // Ensure no other memory op between first_pos and last_pos.
            let mut clean_mem = true;
            for &mid_iid in &iids[first_pos + 1..last_pos] {
                if g_idx.iter().any(|&idx| stores[idx].iid == mid_iid) {
                    continue;
                }
                let mop = f.insts[mid_iid.index()].op;
                if matches!(
                    mop,
                    Opcode::Load
                        | Opcode::Store
                        | Opcode::AtomicLoad
                        | Opcode::AtomicStore
                        | Opcode::AtomicRmw
                        | Opcode::AtomicCmpXchg
                        | Opcode::Fence
                        | Opcode::Memcpy
                        | Opcode::Memmove
                        | Opcode::Memset
                        | Opcode::VecMaskedLoad
                        | Opcode::VecMaskedStore
                        | Opcode::Call
                        | Opcode::IndirectCall
                        | Opcode::TailCall
                        | Opcode::Invoke
                        | Opcode::InlineAsm
                ) {
                    clean_mem = false;
                    break;
                }
            }
            if !clean_mem {
                continue;
            }
            // Recursively resolve each stored vector's lanes back through `VecShuffle`s
            // (depth <= 4) to leaf `(ValueId, lane)` pairs.
            let cl_u = usize::from(cl);
            fn trace_lanes(
                l: &Lower<'_>,
                bb: BlockId,
                v: ValueId,
                ty: TypeId,
                cl_u: usize,
                depth: u8,
                visited_shuffles: &mut Vec<ValueId>,
            ) -> Vec<(ValueId, usize)> {
                if depth > 0
                    && l.in_block(v, bb)
                    && let Some(def) = l.def_inst(v)
                    && def.op == Opcode::VecShuffle
                    && l.ty(v) == ty
                    && let Some(sm) = l.f.aux_shuffles.get(def.aux as usize)
                {
                    let ops = l.f.inst_raw_operands(def);
                    let mask = sm.as_slice();
                    if ops.len() >= 2 && mask.len() == cl_u {
                        let sa = ValueId::new(ops[0]);
                        let sb = ValueId::new(ops[1]);
                        if l.ty(sa) == ty && l.ty(sb) == ty {
                            visited_shuffles.push(v);
                            let la = trace_lanes(l, bb, sa, ty, cl_u, depth - 1, visited_shuffles);
                            let lb = trace_lanes(l, bb, sb, ty, cl_u, depth - 1, visited_shuffles);
                            return mask
                                .iter()
                                .map(|&m| {
                                    let mi = usize::from(m);
                                    if mi < cl_u {
                                        la[mi]
                                    } else if mi < 2 * cl_u {
                                        lb[mi - cl_u]
                                    } else {
                                        (ValueId::INVALID, 0)
                                    }
                                })
                                .collect();
                        }
                    }
                }
                (0..cl_u).map(|i| (v, i)).collect()
            }
            let mut shuffles: Vec<ValueId> = Vec::new();
            let mut flat: Vec<(ValueId, usize)> = Vec::with_capacity(n * cl_u);
            for &idx in &g_idx {
                let sv = stores[idx].val;
                flat.extend(trace_lanes(self, bb, sv, ty, cl_u, 4, &mut shuffles));
            }
            if flat.len() != n * cl_u {
                continue;
            }
            // Check exact stride-`n` interleave: flat[i * n + f] == (fields[f], i).
            let mut fields = [ValueId::INVALID; 4];
            let mut ok = true;
            for (f_i, slot) in fields.iter_mut().enumerate().take(n) {
                let (fv, lane0) = flat[f_i];
                if !fv.is_valid() || lane0 != 0 || self.is_fused(fv) {
                    ok = false;
                    break;
                }
                *slot = fv;
            }
            if !ok {
                continue;
            }
            for elem_i in 0..cl_u {
                for (f_i, &fv) in fields.iter().enumerate().take(n) {
                    if flat[elem_i * n + f_i] != (fv, elem_i) {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                continue;
            }
            // Commit `st3`/`st4` plan: emit at `last_iid`, skip all earlier stores in `g_idx`.
            let last_iid = stores[last_idx].iid;
            for &idx in &g_idx {
                used_st[idx] = true;
                if stores[idx].iid != last_iid {
                    self.fused_void_insts.insert(stores[idx].iid);
                }
            }
            // Single-use shuffle intermediates can safely be fused (skip dead shuffles).
            shuffles.sort_unstable();
            shuffles.dedup();
            let mut sh_uses: crate::FxHashMap<ValueId, u32> = crate::FxHashMap::default();
            for &idx in &g_idx {
                *sh_uses.entry(stores[idx].val).or_default() += 1;
            }
            for &sh in &shuffles {
                if let Some(sdef) = self.def_inst(sh) {
                    let ops = f.inst_raw_operands(sdef);
                    *sh_uses.entry(ValueId::new(ops[0])).or_default() += 1;
                    *sh_uses.entry(ValueId::new(ops[1])).or_default() += 1;
                }
            }
            for &sh in &shuffles {
                if sh_uses.get(&sh).copied().unwrap_or(0) == self.use_count(sh)
                    && self.in_block(sh, bb)
                {
                    self.fused[sh.index()] = true;
                }
            }
            self.vec_struct_stores.insert(
                last_iid,
                VecStructStorePlan {
                    arr,
                    n: n as u8,
                    base_ptr: base,
                    fields,
                },
            );
        }
    }

    pub(crate) fn lower_vec_struct_load(&mut self, plan: &VecStructLoadPlan) -> Result<(), CodegenError> {
        let rbase = self.reg(plan.base_ptr)?;
        let n = usize::from(plan.n);
        let mut defs = [VReg(0); 4];
        let mut o = OpList::default();
        for (k, slot) in defs.iter_mut().enumerate().take(n) {
            let d = self.new_f();
            *slot = d;
            o.raw(def_fixed(d, pv(VEC_STRUCT_BASE + k as u8)));
        }
        o.raw(Operand::Use(rbase, Constraint::AnyReg));
        self.emit(
            MKind::VecLdStruct {
                arr: plan.arr,
                n: plan.n,
            },
            o,
        );
        for (k, &fv_opt) in plan.fields.iter().enumerate().take(n) {
            if let Some(fv) = fv_opt {
                self.set1(fv, defs[k]);
            }
        }
        Ok(())
    }

    pub(crate) fn lower_vec_struct_store(&mut self, plan: &VecStructStorePlan) -> Result<(), CodegenError> {
        let rbase = self.reg(plan.base_ptr)?;
        let n = usize::from(plan.n);
        let mut pairs = Vec::with_capacity(n);
        for (k, &field) in plan.fields[..n].iter().enumerate() {
            let rv = self.reg(field)?;
            pairs.push((rv, pv(VEC_STRUCT_BASE + k as u8)));
        }
        let deduped = self.dedup_fixed(pairs);
        let mut o = OpList::default();
        for &(rv, pr) in &deduped {
            o.raw(use_fixed(rv, pr));
        }
        o.raw(Operand::Use(rbase, Constraint::AnyReg));
        self.emit(
            MKind::VecStStruct {
                arr: plan.arr,
                n: plan.n,
            },
            o,
        );
        Ok(())
    }
}
