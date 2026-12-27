use super::*;
#[derive(Copy, Clone)]
enum TailKind {
    None,
    Always,
    Dynamic,
}

fn insert_const_f64_before(f: &mut Function, pos: InstId, val: f64) -> ValueId {
    let cidx = f.aux_consts.len() as u32;
    f.aux_consts.push(ConstData::Float(val.to_bits() as u128));
    let result = f.alloc_value(f.insts.len() as u32, F, ValueFlags::NONE);
    f.insert_inst_before(
        pos,
        Inst {
            op: Opcode::ConstFloat,
            flags: InstFlags::NONE,
            aux: 0,
            result,
            ops_start: cidx,
            ops_len: 0,
        },
    );
    result
}

fn before_with_flags(
    f: &mut Function,
    pos: InstId,
    op: Opcode,
    flags: InstFlags,
    ty: TypeId,
    args: &[u32],
    aux: u16,
) -> ValueId {
    let (ops_start, ops_len) = f.push_operands(args);
    let result = f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE);
    f.insert_inst_before(
        pos,
        Inst {
            op,
            flags,
            aux,
            result,
            ops_start,
            ops_len,
        },
    );
    result
}

fn set_phi_edge(
    f: &mut Function,
    phi: ValueId,
    old_pred: BlockId,
    new_pred: BlockId,
    new_val: ValueId,
) {
    let id = f.values[phi.index()].def as usize;
    let inst = f.insts[id];
    let (start, len) = crate::passes::util::operand_pool_span(f, &inst);
    let mut i = 0;
    while i + 1 < len {
        if f.operand_pool[start + i] == old_pred.raw() {
            f.operand_pool[start + i] = new_pred.raw();
            f.operand_pool[start + i + 1] = new_val.raw();
        }
        i += 2;
    }
}

fn drop_phi_pred(f: &mut Function, phi: ValueId, pred: BlockId) {
    let id = f.values[phi.index()].def as usize;
    let inst = f.insts[id];
    let mut words = Vec::new();
    f.for_each_phi_incoming(&inst, |p, v| {
        if p != pred {
            words.push(p.raw());
            words.push(v.raw());
        }
    });
    let (ops_start, ops_len) = f.push_operands(&words);
    f.insts[id].ops_start = ops_start;
    f.insts[id].ops_len = ops_len;
}

fn splat_pre(
    f: &mut Function,
    pre_term: InstId,
    pre_splats: &mut FxHashMap<ValueId, ValueId>,
    const_map: &FxHashMap<ValueId, ValueId>,
    v: ValueId,
) -> ValueId {
    let sv = const_map.get(&v).copied().unwrap_or(v);
    *pre_splats
        .entry(sv)
        .or_insert_with(|| before(f, pre_term, Opcode::VecSplat, V, &[sv.raw()], 0))
}

fn emit_vec_op(
    f: &mut Function,
    pos: InstId,
    vop: &VecOp,
    vec_vals: &mut FxHashMap<ValueId, ValueId>,
    mask_vals: &mut FxHashMap<ValueId, ValueId>,
    mut get_f64: impl FnMut(&mut Function, ValueId) -> ValueId,
) {
    match vop {
        VecOp::Fp { res, op, args } => {
            let mut raw = [0u32; 2];
            for (k, &a) in args.iter().enumerate() {
                raw[k] = vec_vals
                    .get(&a)
                    .copied()
                    .unwrap_or_else(|| get_f64(f, a))
                    .raw();
            }
            let out = before(f, pos, *op, V, &raw[..args.len()], 0);
            vec_vals.insert(*res, out);
        }
        VecOp::FCmp { res, pred, a, b } => {
            let va = vec_vals.get(a).copied().unwrap_or_else(|| get_f64(f, *a));
            let vb = vec_vals.get(b).copied().unwrap_or_else(|| get_f64(f, *b));
            let out = before(f, pos, Opcode::FCmp, MASK, &[va.raw(), vb.raw()], *pred);
            mask_vals.insert(*res, out);
        }
        VecOp::Select { res, cond, t, fv } => {
            let m = mask_vals[cond];
            let vt = vec_vals.get(t).copied().unwrap_or_else(|| get_f64(f, *t));
            let vf = vec_vals.get(fv).copied().unwrap_or_else(|| get_f64(f, *fv));
            let out = before(
                f,
                pos,
                Opcode::VecSelect,
                V,
                &[m.raw(), vt.raw(), vf.raw()],
                0,
            );
            vec_vals.insert(*res, out);
        }
    }
}

pub(super) fn emit_nested(f: &mut Function, plan: NestedPlan, chunks: usize) {
    // Adjacent vector chunks are separated by 16 bytes. Rounding the
    // iteration bound with a mask also requires a power-of-two width.
    assert!(matches!(chunks, 1 | 2 | 4));
    let width = chunks * 2;
    let tail = match plan.limit_j_const {
        Some(c) if c.is_multiple_of(width as u128) => TailKind::None,
        Some(_) => TailKind::Always,
        None => TailKind::Dynamic,
    };
    let has_guard = !plan.stream_bases.is_empty()
        || plan.limit_j_const.is_none()
        || plan.inner_limit_guard.is_some();
    let guard_bb = has_guard.then(|| f.create_block());
    let vec_pre = f.create_block();
    let vec_hdr = f.create_block();
    let vec_inner = f.create_block();
    let vec_latch = f.create_block();
    let vec_exit = f.create_block();
    replace_terminator_target(f, plan.pre, plan.outer_hdr, guard_bb.unwrap_or(vec_pre));

    let guard_term = guard_bb.map(|gbb| {
        f.branch_weights.push((gbb, 1000, 1));
        append_term(
            f,
            gbb,
            Opcode::Branch,
            &[0, vec_pre.raw(), plan.outer_hdr.raw()],
        )
    });
    let pre_term = append_term(f, vec_pre, Opcode::Jump, &[vec_hdr.raw()]);
    let hdr_term = append_term(f, vec_hdr, Opcode::Jump, &[vec_inner.raw()]);
    let inner_term = if plan.inner_cont_true {
        f.branch_weights.push((vec_inner, 16, 1));
        append_term(
            f,
            vec_inner,
            Opcode::Branch,
            &[0, vec_inner.raw(), vec_latch.raw()],
        )
    } else {
        f.branch_weights.push((vec_inner, 1, 16));
        append_term(
            f,
            vec_inner,
            Opcode::Branch,
            &[0, vec_latch.raw(), vec_inner.raw()],
        )
    };
    f.branch_weights.push((vec_latch, 16, 1));
    let latch_term = append_term(
        f,
        vec_latch,
        Opcode::Branch,
        &[0, vec_hdr.raw(), vec_exit.raw()],
    );
    let exit_term = match tail {
        TailKind::None => append_term(f, vec_exit, Opcode::Jump, &[plan.outer_exit.raw()]),
        TailKind::Always => append_term(f, vec_exit, Opcode::Jump, &[plan.outer_hdr.raw()]),
        TailKind::Dynamic => append_term(
            f,
            vec_exit,
            Opcode::Branch,
            &[0, plan.outer_hdr.raw(), plan.outer_exit.raw()],
        ),
    };

    let setup_pos = guard_term.unwrap_or(pre_term);
    let mut const_map = FxHashMap::default();
    for &(orig, inst, ty) in &plan.local_consts {
        const_map.insert(orig, clone_const_before(f, setup_pos, inst, ty));
    }
    let mut inv_map = const_map.clone();
    for op in &plan.inv_setup {
        let args: Vec<u32> = op
            .args
            .iter()
            .map(|v| inv_map.get(v).copied().unwrap_or(*v).raw())
            .collect();
        let res = before(f, setup_pos, op.op, op.ty, &args, op.aux);
        inv_map.insert(op.res, res);
    }
    let resolve_inv = |v: ValueId| inv_map.get(&v).copied().unwrap_or(v);
    let dst_ptr = resolve_inv(plan.dst_ptr);
    let vec_end = if let Some(c) = plan.limit_j_const {
        insert_const_int_before(f, setup_pos, I, c - (c % (width as u128)))
    } else {
        let mask = insert_const_int_before(f, setup_pos, I, !((width as u64) - 1) as u128);
        before(
            f,
            setup_pos,
            Opcode::And,
            I,
            &[plan.limit_j.raw(), mask.raw()],
            0,
        )
    };

    if let Some(gt) = guard_term {
        let mut ok: Option<ValueId> = None;
        let mut add_cond = |f: &mut Function, c: ValueId| {
            ok = Some(match ok {
                Some(p) => before(f, gt, Opcode::And, BIT, &[p.raw(), c.raw()], 0),
                None => c,
            });
        };
        if plan.limit_j_const.is_none() {
            let lo = insert_const_int_before(f, gt, I, width as u128);
            let hi = insert_const_int_before(f, gt, I, 1_048_576);
            let ge = before(
                f,
                gt,
                Opcode::ICmp,
                BIT,
                &[plan.limit_j.raw(), lo.raw()],
                ICmpPred::Uge as u16,
            );
            let le = before(
                f,
                gt,
                Opcode::ICmp,
                BIT,
                &[plan.limit_j.raw(), hi.raw()],
                ICmpPred::Ule as u16,
            );
            add_cond(f, ge);
            add_cond(f, le);
        }
        if let Some((s_bits, in_lim)) = plan.inner_limit_guard {
            let lo = insert_const_int_before(f, gt, I, s_bits + 1);
            let hi = insert_const_int_before(f, gt, I, 1_000_000);
            let ge = before(
                f,
                gt,
                Opcode::ICmp,
                BIT,
                &[in_lim.raw(), lo.raw()],
                ICmpPred::Uge as u16,
            );
            let le = before(
                f,
                gt,
                Opcode::ICmp,
                BIT,
                &[in_lim.raw(), hi.raw()],
                ICmpPred::Ule as u16,
            );
            add_cond(f, ge);
            add_cond(f, le);
        }
        if !plan.stream_bases.is_empty() {
            let span = if let Some(c) = plan.limit_j_const {
                insert_const_int_before(f, gt, I, (c - (c % (width as u128))) << 3)
            } else {
                let sh = insert_const_int_before(f, gt, I, 3);
                before(f, gt, Opcode::Shl, I, &[vec_end.raw(), sh.raw()], 0)
            };
            // A streamed destination writes the entire vectorized prefix.
            // Check both directions, including partial overlap in either one.
            let dst_span = if plan.reduction.is_some() {
                insert_const_int_before(f, gt, I, 8)
            } else {
                span
            };
            let mask56 = insert_const_int_before(f, gt, I, (1u128 << 56) - 1);
            let dst_i = before(f, gt, Opcode::PtrToInt, I, &[dst_ptr.raw()], 0);
            for &base in &plan.stream_bases {
                let b_ptr = resolve_inv(base);
                let src_i = before(f, gt, Opcode::PtrToInt, I, &[b_ptr.raw()], 0);
                let da_raw = before(f, gt, Opcode::Sub, I, &[dst_i.raw(), src_i.raw()], 0);
                let da = before(f, gt, Opcode::And, I, &[da_raw.raw(), mask56.raw()], 0);
                let ad_raw = before(f, gt, Opcode::Sub, I, &[src_i.raw(), dst_i.raw()], 0);
                let ad = before(f, gt, Opcode::And, I, &[ad_raw.raw(), mask56.raw()], 0);
                let c1 = before(
                    f,
                    gt,
                    Opcode::ICmp,
                    BIT,
                    &[da.raw(), span.raw()],
                    ICmpPred::Uge as u16,
                );
                let c2 = before(
                    f,
                    gt,
                    Opcode::ICmp,
                    BIT,
                    &[ad.raw(), dst_span.raw()],
                    ICmpPred::Uge as u16,
                );
                add_cond(f, c1);
                add_cond(f, c2);
            }
        }
        set_branch_cond(f, gt, ok.unwrap());
    }

    match (guard_bb, tail) {
        (Some(gbb), TailKind::None) => rename_phi_pred(f, plan.outer_hdr, plan.pre, gbb),
        (Some(gbb), TailKind::Always | TailKind::Dynamic) => {
            rename_phi_pred(f, plan.outer_hdr, plan.pre, gbb);
            add_edge(f, plan.j_iv, vec_exit, vec_end);
        }
        (None, TailKind::Always) => set_phi_edge(f, plan.j_iv, plan.pre, vec_exit, vec_end),
        (None, TailKind::None) => drop_phi_pred(f, plan.j_iv, plan.pre),
        (None, TailKind::Dynamic) => unreachable!(),
    }

    let zero_i = insert_const_int_before(f, pre_term, I, 0);
    let step_i = insert_const_int_before(f, pre_term, I, width as u128);
    let three_i =
        (!plan.stream_bases.is_empty()).then(|| insert_const_int_before(f, pre_term, I, 3));
    let mut offsets = [ValueId::INVALID; 4];
    if !plan.stream_bases.is_empty() {
        for (c, v) in offsets.iter_mut().enumerate().take(chunks).skip(1) {
            *v = insert_const_int_before(f, pre_term, I, 16 * c as u128);
        }
    }
    let acc_init = plan
        .reduction
        .map(|_| before(f, pre_term, Opcode::Load, F, &[dst_ptr.raw(), 8], 0));
    let iv_op = plan.hdr_ops.iter().find_map(|op| match *op {
        HdrOp::IvToFp { op, .. } => Some(op),
        _ => None,
    });
    let iv_offs: Vec<ValueId> = if iv_op.is_some() {
        (0..chunks)
            .map(|c| {
                let a = insert_const_f64_before(f, pre_term, (2 * c) as f64);
                let b = insert_const_f64_before(f, pre_term, (2 * c + 1) as f64);
                let lo = before(f, pre_term, Opcode::VecSplat, V, &[a.raw()], 0);
                before(
                    f,
                    pre_term,
                    Opcode::VecInsertLane,
                    V,
                    &[lo.raw(), b.raw()],
                    1,
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut pre_splats = FxHashMap::default();

    let j_vec = before(
        f,
        hdr_term,
        Opcode::Phi,
        I,
        &[vec_pre.raw(), zero_i.raw()],
        0,
    );
    let acc_phi = acc_init.map(|acc_init| {
        before(
            f,
            hdr_term,
            Opcode::Phi,
            F,
            &[vec_pre.raw(), acc_init.raw()],
            0,
        )
    });
    let jbase = iv_op.map(|op| {
        let jf = before(f, hdr_term, op, F, &[j_vec.raw()], 0);
        before(f, hdr_term, Opcode::VecSplat, V, &[jf.raw()], 0)
    });
    let mut hdr_base_ptr = FxHashMap::default();
    if plan.hdr_ops.iter().any(|op| {
        matches!(
            op,
            HdrOp::StreamLoad {
                deferred: false,
                ..
            }
        )
    }) {
        let off = before(
            f,
            hdr_term,
            Opcode::Shl,
            I,
            &[j_vec.raw(), three_i.unwrap().raw()],
            0,
        );
        for op in &plan.hdr_ops {
            if let HdrOp::StreamLoad {
                base,
                deferred: false,
                ..
            } = op
            {
                hdr_base_ptr.entry(*base).or_insert_with(|| {
                    let b = resolve_inv(*base);
                    before(
                        f,
                        hdr_term,
                        Opcode::PtrOffset,
                        TypeId::PTR,
                        &[b.raw(), off.raw()],
                        0,
                    )
                });
            }
        }
    }
    let mut vec_vals = vec![FxHashMap::default(); chunks];
    let mut mask_vals = vec![FxHashMap::default(); chunks];
    let mut i64_vals: Vec<FxHashMap<ValueId, [ValueId; 2]>> = vec![FxHashMap::default(); chunks];
    for c in 0..chunks {
        let mut hdr_loaded = FxHashMap::default();
        let mut iv_chunk = None;
        for op in &plan.hdr_ops {
            match op {
                HdrOp::IvToFp { res, .. } => {
                    let v = *iv_chunk.get_or_insert_with(|| {
                        before(
                            f,
                            hdr_term,
                            Opcode::FAdd,
                            V,
                            &[jbase.unwrap().raw(), iv_offs[c].raw()],
                            0,
                        )
                    });
                    vec_vals[c].insert(*res, v);
                }
                HdrOp::StreamLoad {
                    res,
                    base,
                    deferred,
                } => {
                    if *deferred {
                        continue;
                    }
                    let v = *hdr_loaded.entry(*base).or_insert_with(|| {
                        let p0 = hdr_base_ptr[base];
                        let p = if c == 0 {
                            p0
                        } else {
                            before(
                                f,
                                hdr_term,
                                Opcode::PtrOffset,
                                TypeId::PTR,
                                &[p0.raw(), offsets[c].raw()],
                                0,
                            )
                        };
                        before(f, hdr_term, Opcode::Load, V, &[p.raw(), 8], 0)
                    });
                    vec_vals[c].insert(*res, v);
                }
                HdrOp::Vec(vop) => {
                    emit_vec_op(
                        f,
                        hdr_term,
                        vop,
                        &mut vec_vals[c],
                        &mut mask_vals[c],
                        |f, v| splat_pre(f, pre_term, &mut pre_splats, &const_map, v),
                    );
                }
                HdrOp::ScalarFpToInt { res, op, src } => {
                    let sv = vec_vals[c][src];
                    let f0 = before(f, hdr_term, Opcode::VecExtractLane, F, &[sv.raw()], 0);
                    let f1 = before(f, hdr_term, Opcode::VecExtractLane, F, &[sv.raw()], 1);
                    let i0 = before(f, hdr_term, *op, I, &[f0.raw()], 0);
                    let i1 = before(f, hdr_term, *op, I, &[f1.raw()], 0);
                    i64_vals[c].insert(*res, [i0, i1]);
                }
                HdrOp::ScalarIntToFp { res, op, src } => {
                    let [i0, i1] = i64_vals[c][src];
                    let f0 = before(f, hdr_term, *op, F, &[i0.raw()], 0);
                    let f1 = before(f, hdr_term, *op, F, &[i1.raw()], 0);
                    let lo = before(f, hdr_term, Opcode::VecSplat, V, &[f0.raw()], 0);
                    let v = before(
                        f,
                        hdr_term,
                        Opcode::VecInsertLane,
                        V,
                        &[lo.raw(), f1.raw()],
                        1,
                    );
                    vec_vals[c].insert(*res, v);
                }
            }
        }
    }

    let mut u_map = FxHashMap::default();
    let mut u_phis = Vec::with_capacity(plan.uniform_phis.len());
    for up in &plan.uniform_phis {
        let init = const_map.get(&up.init).copied().unwrap_or(up.init);
        let phi = before(
            f,
            inner_term,
            Opcode::Phi,
            up.ty,
            &[vec_hdr.raw(), init.raw()],
            0,
        );
        u_map.insert(up.res, phi);
        u_phis.push((up, phi));
    }
    let mut v_phis = Vec::with_capacity(plan.varying_phis.len());
    for vp in &plan.varying_phis {
        let mut cphis = Vec::with_capacity(chunks);
        for vmap in &mut vec_vals {
            let init = vmap
                .get(&vp.init)
                .copied()
                .unwrap_or_else(|| splat_pre(f, pre_term, &mut pre_splats, &const_map, vp.init));
            let phi = before(
                f,
                inner_term,
                Opcode::Phi,
                V,
                &[vec_hdr.raw(), init.raw()],
                0,
            );
            vmap.insert(vp.res, phi);
            cphis.push(phi);
        }
        v_phis.push((vp, cphis));
    }
    let mut inner_splats = FxHashMap::default();
    for op in &plan.inner_ops {
        match op {
            InnerOp::Uniform { inst, ty } => {
                let args: Vec<u32> = f
                    .inst_raw_operands(inst)
                    .iter()
                    .map(|&w| {
                        let v = ValueId::new(w);
                        u_map
                            .get(&v)
                            .or_else(|| const_map.get(&v))
                            .copied()
                            .unwrap_or(v)
                            .raw()
                    })
                    .collect();
                let res =
                    before_with_flags(f, inner_term, inst.op, inst.flags, *ty, &args, inst.aux);
                u_map.insert(inst.result, res);
            }
            InnerOp::Vec(vop) => {
                for c in 0..chunks {
                    emit_vec_op(
                        f,
                        inner_term,
                        vop,
                        &mut vec_vals[c],
                        &mut mask_vals[c],
                        |f, v| {
                            if let Some(&uv) = u_map.get(&v) {
                                *inner_splats.entry(uv).or_insert_with(|| {
                                    before(f, inner_term, Opcode::VecSplat, V, &[uv.raw()], 0)
                                })
                            } else {
                                splat_pre(f, pre_term, &mut pre_splats, &const_map, v)
                            }
                        },
                    );
                }
            }
        }
    }
    for (up, phi) in u_phis {
        let back = u_map
            .get(&up.back)
            .or_else(|| const_map.get(&up.back))
            .copied()
            .unwrap_or(up.back);
        add_edge(f, phi, vec_inner, back);
    }
    for (vp, cphis) in v_phis {
        for (c, phi) in cphis.into_iter().enumerate() {
            let back = vec_vals[c].get(&vp.back).copied().unwrap_or_else(|| {
                if let Some(&uv) = u_map.get(&vp.back) {
                    *inner_splats.entry(uv).or_insert_with(|| {
                        before(f, inner_term, Opcode::VecSplat, V, &[uv.raw()], 0)
                    })
                } else {
                    splat_pre(f, pre_term, &mut pre_splats, &const_map, vp.back)
                }
            });
            add_edge(f, phi, vec_inner, back);
        }
    }
    set_branch_cond(f, inner_term, u_map[&plan.inner_cond]);

    if plan
        .hdr_ops
        .iter()
        .any(|op| matches!(op, HdrOp::StreamLoad { deferred: true, .. }))
    {
        let off = before(
            f,
            latch_term,
            Opcode::Shl,
            I,
            &[j_vec.raw(), three_i.unwrap().raw()],
            0,
        );
        let mut latch_base_ptr = FxHashMap::default();
        for op in &plan.hdr_ops {
            if let HdrOp::StreamLoad {
                base,
                deferred: true,
                ..
            } = op
            {
                latch_base_ptr.entry(*base).or_insert_with(|| {
                    let b = resolve_inv(*base);
                    before(
                        f,
                        latch_term,
                        Opcode::PtrOffset,
                        TypeId::PTR,
                        &[b.raw(), off.raw()],
                        0,
                    )
                });
            }
        }
        for (c, vals) in vec_vals.iter_mut().enumerate() {
            let mut loaded = FxHashMap::default();
            for op in &plan.hdr_ops {
                if let HdrOp::StreamLoad {
                    res,
                    base,
                    deferred: true,
                } = op
                {
                    let v = *loaded.entry(*base).or_insert_with(|| {
                        let p0 = latch_base_ptr[base];
                        let p = if c == 0 {
                            p0
                        } else {
                            before(
                                f,
                                latch_term,
                                Opcode::PtrOffset,
                                TypeId::PTR,
                                &[p0.raw(), offsets[c].raw()],
                                0,
                            )
                        };
                        before(f, latch_term, Opcode::Load, V, &[p.raw(), 8], 0)
                    });
                    vals.insert(*res, v);
                }
            }
        }
    }
    let mut latch_splats = FxHashMap::default();
    for vop in &plan.latch_ops {
        for c in 0..chunks {
            emit_vec_op(
                f,
                latch_term,
                vop,
                &mut vec_vals[c],
                &mut mask_vals[c],
                |f, v| {
                    if let Some(&uv) = u_map.get(&v) {
                        if let Some(&sv) = inner_splats.get(&uv) {
                            sv
                        } else {
                            *latch_splats.entry(uv).or_insert_with(|| {
                                before(f, latch_term, Opcode::VecSplat, V, &[uv.raw()], 0)
                            })
                        }
                    } else {
                        splat_pre(f, pre_term, &mut pre_splats, &const_map, v)
                    }
                },
            );
        }
    }
    if let (Some(acc_phi), Some((op, acc_first))) = (acc_phi, plan.reduction) {
        let mut acc = acc_phi;
        for vmap in &vec_vals {
            let term_v = vmap[&plan.output];
            for lane in 0..2u16 {
                let t = before(
                    f,
                    latch_term,
                    Opcode::VecExtractLane,
                    F,
                    &[term_v.raw()],
                    lane,
                );
                let args = if acc_first {
                    [acc.raw(), t.raw()]
                } else {
                    [t.raw(), acc.raw()]
                };
                acc = before(f, latch_term, op, F, &args, 0);
            }
        }
        add_edge(f, acc_phi, vec_latch, acc);
        emit_store_before(f, exit_term, dst_ptr, acc);
    } else {
        let offset = before(
            f,
            latch_term,
            Opcode::Shl,
            I,
            &[j_vec.raw(), three_i.unwrap().raw()],
            0,
        );
        let first = before(
            f,
            latch_term,
            Opcode::PtrOffset,
            TypeId::PTR,
            &[dst_ptr.raw(), offset.raw()],
            0,
        );
        for (c, values) in vec_vals.iter().enumerate() {
            let ptr = if c == 0 {
                first
            } else {
                before(
                    f,
                    latch_term,
                    Opcode::PtrOffset,
                    TypeId::PTR,
                    &[first.raw(), offsets[c].raw()],
                    0,
                )
            };
            emit_store_before(f, latch_term, ptr, values[&plan.output]);
        }
    }
    let j_next = before(
        f,
        latch_term,
        Opcode::Add,
        I,
        &[j_vec.raw(), step_i.raw()],
        0,
    );
    add_edge(f, j_vec, vec_latch, j_next);

    let more = before(
        f,
        latch_term,
        Opcode::ICmp,
        BIT,
        &[j_next.raw(), vec_end.raw()],
        ICmpPred::Ult as u16,
    );
    set_branch_cond(f, latch_term, more);

    if matches!(tail, TailKind::Dynamic) {
        let has_tail = before(
            f,
            exit_term,
            Opcode::ICmp,
            BIT,
            &[vec_end.raw(), plan.limit_j.raw()],
            ICmpPred::Ult as u16,
        );
        set_branch_cond(f, exit_term, has_tail);
    }
    f.recompute_cfg();
}
