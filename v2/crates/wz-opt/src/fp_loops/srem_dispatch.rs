//! Short branch chains testing signed power-of-two remainders on AArch64.
//! For a positive divisor k, a zero residue is exactly a low-bit test,
//! including negative multiples. Other nonnegative residues need both the
//! sign and the low bits. These fit one AArch64 logical immediate.
//! Only the final comparison can use the sign alone. It must be reached
//! exclusively through failed equalities for every other possible residue.
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{
    const_int_of, insert_const_int_before, replace_terminator_target, replace_use_in_inst,
    unlink_inst_clean, value_use_counts,
};

#[path = "srem_select.rs"]
mod select;

#[derive(Clone, Copy)]
struct EqBr {
    bb: BlockId,
    cmp: InstId,
    pred: ICmpPred,
    val: u128,
    arm: BlockId,
    next: BlockId,
}

fn eq_br(f: &Function, bb: BlockId, scrut: ValueId) -> Option<EqBr> {
    let term = f.blocks[bb.index()].last_inst;
    if f.blocks[bb.index()].region.is_valid()
        || !term.is_valid()
        || f.insts[term.index()].op != Opcode::Branch
    {
        return None;
    }
    let &[cond, t, e] = f.inst_raw_operands(&f.insts[term.index()]) else {
        return None;
    };
    let (t, e) = (BlockId::new(t), BlockId::new(e));
    let m = (t != e)
        .then_some(ValueId::new(cond))
        .and_then(|v| f.value_meta(v))?;
    let cmp = (!m.flags.contains(ValueFlags::IS_PARAM)).then_some(InstId::new(m.def))?;
    let ci = f.insts.get(cmp.index())?;
    let pred = (ci.op == Opcode::ICmp)
        .then_some(ci.aux)
        .and_then(ICmpPred::from_u16)
        .filter(|p| matches!(p, ICmpPred::Eq | ICmpPred::Ne))?;
    let &[a, b] = f.inst_raw_operands(ci) else {
        return None;
    };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    let val = if a == scrut {
        const_int_of(f, b)?.0
    } else if b == scrut {
        const_int_of(f, a)?.0
    } else {
        return None;
    };
    let (arm, next) = if pred == ICmpPred::Eq { (t, e) } else { (e, t) };
    Some(EqBr {
        bb,
        cmp,
        pred,
        val,
        arm,
        next,
    })
}

fn pure_eq_step(f: &Function, eb: EqBr, uses: &[u32]) -> bool {
    let (term, res) = (
        f.blocks[eb.bb.index()].last_inst,
        f.insts[eb.cmp.index()].result,
    );
    if f.inst_links[eb.cmp.index()].block != eb.bb || uses.get(res.index()).copied() != Some(1) {
        return false;
    }
    let ops = f.inst_raw_operands(&f.insts[eb.cmp.index()]);
    f.block_insts(eb.bb).all(|id| {
        let i = f.insts[id.index()];
        id == eb.cmp
            || id == term
            || (matches!(i.op, Opcode::ConstInt | Opcode::ConstZero)
                && uses.get(i.result.index()).copied() == Some(1)
                && ops.contains(&i.result.raw()))
    })
}

fn fallthrough_src(f: &Function, cfg: &CfgInfo, eb: EqBr, def_bb: BlockId) -> Option<BlockId> {
    let (m, term) = (eb.arm, f.blocks[eb.arm.index()].last_inst);
    if [def_bb, eb.bb, eb.next].contains(&m)
        || f.blocks[m.index()].region.is_valid()
        || cfg.preds(m) != [eb.bb]
        || !term.is_valid()
    {
        return None;
    }
    let (op, ops) = (
        f.insts[term.index()].op,
        f.inst_raw_operands(&f.insts[term.index()]),
    );
    if op == Opcode::Jump && ops.first() == Some(&eb.next.raw()) {
        return Some(m);
    }
    if op != Opcode::Branch || ops.len() < 3 || ops[1] == ops[2] {
        return None;
    }
    let arms = [BlockId::new(ops[1]), BlockId::new(ops[2])];
    if arms.contains(&eb.next) {
        return Some(m);
    }
    arms.into_iter().find(|&c| {
        let ct = f.blocks[c.index()].last_inst;
        ![def_bb, eb.bb, m, eb.next].contains(&c)
            && !f.blocks[c.index()].region.is_valid()
            && cfg.preds(c) == [m]
            && ct.is_valid()
            && f.insts[ct.index()].op == Opcode::Jump
            && f.inst_raw_operands(&f.insts[ct.index()]).first() == Some(&eb.next.raw())
    })
}

// Analyze one complete chain before changing any edges. In particular,
// failing a guard inside a matched arm must skip the remaining tests
// before we may replace the last test with a sign check.
struct Chain {
    tests: Vec<EqBr>,
    redirects: Vec<(BlockId, BlockId)>,
    masked: Vec<InstId>,
}

fn chain(
    f: &Function,
    cfg: &CfgInfo,
    first: EqBr,
    d: ValueId,
    k: u128,
    sign: u128,
) -> Option<Chain> {
    let uses = value_use_counts(f);
    let mut tests = vec![first];
    let mut redirects = Vec::new();
    let mut seen = 1u32 << first.val;
    while tests.len() < k as usize {
        let cur = *tests.last()?;
        let next = cur.next;
        if next == BlockId::new(0) || next == first.bb || tests.iter().any(|s| s.bb == next) {
            return None;
        }
        let nb = eq_br(f, next, d)?;
        if nb.val >= k || (seen & (1u32 << nb.val)) != 0 || !pure_eq_step(f, nb, &uses) {
            return None;
        }
        let preds = cfg.preds(next);
        if preds != [cur.bb] {
            let src = fallthrough_src(f, cfg, cur, first.bb)?;
            if preds.len() != 2
                || !preds.contains(&cur.bb)
                || !preds.contains(&src)
                || src == BlockId::new(0)
                || cur.arm == BlockId::new(0)
            {
                return None;
            }
            redirects.push((src, next));
        }
        seen |= 1u32 << nb.val;
        tests.push(nb);
    }
    let last = *tests.last()?;
    let default = last.next;
    let block = &f.blocks[default.index()];
    if last.val == 0
        || default == BlockId::new(0)
        || block.region.is_valid()
        || tests.iter().any(|s| s.bb == default)
        || !block.first_inst.is_valid()
    {
        return None;
    }
    let op = f.insts[block.first_inst.index()].op;
    if matches!(op, Opcode::Phi | Opcode::CatchSwitch) || op.is_eh_pad() {
        return None;
    }
    for &(src, _) in &redirects {
        if src == default || cfg.succs(src).contains(&default) || tests.iter().any(|s| s.bb == src)
        {
            return None;
        }
    }

    // Negative nonmultiples can only follow the chain of misses. Starting
    // at the default, walk all possible edges up to a new definition of d.
    // A guarded use after a match may drop the sign bit. For a negative
    // multiple this restores the true residue zero.
    let mut unsafe_mask = vec![false; f.blocks.len()];
    for t in &tests {
        unsafe_mask[t.bb.index()] = true;
    }
    let mut work = vec![default];
    unsafe_mask[default.index()] = true;
    while let Some(bb) = work.pop() {
        for &succ in cfg.succs(bb) {
            if !unsafe_mask[succ.index()] {
                unsafe_mask[succ.index()] = true;
                work.push(succ);
            }
        }
    }
    let mut masked = Vec::new();
    for (bi, &reject_mask) in unsafe_mask.iter().enumerate() {
        for iid in f.block_insts(BlockId::from_usize(bi)) {
            let inst = f.insts[iid.index()];
            let mut hits = 0;
            for_each_inst_value_use(f, &inst, |v| hits += usize::from(v == d));
            if hits == 0 || tests.iter().any(|s| s.cmp == iid) {
                continue;
            }
            if hits != 1 || reject_mask || inst.op != Opcode::And {
                return None;
            }
            let &[a, b] = f.inst_raw_operands(&inst) else {
                return None;
            };
            let mask = ValueId::new(if a == d.raw() { b } else { a });
            if const_int_of(f, mask)?.0 & sign != 0 {
                return None;
            }
            masked.push(iid);
        }
    }
    Some(Chain {
        tests,
        redirects,
        masked,
    })
}

pub(super) fn run(f: &mut Function, analyses: &mut FunctionAnalysisCache) -> bool {
    // Avoid per-remainder CFG scans. Only the branch in the defining block
    // can start the chain, and we analyze at most four candidates per pass.
    let cfg = analyses.cfg(f);
    let candidate = || {
        let mut attempted = 0;
        for &bb in cfg.rpo() {
            if f.blocks[bb.index()].cold || f.blocks[bb.index()].region.is_valid() {
                continue;
            }
            for id in f.block_insts(bb) {
                let inst = f.insts[id.index()];
                if inst.op != Opcode::SRem {
                    continue;
                }
                let d = inst.result;
                let Some(ty @ (TypeId::I32 | TypeId::I64)) = f.value_type(d) else {
                    continue;
                };
                let &[x, k] = f.inst_raw_operands(&inst) else {
                    continue;
                };
                let x = ValueId::new(x);
                let Some((k, bits)) = const_int_of(f, ValueId::new(k)) else {
                    continue;
                };
                if !(4..=16).contains(&k)
                    || !k.is_power_of_two()
                    || def(f, x).is_some_and(|i| {
                        matches!(
                            i.op,
                            Opcode::ConstPoison
                                | Opcode::ConstUndef
                                | Opcode::ConstInt
                                | Opcode::ConstZero
                        )
                    })
                {
                    continue;
                }
                let Some(first) = eq_br(f, bb, d) else {
                    continue;
                };
                if first.val >= k || f.inst_links[first.cmp.index()].block != bb {
                    continue;
                }
                let sign = 1u128 << (bits - 1);
                if let Some(plan) = chain(f, cfg, first, d, k, sign) {
                    return Some((bb, id, d, ty, x, k, sign, plan));
                }
                attempted += 1;
                if attempted == 4 {
                    return None;
                }
            }
        }
        None
    };
    let Some((bb, id, d, ty, x, k, sign, plan)) = candidate() else {
        return false;
    };
    if k == 4 && select::try_apply(f, analyses, id, x, &plan) {
        return true;
    }
    let last = *plan.tests.last().unwrap();
    for (src, old) in plan.redirects {
        replace_terminator_target(f, src, old, last.next);
        f.branch_weights.retain(|&(b, _, _)| b != src);
    }
    let m = insert_const_int_before(f, id, ty, sign | (k - 1));
    let u = before(f, id, Opcode::And, ty, &[x.raw(), m.raw()], 0);
    let zero = insert_const_int_before(f, last.cmp, ty, 0);
    let (ops_start, ops_len) = f.push_operands(&[u.raw(), zero.raw()]);
    let cmp = &mut f.insts[last.cmp.index()];
    cmp.aux = if last.pred == ICmpPred::Eq {
        ICmpPred::Sge
    } else {
        ICmpPred::Slt
    } as u16;
    cmp.flags = InstFlags::NONE;
    (cmp.ops_start, cmp.ops_len) = (ops_start, ops_len);
    for t in &plan.tests[..plan.tests.len() - 1] {
        let r = if t.val == 0 {
            let src = if t.bb == bb { x } else { u };
            let mask = insert_const_int_before(f, t.cmp, ty, k - 1);
            before(f, t.cmp, Opcode::And, ty, &[src.raw(), mask.raw()], 0)
        } else {
            u
        };
        replace_use_in_inst(f, t.cmp, d, r);
    }
    for id in plan.masked {
        replace_use_in_inst(f, id, d, u);
    }
    unlink_inst_clean(f, id);
    f.recompute_cfg();
    analyses.invalidate(PreservedAnalyses::NONE);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{
        CallingConv, FuncId, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module,
    };
    use wz_target::OptLevel;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum DispatchCase {
        Valid,
        NegEscapeInDefault,
        ExtraPredIntoChain,
        NonDefBlockStart,
        ImpureChainStep,
        PhiInChainStep,
        PhiInDefaultTarget,
        PhiUsesSRem,
        NegResidueInChain,
        DuplicateResidue,
        NegResidueExtraCmp,
        SignBitMaskOnAnd,
    }

    fn build_dispatch_module(case: DispatchCase) -> (Module, FuncId, [BlockId; 4], BlockId) {
        let (target, i) = (
            TargetSpec::parse("aarch64-apple-darwin").unwrap(),
            TypeId::I64,
        );
        let mut m = ModuleBuilder::new(target);
        let id = m.declare_function("disp", vec![i, i], vec![i], CallingConv::C);
        let mut b = m.build_function(id);
        let [
            pre,
            hdr,
            a0,
            t0,
            c1,
            a1,
            t1,
            c2,
            a2,
            t2,
            c3,
            a3,
            join,
            def,
            latch,
            exit,
        ] = std::array::from_fn(|_| b.create_block());
        let c0 = (case == DispatchCase::NonDefBlockStart).then(|| b.create_block());
        b.switch_to_block(pre);
        let (seed, flag) = (b.param(0), b.param(1));
        let [z, one, two, three, four, m63] = [0, 1, 2, 3, 4, 63].map(|n| b.const_int(i, n));
        let neg_one = b.const_int(i, u128::from(u64::MAX));
        let bad_mask = b.const_int(i, (1u128 << 63) | 63);
        let slot_ptr = (case == DispatchCase::ImpureChainStep).then(|| {
            let slot = b.create_slot(8, 8);
            b.addr_of_slot(slot)
        });
        b.jump(hdr);
        b.switch_to_block(hdr);
        let ((ji, j), (ai, acc)) = (b.phi(i, &[(pre, z)]), b.phi(i, &[(pre, z)]));
        let x = b.add(seed, j);
        let d = b.binop(Opcode::SRem, InstFlags::NONE, x, four);
        if let Some(start) = c0 {
            b.jump(start);
            b.switch_to_block(start);
        }
        let eq0 = b.icmp(ICmpPred::Eq, d, z);
        b.branch(eq0, a0, c1);
        for (chk, arm, tramp, next, k) in [
            (None, a0, Some(t0), c1, z),
            (Some(c1), a1, Some(t1), c2, one),
            (Some(c2), a2, Some(t2), c3, two),
            (Some(c3), a3, None, def, three),
        ] {
            if let Some(cb) = chk {
                b.switch_to_block(cb);
                if case == DispatchCase::PhiInChainStep && cb == c2 {
                    let _ = b.phi(i, &[(c1, one), (t1, two)]);
                }
                if let Some(ptr) = slot_ptr
                    && cb == c2
                {
                    b.store(ptr, one, 8);
                }
                if case == DispatchCase::NegResidueInChain && cb == c2 {
                    let eq = b.icmp(ICmpPred::Eq, d, neg_one);
                    b.branch(eq, arm, next);
                } else if case == DispatchCase::DuplicateResidue && cb == c2 {
                    let eq = b.icmp(ICmpPred::Eq, d, one);
                    b.branch(eq, arm, next);
                } else if cb == c1 {
                    let ne = b.icmp(ICmpPred::Ne, k, d);
                    b.branch(ne, next, arm);
                } else {
                    let eq = b.icmp(ICmpPred::Eq, d, k);
                    b.branch(eq, arm, next);
                }
            }
            b.switch_to_block(arm);
            let g = b.icmp(ICmpPred::Sgt, flag, k);
            b.branch(g, join, tramp.unwrap_or(next));
            if let Some(tb) = tramp {
                b.switch_to_block(tb);
                let tgt = if case == DispatchCase::ExtraPredIntoChain && tb == t0 {
                    c2
                } else {
                    next
                };
                b.jump(tgt);
            }
        }
        b.switch_to_block(join);
        let mask = if case == DispatchCase::SignBitMaskOnAnd {
            bad_mask
        } else {
            m63
        };
        let sh = b.binop(Opcode::And, InstFlags::NONE, d, mask);
        let bit = b.binop(Opcode::Shl, InstFlags::NONE, one, sh);
        let acc_j = b.add(acc, bit);
        b.jump(latch);
        b.switch_to_block(def);
        let acc_d = match case {
            DispatchCase::PhiInDefaultTarget => b.phi(i, &[(c3, z), (a3, acc)]).1,
            DispatchCase::NegEscapeInDefault => {
                let bad = b.binop(Opcode::And, InstFlags::NONE, d, m63);
                b.add(acc, bad)
            }
            DispatchCase::NegResidueExtraCmp => {
                let is_m1 = b.icmp(ICmpPred::Eq, d, neg_one);
                b.select(is_m1, one, acc)
            }
            _ => acc,
        };
        b.jump(latch);
        b.switch_to_block(latch);
        let def_in = if case == DispatchCase::PhiUsesSRem {
            d
        } else {
            acc_d
        };
        let (_, acc2) = b.phi(i, &[(join, acc_j), (def, def_in)]);
        let next = b.add(j, one);
        b.add_phi_incoming(ji, latch, next);
        b.add_phi_incoming(ai, latch, acc2);
        let more = b.icmp(ICmpPred::Slt, next, four);
        b.branch(more, hdr, exit);
        b.switch_to_block(exit);
        b.ret(&[acc2]);
        b.finish();
        let module = m.finish();
        verify_module(&module).unwrap();
        (module, id, [t0, t1, t2, c3], def)
    }

    fn has_srem(f: &Function) -> bool {
        (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi))
                .any(|iid| f.insts[iid.index()].op == Opcode::SRem)
        })
    }

    fn assert_rejected(case: DispatchCase) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let (before, id, [t0, t1, t2, _], def) = build_dispatch_module(case);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut func = before.defined_func(id).unwrap().clone();
        let mut cache = FunctionAnalysisCache::new();
        assert_eq!(
            FpLoops
                .run(&mut func, Some(&before), &cfg, &mut cache)
                .unwrap(),
            PreservedAnalyses::ALL
        );
        assert!(has_srem(&func));
        for tb in [t0, t1, t2] {
            assert_ne!(
                func.inst_raw_operands(&func.insts[func.blocks[tb.index()].last_inst.index()]),
                [def.raw()].as_slice()
            );
        }
    }

    #[test]
    fn simplifies_signed_pow2_rem_dispatch() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let (before, id, [t0, t1, t2, c3], def) = build_dispatch_module(DispatchCase::Valid);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &before,
            &FpLoops,
            id,
            &[InterpValue::i64(-4), InterpValue::i64(4)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .unwrap();
        for s in [i64::MIN, -7, -4, -3, -2, -1, 0, 1, 2, 3, 4, i64::MAX - 4] {
            for fl in [0, 2, 4] {
                diff_check_module(
                    &before,
                    &after,
                    id,
                    &[InterpValue::i64(s), InterpValue::i64(fl)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
        let f = after.defined_func(id).unwrap();
        assert!(!has_srem(f));
        for tb in [t0, t1, t2] {
            assert_eq!(
                f.inst_raw_operands(&f.insts[f.blocks[tb.index()].last_inst.index()]),
                [def.raw()].as_slice()
            );
        }
        let br = f.insts[f.blocks[c3.index()].last_inst.index()];
        assert_eq!(
            f.insts[f.values[ValueId::new(f.inst_raw_operands(&br)[0]).index()].def as usize].aux,
            ICmpPred::Sge as u16
        );
        let (mut again, mut cache) = (f.clone(), FunctionAnalysisCache::new());
        assert_eq!(
            FpLoops
                .run(&mut again, Some(&after), &cfg, &mut cache)
                .unwrap(),
            PreservedAnalyses::ALL
        );
    }

    #[test]
    fn rejects_cfg_hazards() {
        for case in [
            DispatchCase::ExtraPredIntoChain,
            DispatchCase::NonDefBlockStart,
            DispatchCase::ImpureChainStep,
            DispatchCase::DuplicateResidue,
        ] {
            assert_rejected(case);
        }
    }

    #[test]
    fn rejects_phi_hazards() {
        for case in [
            DispatchCase::PhiInChainStep,
            DispatchCase::PhiInDefaultTarget,
            DispatchCase::PhiUsesSRem,
        ] {
            assert_rejected(case);
        }
    }

    #[test]
    fn rejects_negative_residue_hazards() {
        for case in [
            DispatchCase::NegEscapeInDefault,
            DispatchCase::NegResidueInChain,
            DispatchCase::NegResidueExtraCmp,
            DispatchCase::SignBitMaskOnAnd,
        ] {
            assert_rejected(case);
        }
    }
}
