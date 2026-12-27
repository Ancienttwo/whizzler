//! Select-tree lowering for complete four-way signed `srem 4` dispatch chains
//! guarding pure wrapping `add`/`sub` ops into a single-phi nonnegative check.
use super::super::{before, def, incoming, invert_pred, swap_pred};
use super::Chain;
use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{
    batch_unlink_insts_clean, const_int_of, for_each_inst_value_use, insert_const_int_before,
    mask_bits, replace_all_uses_with, replace_use_in_inst, value_use_counts,
};
use crate::pipeline::{FunctionAnalysisCache, PreservedAnalyses};
use rustc_hash::FxHashSet;
use wz_ir::{
    BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags, ValueId,
};
#[derive(Clone, Copy)]
enum Arg {
    Val(ValueId),
    Const(u128, TypeId),
}
#[derive(Clone, Copy)]
struct Arm {
    pred: ICmpPred,
    ga: Arg,
    gb: Arg,
    op: Opcode,
    aa: Arg,
    ab: Arg,
}
#[derive(Clone, Copy)]
struct BrCmp {
    term: InstId,
    cmp: InstId,
    pred: ICmpPred,
    a: ValueId,
    b: ValueId,
    t: BlockId,
    e: BlockId,
}
#[derive(Clone, Copy)]
struct RawArm {
    arm: BlockId,
    ok: BlockId,
    fail: BlockId,
    next: BlockId,
    arith: InstId,
    pred: ICmpPred,
    op: Opcode,
    ga: ValueId,
    gb: ValueId,
    aa: ValueId,
    ab: ValueId,
}
struct Plan {
    arms: [Arm; 4],
    cand_ty: TypeId,
    phi: ValueId,
    pos: BlockId,
    fail: BlockId,
    dead: Vec<BlockId>,
}
fn bad_target(f: &Function, bb: BlockId) -> bool {
    let b = &f.blocks[bb.index()];
    bb == BlockId::new(0)
        || b.region.is_valid()
        || !b.first_inst.is_valid()
        || matches!(
            f.insts[b.first_inst.index()].op,
            Opcode::Phi | Opcode::CatchSwitch
        )
        || f.insts[b.first_inst.index()].op.is_eh_pad()
}
fn empty_jump(f: &Function, bb: BlockId, tgt: BlockId) -> bool {
    let b = &f.blocks[bb.index()];
    bb != BlockId::new(0)
        && !b.region.is_valid()
        && b.first_inst.is_valid()
        && b.first_inst == b.last_inst
        && f.insts[b.last_inst.index()].op == Opcode::Jump
        && f.inst_raw_operands(&f.insts[b.last_inst.index()]).first() == Some(&tgt.raw())
}
fn pure_block(f: &Function, bb: BlockId, keep: &[InstId], ops: &[u32], uses: &[u32]) -> bool {
    f.block_insts(bb).all(|id| {
        let i = f.insts[id.index()];
        keep.contains(&id)
            || (matches!(i.op, Opcode::ConstInt | Opcode::ConstZero)
                && uses.get(i.result.index()).copied() == Some(1)
                && ops.contains(&i.result.raw()))
    })
}
fn branch_icmp(f: &Function, bb: BlockId, uses: &[u32]) -> Option<BrCmp> {
    let term = f.blocks[bb.index()].last_inst;
    let &[c, t, e] = f.inst_raw_operands(
        f.insts
            .get(term.index())
            .filter(|i| i.op == Opcode::Branch)?,
    ) else {
        return None;
    };
    let (c, t, e) = (ValueId::new(c), BlockId::new(t), BlockId::new(e));
    if t == e || uses.get(c.index()).copied() != Some(1) {
        return None;
    }
    let cmp = InstId::new(
        f.value_meta(c)
            .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?
            .def,
    );
    let ci = f
        .insts
        .get(cmp.index())
        .copied()
        .filter(|_| f.inst_links.get(cmp.index()).is_some_and(|l| l.block == bb))?;
    let pred = (ci.op == Opcode::ICmp)
        .then_some(ci.aux)
        .and_then(ICmpPred::from_u16)?;
    let &[a, b] = f.inst_raw_operands(&ci) else {
        return None;
    };
    Some(BrCmp {
        term,
        cmp,
        pred,
        a: ValueId::new(a),
        b: ValueId::new(b),
        t,
        e,
    })
}
// Only scalar inputs proved concrete on entry may feed a newly eager guard.
// The dispatch itself consumes x. Dominating integer branches consume both
// comparison operands. Refrain from inferring any other live-in from a pointer,
// an unselected expression, or a loop-carried value.
fn observed_before(f: &Function, dom: &DomTree, bb: BlockId, x: ValueId) -> FxHashSet<ValueId> {
    let mut obs = FxHashSet::default();
    obs.insert(x);
    let mut cur = dom.idom(bb);
    while let Some(b) = cur {
        cur = dom.idom(b);
        let term = f.blocks[b.index()].last_inst;
        let Some(i) = f.insts.get(term.index()).filter(|i| i.op == Opcode::Branch) else {
            continue;
        };
        let &[cond, t, e] = f.inst_raw_operands(i) else {
            continue;
        };
        if t == e {
            continue;
        }
        let Some(cmp) = def(f, ValueId::new(cond)).filter(|i| i.op == Opcode::ICmp) else {
            continue;
        };
        if let &[a, b] = f.inst_raw_operands(&cmp)
            && a != b
        {
            obs.insert(ValueId::new(a));
            obs.insert(ValueId::new(b));
        }
    }
    obs
}

fn is_defined(f: &Function, obs: &FxHashSet<ValueId>, v: ValueId) -> bool {
    if obs.contains(&v) || const_int_of(f, v).is_some() {
        return true;
    }
    let Some(i) = def(f, v) else { return false };
    if i.op != Opcode::SRem || i.flags != InstFlags::NONE {
        return false;
    }
    let &[a, b] = f.inst_raw_operands(&i) else {
        return false;
    };
    obs.contains(&ValueId::new(a))
        && const_int_of(f, ValueId::new(b)).is_some_and(|(k, w)| k != 0 && k < (1u128 << (w - 1)))
}

fn resolve_arg(
    f: &Function,
    dom: &DomTree,
    obs: &FxHashSet<ValueId>,
    ctx: &(BlockId, [InstId; 3]),
    local_bb: BlockId,
    v: ValueId,
) -> Option<Arg> {
    let m = f.value_meta(v)?;
    if let Some((c, _)) = const_int_of(f, v)
        && f.inst_links
            .get(m.def as usize)
            .is_some_and(|l| l.block == local_bb)
    {
        return Some(Arg::Const(c, m.ty));
    }
    let avail = m.flags.contains(ValueFlags::IS_PARAM)
        || f.inst_links.get(m.def as usize).is_some_and(|l| {
            let id = InstId::new(m.def);
            l.block.is_valid()
                && ((dom.strictly_dominates(l.block, ctx.0)
                    && f.insts[id.index()].op != Opcode::Invoke)
                    || (l.block == ctx.0 && !ctx.1.contains(&id)))
        });
    (avail && is_defined(f, obs, v)).then_some(Arg::Val(v))
}
fn match_ok_body(
    f: &Function,
    cfg: &CfgInfo,
    arm: BlockId,
    ok: BlockId,
    uses: &[u32],
) -> Option<(BlockId, InstId, Opcode, ValueId, ValueId)> {
    if bad_target(f, ok) || cfg.preds(ok) != [arm] {
        return None;
    }
    let term = f.blocks[ok.index()].last_inst;
    let join = BlockId::new(
        *f.inst_raw_operands(f.insts.get(term.index()).filter(|i| i.op == Opcode::Jump)?)
            .first()?,
    );
    let mut arith = None;
    for iid in f.block_insts(ok) {
        let i = f.insts[iid.index()];
        if matches!(i.op, Opcode::Add | Opcode::Sub) {
            if arith.is_some() || i.flags != InstFlags::NONE {
                return None;
            }
            arith = Some(iid);
        }
    }
    let aid = arith?;
    let ai = f.insts[aid.index()];
    let ops = f.inst_raw_operands(&ai);
    let &[a, b] = ops else { return None };
    (uses.get(ai.result.index()).copied() == Some(1) && pure_block(f, ok, &[aid, term], ops, uses))
        .then_some((join, aid, ai.op, ValueId::new(a), ValueId::new(b)))
}
fn analyze(
    f: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    id: InstId,
    x: ValueId,
    plan: &Chain,
) -> Option<Plan> {
    if plan.tests.len() != 4 {
        return None;
    }
    let (first, uses) = (plan.tests[0], value_use_counts(f));
    let (bb, term) = (first.bb, f.blocks[first.bb.index()].last_inst);
    if uses.get(f.insts[first.cmp.index()].result.index()).copied() != Some(1) {
        return None;
    }
    let (mut raw, mut common_join) = ([None; 4], None);
    for &t in &plan.tests {
        let arm = t.arm;
        if bad_target(f, arm) || cfg.preds(arm) != [t.bb] {
            return None;
        }
        let bc = branch_icmp(f, arm, &uses)?;
        let (gty, gops) = (
            f.value_type(bc.a)?,
            f.inst_raw_operands(&f.insts[bc.cmp.index()]),
        );
        if gty != f.value_type(bc.b)?
            || !gty.int_bits().is_some_and(|w| w <= 64)
            || !pure_block(f, arm, &[bc.cmp, bc.term], gops, &uses)
        {
            return None;
        }
        let (ok, fail, pred, (join, arith, op, aa, ab)) =
            match match_ok_body(f, cfg, arm, bc.t, &uses) {
                Some(b) => (bc.t, bc.e, bc.pred, b),
                None => (
                    bc.e,
                    bc.t,
                    invert_pred(bc.pred),
                    match_ok_body(f, cfg, arm, bc.e, &uses)?,
                ),
            };
        if *common_join.get_or_insert(join) != join {
            return None;
        }
        *raw.get_mut(t.val as usize)? = Some(RawArm {
            arm,
            ok,
            fail,
            next: t.next,
            arith,
            pred,
            op,
            ga: bc.a,
            gb: bc.b,
            aa,
            ab,
        });
    }
    let (raw, join) = ([raw[0]?, raw[1]?, raw[2]?, raw[3]?], common_join?);
    if join == BlockId::new(0)
        || join == bb
        || f.blocks[join.index()].region.is_valid()
        || cfg.preds(join).len() != 4
    {
        return None;
    }
    let phi_id = f.blocks[join.index()].first_inst;
    if !phi_id.is_valid() || f.insts[phi_id.index()].op != Opcode::Phi {
        return None;
    }
    let (phi_i, phi) = (f.insts[phi_id.index()], f.insts[phi_id.index()].result);
    let Some(cand_ty @ (TypeId::I32 | TypeId::I64)) = f.value_type(phi) else {
        return None;
    };
    if !raw.iter().all(|r| {
        let a = f.insts[r.arith.index()].result;
        cfg.preds(join).contains(&r.ok)
            && f.value_type(a) == Some(cand_ty)
            && incoming(f, phi_i, r.ok) == Some(a)
    }) {
        return None;
    }
    let jc = branch_icmp(f, join, &uses)?;
    let (jpred, other) = if jc.a == phi {
        (jc.pred, jc.b)
    } else if jc.b == phi {
        (swap_pred(jc.pred), jc.a)
    } else {
        return None;
    };
    let (c, w) = const_int_of(f, other)?;
    let all = mask_bits(u128::MAX, w);
    let nonneg_t = match jpred {
        ICmpPred::Sge if c == 0 => true,
        ICmpPred::Slt if c == 0 => false,
        ICmpPred::Sgt if c == all => true,
        ICmpPred::Sle if c == all => false,
        _ => return None,
    };
    let (pos, fail, default) = (
        if nonneg_t { jc.t } else { jc.e },
        if nonneg_t { jc.e } else { jc.t },
        plan.tests[3].next,
    );
    if !pure_block(
        f,
        join,
        &[phi_id, jc.cmp, jc.term],
        f.inst_raw_operands(&f.insts[jc.cmp.index()]),
        &uses,
    ) || bad_target(f, pos)
        || bad_target(f, fail)
        || cfg.preds(pos) != [join]
        || !dom.strictly_dominates(join, pos)
        || (default != fail && !empty_jump(f, default, fail))
    {
        return None;
    }
    let mut dead: Vec<BlockId> = plan.tests[1..].iter().map(|t| t.bb).chain([join]).collect();
    for r in &raw {
        dead.extend([r.arm, r.ok]);
        // A guard may fall through short empty jump chains shared by
        // several arms. All predecessors must also be removed (checked
        // below). Never absorb effects, phis, an external entry or a cycle.
        let mut edge = r.fail;
        let mut budget = 4;
        while ![r.next, default, fail].contains(&edge) {
            if budget == 0 {
                return None;
            }
            budget -= 1;
            let &[dest] = cfg.succs(edge) else {
                return None;
            };
            if !empty_jump(f, edge, dest) {
                return None;
            }
            if !dead.contains(&edge) {
                dead.push(edge);
            }
            edge = dest;
        }
    }
    if default != fail
        && !dead.contains(&default)
        && cfg.preds(default).iter().all(|p| dead.contains(p))
    {
        dead.push(default);
    }
    let dead_set: FxHashSet<_> = dead.iter().copied().collect();
    if dead_set.len() != dead.len()
        || dead.iter().any(|&b| {
            cfg.preds(b)
                .iter()
                .any(|&p| p != bb && !dead_set.contains(&p))
        })
    {
        return None;
    }
    let phi_ok = (0..f.blocks.len()).all(|bi| {
        let ubb = BlockId::from_usize(bi);
        f.block_insts(ubb).all(|iid| {
            iid == jc.cmp || {
                let i = f.insts[iid.index()];
                if i.op == Opcode::Phi {
                    let mut ok = true;
                    f.for_each_phi_incoming(&i, |p, v| {
                        if v == phi {
                            ok &= p != join && dom.dominates(pos, p);
                        }
                    });
                    ok
                } else {
                    let mut u = false;
                    for_each_inst_value_use(f, &i, |v| u |= v == phi);
                    !u || (ubb != join && dom.dominates(pos, ubb))
                }
            }
        })
    });
    if [bb, pos, fail].iter().any(|b| dead.contains(b))
        || pos == bb
        || fail == bb
        || pos == default
        || plan.masked.iter().any(|&mid| {
            let b = f.inst_links[mid.index()].block;
            dead.contains(&b) || !dom.dominates(pos, b)
        })
        || !phi_ok
    {
        return None;
    }
    let (obs, ctx, mut arms) = (
        observed_before(f, dom, bb, x),
        (bb, [id, first.cmp, term]),
        [None; 4],
    );
    for (slot, r) in arms.iter_mut().zip(&raw) {
        *slot = Some(Arm {
            pred: r.pred,
            op: r.op,
            ga: resolve_arg(f, dom, &obs, &ctx, r.arm, r.ga)?,
            gb: resolve_arg(f, dom, &obs, &ctx, r.arm, r.gb)?,
            aa: resolve_arg(f, dom, &obs, &ctx, r.ok, r.aa)?,
            ab: resolve_arg(f, dom, &obs, &ctx, r.ok, r.ab)?,
        });
    }
    Some(Plan {
        arms: [arms[0]?, arms[1]?, arms[2]?, arms[3]?],
        cand_ty,
        phi,
        pos,
        fail,
        dead,
    })
}
pub(super) fn try_apply(
    f: &mut Function,
    analyses: &mut FunctionAnalysisCache,
    id: InstId,
    x: ValueId,
    plan: &Chain,
) -> bool {
    let sel = {
        let (cfg, dom) = analyses.cfg_and_dom(f);
        analyze(f, cfg, dom, id, x, plan)
    };
    let Some(sel) = sel else { return false };
    let (first, d) = (plan.tests[0], f.insts[id.index()].result);
    let (bb, term) = (first.bb, f.blocks[first.bb.index()].last_inst);
    let (ty, cbits) = (f.value_type(d).unwrap(), sel.cand_ty.int_bits().unwrap());
    let [c0, c1, c2, c3] = [0, 1, 2, 3].map(|n| insert_const_int_before(f, term, ty, n));
    let (low, neg1) = (
        before(f, term, Opcode::And, ty, &[x.raw(), c3.raw()], 0),
        insert_const_int_before(f, term, sel.cand_ty, mask_bits(u128::MAX, cbits)),
    );
    // These uses are dominated by the successful candidate check.
    // Negative nonmultiples are sent to the failure edge. A negative
    // multiple of four has residue zero, just like its two low bits.
    for &mid in &plan.masked {
        replace_use_in_inst(f, mid, d, low);
    }
    let mat = |f: &mut Function, a: Arg| match a {
        Arg::Val(v) => v,
        Arg::Const(c, t) => insert_const_int_before(f, term, t, c),
    };
    let cmp = |f: &mut Function, p: ICmpPred, a: ValueId, b: ValueId| {
        before(
            f,
            term,
            Opcode::ICmp,
            TypeId::I1,
            &[a.raw(), b.raw()],
            p as u16,
        )
    };
    let sel_v = |f: &mut Function, c: ValueId, t: ValueId, e: ValueId| {
        before(
            f,
            term,
            Opcode::Select,
            sel.cand_ty,
            &[c.raw(), t.raw(), e.raw()],
            0,
        )
    };
    let arm_v = |f: &mut Function, a: Arm| {
        let (aa, ab, ga, gb) = (mat(f, a.aa), mat(f, a.ab), mat(f, a.ga), mat(f, a.gb));
        let (cand, g) = (
            before(f, term, a.op, sel.cand_ty, &[aa.raw(), ab.raw()], 0),
            cmp(f, a.pred, ga, gb),
        );
        sel_v(f, g, cand, neg1)
    };
    let (v0, v1) = (arm_v(f, sel.arms[0]), arm_v(f, sel.arms[1]));
    let p01 = {
        let b0 = before(f, term, Opcode::And, ty, &[x.raw(), c1.raw()], 0);
        let g = cmp(f, ICmpPred::Eq, b0, c0);
        sel_v(f, g, v0, v1)
    };
    let (v2, v3) = (arm_v(f, sel.arms[2]), arm_v(f, sel.arms[3]));
    let p23 = {
        let g = cmp(f, ICmpPred::Eq, low, c2);
        sel_v(f, g, v2, v3)
    };
    let cand = {
        let g = cmp(f, ICmpPred::Ult, low, c2);
        sel_v(f, g, p01, p23)
    };
    let cand2 = {
        let (g0, g1) = (cmp(f, ICmpPred::Sge, x, c0), cmp(f, ICmpPred::Eq, low, c0));
        let ok = before(f, term, Opcode::Or, TypeId::I1, &[g0.raw(), g1.raw()], 0);
        sel_v(f, ok, cand, neg1)
    };
    let ok = {
        let cz = insert_const_int_before(f, term, sel.cand_ty, 0);
        cmp(f, ICmpPred::Sge, cand2, cz)
    };
    let (ops_start, ops_len) = f.push_operands(&[ok.raw(), sel.pos.raw(), sel.fail.raw()]);
    let br = &mut f.insts[term.index()];
    (br.flags, br.aux, br.ops_start, br.ops_len) = (InstFlags::NONE, 0, ops_start, ops_len);
    let mut dead_insts = vec![id, first.cmp];
    for &dbb in &sel.dead {
        dead_insts.extend(f.block_insts(dbb));
    }
    batch_unlink_insts_clean(f, &dead_insts);
    replace_all_uses_with(f, sel.phi, cand2);
    let unreach = Inst {
        op: Opcode::Unreachable,
        flags: InstFlags::NONE,
        result: ValueId::INVALID,
        ops_start: 0,
        ops_len: 0,
        aux: 0,
    };
    for &dbb in &sel.dead {
        f.append_inst(dbb, unreach);
    }
    f.branch_weights
        .retain(|&(b, _, _)| b != bb && !sel.dead.contains(&b));
    f.recompute_cfg();
    analyses.invalidate(PreservedAnalyses::NONE);
    true
}
#[cfg(test)]
mod tests {
    use super::super::super::FpLoops;
    use super::*;
    use crate::{
        fuzz::{diff_check_module, diff_check_pass},
        pipeline::{FunctionPass, OptPipelineConfig},
    };
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module};
    use wz_target::OptLevel;
    #[test]
    fn selects_guarded_four_way_srem_and_guards_hazards() {
        let (target, i) = (
            TargetSpec::parse("aarch64-apple-darwin").unwrap(),
            TypeId::I64,
        );
        for hazard in 0..7 {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("sel4", vec![i, i, i], vec![i], CallingConv::C);
            let mut b = m.build_function(id);
            let [
                pre,
                pre2,
                bail,
                hdr,
                a0,
                b0,
                t0,
                c1,
                a1,
                b1,
                t1,
                c2,
                a2,
                b2,
                t2,
                c3,
                a3,
                b3,
                join,
                pos,
                use_bb,
                oob,
                def,
                latch,
                exit,
                merge,
            ] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let (seed, base, extra) = (b.param(0), b.param(1), b.param(2));
            let [z, one, two, three, four, c31, c32, c63, c992, c995] =
                [0, 1, 2, 3, 4, 31, 32, 63, 992, 995].map(|n| b.const_int(i, n));
            let (lim, slot) = (b.const_int(i, u128::from(u64::MAX)), b.create_slot(8, 8));
            let ptr = b.addr_of_slot(slot);
            b.store(ptr, z, 8);
            let ok0 = b.icmp(ICmpPred::Ult, base, lim);
            b.branch(ok0, pre2, bail);
            b.switch_to_block(pre2);
            let col = b.binop(Opcode::SRem, InstFlags::NONE, base, c32);
            b.jump(hdr);
            b.switch_to_block(hdr);
            let (ji, j) = b.phi(i, &[(pre2, z)]);
            let x = b.add(seed, j);
            let d = b.binop(Opcode::SRem, InstFlags::NONE, x, four);
            let eq0 = b.icmp(ICmpPred::Eq, d, z);
            b.branch(eq0, a0, c1);
            let mut vs = [z; 4];
            let arms = [
                (
                    None,
                    a0,
                    b0,
                    Some(t0),
                    c1,
                    z,
                    ICmpPred::Slt,
                    col,
                    c31,
                    Opcode::Add,
                    one,
                ),
                (
                    Some(c1),
                    a1,
                    b1,
                    Some(t1),
                    c2,
                    one,
                    ICmpPred::Slt,
                    base,
                    c992,
                    Opcode::Add,
                    c32,
                ),
                (
                    Some(c2),
                    a2,
                    b2,
                    Some(t2),
                    c3,
                    two,
                    ICmpPred::Sgt,
                    if hazard == 1 { extra } else { col },
                    z,
                    Opcode::Sub,
                    one,
                ),
                (
                    Some(c3),
                    a3,
                    b3,
                    None,
                    def,
                    three,
                    ICmpPred::Sge,
                    base,
                    c32,
                    Opcode::Sub,
                    c32,
                ),
            ];
            for (idx, (chk, arm, ok, tr, next, kv, gp, ga, gb, op, delta)) in
                arms.into_iter().enumerate()
            {
                if let Some(cb) = chk {
                    b.switch_to_block(cb);
                    if cb == c1 {
                        let ne = b.icmp(ICmpPred::Ne, kv, d);
                        b.branch(ne, next, arm);
                    } else {
                        let eq = b.icmp(ICmpPred::Eq, d, kv);
                        b.branch(eq, arm, next);
                    }
                }
                b.switch_to_block(arm);
                let g = b.icmp(gp, ga, gb);
                b.branch(g, ok, tr.unwrap_or(next));
                if let Some(tb) = tr {
                    b.switch_to_block(tb);
                    if hazard == 6 && idx == 0 {
                        b.store(ptr, one, 8);
                    }
                    b.jump(if hazard >= 5 {
                        [t1, t2, def][idx]
                    } else {
                        next
                    });
                }
                b.switch_to_block(ok);
                vs[idx] = b.binop(
                    op,
                    if hazard == 2 && idx == 1 {
                        InstFlags::NSW
                    } else {
                        InstFlags::NONE
                    },
                    base,
                    delta,
                );
                b.jump(join);
            }
            b.switch_to_block(join);
            let (_, nv) = b.phi(i, &[(b0, vs[0]), (b1, vs[1]), (b2, vs[2]), (b3, vs[3])]);
            let ge = b.icmp(ICmpPred::Sge, nv, z);
            b.branch(ge, pos, latch);
            b.switch_to_block(pos);
            let inb = b.icmp(ICmpPred::Ult, nv, c995);
            b.branch(inb, use_bb, oob);
            b.switch_to_block(use_bb);
            let (sh, cur) = (
                b.binop(Opcode::And, InstFlags::NONE, d, c63),
                b.load(ptr, i, 8),
            );
            let (bit, s1) = (
                b.binop(Opcode::Shl, InstFlags::NONE, one, sh),
                b.add(cur, nv),
            );
            let s2 = b.add(s1, bit);
            b.store(ptr, s2, 8);
            b.jump(latch);
            b.switch_to_block(def);
            if hazard == 4 {
                let c = b.load(ptr, i, 8);
                let n = b.add(c, one);
                b.store(ptr, n, 8);
            }
            b.jump(latch);
            b.switch_to_block(latch);
            if hazard == 3 {
                let _ = b.phi(i, &[(join, nv), (def, z), (use_bb, z)]);
            }
            let jn = b.add(j, one);
            b.add_phi_incoming(ji, latch, jn);
            let more = b.icmp(ICmpPred::Slt, jn, four);
            b.branch(more, hdr, exit);
            b.switch_to_block(exit);
            let out = b.load(ptr, i, 8);
            b.ret(&[out]);
            b.switch_to_block(bail);
            b.jump(merge);
            b.switch_to_block(oob);
            b.jump(merge);
            b.switch_to_block(merge);
            let (_, mv) = b.phi(i, &[(bail, base), (oob, nv)]);
            b.ret(&[mv]);
            b.finish();
            let before = m.finish();
            verify_module(&before).unwrap();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &before,
                &FpLoops,
                id,
                &[
                    InterpValue::i64(-4),
                    InterpValue::i64(32),
                    InterpValue::i64(5),
                ],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            if hazard == 1 {
                for bad in [InterpValue::Undef(i), InterpValue::Poison(i)] {
                    diff_check_module(
                        &before,
                        &after,
                        id,
                        &[InterpValue::i64(-4), InterpValue::i64(32), bad],
                        InterpConfig::default(),
                    )
                    .unwrap();
                }
            } else if matches!(hazard, 0 | 5) {
                for s in [
                    i64::MIN,
                    -8,
                    -7,
                    -4,
                    -3,
                    -2,
                    -1,
                    0,
                    1,
                    2,
                    3,
                    4,
                    i64::MAX - 4,
                ] {
                    for bs in [-2, -1, 0, 31, 32, 991, 992] {
                        diff_check_module(
                            &before,
                            &after,
                            id,
                            &[
                                InterpValue::i64(s),
                                InterpValue::i64(bs),
                                InterpValue::i64(0),
                            ],
                            InterpConfig::default(),
                        )
                        .unwrap();
                    }
                }
            }
            let f = after.defined_func(id).unwrap();
            assert_eq!(
                f.block_insts(hdr)
                    .filter(|&k| f.insts[k.index()].op == Opcode::Select)
                    .count()
                    >= 7,
                matches!(hazard, 0 | 5)
            );
            if matches!(hazard, 0 | 5) {
                assert!(
                    !f.block_insts(hdr)
                        .any(|k| f.insts[k.index()].op == Opcode::SRem)
                );
                assert_eq!(
                    &f.inst_raw_operands(&f.insts[f.blocks[hdr.index()].last_inst.index()])[1..],
                    [pos.raw(), latch.raw()].as_slice()
                );
                let (mut again, mut cache) = (f.clone(), FunctionAnalysisCache::new());
                assert_eq!(
                    FpLoops
                        .run(&mut again, Some(&after), &cfg, &mut cache)
                        .unwrap(),
                    PreservedAnalyses::ALL
                );
            }
        }
    }
}
