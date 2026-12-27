//! Two-lane batching of bounded loops with independent early exits.
//! An even outer index refills the pair for i and i+1. The odd iteration
//! consumes the cached high lane, preserving scalar reduction order. Only
//! pure operations on dominating invariants and the induction variable
//! may be evaluated for a speculative final lane.
//!
//! Lanes which have exited cannot become active again. Preserve their
//! first exit value while the other lane finishes, or count active steps.
use super::strict_vec::{fp_op_arity, is_strict_f64_vec_op};
use super::*;
#[path = "recurrence/exits.rs"]
mod exits;
use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{batch_unlink_insts_clean, const_int_of, insert_const_int_before};
use exits::{ExitPaths, Exits};
use wz_ir::FCmpPred;

const F: TypeId = TypeId::F64;
const V: TypeId = TypeId::V128_F64;
const I: TypeId = TypeId::I64;
const MASK: TypeId = TypeId::V128_I64;

// Original result, opcode, predicate and scalar operands.
type RecOp = (ValueId, Opcode, u16, [ValueId; 3]);
enum RecExit {
    Count(TypeId),
    State(usize),
}
struct RecPlan {
    b: [BlockId; 5],
    v: [ValueId; 2],
    k_ty: TypeId,
    k_pred: u16,
    exits: Exits,
    outer_ops: Vec<InstId>,
    states: Vec<(ValueId, ValueId, ValueId)>,
    pre: Vec<RecOp>,
    guards: Vec<(ValueId, bool)>,
    post: Vec<RecOp>,
    dead_blks: Vec<BlockId>,
    dead: Vec<InstId>,
}

fn u1(f: &mut Function, p: InstId, op: Opcode, t: TypeId, a: ValueId) -> ValueId {
    before(f, p, op, t, &[a.raw()], 0)
}

fn u2(f: &mut Function, p: InstId, op: Opcode, t: TypeId, a: ValueId, b: ValueId) -> ValueId {
    before(f, p, op, t, &[a.raw(), b.raw()], 0)
}

fn phi1(f: &mut Function, p: InstId, t: TypeId, b: BlockId, v: ValueId) -> ValueId {
    before(f, p, Opcode::Phi, t, &[b.raw(), v.raw()], 0)
}

fn set_br(f: &mut Function, br: InstId, c: ValueId) {
    f.operand_pool[f.insts[br.index()].ops_start as usize] = c.raw();
}

fn rec_br(f: &Function, bb: BlockId) -> Option<(ValueId, BlockId, BlockId)> {
    let l = f.blocks[bb.index()].last_inst;
    if !l.is_valid() || f.insts[l.index()].op != Opcode::Branch {
        return None;
    }
    let &[c, a, b] = f.inst_raw_operands(&f.insts[l.index()]) else {
        return None;
    };
    Some((ValueId::new(c), BlockId::new(a), BlockId::new(b)))
}

fn rec_term(f: &mut Function, bb: BlockId, op: Opcode, a: &[u32]) -> InstId {
    let (ops_start, ops_len) = f.push_operands(a);
    f.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    )
}

fn rec_op(
    f: &Function,
    ext: &impl Fn(ValueId) -> bool,
    fp: &mut FxHashSet<ValueId>,
    mk: &mut FxHashSet<ValueId>,
    ops: &mut Vec<RecOp>,
    i: Inst,
) -> Option<()> {
    use Opcode as Op;
    if i.flags != InstFlags::NONE {
        return None;
    }
    let (raw, mut a) = (f.inst_raw_operands(&i), [ValueId::INVALID; 3]);
    let ok = |v| f.value_type(v) == Some(F) && (fp.contains(&v) || ext(v));
    let (op, aux, m) = match i.op {
        op if is_strict_f64_vec_op(op)
            && f.value_type(i.result) == Some(F)
            && raw.len() == fp_op_arity(op) =>
        {
            (op, 0, false)
        }
        Op::FCmp if raw.len() == 2 && FCmpPred::from_u16(i.aux).is_some() => {
            (Op::FCmp, i.aux, true)
        }
        Op::Select if f.value_type(i.result) == Some(F) && raw.len() == 3 => {
            (Op::VecSelect, 0, false)
        }
        _ => return None,
    };
    for (k, &r) in raw.iter().enumerate() {
        let v = ValueId::new(r);
        let supported = if op == Op::VecSelect && k == 0 {
            mk.contains(&v)
        } else {
            ok(v)
        };
        if !supported {
            return None;
        }
        a[k] = v;
    }
    if m {
        mk.insert(i.result);
    } else {
        fp.insert(i.result);
    }
    ops.push((i.result, op, aux, a));
    Some(())
}

fn emit_rec(
    f: &mut Function,
    pos: InstId,
    (_, op, aux, a): RecOp,
    vals: &FxHashMap<ValueId, ValueId>,
    splat: &mut impl FnMut(&mut Function, ValueId) -> ValueId,
) -> ValueId {
    use Opcode as Op;
    let (n, mut raw) = (
        if op == Op::VecSelect {
            3
        } else {
            fp_op_arity(op)
        },
        [0u32; 3],
    );
    for (k, &v) in a[..n].iter().enumerate() {
        raw[k] = (if op == Op::VecSelect && k == 0 {
            vals[&v]
        } else {
            vals.get(&v).copied().unwrap_or_else(|| splat(f, v))
        })
        .raw();
    }
    before(
        f,
        pos,
        op,
        if op == Op::FCmp { MASK } else { V },
        &raw[..n],
        aux,
    )
}

fn analyze_rec(
    f: &Function,
    g: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    parent: &LoopInfo,
) -> Option<RecPlan> {
    use Opcode as Op;
    let (outer, init, v) = (parent.header, lp.header, ValueId::new);
    let (ins, ops, ty, last) = (
        |id: InstId| f.insts[id.index()],
        |i: Inst| f.inst_raw_operands(&i),
        |x| f.value_type(x),
        |b: BlockId| f.blocks[b.index()].last_inst,
    );
    if lp.preheader != Some(outer)
        || !(2..=12).contains(&lp.blocks.len())
        || lp.latches.len() != 1
        || parent.blocks.len() > 24
        || parent.latches.len() != 1
        || g.preds(outer).len() != 2
        || g.preds(init).len() != 2
    {
        return None;
    }
    let (latch, join) = (lp.latches[0], parent.latches[0]);
    if latch == init
        || join == outer
        || !g.preds(init).contains(&outer)
        || !g.preds(init).contains(&latch)
    {
        return None;
    }
    let entry = *g.preds(outer).iter().find(|&&b| b != join)?;
    let (pblks, in_lp): (FxHashSet<_>, FxHashSet<_>) = (
        parent.blocks.iter().copied().collect(),
        lp.blocks.iter().copied().collect(),
    );
    let out_lp = |b: BlockId| pblks.contains(&b) && !in_lp.contains(&b) && b != outer && b != join;
    let jmp_dst = |b: BlockId| {
        let l = last(b);
        (l.is_valid()
            && !f.blocks[b.index()].region.is_valid()
            && f.block_insts(b).count() == 1
            && ins(l).op == Op::Jump)
            .then(|| BlockId::new(ops(ins(l))[0]))
    };
    let (et, ot) = (last(entry), last(outer));
    if entry == outer
        || pblks.contains(&entry)
        || !dom.dominates(entry, outer)
        || [entry, outer, join]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
        || !et.is_valid()
        || !matches!(ins(et).op, Op::Jump | Op::Branch)
        || !ot.is_valid()
        || ins(ot).op != Op::Jump
        || ops(ins(ot)) != [init.raw()]
    {
        return None;
    }
    // CFG cleanup can fold empty exit blocks into the join. Recognize
    // both edge layouts, and keep the original SSA intact until the
    // entire proof has succeeded.
    let top = ins(last(latch)).op == Op::Jump;
    let (again, guard_start, exhaust) = if top {
        if ops(ins(last(latch))) != [init.raw()] {
            return None;
        }
        let (cond, first, exit) = rec_br(f, init)?;
        if exit != join || !in_lp.contains(&first) || first == latch || g.preds(first) != [init] {
            return None;
        }
        (cond, first, init)
    } else {
        let (cond, dest, exit) = rec_br(f, latch)?;
        if dest != init {
            return None;
        }
        if exit == join {
            (cond, init, latch)
        } else if out_lp(exit) && g.preds(exit) == [latch] && jmp_dst(exit) == Some(join) {
            (cond, init, exit)
        } else {
            return None;
        }
    };
    let add1 = |x: ValueId, bits: u8| {
        let i = def(f, x)?;
        if i.op != Op::Add || i.flags != InstFlags::NONE {
            return None;
        }
        let &[a, b] = ops(i) else { return None };
        if const_int_of(f, v(b)) == Some((1, bits)) {
            Some(v(a))
        } else if const_int_of(f, v(a)) == Some((1, bits)) {
            Some(v(b))
        } else {
            None
        }
    };
    let cmp_k = def(f, again)?;
    if cmp_k.op != Op::ICmp
        || cmp_k.flags != InstFlags::NONE
        || !matches!(
            ICmpPred::from_u16(cmp_k.aux)?,
            ICmpPred::Slt | ICmpPred::Ult
        )
    {
        return None;
    }
    let &[kn_r, lim_r] = ops(cmp_k) else {
        return None;
    };
    let (tested, limit, k_ty) = (v(kn_r), v(lim_r), ty(v(kn_r))?);
    let k_next = if top {
        let counter = def(f, tested)?;
        if counter.op != Op::Phi {
            return None;
        }
        incoming(f, counter, latch)?
    } else {
        tested
    };
    let kb = match k_ty {
        TypeId::I32 => 32u8,
        TypeId::I64 => 64u8,
        _ => return None,
    };
    let (lv, lb) = const_int_of(f, limit)?;
    let ext = |x: ValueId| {
        f.value_meta(x).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || (!pblks.contains(&f.inst_links[m.def as usize].block)
                    && dom.dominates(f.inst_links[m.def as usize].block, outer))
        })
    };
    if lb != kb
        || !(2..=4096).contains(
            &(if kb == 32 {
                lv as i32 as i64
            } else {
                lv as i64
            }),
        )
        || !ext(limit)
    {
        return None;
    }
    let k_phi = add1(k_next, kb)?;
    if (top && k_phi != tested)
        || !in_lp.contains(&f.inst_links[f.values[k_next.index()].def as usize].block)
        || !in_lp.contains(&f.inst_links[f.values[again.index()].def as usize].block)
    {
        return None;
    }
    let iv = f
        .block_insts(outer)
        .take_while(|&id| ins(id).op == Op::Phi)
        .find_map(|id| {
            let i = ins(id);
            (ty(i.result) == Some(I)
                && incoming(f, i, entry).and_then(|x| const_int_of(f, x)) == Some((0, 64))
                && incoming(f, i, join).and_then(|s| add1(s, 64)) == Some(i.result))
            .then_some(i.result)
        })?;
    let (mut int_k, mut fp_k, mut mk, mut outer_ops) = (
        [iv].into_iter().collect::<FxHashSet<_>>(),
        FxHashSet::default(),
        FxHashSet::default(),
        Vec::new(),
    );
    for id in f.block_insts(outer) {
        let i = ins(id);
        if matches!(i.op, Op::Phi | Op::Jump) || i.flags != InstFlags::NONE {
            continue;
        }
        let raw = ops(i);
        match i.op {
            Op::Add
            | Op::Sub
            | Op::Mul
            | Op::And
            | Op::Or
            | Op::Xor
            | Op::Shl
            | Op::LShr
            | Op::AShr
                if ty(i.result) == Some(I) && raw.len() == 2 =>
            {
                let (a, b) = (v(raw[0]), v(raw[1]));
                if (int_k.contains(&a) || ext(a))
                    && (int_k.contains(&b) || ext(b))
                    && (int_k.contains(&a) || int_k.contains(&b))
                    && (!matches!(i.op, Op::Shl | Op::LShr | Op::AShr)
                        || const_int_of(f, b).is_some_and(|(s, sb)| sb == 64 && s < 64))
                {
                    int_k.insert(i.result);
                    outer_ops.push(id);
                }
            }
            Op::SIToFP | Op::UIToFP
                if ty(i.result) == Some(F) && raw.len() == 1 && int_k.contains(&v(raw[0])) =>
            {
                fp_k.insert(i.result);
                outer_ops.push(id);
            }
            op if is_strict_f64_vec_op(op)
                && ty(i.result) == Some(F)
                && raw.len() == fp_op_arity(op)
                && raw
                    .iter()
                    .all(|&r| ty(v(r)) == Some(F) && (fp_k.contains(&v(r)) || ext(v(r))))
                && raw.iter().any(|&r| fp_k.contains(&v(r))) =>
            {
                fp_k.insert(i.result);
                outer_ops.push(id);
            }
            _ => {}
        }
    }
    if outer_ops.is_empty() || outer_ops.len() > 36 || fp_k.is_empty() {
        return None;
    }
    let rpo: FxHashMap<BlockId, usize> =
        lp.blocks.iter().enumerate().map(|(i, &b)| (b, i)).collect();
    if rpo.get(&latch) != Some(&(lp.blocks.len() - 1))
        || lp.blocks.iter().any(|&bb| {
            g.succs(bb).iter().any(|&s| {
                rpo.get(&s)
                    .is_some_and(|&x| !(bb == latch && s == init) && x <= rpo[&bb])
            })
        })
    {
        return None;
    }
    let (mut states, mut seen_k, mut dead, mut defs, outer_fp) = (
        Vec::new(),
        false,
        Vec::new(),
        FxHashSet::default(),
        fp_k.clone(),
    );
    for id in f.block_insts(init).take_while(|&id| ins(id).op == Op::Phi) {
        let i = ins(id);
        let (st, en) = (incoming(f, i, outer)?, incoming(f, i, latch)?);
        if i.result == k_phi {
            if seen_k
                || ty(i.result) != Some(k_ty)
                || const_int_of(f, st) != Some((0, kb))
                || en != k_next
            {
                return None;
            }
            seen_k = true;
        } else if ty(i.result) == Some(F) && (fp_k.contains(&st) || ext(st)) {
            states.push((i.result, st, en));
            fp_k.insert(i.result);
        } else {
            return None;
        }
    }
    if !seen_k || !(1..=6).contains(&states.len()) {
        return None;
    }
    let mut paths = Vec::new();
    let (mut tramps, mut pre, mut guards, mut post) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut p1, mut next_g, mut p2, mut nops) = (true, guard_start, 0usize, 0usize);
    for &bb in &lp.blocks {
        let term = last(bb);
        if top && bb == init {
            // The bound is a positive constant. It is safe to move this
            // comparison to the latch only with no other header work.
            for id in f.block_insts(bb) {
                let i = ins(id);
                if i.op != Op::Phi && id != term && i.result != again {
                    return None;
                }
                dead.push(id);
                if i.result.is_valid() {
                    defs.insert(i.result);
                }
            }
            continue;
        }
        if !term.is_valid() || (p1 && (bb != next_g || (bb != init && g.preds(bb).len() != 1))) {
            return None;
        }
        let mut reach_e = |mut cur: BlockId| {
            let mut hops = Vec::new();
            for _ in 0..4 {
                if cur == join {
                    for h in hops {
                        if !tramps.contains(&h) {
                            tramps.push(h);
                        }
                    }
                    return true;
                }
                let Some(nxt) = (out_lp(cur) && cur != exhaust)
                    .then(|| exits::forward(f, cur, k_ty))
                    .flatten()
                else {
                    return false;
                };
                hops.push(cur);
                cur = nxt;
            }
            false
        };
        let guard = (p1 && bb != latch)
            .then(|| {
                rec_br(f, bb).and_then(|(c, tb, fb)| {
                    if in_lp.contains(&fb) && reach_e(tb) {
                        Some((c, false, fb))
                    } else if in_lp.contains(&tb) && reach_e(fb) {
                        Some((c, true, tb))
                    } else {
                        None
                    }
                })
            })
            .flatten();
        if p1 && guard.is_none() {
            if guards.is_empty() {
                return None;
            }
            p1 = false;
            p2 = rpo[&bb];
        }
        let (target, first) = (
            if p1 { &mut pre } else { &mut post },
            f.blocks[bb.index()].first_inst,
        );
        let dia = if bb != init && first.is_valid() && ins(first).op == Op::Phi {
            if p1 || rpo[&bb] == p2 {
                return None;
            }
            let &[p0, p1b] = g.preds(bb) else { return None };
            let tri = |h: BlockId, arm: BlockId| {
                (g.preds(arm) == [h]
                    && g.succs(arm) == [bb]
                    && rpo.get(&h).is_some_and(|&p| p >= p2))
                .then(|| {
                    rec_br(f, h).and_then(|(c, tb, fb)| {
                        if tb == arm && fb == bb {
                            Some((c, arm, h))
                        } else if fb == arm && tb == bb {
                            Some((c, h, arm))
                        } else {
                            None
                        }
                    })
                })
                .flatten()
            };
            let (c, tp, fp_b) = tri(p0, p1b).or_else(|| tri(p1b, p0))?;
            if !mk.contains(&c) {
                return None;
            }
            Some((c, tp, fp_b))
        } else {
            None
        };
        for id in f.block_insts(bb) {
            dead.push(id);
            let i = ins(id);
            if i.result.is_valid() {
                defs.insert(i.result);
            }
            if id == term || i.result == k_next || i.result == again {
                continue;
            }
            if i.op == Op::Phi {
                if bb == init {
                    continue;
                }
                let (c, tp, fp_b) = dia?;
                let (tv, fv) = (incoming(f, i, tp)?, incoming(f, i, fp_b)?);
                if ty(i.result) != Some(F)
                    || ty(tv) != Some(F)
                    || ty(fv) != Some(F)
                    || (!fp_k.contains(&tv) && !ext(tv))
                    || (!fp_k.contains(&fv) && !ext(fv))
                    || nops >= 80
                {
                    return None;
                }
                fp_k.insert(i.result);
                nops += 1;
                target.push((i.result, Op::VecSelect, 0, [c, tv, fv]));
                continue;
            }
            if nops >= 80 {
                return None;
            }
            rec_op(f, &ext, &mut fp_k, &mut mk, target, i)?;
            nops += 1;
        }
        if let Some((c, st, nxt)) = guard {
            if !mk.contains(&c) {
                return None;
            }
            let (_, yes, no) = rec_br(f, bb)?;
            paths.push((bb, if st { no } else { yes }));
            guards.push((c, st));
            next_g = nxt;
        } else if bb != latch
            && !((ins(term).op == Op::Jump
                && ops(ins(term))
                    .first()
                    .is_some_and(|&t| in_lp.contains(&BlockId::new(t))))
                || (ins(term).op == Op::Branch
                    && rec_br(f, bb).is_some_and(|(c, tb, fb)| {
                        mk.contains(&c) && in_lp.contains(&tb) && in_lp.contains(&fb)
                    })))
        {
            return None;
        }
    }
    let varied = states.iter().any(|s| outer_fp.contains(&s.1))
        || pre.iter().chain(&post).any(|o| {
            o.3[..if o.1 == Op::VecSelect {
                3
            } else {
                fp_op_arity(o.1)
            }]
                .iter()
                .any(|x| outer_fp.contains(x))
        });
    if nops < 4 || !varied || !states.iter().all(|s| fp_k.contains(&s.2)) {
        return None;
    }
    // Include the cloned outer arithmetic even when unrelated to an
    // inner use. Both lanes of every splat must have concrete inputs.
    if !super::nested::concrete_inputs(f, lp, outer, &[guard_start], &outer_ops) {
        return None;
    }
    // Every edge into the join must be a proven guard exit or the
    // exhausted counter, possibly via an empty chain. An unrelated edge
    // would require a separate phi input in the replacement.
    if !in_lp.contains(&exhaust) {
        tramps.push(exhaust);
    }
    let internal = |b: &BlockId| in_lp.contains(b) || tramps.contains(b);
    if tramps
        .iter()
        .chain([&join])
        .any(|&b| !g.preds(b).iter().all(internal))
    {
        return None;
    }
    let mut result = None;
    let mut handled = FxHashSet::default();
    for &b in &tramps {
        for id in f.block_insts(b) {
            if ins(id).op == Op::Phi {
                defs.insert(ins(id).result);
                handled.insert(id);
            }
        }
    }
    let exits = if top {
        // A top-tested recurrence exposes a header value directly.
        if ins(f.blocks[join.index()].first_inst).op == Op::Phi {
            return None;
        }
        None
    } else {
        let outs = Exits::analyze(
            f,
            ExitPaths {
                join,
                exhaust,
                guards: &paths,
                states: &states,
                k: k_phi,
                k_next,
                k_ty,
            },
        )?;
        for &(v, _) in &outs.values {
            let id = InstId::new(f.value_meta(v)?.def);
            handled.insert(id);
            dead.push(id);
        }
        Some(outs)
    };
    for bi in 0..f.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if !in_lp.contains(&bb) {
            for id in f.block_insts(bb) {
                if handled.contains(&id) {
                    continue;
                }
                let mut invalid = false;
                for_each_inst_value_use(f, &ins(id), |x| {
                    if !defs.contains(&x) {
                        return;
                    }
                    if !top || bb != join {
                        invalid = true;
                    } else if let Some((v, _)) = &result {
                        invalid |= x != *v;
                    } else if x == k_phi {
                        result = Some((x, RecExit::Count(k_ty)));
                    } else if let Some(idx) = states.iter().position(|s| x == s.0) {
                        result = Some((x, RecExit::State(idx)));
                    } else {
                        invalid = true;
                    }
                });
                if invalid {
                    return None;
                }
            }
        }
    }
    let exits = if let Some(x) = exits {
        x
    } else {
        Exits {
            values: vec![result?],
            counted_after: guards.len(),
        }
    };
    for &tb in &tramps {
        dead.extend(f.block_insts(tb));
    }
    dead.push(ot);
    let dead_blks = lp
        .blocks
        .iter()
        .copied()
        .filter(|&b| b != init && b != latch)
        .chain(tramps)
        .collect();
    Some(RecPlan {
        b: [entry, outer, init, latch, join],
        v: [iv, limit],
        k_ty,
        k_pred: cmp_k.aux,
        exits,
        outer_ops,
        states,
        pre,
        guards,
        post,
        dead_blks,
        dead,
    })
}

pub(super) fn batch_recurrence(
    f: &mut Function,
    g: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    parent: &LoopInfo,
) -> bool {
    use Opcode as Op;
    let Some(p) = analyze_rec(f, g, dom, lp, parent) else {
        return false;
    };
    let ([entry, outer, init, body, join], [iv, limit]) = (p.b, p.v);
    let mut caches = Vec::new();
    for (_, kind) in &p.exits.values {
        let (cty, _) = kind.types();
        let zc = before(
            f,
            f.blocks[entry.index()].last_inst,
            Op::ConstZero,
            cty,
            &[],
            0,
        );
        caches.push(phi1(
            f,
            first_non_phi_inst(f, outer).unwrap(),
            cty,
            entry,
            zc,
        ));
    }
    let (hdr, finish) = (f.create_block(), f.create_block());
    let bbs = [init, body, finish];
    let touched: FxHashSet<_> = bbs
        .into_iter()
        .chain([outer])
        .chain(p.dead_blks.iter().copied())
        .collect();
    f.branch_weights.retain(|(bb, _, _)| !touched.contains(bb));
    for bb in bbs.into_iter().chain([hdr]) {
        f.blocks[bb.index()].cold = false;
    }
    batch_unlink_insts_clean(f, &p.dead);
    for &db in &p.dead_blks {
        rec_term(f, db, Op::Unreachable, &[]);
    }
    let obr = rec_term(f, outer, Op::Branch, &[0, init.raw(), join.raw()]);
    let (z64, one64) = (
        insert_const_int_before(f, obr, I, 0),
        insert_const_int_before(f, obr, I, 1),
    );
    let parity = u2(f, obr, Op::And, I, iv, one64);
    let refill = before(
        f,
        obr,
        Op::ICmp,
        TypeId::I1,
        &[parity.raw(), z64.raw()],
        ICmpPred::Eq as u16,
    );
    set_br(f, obr, refill);
    let (ijmp, hbr, bbr, fjmp) = (
        rec_term(f, init, Op::Jump, &[hdr.raw()]),
        rec_term(f, hdr, Op::Branch, &[0, body.raw(), finish.raw()]),
        rec_term(f, body, Op::Branch, &[0, hdr.raw(), finish.raw()]),
        rec_term(f, finish, Op::Jump, &[join.raw()]),
    );
    let all1 = insert_const_int_before(f, ijmp, I, u64::MAX as u128);
    let (init_act, zk, ok) = (
        u1(f, ijmp, Op::VecSplat, MASK, all1),
        insert_const_int_before(f, ijmp, p.k_ty, 0),
        insert_const_int_before(f, ijmp, p.k_ty, 1),
    );
    let mut splats = FxHashMap::default();
    let mut splat = |f: &mut Function, x: ValueId| {
        *splats
            .entry(x)
            .or_insert_with(|| u1(f, ijmp, Op::VecSplat, V, x))
    };
    let iv1 = u2(f, ijmp, Op::Add, I, iv, one64);
    let mut int_l: [FxHashMap<ValueId, ValueId>; 2] = [
        [(iv, iv)].into_iter().collect(),
        [(iv, iv1)].into_iter().collect(),
    ];
    let mut vals = FxHashMap::default();
    for &oid in &p.outer_ops {
        let i = f.insts[oid.index()];
        let (op, res) = (i.op, i.result);
        if matches!(op, Op::SIToFP | Op::UIToFP) {
            let src = ValueId::new(f.inst_raw_operands(&i)[0]);
            let fl = [0, 1].map(|l| u1(f, ijmp, op, F, int_l[l].get(&src).copied().unwrap_or(src)));
            let lo = u1(f, ijmp, Op::VecSplat, V, fl[0]);
            vals.insert(
                res,
                before(f, ijmp, Op::VecInsertLane, V, &[lo.raw(), fl[1].raw()], 1),
            );
        } else if is_strict_f64_vec_op(op) {
            let mut a = [ValueId::INVALID; 3];
            for (k, &r) in f.inst_raw_operands(&i).iter().enumerate() {
                a[k] = ValueId::new(r);
            }
            let v = emit_rec(f, ijmp, (res, op, 0, a), &vals, &mut splat);
            vals.insert(res, v);
        } else {
            let &[ra, rb] = f.inst_raw_operands(&i) else {
                unreachable!()
            };
            let (a0, b0v) = (ValueId::new(ra), ValueId::new(rb));
            for m in &mut int_l {
                let r = u2(
                    f,
                    ijmp,
                    op,
                    I,
                    m.get(&a0).copied().unwrap_or(a0),
                    m.get(&b0v).copied().unwrap_or(b0v),
                );
                m.insert(res, r);
            }
        }
    }
    let k = phi1(f, hbr, p.k_ty, init, zk);
    let sphis: Vec<_> = p
        .states
        .iter()
        .map(|&(orig, st, _)| {
            let s0 = vals.get(&st).copied().unwrap_or_else(|| splat(f, st));
            let phi = phi1(f, hbr, V, init, s0);
            vals.insert(orig, phi);
            phi
        })
        .collect();
    let act = phi1(f, hbr, MASK, init, init_act);
    let cnt = p
        .exits
        .values
        .iter()
        .any(|(_, e)| matches!(e, RecExit::Count(_)))
        .then(|| {
            let z = before(f, ijmp, Op::ConstZero, MASK, &[], 0);
            phi1(f, hbr, MASK, init, z)
        });
    for &op in &p.pre {
        let r = emit_rec(f, hbr, op, &vals, &mut splat);
        vals.insert(op.0, r);
    }
    let n = p.exits.counted_after;
    let counted = mask(f, hbr, act, &p.guards[..n], &vals);
    let live = mask(f, hbr, counted, &p.guards[n..], &vals);
    // A lane can count on the same step that terminates the vector loop.
    // That last increment must dominate the direct header-to-finish edge.
    let counted_early = if n < p.guards.len() {
        Some(u2(f, hbr, Op::Sub, MASK, cnt.unwrap(), counted))
    } else {
        None
    };
    let (lo, hi) = (
        before(f, hbr, Op::VecExtractLane, I, &[live.raw()], 0),
        before(f, hbr, Op::VecExtractLane, I, &[live.raw()], 1),
    );
    let either = u2(f, hbr, Op::Or, I, lo, hi);
    let nonempty = before(
        f,
        hbr,
        Op::ICmp,
        TypeId::I1,
        &[either.raw(), z64.raw()],
        ICmpPred::Ne as u16,
    );
    set_br(f, hbr, nonempty);
    add_edge(f, act, body, live);
    for &op in &p.post {
        let r = emit_rec(f, bbr, op, &vals, &mut splat);
        vals.insert(op.0, r);
    }
    let counts = cnt.map(|c| {
        let nc = counted_early.unwrap_or_else(|| u2(f, bbr, Op::Sub, MASK, c, live));
        add_edge(f, c, body, nc);
        (counted_early.unwrap_or(c), nc)
    });
    let mut next = Vec::new();
    for (s, &(_, _, en)) in p.states.iter().enumerate() {
        let (cs, rn) = (
            sphis[s],
            vals.get(&en).copied().unwrap_or_else(|| splat(f, en)),
        );
        let nxt = if p
            .exits
            .values
            .iter()
            .any(|(_, e)| matches!(e,RecExit::State(ri) if *ri==s))
        {
            before(
                f,
                bbr,
                Op::VecSelect,
                V,
                &[live.raw(), rn.raw(), cs.raw()],
                0,
            )
        } else {
            rn
        };
        next.push(nxt);
        add_edge(f, cs, body, nxt);
    }
    let kn = u2(f, bbr, Op::Add, p.k_ty, k, ok);
    add_edge(f, k, body, kn);
    let more = before(
        f,
        bbr,
        Op::ICmp,
        TypeId::I1,
        &[kn.raw(), limit.raw()],
        p.k_pred,
    );
    set_br(f, bbr, more);
    let jat = first_non_phi_inst(f, join).unwrap();
    let mut words = Vec::new();
    for ((_, e), cache) in p.exits.values.iter().zip(caches) {
        let (cty, _) = e.types();
        let (hres, bres) = match e {
            RecExit::Count(_) => counts.unwrap(),
            RecExit::State(i) => (sphis[*i], next[*i]),
        };
        let fres = before(
            f,
            fjmp,
            Op::Phi,
            cty,
            &[hdr.raw(), hres.raw(), body.raw(), bres.raw()],
            0,
        );
        let word = before(
            f,
            jat,
            Op::Phi,
            cty,
            &[finish.raw(), fres.raw(), outer.raw(), cache.raw()],
            0,
        );
        add_edge(f, cache, join, word);
        words.push(word);
    }
    let mut replacements = FxHashMap::default();
    for ((res, e), word) in p.exits.values.iter().zip(words) {
        let (_, sty) = e.types();
        let e0 = before(f, jat, Op::VecExtractLane, sty, &[word.raw()], 0);
        let e1 = before(f, jat, Op::VecExtractLane, sty, &[word.raw()], 1);
        let mut out = before(
            f,
            jat,
            Op::Select,
            sty,
            &[refill.raw(), e0.raw(), e1.raw()],
            0,
        );
        if matches!(e, RecExit::Count(TypeId::I32)) {
            out = u1(f, jat, Op::Trunc, TypeId::I32, out)
        }
        replacements.insert(*res, out);
    }
    batch_replace_uses(f, &replacements);
    f.recompute_cfg();
    true
}

fn mask(
    f: &mut Function,
    hbr: InstId,
    act: ValueId,
    guards: &[(ValueId, bool)],
    vals: &FxHashMap<ValueId, ValueId>,
) -> ValueId {
    use Opcode as Op;
    let (mut live, mut exited) = (act, None);
    for &(c, st) in guards {
        let m = vals[&c];
        if st {
            live = u2(f, hbr, Op::And, MASK, live, m)
        } else {
            exited = Some(match exited {
                None => m,
                Some(pr) => u2(f, hbr, Op::Or, MASK, pr, m),
            })
        }
    }
    if let Some(ex) = exited {
        let st = u1(f, hbr, Op::Not, MASK, ex);
        live = u2(f, hbr, Op::And, MASK, live, st);
    }
    live
}
