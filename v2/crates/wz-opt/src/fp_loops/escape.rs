//! Batch a bounded, pure inner recurrence whose only observable result is
//! a final predicate or the first iteration on which it fails. The outer loop consumes
//! one bit or byte per iteration, including when its trip count isn't a multiple of
//! the batch size. Speculative lanes perform only non-trapping arithmetic.
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{batch_unlink_insts_clean, const_int_of, insert_const_int_before};
use wz_ir::{ConstData, FCmpPred, ICmpPred};

const WIDTH: usize = 8;
const V: TypeId = TypeId::V128_F64;
const MASK: TypeId = TypeId::V128_I64;
const I: TypeId = TypeId::I64;

#[path = "iteration_counts.rs"]
mod iteration_counts;

struct Plan {
    outer: BlockId,
    entry: BlockId,
    back: BlockId,
    iv: ValueId,
    init: BlockId,
    body: BlockId,
    finish: BlockId,
    skip: BlockId,
    join: BlockId,
    states: Vec<(ValueId, ValueId, ValueId)>,
    ops: Vec<(ValueId, Opcode, [ValueId; 2])>,
    convert: ValueId,
    test: [ValueId; 2],
    limit: ValueId,
    count: ValueId,
    result: ValueId,
    dead: Vec<InstId>,
    counts: Option<iteration_counts::Counts>,
}

fn binary(f: &Function, i: Inst) -> Option<[ValueId; 2]> {
    let &[a, b] = f.inst_raw_operands(&i) else {
        return None;
    };
    Some([ValueId::new(a), ValueId::new(b)])
}
fn branch(f: &Function, bb: BlockId) -> Option<(ValueId, BlockId, BlockId)> {
    let t = f.insts[f.blocks[bb.index()].last_inst.index()];
    if t.op != Opcode::Branch {
        return None;
    }
    let &[v, a, b] = f.inst_raw_operands(&t) else {
        return None;
    };
    Some((ValueId::new(v), BlockId::new(a), BlockId::new(b)))
}
fn zero(f: &Function, v: ValueId) -> bool {
    def(f, v).is_some_and(|i| {
        i.op == Opcode::ConstZero
            || (i.op == Opcode::ConstFloat
                && matches!(
                    f.aux_consts.get(i.ops_start as usize),
                    Some(ConstData::Float(0))
                ))
    })
}
fn increment(f: &Function, next: ValueId, iv: ValueId) -> bool {
    def(f, next).is_some_and(|i| {
        i.op == Opcode::Add
            && binary(f, i).is_some_and(|[x, y]| x == iv && const_int_of(f, y) == Some((1, 64)))
    })
}

fn analyze(f: &Function, g: &CfgInfo, lp: &LoopInfo, parent: &LoopInfo) -> Option<Plan> {
    let outer = parent.header;
    let init = lp.header;
    if lp.preheader != Some(outer)
        || lp.blocks.len() != 2
        || parent.latches.len() != 1
        || parent.blocks.len() > 64
        || g.preds(outer).len() != 2
        || g.preds(init).len() != 2
        || f.insts[f.blocks[outer.index()].last_inst.index()].op != Opcode::Jump
    {
        return None;
    }
    let back = parent.latches[0];
    let entry = *g.preds(outer).iter().find(|&&b| b != back)?;
    let (cond, body, finish) = branch(f, init)?;
    if body != lp.blocks[1] || g.preds(body) != [init] || g.preds(finish) != [init] {
        return None;
    }
    let (again, target, skip) = branch(f, body)?;
    if target != init || skip == finish || g.preds(skip) != [body] {
        return None;
    }
    let &[join] = g.succs(finish) else {
        return None;
    };
    if g.succs(skip) != [join] || g.preds(join).len() != 2 || !parent.blocks.contains(&join) {
        return None;
    }
    for bb in [finish, skip] {
        if f.block_insts(bb).count() != 1
            || f.insts[f.blocks[bb.index()].last_inst.index()].op != Opcode::Jump
        {
            return None;
        }
    }
    let cmp = def(f, cond)?;
    if let Some(plan) = iteration_counts::analyze(f, g, lp, parent, entry, join) {
        return Some(plan);
    }
    if cmp.op != Opcode::FCmp || cmp.aux != FCmpPred::Ole as u16 || cmp.flags != InstFlags::NONE {
        return None;
    }
    let [sum, limit] = binary(f, cmp)?;
    let bound = def(f, limit)?;
    if bound.op != Opcode::ConstFloat || f.value_type(limit) != Some(TypeId::F64) {
        return None;
    }
    let ConstData::Float(bits) = f.aux_consts[bound.ops_start as usize] else {
        return None;
    };
    if !(0.0..=f64::MAX).contains(&f64::from_bits(bits as u64)) {
        return None;
    }
    let add = def(f, sum)?;
    if add.op != Opcode::FAdd || add.flags != InstFlags::NONE {
        return None;
    }
    let test = binary(f, add)?;
    let cmp_i = def(f, again)?;
    if cmp_i.op != Opcode::ICmp || cmp_i.aux != ICmpPred::Ult as u16 {
        return None;
    }
    let [next, count] = binary(f, cmp_i)?;
    if !matches!(const_int_of(f, count), Some((8..=4096, 64))) {
        return None;
    }
    let mut states = Vec::new();
    let mut counter = None;
    let mut dead = Vec::new();
    for id in f.block_insts(init) {
        let i = f.insts[id.index()];
        dead.push(id);
        if i.op == Opcode::Phi {
            let start = incoming(f, i, outer)?;
            let end = incoming(f, i, body)?;
            match f.value_type(i.result)? {
                TypeId::F64 if zero(f, start) => states.push((i.result, start, end)),
                TypeId::I64
                    if counter.is_none()
                        && const_int_of(f, start) == Some((0, 64))
                        && end == next
                        && increment(f, next, i.result) =>
                {
                    counter = Some(i.result)
                }
                _ => return None,
            }
        } else if i.result != sum && i.result != cond && i.op != Opcode::Branch {
            return None;
        }
    }
    counter?;
    if !(2..=5).contains(&states.len()) || !test.iter().all(|v| states.iter().any(|p| p.0 == *v)) {
        return None;
    }
    let mut ops = Vec::new();
    let mut convert = None;
    for id in f.block_insts(outer) {
        let i = f.insts[id.index()];
        if i.op == Opcode::UIToFP && f.value_type(i.result) == Some(TypeId::F64) {
            if convert.is_some() {
                return None;
            }
            convert = Some((i.result, ValueId::new(f.inst_raw_operands(&i)[0])));
        }
    }
    let (convert, iv) = convert?;
    let iv_phi = def(f, iv)?;
    if iv_phi.op != Opcode::Phi
        || const_int_of(f, incoming(f, iv_phi, entry)?) != Some((0, 64))
        || !increment(f, incoming(f, iv_phi, back)?, iv)
        || f.inst_links[f.values[iv.index()].def as usize].block != outer
    {
        return None;
    }
    let mut known: FxHashSet<_> = states.iter().map(|p| p.0).collect();
    known.insert(convert);
    for bb in [outer, body] {
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if bb == body {
                dead.push(id);
                if i.op == Opcode::Branch || i.result == next || i.result == again {
                    continue;
                }
            } else if !matches!(i.op, Opcode::FAdd | Opcode::FSub | Opcode::FMul) {
                continue;
            }
            if !matches!(i.op, Opcode::FAdd | Opcode::FSub | Opcode::FMul)
                || f.value_type(i.result) != Some(TypeId::F64)
                || i.flags != InstFlags::NONE
                || ops.len() >= 12
            {
                return None;
            }
            let args = binary(f, i)?;
            for v in args {
                let m = f.value_meta(v)?;
                if !known.contains(&v)
                    && !m.flags.contains(ValueFlags::IS_PARAM)
                    && parent.blocks.contains(&f.inst_links[m.def as usize].block)
                {
                    return None;
                }
            }
            known.insert(i.result);
            ops.push((i.result, i.op, args));
        }
    }
    if !states.iter().all(|s| known.contains(&s.2)) {
        return None;
    }
    // Both exits must feed the same test, using current state on a failed
    // guard and updated state on exhaustion of the counter.
    let mut exits = FxHashMap::default();
    let mut final_sum = None;
    let mut result = None;
    for id in f.block_insts(join) {
        let i = f.insts[id.index()];
        match i.op {
            Opcode::Phi => {
                let x = incoming(f, i, finish)?;
                let y = incoming(f, i, skip)?;
                if !states.iter().any(|s| s.0 == x && s.2 == y) {
                    return None;
                }
                exits.insert(i.result, x);
                dead.push(id);
            }
            Opcode::FAdd if i.flags == InstFlags::NONE => {
                let [x, y] = binary(f, i)?;
                if exits.get(&x) == Some(&test[0]) && exits.get(&y) == Some(&test[1]) {
                    final_sum = Some(i.result);
                    dead.push(id);
                }
            }
            Opcode::FCmp
                if i.aux == cmp.aux
                    && i.flags == InstFlags::NONE
                    && binary(f, i)? == [final_sum?, limit] =>
            {
                result = Some(i.result);
                dead.push(id);
                break;
            }
            _ => {}
        }
    }
    let result = result?;
    let hidden: FxHashSet<_> = dead
        .iter()
        .filter_map(|id| {
            let v = f.insts[id.index()].result;
            (v.is_valid() && v != result).then_some(v)
        })
        .collect();
    let removed: FxHashSet<_> = dead.iter().copied().collect();
    for &bb in g.rpo() {
        for id in f.block_insts(bb) {
            if removed.contains(&id) {
                continue;
            }
            let mut used = false;
            for_each_inst_value_use(f, &f.insts[id.index()], |v| used |= hidden.contains(&v));
            if used {
                return None;
            }
        }
    }
    Some(Plan {
        outer,
        entry,
        back,
        iv,
        init,
        body,
        finish,
        skip,
        join,
        states,
        ops,
        convert,
        test,
        limit,
        count,
        result,
        dead,
        counts: None,
    })
}

fn term(f: &mut Function, bb: BlockId, op: Opcode, args: &[u32]) -> InstId {
    let (ops_start, ops_len) = f.push_operands(args);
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

fn emit(f: &mut Function, p: Plan) {
    let Plan {
        outer,
        entry,
        back,
        iv,
        init,
        body,
        finish,
        skip,
        join,
        states,
        ops,
        convert,
        test,
        limit,
        count,
        result,
        mut dead,
        counts,
    } = p;
    dead.extend([outer, finish, skip].map(|bb| f.blocks[bb.index()].last_inst));
    f.branch_weights
        .retain(|(bb, _, _)| *bb != init && *bb != body);
    batch_unlink_insts_clean(f, &dead);
    // Reuse the original blocks. Every WIDTH iterations refill the bits,
    // otherwise take the cheap path straight to the original consumer.
    let outer_at = term(f, outer, Opcode::Branch, &[0, init.raw(), skip.raw()]);
    let start = term(f, init, Opcode::Jump, &[body.raw()]);
    let step = term(f, body, Opcode::Branch, &[0, body.raw(), finish.raw()]);
    let pack = term(f, finish, Opcode::Jump, &[join.raw()]);
    term(f, skip, Opcode::Jump, &[join.raw()]);
    let zero = incoming(f, def(f, iv).unwrap(), entry).unwrap();
    let cache_at = first_non_phi_inst(f, outer).unwrap();
    let cache = before(f, cache_at, Opcode::Phi, I, &[entry.raw(), zero.raw()], 0);
    let low = insert_const_int_before(f, outer_at, I, (WIDTH - 1) as u128);
    let index = before(f, outer_at, Opcode::And, I, &[iv.raw(), low.raw()], 0);
    let refill = before(
        f,
        outer_at,
        Opcode::ICmp,
        TypeId::I1,
        &[index.raw(), zero.raw()],
        ICmpPred::Eq as u16,
    );
    f.operand_pool[f.insts[outer_at.index()].ops_start as usize] = refill.raw();

    let one = insert_const_int_before(f, start, I, 1);
    let all = insert_const_int_before(f, start, I, u64::MAX as u128);
    let mask = before(f, start, Opcode::VecSplat, MASK, &[all.raw()], 0);
    let k = before(f, step, Opcode::Phi, I, &[init.raw(), zero.raw()], 0);
    let mut constants = FxHashMap::default();
    let mut splat = |f: &mut Function, x: ValueId| {
        *constants
            .entry(x)
            .or_insert_with(|| before(f, start, Opcode::VecSplat, V, &[x.raw()], 0))
    };
    let bound = if counts.is_some() {
        ValueId::INVALID
    } else {
        splat(f, limit)
    };
    let mut groups = Vec::new();
    let mut masks = Vec::new();
    let mut counters = Vec::new();
    let cast = def(f, convert).unwrap().op;
    let zeros = counts
        .as_ref()
        .map(|_| before(f, start, Opcode::VecSplat, MASK, &[zero.raw()], 0));
    for i in (0..WIDTH).step_by(2) {
        let mut lane = |offset: usize| {
            let delta = insert_const_int_before(f, start, I, offset as u128);
            let x = before(f, start, Opcode::Add, I, &[iv.raw(), delta.raw()], 0);
            before(f, start, cast, TypeId::F64, &[x.raw()], 0)
        };
        let x = lane(i);
        let y = lane(i + 1);
        let base = before(f, start, Opcode::VecSplat, V, &[x.raw()], 0);
        let pair = before(
            f,
            start,
            Opcode::VecInsertLane,
            V,
            &[base.raw(), y.raw()],
            1,
        );
        let mut values = FxHashMap::default();
        values.insert(convert, pair);
        if let Some(c) = &counts {
            c.outer(f, start, &mut values, &mut splat);
        }
        for &(v, initial, _) in &states {
            let x = values
                .get(&initial)
                .copied()
                .unwrap_or_else(|| splat(f, initial));
            values.insert(
                v,
                before(f, step, Opcode::Phi, V, &[init.raw(), x.raw()], 0),
            );
        }
        let active = before(f, step, Opcode::Phi, MASK, &[init.raw(), mask.raw()], 0);
        let counter = zeros.map(|z| before(f, step, Opcode::Phi, MASK, &[init.raw(), z.raw()], 0));
        groups.push((values, active, counter));
    }
    for (mut values, active, counter) in groups {
        if let Some(c) = &counts {
            let good = c.iteration(f, step, &mut values, &mut splat);
            let live = before(f, step, Opcode::And, MASK, &[active.raw(), good.raw()], 0);
            add_edge(f, active, body, live);
            // A true comparison is all ones. Subtracting it counts only
            // iterations whose guard has succeeded on every test so far.
            let n = counter.unwrap();
            let updated = before(f, step, Opcode::Sub, MASK, &[n.raw(), live.raw()], 0);
            add_edge(f, n, body, updated);
            counters.push(updated);
            for &(state, _, end) in &states {
                add_edge(f, values[&state], body, values[&end]);
            }
            masks.push(live);
            continue;
        }
        let mut varying: FxHashSet<_> = states.iter().map(|s| s.0).collect();
        for &(out, op, args) in &ops {
            let dynamic = args.iter().any(|x| varying.contains(x));
            let at = if dynamic {
                varying.insert(out);
                step
            } else {
                start
            };
            let args = args.map(|v| values.get(&v).copied().unwrap_or_else(|| splat(f, v)).raw());
            values.insert(out, before(f, at, op, V, &args, 0));
        }
        let mut updates = FxHashMap::default();
        for &(state, _, end) in &states {
            let next = values[&end];
            add_edge(f, values[&state], body, next);
            updates.insert(state, next);
        }
        let sum = before(
            f,
            step,
            Opcode::FAdd,
            V,
            &test.map(|v| updates[&v].raw()),
            0,
        );
        let good = before(
            f,
            step,
            Opcode::FCmp,
            MASK,
            &[sum.raw(), bound.raw()],
            FCmpPred::Ole as u16,
        );
        let live = before(f, step, Opcode::And, MASK, &[active.raw(), good.raw()], 0);
        add_edge(f, active, body, live);
        masks.push(live);
    }
    let any = masks
        .iter()
        .copied()
        .reduce(|a, b| before(f, step, Opcode::Or, MASK, &[a.raw(), b.raw()], 0))
        .unwrap();
    let a = before(f, step, Opcode::VecExtractLane, I, &[any.raw()], 0);
    let b = before(f, step, Opcode::VecExtractLane, I, &[any.raw()], 1);
    let either = before(f, step, Opcode::Or, I, &[a.raw(), b.raw()], 0);
    let live = before(
        f,
        step,
        Opcode::ICmp,
        TypeId::I1,
        &[either.raw(), zero.raw()],
        ICmpPred::Ne as u16,
    );
    let next = before(f, step, Opcode::Add, I, &[k.raw(), one.raw()], 0);
    add_edge(f, k, body, next);
    let more = before(
        f,
        step,
        Opcode::ICmp,
        TypeId::I1,
        &[next.raw(), count.raw()],
        ICmpPred::Ult as u16,
    );
    let again = before(
        f,
        step,
        Opcode::And,
        TypeId::I1,
        &[more.raw(), live.raw()],
        0,
    );
    f.operand_pool[f.insts[step.index()].ops_start as usize] = again.raw();

    let mut bits = zero;
    if counts.is_some() {
        // Every count is at most 255. Pack the results into one word so
        // the original scalar consumer sees them in program order.
        for (j, m) in counters.into_iter().enumerate() {
            for lane in 0..2 {
                let x = before(f, pack, Opcode::VecExtractLane, I, &[m.raw()], lane);
                let offset =
                    insert_const_int_before(f, pack, I, 8 * (2 * j + lane as usize) as u128);
                let field = before(f, pack, Opcode::Shl, I, &[x.raw(), offset.raw()], 0);
                bits = before(f, pack, Opcode::Or, I, &[field.raw(), bits.raw()], 0);
            }
        }
    } else {
        for (j, m) in masks.into_iter().enumerate() {
            for lane in 0..2 {
                let x = before(f, pack, Opcode::VecExtractLane, I, &[m.raw()], lane);
                let weight = insert_const_int_before(f, pack, I, 1 << (2 * j + lane as usize));
                let bit = before(f, pack, Opcode::And, I, &[x.raw(), weight.raw()], 0);
                bits = before(f, pack, Opcode::Or, I, &[bits.raw(), bit.raw()], 0);
            }
        }
    }
    let at = first_non_phi_inst(f, join).unwrap();
    let word = before(
        f,
        at,
        Opcode::Phi,
        I,
        &[finish.raw(), bits.raw(), skip.raw(), cache.raw()],
        0,
    );
    add_edge(f, cache, back, word);
    let index = if counts.is_some() {
        let shift = insert_const_int_before(f, at, I, 3);
        before(f, at, Opcode::Shl, I, &[index.raw(), shift.raw()], 0)
    } else {
        index
    };
    let shifted = before(f, at, Opcode::LShr, I, &[word.raw(), index.raw()], 0);
    let ok = if counts.is_some() {
        let mask = insert_const_int_before(f, at, I, 255);
        before(f, at, Opcode::And, I, &[shifted.raw(), mask.raw()], 0)
    } else {
        before(f, at, Opcode::Trunc, TypeId::I1, &[shifted.raw()], 0)
    };
    batch_replace_uses(f, &[(result, ok)].into_iter().collect());
    f.recompute_cfg();
}

pub(super) fn try_batch(f: &mut Function, g: &CfgInfo, lp: &LoopInfo, parent: &LoopInfo) -> bool {
    let Some(p) = analyze(f, g, lp, parent) else {
        return false;
    };
    emit(f, p);
    true
}
