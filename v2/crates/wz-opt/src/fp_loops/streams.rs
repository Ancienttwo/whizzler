//! Vectorize the middle of a checked, unit-stride f64 loop. The first
//! scalar iteration supplies real addresses and establishes every guard.
//! Re-enter the original header for the final one to four iterations, so
//! every exit (including unwind) keeps its original scalar definitions.
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{
    const_int_of, insert_const_int_before, rename_phi_pred, replace_terminator_target,
};
use wz_ir::ICmpPred;

const I: TypeId = TypeId::I64;
const F: TypeId = TypeId::F64;
const V: TypeId = TypeId::V128_F64;

struct StreamPlan {
    header: BlockId,
    latch: BlockId,
    iv: ValueId,
    first: ValueId,
    next: ValueId,
    end: ValueId,
    checks: Vec<(ValueId, ValueId)>,
    unchecked: Vec<ValueId>,
    // All read addresses except the exact read of the output element.
    // Scalar loads, including array metadata, must also be disjoint.
    reads: Vec<(ValueId, bool)>,
    ops: Vec<Inst>,
    dst: ValueId,
    result: ValueId,
}

fn binary(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let inst = def(f, v)?;
    if inst.op != op || inst.flags != InstFlags::NONE {
        return None;
    }
    let &[x, y] = f.inst_raw_operands(&inst) else {
        return None;
    };
    Some((ValueId::new(x), ValueId::new(y)))
}

fn analyze(f: &Function, graph: &CfgInfo, lp: &LoopInfo) -> Option<StreamPlan> {
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    let header = lp.header;
    if !(1..=7).contains(&lp.blocks.len()) || graph.preds(header).len() != 2 {
        return None;
    }
    let phi = f.insts[f.blocks[header.index()].first_inst.index()];
    let iv = phi.result;
    if phi.op != Opcode::Phi || f.value_type(iv) != Some(I) || f.inst_raw_operands(&phi).len() != 4
    {
        return None;
    }
    let first = incoming(f, phi, *graph.preds(header).iter().find(|&&p| p != latch)?)?;
    let next = incoming(f, phi, latch)?;
    let (x, one) = binary(f, next, Opcode::Add)?;
    if x != iv || const_int_of(f, one)?.0 != 1 {
        return None;
    }
    let outside = |v: ValueId| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    if !outside(first) {
        return None;
    }
    let affine = |v: ValueId| {
        v == iv
            || binary(f, v, Opcode::Add)
                .is_some_and(|(a, b)| (a == iv && outside(b)) || (b == iv && outside(a)))
            || binary(f, v, Opcode::Sub).is_some_and(|(a, b)| a == iv && outside(b))
    };
    let mut stable = FxHashSet::default();
    let mut checks = vec![];
    let mut unchecked = vec![];
    let mut reads = vec![];
    let mut ops = vec![];
    let mut dst = None;
    let mut bb = header;
    let mut visited = 0;
    let mut sources = FxHashSet::default();
    let end = loop {
        visited += 1;
        if visited > lp.blocks.len() {
            return None;
        }
        let last = f.blocks[bb.index()].last_inst;
        for id in f.block_insts(bb) {
            if id == last {
                break;
            }
            let inst = f.insts[id.index()];
            if inst.flags != InstFlags::NONE {
                return None;
            }
            let words = f.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Phi if inst.result == iv => {}
                Opcode::Add | Opcode::Sub | Opcode::Shl | Opcode::PtrOffset | Opcode::ICmp => {}
                Opcode::Load | Opcode::Store => {
                    // The single write must follow all loads and checks.
                    if dst.is_some() || words.last() != Some(&8) {
                        return None;
                    }
                    let addr = ValueId::new(words[0]);
                    if outside(addr) && inst.op == Opcode::Load {
                        if !matches!(f.value_type(inst.result)?, F | I | TypeId::PTR) {
                            return None;
                        }
                        stable.insert(inst.result);
                        reads.push((addr, false));
                        continue;
                    }
                    let (base, off) = binary(f, addr, Opcode::PtrOffset)?;
                    let (idx, scale) = binary(f, off, Opcode::Shl)?;
                    if !(outside(base) || stable.contains(&base))
                        || const_int_of(f, scale)?.0 != 3
                        || !affine(idx)
                    {
                        return None;
                    }
                    if !checks.iter().any(|&(a, _)| a == idx) {
                        // After range analysis an affine access may have
                        // no surviving comparison. Still guard offset wrap.
                        if header != latch {
                            return None;
                        }
                        unchecked.push(idx);
                    }
                    if inst.op == Opcode::Store {
                        let result = ValueId::new(words[1]);
                        if bb != latch || !sources.contains(&result) {
                            return None;
                        }
                        dst = Some((addr, result));
                    } else {
                        if f.value_type(inst.result) != Some(F) {
                            return None;
                        }
                        reads.push((addr, true));
                        ops.push(inst);
                        sources.insert(inst.result);
                    }
                }
                Opcode::FAdd | Opcode::FSub | Opcode::FMul => {
                    if f.value_type(inst.result) != Some(F)
                        || !words.iter().all(|&w| {
                            let v = ValueId::new(w);
                            outside(v) || stable.contains(&v) || sources.contains(&v)
                        })
                    {
                        return None;
                    }
                    ops.push(inst);
                    sources.insert(inst.result);
                }
                _ => return None,
            }
        }
        let term = &f.insts[last.index()];
        let &[cond, t, other] = f.inst_raw_operands(term) else {
            return None;
        };
        let t = BlockId::new(t);
        if term.op != Opcode::Branch || lp.blocks.contains(&BlockId::new(other)) {
            return None;
        }
        let cond = ValueId::new(cond);
        let (a, b) = binary(f, cond, Opcode::ICmp)?;
        let pred = ICmpPred::from_u16(def(f, cond)?.aux)?;
        if bb == latch {
            if visited != lp.blocks.len()
                || t != header
                || a != next
                || pred != ICmpPred::Slt
                || !outside(b)
                || !(24..=1_048_576).contains(&const_int_of(f, b)?.0)
            {
                return None;
            }
            break b;
        }
        if !lp.blocks.contains(&t) || graph.preds(t) != [bb] {
            return None;
        }
        // An invariant branch already succeeded for the scalar prefix.
        if !outside(cond) {
            if pred != ICmpPred::Ult || !affine(a) || !(outside(b) || stable.contains(&b)) {
                return None;
            }
            checks.push((a, b));
        }
        bb = t;
    };
    let (dst, result) = dst?;
    if reads.len() > 8
        || ops.len() > 16
        || !ops
            .iter()
            .any(|i| matches!(i.op, Opcode::FAdd | Opcode::FSub | Opcode::FMul))
    {
        return None;
    }
    reads.retain(|&(addr, _)| addr != dst);
    Some(StreamPlan {
        header,
        latch,
        iv,
        first,
        next,
        end,
        checks,
        unchecked,
        reads,
        ops,
        dst,
        result,
    })
}

fn branch(f: &mut Function, bb: BlockId, t: BlockId, other: BlockId) -> InstId {
    let (ops_start, ops_len) = f.push_operands(&[0, t.raw(), other.raw()]);
    f.append_inst(
        bb,
        Inst {
            op: Opcode::Branch,
            flags: InstFlags::NONE,
            aux: 0,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
        },
    )
}

fn set_cond(f: &mut Function, id: InstId, c: ValueId) {
    f.operand_pool[f.insts[id.index()].ops_start as usize] = c.raw();
}

fn emit(f: &mut Function, p: StreamPlan) {
    // Evaluate the full bounds and alias tests once, never once per
    // element on an overlapping input or on the scalar tail.
    let prefix = f.create_block();
    let check = f.create_block();
    let first_trip = branch(f, prefix, check, p.header);
    let vector = f.create_block();
    let guard = branch(f, check, vector, p.header);
    let again = branch(f, vector, vector, p.header);
    replace_terminator_target(f, p.latch, p.header, prefix);
    f.branch_weights.push((vector, 16, 1));
    let first = before(
        f,
        first_trip,
        Opcode::ICmp,
        TypeId::I1,
        &[p.iv.raw(), p.first.raw()],
        ICmpPred::Eq as u16,
    );
    set_cond(f, first_trip, first);
    add_edge(f, p.iv, prefix, p.next);
    rename_phi_pred(f, p.header, p.latch, check);
    let val = |f: &mut Function, op, a: ValueId, b: ValueId| {
        before(f, guard, op, I, &[a.raw(), b.raw()], 0)
    };
    let cmp = |f: &mut Function, pred: ICmpPred, a: ValueId, b: ValueId| {
        before(
            f,
            guard,
            Opcode::ICmp,
            TypeId::I1,
            &[a.raw(), b.raw()],
            pred as u16,
        )
    };
    let both = |f: &mut Function, a: ValueId, b: ValueId| {
        before(f, guard, Opcode::And, TypeId::I1, &[a.raw(), b.raw()], 0)
    };
    let address =
        |f: &mut Function, a: ValueId| before(f, guard, Opcode::PtrToInt, I, &[a.raw()], 0);
    let one = insert_const_int_before(f, guard, I, 1);
    let eight = insert_const_int_before(f, guard, I, 8);
    let three = insert_const_int_before(f, guard, I, 3);
    let mask = insert_const_int_before(f, guard, I, (u64::MAX - 3) as u128);
    let min = insert_const_int_before(f, guard, I, 15);
    let limit = val(f, Opcode::Sub, p.end, min);
    let mut ok = cmp(f, ICmpPred::Ult, p.iv, limit);
    // At least one iteration always remains on the scalar path.
    let remain = val(f, Opcode::Sub, p.end, p.next);
    let space = val(f, Opcode::Sub, remain, one);
    let count = val(f, Opcode::And, space, mask);
    let next_scalar = val(f, Opcode::Add, p.next, count);
    let bytes = val(f, Opcode::Shl, count, three);
    let span = val(f, Opcode::Add, bytes, eight);
    // Every stream advanced by count must stay in its original slice,
    // without wrapping either the subscript or the scaled byte offset.
    let max = insert_const_int_before(f, guard, I, (i64::MAX as u128 >> 3) - 1_048_576);
    let mut seen = FxHashSet::default();
    for idx in p.unchecked {
        if seen.insert(idx) {
            let fits = cmp(f, ICmpPred::Ule, idx, max);
            ok = both(f, ok, fits);
        }
    }
    for (idx, bound) in p.checks {
        if seen.insert(idx) {
            let fits = cmp(f, ICmpPred::Ule, idx, max);
            ok = both(f, ok, fits);
        }
        let high = val(f, Opcode::Add, idx, count);
        let within = cmp(f, ICmpPred::Ult, high, bound);
        ok = both(f, ok, within);
    }
    // Check disjoint half-open intervals, including the first scalar
    // store. Otherwise a cached scalar or a buffer header could be stale.
    let dst = address(f, p.dst);
    let dst_end = val(f, Opcode::Add, dst, span);
    let valid = cmp(f, ICmpPred::Ugt, dst_end, dst);
    ok = both(f, ok, valid);
    for (ptr, varying) in p.reads {
        let src = address(f, ptr);
        let end = val(f, Opcode::Add, src, if varying { span } else { eight });
        let valid = cmp(f, ICmpPred::Ugt, end, src);
        let below = cmp(f, ICmpPred::Ule, end, dst);
        let above = cmp(f, ICmpPred::Ule, dst_end, src);
        let apart = before(
            f,
            guard,
            Opcode::Or,
            TypeId::I1,
            &[below.raw(), above.raw()],
            0,
        );
        let safe = both(f, valid, apart);
        ok = both(f, ok, safe);
    }
    set_cond(f, guard, ok);
    let initial = before(f, again, Opcode::Phi, I, &[check.raw(), eight.raw()], 0);
    let mut splats = FxHashMap::default();
    let stride = insert_const_int_before(f, guard, I, 32);
    let mut offset = initial;
    for chunk in 0..2 {
        if chunk != 0 {
            let step = insert_const_int_before(f, guard, I, 16);
            offset = before(f, again, Opcode::Add, I, &[offset.raw(), step.raw()], 0);
        }
        let mut lanes = FxHashMap::<u32, ValueId>::default();
        let mut pointers = FxHashMap::default();
        let mut pointer = |f: &mut Function, addr| {
            *pointers.entry(addr).or_insert_with(|| {
                before(
                    f,
                    again,
                    Opcode::PtrOffset,
                    TypeId::PTR,
                    &[addr, offset.raw()],
                    0,
                )
            })
        };

        for op in &p.ops {
            let [a, b] = f.inst_raw_operands(op) else {
                unreachable!()
            };
            let (a, b) = (*a, *b);
            let v = if op.op == Opcode::Load {
                let ptr = pointer(f, a);
                before(f, again, Opcode::Load, V, &[ptr.raw(), 8], 0)
            } else {
                let args = [a, b].map(|w| {
                    lanes
                        .get(&w)
                        .copied()
                        .unwrap_or_else(|| {
                            *splats
                                .entry(w)
                                .or_insert_with(|| before(f, guard, Opcode::VecSplat, V, &[w], 0))
                        })
                        .raw()
                });
                before(f, again, op.op, V, &args, 0)
            };
            lanes.insert(op.result.raw(), v);
        }
        let out = pointer(f, p.dst.raw());
        let (ops_start, ops_len) = f.push_operands(&[out.raw(), lanes[&p.result.raw()].raw(), 8]);
        f.insert_inst_before(
            again,
            Inst {
                op: Opcode::Store,
                flags: InstFlags::NONE,
                aux: 0,
                result: ValueId::INVALID,
                ops_start,
                ops_len,
            },
        );
    }
    let step = before(f, again, Opcode::Add, I, &[initial.raw(), stride.raw()], 0);
    add_edge(f, initial, vector, step);
    let cont = before(
        f,
        again,
        Opcode::ICmp,
        TypeId::I1,
        &[step.raw(), span.raw()],
        ICmpPred::Ult as u16,
    );
    set_cond(f, again, cont);
    add_edge(f, p.iv, vector, next_scalar);
}

pub(super) fn transform(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> bool {
    let Some(plan) = analyze(f, g, lp) else {
        return false;
    };
    emit(f, plan);
    true
}

#[cfg(test)]
#[path = "streams_tests.rs"]
mod tests;
