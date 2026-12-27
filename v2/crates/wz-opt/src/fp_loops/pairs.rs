//! Loop-carried SLP. Seed pairs from adjacent squares in sums of squares,
//! then walk their dependencies through the loop phis. Only lower two-lane
//! reductions, preserving rounding and the order of each addition.
use super::*;
use crate::passes::util::batch_unlink_insts_clean;

type Pair = [ValueId; 2];
const VEC: TypeId = TypeId::V128_F64;

fn operands(f: &Function, i: Inst) -> Pair {
    let a = f.inst_raw_operands(&i);
    [ValueId::new(a[0]), ValueId::new(a[1])]
}

fn square(f: &Function, v: ValueId) -> bool {
    def(f, v).is_some_and(|i| {
        i.op == Opcode::FMul && {
            let [x, y] = operands(f, i);
            x == y
        }
    })
}

struct Pack {
    lanes: Pair,
    inputs: [Pair; 2],
    op: Opcode,
    pos: usize,
}

fn plan(f: &Function, bb: BlockId, pre: BlockId, ids: &[InstId]) -> Option<Vec<Pack>> {
    let mut pos = FxHashMap::default();
    let mut stack = Vec::new();
    for (index, &id) in ids.iter().enumerate() {
        let i = f.insts[id.index()];
        if f.value_type(i.result) != Some(TypeId::F64) {
            continue;
        }
        pos.insert(i.result, index);
        if i.op == Opcode::FAdd {
            let pair = operands(f, i);
            if pair.iter().all(|&v| square(f, v)) {
                stack.push(pair);
            }
        }
    }
    if stack.len() < 3 {
        return None;
    }
    let mut packs = Vec::new();
    let mut owners = FxHashMap::default();
    while let Some(lanes @ [x, y]) = stack.pop() {
        if x == y || owners.get(&x) == Some(&lanes) {
            continue;
        }
        if owners.insert(x, lanes).is_some() || owners.insert(y, lanes).is_some() {
            return None;
        }
        let a = def(f, x)?;
        let b = def(f, y)?;
        if a.op != b.op || a.flags != InstFlags::NONE || b.flags != InstFlags::NONE {
            return None;
        }
        let inputs = match a.op {
            Opcode::Phi => {
                let init = [incoming(f, a, pre)?, incoming(f, b, pre)?];
                let back = [incoming(f, a, bb)?, incoming(f, b, bb)?];
                if back[0] == back[1] {
                    return None;
                }
                stack.push(back);
                [init, back]
            }
            Opcode::FMul | Opcode::FSub | Opcode::FAdd => {
                let [l, r] = operands(f, a);
                let [s, t] = operands(f, b);
                stack.extend([[l, s], [r, t]]);
                [[l, s], [r, t]]
            }
            _ => return None,
        };
        packs.push(Pack {
            lanes,
            inputs,
            op: a.op,
            pos: (*pos.get(&x)?).max(*pos.get(&y)?),
        });
    }
    if packs.len() < 20 || packs.iter().filter(|p| p.op == Opcode::Phi).count() < 4 {
        return None;
    }
    // Emit at the later member of each pair. Bail out on an intervening
    // use, including dependent pairs that would require rescheduling.
    for (k, &id) in ids.iter().enumerate() {
        let i = f.insts[id.index()];
        if i.op == Opcode::Phi {
            continue;
        }
        let use_pos = owners.get(&i.result).map_or(k, |[a, b]| pos[a].max(pos[b]));
        let mut early = false;
        for_each_inst_value_use(f, &i, |v| {
            if let Some([a, b]) = owners.get(&v) {
                early |= pos[a].max(pos[b]) >= use_pos;
            }
        });
        if early {
            return None;
        }
    }
    packs.sort_unstable_by_key(|p| p.pos);
    Some(packs)
}

pub(super) fn try_pack(f: &mut Function, lp: &LoopInfo, preds: &[BlockId]) -> bool {
    let bb = lp.header;
    if preds.len() != 2 || !preds.contains(&bb) {
        return false;
    }
    let pre = *preds.iter().find(|&&b| b != bb).unwrap();
    let last = f.blocks[pre.index()].last_inst;
    if !matches!(f.insts[last.index()].op, Opcode::Jump | Opcode::Branch) {
        return false;
    }
    let Some(first) = first_non_phi_inst(f, bb) else {
        return false;
    };
    if f.block_insts(bb)
        .take_while(|id| f.insts[id.index()].op == Opcode::Phi)
        .filter(|id| f.value_type(f.insts[id.index()].result) == Some(TypeId::F64))
        .take(8)
        .count()
        < 8
    {
        return false;
    }
    let ids: Vec<_> = f.block_insts(bb).take(1025).collect();
    if ids.len() > 1024 {
        return false;
    }
    let Some(packs) = plan(f, bb, pre, &ids) else {
        return false;
    };
    let mut vectors = FxHashMap::default();
    let mut splats = FxHashMap::default();
    let mut replacements = FxHashMap::default();
    let mut dead = Vec::new();
    let mut edges = Vec::new();
    // Scalar replacement can expose several names for one recurrence.
    // Share its vector phi when both initial and backedge operands match.
    let mut header = FxHashMap::default();
    let mut phi_at = first;
    for p in packs {
        let at = ids[p.pos];
        let (result, extract_at) = if p.op == Opcode::Phi {
            let phi = *header.entry(p.inputs).or_insert_with(|| {
                let [x, y] = p.inputs[0];
                let init = before(f, last, Opcode::VecSplat, VEC, &[x.raw()], 0);
                let init = if x != y {
                    before(
                        f,
                        last,
                        Opcode::VecInsertLane,
                        VEC,
                        &[init.raw(), y.raw()],
                        1,
                    )
                } else {
                    init
                };
                let phi = before(f, phi_at, Opcode::Phi, VEC, &[pre.raw(), init.raw()], 0);
                edges.push((phi, p.inputs[1]));
                phi
            });
            (phi, first)
        } else {
            let args = p.inputs.map(|pair| {
                let [x, y] = pair;
                if x == y {
                    *splats
                        .entry(x)
                        .or_insert_with(|| before(f, at, Opcode::VecSplat, VEC, &[x.raw()], 0))
                } else {
                    vectors[&pair]
                }
            });
            (before(f, at, p.op, VEC, &args.map(ValueId::raw), 0), at)
        };
        vectors.insert(p.lanes, result);
        for (lane, v) in p.lanes.into_iter().enumerate() {
            let scalar = before(
                f,
                extract_at,
                Opcode::VecExtractLane,
                TypeId::F64,
                &[result.raw()],
                lane as u16,
            );
            if phi_at == first && p.op == Opcode::Phi {
                phi_at = InstId::new(f.values[scalar.index()].def);
            }
            replacements.insert(v, scalar);
            dead.push(InstId::new(f.values[v.index()].def));
        }
    }
    let mut scalar_phis = FxHashMap::default();
    for &id in ids.iter().take_while(|&&id| id != first) {
        let i = f.insts[id.index()];
        if i.flags == InstFlags::NONE
            && f.value_type(i.result) == Some(TypeId::F64)
            && !replacements.contains_key(&i.result)
            && let (Some(init), Some(back)) = (incoming(f, i, pre), incoming(f, i, bb))
            && let Some(prior) = scalar_phis.insert((init, back), i.result)
        {
            replacements.insert(i.result, prior);
            dead.push(id);
        }
    }
    // An exact two-lane reduction is one ordered add. Wider reductions
    // would need a reassociation proof.
    for id in ids {
        let i = f.insts[id.index()];
        if i.op == Opcode::FAdd
            && i.flags == InstFlags::NONE
            && !replacements.contains_key(&i.result)
            && let Some(v) = vectors.get(&operands(f, i))
        {
            let sum = before(f, id, Opcode::VecReduceAdd, TypeId::F64, &[v.raw()], 0);
            replacements.insert(i.result, sum);
            dead.push(id);
        }
    }
    for (phi, back) in edges {
        add_edge(f, phi, bb, vectors[&back]);
    }
    if let [exit] = lp.exit_blocks[..] {
        sink_exit_pairs(f, bb, pre, exit, &vectors, &mut replacements, &mut dead);
    }
    batch_replace_uses(f, &replacements);
    batch_unlink_insts_clean(f, &dead);
    true
}

// A rotated loop can have a parallel set of scalar exit phis, merging
// initial values (zero iterations) with final updates. Extract once in
// the exit block instead of keeping both lanes live across the backedge.
fn sink_exit_pairs(
    f: &mut Function,
    bb: BlockId,
    pre: BlockId,
    exit: BlockId,
    vectors: &FxHashMap<Pair, ValueId>,
    replacements: &mut FxHashMap<ValueId, ValueId>,
    dead: &mut Vec<InstId>,
) {
    let Some(at) = first_non_phi_inst(f, exit) else {
        return;
    };
    let mut phi_at = at;
    let mut outputs = FxHashMap::default();
    let mut order = Vec::new();
    for id in f
        .block_insts(exit)
        .take_while(|i| f.insts[i.index()].op == Opcode::Phi)
    {
        let i = f.insts[id.index()];
        if i.ops_len == 4
            && f.value_type(i.result) == Some(TypeId::F64)
            && let (Some(start), Some(last)) = (incoming(f, i, pre), incoming(f, i, bb))
        {
            outputs.insert(last, (start, i.result, id));
            order.push(last);
        }
    }
    let mut by_first = FxHashMap::default();
    for (&[x, y], &v) in vectors {
        by_first.insert(x, (y, v));
    }
    for x in order {
        let Some(&(y, v)) = by_first.get(&x) else {
            continue;
        };
        let Some(&(b, out_b, id_b)) = outputs.get(&y) else {
            continue;
        };
        let (a, out_a, id_a) = outputs[&x];
        let last = f.blocks[pre.index()].last_inst;
        let init = before(f, last, Opcode::VecSplat, VEC, &[a.raw()], 0);
        let init = before(
            f,
            last,
            Opcode::VecInsertLane,
            VEC,
            &[init.raw(), b.raw()],
            1,
        );

        let merged = before(
            f,
            phi_at,
            Opcode::Phi,
            VEC,
            &[pre.raw(), init.raw(), bb.raw(), v.raw()],
            0,
        );
        for (lane, out) in [out_a, out_b].into_iter().enumerate() {
            let extracted = before(
                f,
                at,
                Opcode::VecExtractLane,
                TypeId::F64,
                &[merged.raw()],
                lane as u16,
            );
            if phi_at == at {
                phi_at = InstId::new(f.values[extracted.index()].def);
            }
            replacements.insert(out, extracted);
        }
        dead.extend([id_a, id_b]);
    }
}
