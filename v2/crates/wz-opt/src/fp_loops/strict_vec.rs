//! Strict floating-point rewrites and two-lane SLP on AArch64.
use super::*;
use crate::analysis::DomTree;
use crate::passes::util::{batch_unlink_insts_clean, value_use_counts};
use wz_ir::{ConstData, FCmpPred};

const F: TypeId = TypeId::F64;
const V: TypeId = TypeId::V128_F64;

fn is_fp_zero_const(f: &Function, v: ValueId, ty: TypeId) -> bool {
    let Some(inst) = def(f, v) else { return false };
    match inst.op {
        Opcode::ConstZero => true,
        Opcode::ConstFloat => match f.aux_consts.get(inst.ops_start as usize) {
            Some(ConstData::Float(bits)) => match ty {
                TypeId::F32 => ((*bits as u32) & 0x7fff_ffff) == 0,
                TypeId::F64 => ((*bits as u64) & 0x7fff_ffff_ffff_ffff) == 0,
                _ => false,
            },
            _ => false,
        },
        _ => false,
    }
}

fn swap_fcmp(pred: FCmpPred) -> FCmpPred {
    match pred {
        FCmpPred::Olt => FCmpPred::Ogt,
        FCmpPred::Ole => FCmpPred::Oge,
        FCmpPred::Ogt => FCmpPred::Olt,
        FCmpPred::Oge => FCmpPred::Ole,
        FCmpPred::Ult => FCmpPred::Ugt,
        FCmpPred::Ule => FCmpPred::Uge,
        FCmpPred::Ugt => FCmpPred::Ult,
        FCmpPred::Uge => FCmpPred::Ule,
        other => other,
    }
}

pub(super) fn is_strict_f64_vec_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::FAdd
            | Opcode::FSub
            | Opcode::FMul
            | Opcode::FDiv
            | Opcode::FNeg
            | Opcode::FAbs
            | Opcode::FSqrt
    )
}

pub(super) fn fp_op_arity(op: Opcode) -> usize {
    if matches!(op, Opcode::FNeg | Opcode::FAbs | Opcode::FSqrt) {
        1
    } else {
        2
    }
}

fn match_abs_select(f: &Function, inst: Inst) -> Option<ValueId> {
    if inst.op != Opcode::Select || inst.flags != InstFlags::NONE {
        return None;
    }
    let ty = f.value_type(inst.result)?;
    if !matches!(ty, TypeId::F32 | TypeId::F64) {
        return None;
    }
    let &[c, t, fv] = f.inst_raw_operands(&inst) else {
        return None;
    };
    let (c, t, fv) = (ValueId::new(c), ValueId::new(t), ValueId::new(fv));
    let is_fneg = |cand: ValueId, x: ValueId| {
        def(f, cand).is_some_and(|n| {
            n.op == Opcode::FNeg
                && n.flags == InstFlags::NONE
                && f.inst_raw_operands(&n) == [x.raw()]
        })
    };
    let (x, neg_on_true) = if is_fneg(t, fv) {
        (fv, true)
    } else if is_fneg(fv, t) {
        (t, false)
    } else {
        return None;
    };
    let cmp = def(f, c)?;
    if cmp.op != Opcode::FCmp || cmp.flags != InstFlags::NONE {
        return None;
    }
    let &[lhs, rhs] = f.inst_raw_operands(&cmp) else {
        return None;
    };
    let (lhs, rhs) = (ValueId::new(lhs), ValueId::new(rhs));
    let pred = FCmpPred::from_u16(cmp.aux)?;
    let norm = if lhs == x && is_fp_zero_const(f, rhs, ty) {
        pred
    } else if rhs == x && is_fp_zero_const(f, lhs, ty) {
        swap_fcmp(pred)
    } else {
        return None;
    };
    let ok = if neg_on_true {
        matches!(
            norm,
            FCmpPred::Olt | FCmpPred::Ole | FCmpPred::Ult | FCmpPred::Ule
        )
    } else {
        matches!(
            norm,
            FCmpPred::Ogt | FCmpPred::Oge | FCmpPred::Ugt | FCmpPred::Uge
        )
    };
    ok.then_some(x)
}

pub(super) fn fold_fcmp_abs(f: &mut Function, blocks: &[BlockId]) -> bool {
    let mut cands = Vec::new();
    for &bb in blocks {
        for id in f.block_insts(bb) {
            let inst = f.insts[id.index()];
            if let Some(x) = match_abs_select(f, inst) {
                cands.push((id, inst.result, x));
            }
        }
    }
    if cands.is_empty() {
        return false;
    }
    let mut states: FxHashMap<ValueId, (bool, bool)> =
        cands.iter().map(|&(_, r, _)| (r, (false, true))).collect();
    // The scalar idiom and FAbs can disagree on the sign of a zero or
    // NaN. One strict add/subtract can only pass that difference on as a
    // zero or NaN sign. Require every consumer to ignore that sign.
    let mut bridges: FxHashMap<ValueId, (bool, bool)> = FxHashMap::default();
    let mut bridge_edges: Vec<(ValueId, ValueId)> = Vec::new();
    for bi in 0..f.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for id in f.block_insts(bb) {
            let inst = f.insts[id.index()];
            let is_fcmp = inst.op == Opcode::FCmp;
            let is_add_sub = matches!(inst.op, Opcode::FAdd | Opcode::FSub)
                && inst.flags == InstFlags::NONE
                && inst.result.is_valid();
            for_each_inst_value_use(f, &inst, |v| {
                if let Some((seen, ok)) = states.get_mut(&v) {
                    *seen = true;
                    if is_add_sub && *ok {
                        bridges.entry(inst.result).or_insert((false, true));
                        bridge_edges.push((v, inst.result));
                    } else {
                        *ok &= is_fcmp;
                    }
                }
            });
        }
    }
    if !bridges.is_empty() {
        for bi in 0..f.blocks.len() {
            let bb = BlockId::from_usize(bi);
            for id in f.block_insts(bb) {
                let inst = f.insts[id.index()];
                let is_fcmp = inst.op == Opcode::FCmp;
                for_each_inst_value_use(f, &inst, |v| {
                    if let Some((seen, ok)) = bridges.get_mut(&v) {
                        *seen = true;
                        *ok &= is_fcmp;
                    }
                });
            }
        }
        for (cand, bridge) in bridge_edges {
            if bridges.get(&bridge) != Some(&(true, true))
                && let Some((_, ok)) = states.get_mut(&cand)
            {
                *ok = false;
            }
        }
    }
    let mut changed = false;
    for (id, res, x) in cands {
        if states.get(&res) == Some(&(true, true)) {
            let (ops_start, ops_len) = f.push_operands(&[x.raw()]);
            let slot = &mut f.insts[id.index()];
            slot.op = Opcode::FAbs;
            slot.flags = InstFlags::NONE;
            slot.aux = 0;
            slot.ops_start = ops_start;
            slot.ops_len = ops_len;
            changed = true;
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// 2. Intra-block strict V128_F64 SLP vectorizer
// ---------------------------------------------------------------------------

struct SlpCtx<'a> {
    f: &'a Function,
    dom: &'a DomTree,
    orig_pos: FxHashMap<ValueId, usize>,
    pre_pos: Option<(BlockId, InstId)>,
    uses: &'a [u32],
}

impl SlpCtx<'_> {
    fn is_preheader_ready(&self, v: ValueId) -> bool {
        let Some((pre, _)) = self.pre_pos else {
            return false;
        };
        if self.orig_pos.contains_key(&v) {
            return false;
        }
        self.f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || (self.f.insts[m.def as usize].op != Opcode::Invoke
                    && self
                        .dom
                        .dominates(self.f.inst_links[m.def as usize].block, pre))
        })
    }

    fn slp_op(&self, v: ValueId) -> Option<Inst> {
        if !self.orig_pos.contains_key(&v) {
            return None;
        }
        let i = def(self.f, v)?;
        (i.flags == InstFlags::NONE
            && self.f.value_type(v) == Some(F)
            && is_strict_f64_vec_op(i.op))
        .then_some(i)
    }
}

struct SlpPack {
    lanes: [ValueId; 2],
    op: Opcode,
    inputs: Vec<[ValueId; 2]>,
}
struct SlpSchedule {
    order: Vec<usize>,
    deadline: Vec<usize>,
    need_extract: Vec<[bool; 2]>,
    need_splat: Vec<[bool; 2]>,
}

fn score_pair_tree(
    ctx: &SlpCtx<'_>,
    a: ValueId,
    b: ValueId,
    depth: u8,
    visited: &mut FxHashSet<(ValueId, ValueId)>,
) -> i32 {
    if depth >= 16 || visited.len() >= 128 || !visited.insert((a, b)) {
        return 0;
    }
    if a == b {
        return if ctx.is_preheader_ready(a) { 10 } else { 8 };
    }
    if ctx.is_preheader_ready(a) && ctx.is_preheader_ready(b) {
        return 2;
    }
    if let (Some(ia), Some(ib)) = (ctx.slp_op(a), ctx.slp_op(b))
        && ia.op == ib.op
    {
        let shared = ctx.uses.get(a.index()).copied().unwrap_or(0) > 1
            || ctx.uses.get(b.index()).copied().unwrap_or(0) > 1;
        let mut s = if matches!(ia.op, Opcode::FDiv | Opcode::FSqrt) {
            8
        } else if shared {
            2
        } else {
            4
        };
        let oa = ctx.f.inst_raw_operands(&ia);
        let ob = ctx.f.inst_raw_operands(&ib);
        for k in 0..fp_op_arity(ia.op) {
            s += score_pair_tree(
                ctx,
                ValueId::new(oa[k]),
                ValueId::new(ob[k]),
                depth + 1,
                visited,
            );
        }
        return s;
    }
    -2
}

fn try_build_seed(
    ctx: &SlpCtx<'_>,
    seed: [ValueId; 2],
    is_reduce_add: bool,
    packs: &[SlpPack],
    owners: &FxHashMap<ValueId, usize>,
    pair_to_pack: &FxHashMap<[ValueId; 2], usize>,
) -> Option<Vec<SlpPack>> {
    let mut local_packs = Vec::new();
    let mut local_owners = FxHashMap::default();
    let mut local_pairs = FxHashMap::default();
    let mut stack = vec![seed];
    while let Some(pair @ [x, y]) = stack.pop() {
        if x == y || pair_to_pack.contains_key(&pair) || local_pairs.contains_key(&pair) {
            continue;
        }
        if owners.contains_key(&x)
            || owners.contains_key(&y)
            || local_owners.contains_key(&x)
            || local_owners.contains_key(&y)
        {
            if pair == seed {
                return None;
            }
            continue;
        }
        let (Some(ix), Some(iy)) = (ctx.slp_op(x), ctx.slp_op(y)) else {
            if pair == seed {
                return None;
            }
            continue;
        };
        if ix.op != iy.op {
            if pair == seed {
                return None;
            }
            continue;
        }
        if packs.len() + local_packs.len() >= 128 {
            return None;
        }
        let ox = ctx.f.inst_raw_operands(&ix);
        let oy = ctx.f.inst_raw_operands(&iy);
        let inputs: Vec<[ValueId; 2]> = (0..fp_op_arity(ix.op))
            .map(|k| [ValueId::new(ox[k]), ValueId::new(oy[k])])
            .collect();
        let idx = packs.len() + local_packs.len();
        local_owners.insert(x, idx);
        local_owners.insert(y, idx);
        local_pairs.insert(pair, idx);
        stack.extend(inputs.iter().copied());
        local_packs.push(SlpPack {
            lanes: pair,
            op: ix.op,
            inputs,
        });
    }
    if local_packs.is_empty() {
        return None;
    }
    let mut saved: i32 = if is_reduce_add { 0 } else { -1 };
    let mut seen_splats = FxHashSet::default();
    let mut seen_gathers = FxHashSet::default();
    for p in &local_packs {
        saved += if matches!(p.op, Opcode::FDiv | Opcode::FSqrt) {
            4
        } else {
            1
        };
        for &pair @ [a, b] in &p.inputs {
            if a == b {
                if !ctx.is_preheader_ready(a) && seen_splats.insert(a) {
                    saved -= 1;
                }
            } else if !pair_to_pack.contains_key(&pair)
                && !local_pairs.contains_key(&pair)
                && !(ctx.is_preheader_ready(a) && ctx.is_preheader_ready(b))
                && seen_gathers.insert(pair)
            {
                saved -= 2;
            }
        }
    }
    (saved >= 2).then_some(local_packs)
}

fn for_each_pack_input_dep(
    pair: [ValueId; 2],
    owners: &FxHashMap<ValueId, usize>,
    pair_to_pack: &FxHashMap<[ValueId; 2], usize>,
    mut on_pack: impl FnMut(usize),
    mut on_scalar: impl FnMut(ValueId),
) {
    let [a, b] = pair;
    if a == b {
        if let Some(&q) = owners.get(&a) {
            on_pack(q);
        } else {
            on_scalar(a);
        }
    } else if let Some(&q) = pair_to_pack.get(&pair) {
        on_pack(q);
    } else {
        for v in [a, b] {
            if let Some(&q) = owners.get(&v) {
                on_pack(q);
            } else {
                on_scalar(v);
            }
        }
    }
}

fn schedule_packs(
    ctx: &SlpCtx<'_>,
    ids: &[InstId],
    first_non_phi_idx: usize,
    packs: &[SlpPack],
    owners: &FxHashMap<ValueId, usize>,
    pair_to_pack: &FxHashMap<[ValueId; 2], usize>,
    reduce_adds: &[(InstId, [ValueId; 2])],
) -> Option<SlpSchedule> {
    let n = packs.len();
    let mut deps: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut rdeps: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_deg = vec![0usize; n];
    let mut self_cycle = false;
    for (p, pack) in packs.iter().enumerate() {
        for &pair in &pack.inputs {
            for_each_pack_input_dep(
                pair,
                owners,
                pair_to_pack,
                |q| {
                    if q == p {
                        self_cycle = true;
                    } else if !deps[p].contains(&q) {
                        deps[p].push(q);
                        rdeps[q].push(p);
                        in_deg[p] += 1;
                    }
                },
                |_| {},
            );
        }
    }
    if self_cycle {
        return None;
    }
    let mut queue: Vec<usize> = (0..n).filter(|&p| in_deg[p] == 0).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(u) = queue.pop() {
        order.push(u);
        for &v in &rdeps[u] {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                queue.push(v);
            }
        }
    }
    if order.len() != n {
        return None;
    }
    let mut ready = vec![first_non_phi_idx; n];
    for &p in &order {
        let mut r = deps[p]
            .iter()
            .map(|&q| ready[q])
            .max()
            .unwrap_or(first_non_phi_idx);
        for &pair in &packs[p].inputs {
            for_each_pack_input_dep(
                pair,
                owners,
                pair_to_pack,
                |_| {},
                |v| {
                    if let Some(&idx) = ctx.orig_pos.get(&v)
                        && ctx.f.insts[ids[idx].index()].op != Opcode::Phi
                    {
                        r = r.max(idx + 1);
                    }
                },
            );
        }
        ready[p] = r;
    }
    let mut packed_ids = FxHashSet::default();
    for pack in packs {
        for v in pack.lanes {
            packed_ids.insert(InstId::new(ctx.f.values[v.index()].def));
        }
    }
    let reduce_ids: FxHashSet<InstId> = reduce_adds.iter().map(|&(id, _)| id).collect();
    let mut deadline = vec![ids.len() - 1; n];
    let mut need_extract = vec![[false; 2]; n];
    let mut need_splat = vec![[false; 2]; n];
    let mut in_bb_uses: FxHashMap<ValueId, u32> = FxHashMap::default();
    for (idx, &id) in ids.iter().enumerate() {
        let inst = ctx.f.insts[id.index()];
        for_each_inst_value_use(ctx.f, &inst, |v| *in_bb_uses.entry(v).or_insert(0) += 1);
        if packed_ids.contains(&id) {
            continue;
        }
        if reduce_ids.contains(&id) {
            let ops = ctx.f.inst_raw_operands(&inst);
            if let Some(&q) = pair_to_pack.get(&[ValueId::new(ops[0]), ValueId::new(ops[1])]) {
                deadline[q] = deadline[q].min(idx);
            }
            continue;
        }
        let is_phi = inst.op == Opcode::Phi;
        for_each_inst_value_use(ctx.f, &inst, |v| {
            if let Some(&q) = owners.get(&v) {
                need_extract[q][usize::from(packs[q].lanes[1] == v)] = true;
                if !is_phi {
                    deadline[q] = deadline[q].min(idx);
                }
            }
        });
    }
    for pack in packs {
        for &pair @ [a, b] in &pack.inputs {
            if a == b {
                if let Some(&q) = owners.get(&a) {
                    let lane = usize::from(packs[q].lanes[1] == a);
                    need_extract[q][lane] = true;
                    need_splat[q][lane] = true;
                }
            } else if !pair_to_pack.contains_key(&pair) {
                for v in [a, b] {
                    if let Some(&q) = owners.get(&v) {
                        need_extract[q][usize::from(packs[q].lanes[1] == v)] = true;
                    }
                }
            }
        }
    }
    for (q, pack) in packs.iter().enumerate() {
        for (lane, &v) in pack.lanes.iter().enumerate() {
            if ctx.uses.get(v.index()).copied().unwrap_or(0)
                > in_bb_uses.get(&v).copied().unwrap_or(0)
            {
                need_extract[q][lane] = true;
            }
        }
    }
    for &p in order.iter().rev() {
        for &q in &deps[p] {
            deadline[q] = deadline[q].min(deadline[p]);
        }
    }
    if (0..n).any(|p| ready[p] > deadline[p]) {
        return None;
    }
    Some(SlpSchedule {
        order,
        deadline,
        need_extract,
        need_splat,
    })
}

// A poison scalar in a gather could contaminate a defined sibling lane.
// Follow the scalar recurrences, including their incoming phi edges, before
// materializing a vector. Stop at values defined by the calling convention,
// concrete constants and completed loads.
fn concrete_lanes(f: &Function, mut work: Vec<ValueId>) -> bool {
    let mut seen = FxHashSet::default();
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if seen.len() > 1024 {
            return false;
        }
        // A wrapping integer induction starting at a concrete constant is
        // defined on every trip. Follow its inputs with the same cycle guard.
        if matches!(f.value_type(v), Some(TypeId::I64 | TypeId::I32)) {
            let Some(i) = def(f, v) else { return false };
            if i.flags != InstFlags::NONE {
                return false;
            }
            match i.op {
                Opcode::ConstInt | Opcode::ConstZero => {}
                Opcode::Phi | Opcode::Add | Opcode::Sub => {
                    for_each_inst_value_use(f, &i, |x| work.push(x))
                }
                _ => return false,
            }
            continue;
        }
        if f.value_type(v) != Some(F) {
            return false;
        }
        if f.value_meta(v)
            .is_some_and(|m| m.flags.contains(ValueFlags::IS_PARAM))
        {
            continue;
        }
        let Some(i) = def(f, v) else {
            return false;
        };
        match i.op {
            Opcode::ConstZero | Opcode::ConstFloat => (),
            Opcode::Load if !i.flags.contains(InstFlags::VOLATILE) => (),
            Opcode::SIToFP | Opcode::UIToFP if i.flags == InstFlags::NONE => {
                let &[arg] = f.inst_raw_operands(&i) else {
                    return false;
                };
                let arg = ValueId::new(arg);
                if crate::passes::util::const_int_of(f, arg).is_none() {
                    work.push(arg);
                }
            }
            op if (op == Opcode::Phi || is_strict_f64_vec_op(op)) && i.flags == InstFlags::NONE => {
                for_each_inst_value_use(f, &i, |u| work.push(u));
            }
            _ => return false,
        }
    }
    true
}

pub(super) fn slp_block(
    f: &mut Function,
    dom: &DomTree,
    lp: &LoopInfo,
    counts: &mut Option<Vec<u32>>,
) -> bool {
    if lp.blocks.len() != 1 {
        return false;
    }
    let bb = lp.header;
    let ids: Vec<InstId> = f.block_insts(bb).take(1025).collect();
    if !(8..=1024).contains(&ids.len()) {
        return false;
    }
    let fp_count = ids
        .iter()
        .filter(|&&id| {
            let i = f.insts[id.index()];
            i.flags == InstFlags::NONE
                && f.value_type(i.result) == Some(F)
                && matches!(
                    i.op,
                    Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv
                )
        })
        .count();
    if fp_count < 20
        || ids.iter().any(|id| {
            let i = f.insts[id.index()];
            i.flags.contains(InstFlags::VOLATILE)
                || matches!(
                    i.op,
                    Opcode::Call | Opcode::IndirectCall | Opcode::Invoke | Opcode::Trap
                )
        })
    {
        return false;
    }
    let Some(first_non_phi_idx) = ids
        .iter()
        .position(|&id| f.insts[id.index()].op != Opcode::Phi)
    else {
        return false;
    };
    if first_non_phi_idx + 1 >= ids.len() {
        return false;
    }
    let mut orig_pos = FxHashMap::default();
    let mut is_phi_in_bb = FxHashSet::default();
    for (idx, &id) in ids.iter().enumerate() {
        let i = f.insts[id.index()];
        if i.result.is_valid() {
            orig_pos.insert(i.result, idx);
            if i.op == Opcode::Phi {
                is_phi_in_bb.insert(i.result);
            }
        }
    }
    let pre_pos = lp.preheader.and_then(|pre| {
        if !dom.dominates(pre, bb) || f.blocks[pre.index()].region.is_valid() {
            return None;
        }
        let last = f.blocks[pre.index()].last_inst;
        (last.is_valid() && matches!(f.insts[last.index()].op, Opcode::Jump | Opcode::Branch))
            .then_some((pre, last))
    });
    let ctx = SlpCtx {
        f,
        dom,
        orig_pos: orig_pos.clone(),
        pre_pos,
        uses: counts.get_or_insert_with(|| value_use_counts(f)),
    };
    let mut seeds: Vec<([ValueId; 2], Option<InstId>)> = Vec::new();
    for &id in &ids {
        let i = ctx.f.insts[id.index()];
        if i.op == Opcode::FAdd
            && i.flags == InstFlags::NONE
            && ctx.f.value_type(i.result) == Some(F)
        {
            let &[a, b] = ctx.f.inst_raw_operands(&i) else {
                continue;
            };
            let (a, b) = (ValueId::new(a), ValueId::new(b));
            if a != b
                && let (Some(ia), Some(ib)) = (ctx.slp_op(a), ctx.slp_op(b))
                && ia.op == ib.op
            {
                seeds.push(([a, b], Some(id)));
            }
        }
    }
    let mut store_roots = Vec::new();
    let mut seen_roots = FxHashSet::default();
    for &id in &ids {
        let i = ctx.f.insts[id.index()];
        if i.op == Opcode::Store && i.flags == InstFlags::NONE {
            let &[_, val, 8] = ctx.f.inst_raw_operands(&i) else {
                continue;
            };
            let v = ValueId::new(val);
            if ctx.slp_op(v).is_some() && seen_roots.insert(v) && store_roots.len() < 32 {
                store_roots.push(v);
            }
        }
    }
    // Independently updated state can feed the next trip without ever
    // passing through memory. Consider its backedge values alongside stores.
    for &id in &ids[..first_non_phi_idx] {
        let phi = ctx.f.insts[id.index()];
        if store_roots.len() < 32
            && ctx.f.value_type(phi.result) == Some(F)
            && let Some(v) = incoming(ctx.f, phi, bb)
            && ctx.slp_op(v).is_some()
            && seen_roots.insert(v)
        {
            store_roots.push(v);
        }
    }
    let mut scored = Vec::new();
    let mut visited = FxHashSet::default();
    for (p, &ra) in store_roots.iter().enumerate() {
        for (q, &rb) in store_roots.iter().enumerate().skip(p + 1) {
            visited.clear();
            let s = score_pair_tree(&ctx, ra, rb, 0, &mut visited);
            if s >= 4 {
                scored.push((s, p, q));
            }
        }
    }
    scored.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut matched_roots = FxHashSet::default();
    for (_, p, q) in scored {
        let (a, b) = (store_roots[p], store_roots[q]);
        if !matched_roots.contains(&a) && !matched_roots.contains(&b) {
            matched_roots.insert(a);
            matched_roots.insert(b);
            seeds.push(([a, b], None));
        }
    }
    let mut packs = Vec::new();
    let mut owners = FxHashMap::default();
    let mut pair_to_pack = FxHashMap::default();
    let mut reduce_adds: Vec<(InstId, [ValueId; 2])> = Vec::new();
    let mut best_sched: Option<SlpSchedule> = None;
    for (seed, red_id) in seeds.into_iter().take(64) {
        let Some(new_packs) =
            try_build_seed(&ctx, seed, red_id.is_some(), &packs, &owners, &pair_to_pack)
        else {
            continue;
        };
        let old_len = packs.len();
        let old_reds = reduce_adds.len();
        for p in new_packs {
            let idx = packs.len();
            owners.insert(p.lanes[0], idx);
            owners.insert(p.lanes[1], idx);
            pair_to_pack.insert(p.lanes, idx);
            packs.push(p);
        }
        if let Some(id) = red_id {
            reduce_adds.push((id, seed));
        }
        let filtered: Vec<_> = reduce_adds
            .iter()
            .copied()
            .filter(|&(id, pair)| {
                !owners.contains_key(&ctx.f.insts[id.index()].result)
                    && pair_to_pack.contains_key(&pair)
            })
            .collect();
        if let Some(sched) = schedule_packs(
            &ctx,
            &ids,
            first_non_phi_idx,
            &packs,
            &owners,
            &pair_to_pack,
            &filtered,
        ) {
            reduce_adds = filtered;
            best_sched = Some(sched);
        } else {
            for p in packs.drain(old_len..) {
                owners.remove(&p.lanes[0]);
                owners.remove(&p.lanes[1]);
                pair_to_pack.remove(&p.lanes);
            }
            reduce_adds.truncate(old_reds);
        }
    }
    let Some(sched) = best_sched else {
        return false;
    };
    if !concrete_lanes(
        f,
        packs
            .iter()
            .flat_map(|p| p.inputs.iter().flatten().copied())
            .collect(),
    ) {
        return false;
    }
    let mut pre_ready = FxHashSet::default();
    for p in &packs {
        for &[a, b] in &p.inputs {
            if ctx.is_preheader_ready(a) {
                pre_ready.insert(a);
            }
            if ctx.is_preheader_ready(b) {
                pre_ready.insert(b);
            }
        }
    }
    drop(ctx);
    let mut pre_splats = FxHashMap::default();
    let mut pre_gathers = FxHashMap::default();
    let mut top_splats = FxHashMap::default();
    let mut scalar_splats = FxHashMap::default();
    let mut pack_splats = FxHashMap::default();
    let mut extracted = FxHashMap::default();
    let mut replacements = FxHashMap::default();
    let mut dead = Vec::new();
    let mut vec_vals = vec![ValueId::INVALID; packs.len()];
    for &p in &sched.order {
        let anchor = ids[sched.deadline[p]];
        let mut args = Vec::with_capacity(packs[p].inputs.len());
        for &pair @ [a, b] in &packs[p].inputs {
            let v = if a == b {
                if let Some(&sv) = pack_splats.get(&a) {
                    sv
                } else if let Some((_, pre_term)) = pre_pos
                    && pre_ready.contains(&a)
                {
                    *pre_splats
                        .entry(a)
                        .or_insert_with(|| before(f, pre_term, Opcode::VecSplat, V, &[a.raw()], 0))
                } else if let Some(&idx) = orig_pos.get(&a) {
                    if is_phi_in_bb.contains(&a) {
                        *top_splats.entry(a).or_insert_with(|| {
                            before(
                                f,
                                ids[first_non_phi_idx],
                                Opcode::VecSplat,
                                V,
                                &[a.raw()],
                                0,
                            )
                        })
                    } else {
                        *scalar_splats.entry(a).or_insert_with(|| {
                            before(f, ids[idx + 1], Opcode::VecSplat, V, &[a.raw()], 0)
                        })
                    }
                } else {
                    *top_splats.entry(a).or_insert_with(|| {
                        before(
                            f,
                            ids[first_non_phi_idx],
                            Opcode::VecSplat,
                            V,
                            &[a.raw()],
                            0,
                        )
                    })
                }
            } else if let Some(&q) = pair_to_pack.get(&pair) {
                vec_vals[q]
            } else if let Some((_, pre_term)) = pre_pos
                && pre_ready.contains(&a)
                && pre_ready.contains(&b)
            {
                *pre_gathers.entry(pair).or_insert_with(|| {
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
            } else {
                let sa = extracted.get(&a).copied().unwrap_or(a);
                let sb = extracted.get(&b).copied().unwrap_or(b);
                let lo = before(f, anchor, Opcode::VecSplat, V, &[sa.raw()], 0);
                before(
                    f,
                    anchor,
                    Opcode::VecInsertLane,
                    V,
                    &[lo.raw(), sb.raw()],
                    1,
                )
            };
            args.push(v.raw());
        }
        let vec_res = before(f, anchor, packs[p].op, V, &args, 0);
        vec_vals[p] = vec_res;
        for (lane, &orig_v) in packs[p].lanes.iter().enumerate() {
            dead.push(InstId::new(f.values[orig_v.index()].def));
            if sched.need_extract[p][lane] {
                let ext = before(
                    f,
                    anchor,
                    Opcode::VecExtractLane,
                    F,
                    &[vec_res.raw()],
                    lane as u16,
                );
                extracted.insert(orig_v, ext);
                replacements.insert(orig_v, ext);
                if sched.need_splat[p][lane] {
                    let sp = before(f, anchor, Opcode::VecSplat, V, &[ext.raw()], 0);
                    pack_splats.insert(orig_v, sp);
                }
            }
        }
    }
    for (add_id, pair) in reduce_adds {
        let q = pair_to_pack[&pair];
        let sum = before(f, add_id, Opcode::VecReduceAdd, F, &[vec_vals[q].raw()], 0);
        replacements.insert(f.insts[add_id.index()].result, sum);
        dead.push(add_id);
    }
    batch_replace_uses(f, &replacements);
    batch_unlink_insts_clean(f, &dead);
    true
}

// Factor a comparison and its select out of a diamond that chooses the
// sign of a value. Keep an explicit select for the sign, so -0 and NaN
// payloads are preserved even if the chosen value escapes as raw bits.
pub(super) fn factor_sign(
    f: &mut Function,
    g: &crate::analysis::CfgInfo,
    bb: BlockId,
) -> Option<()> {
    use Opcode::*;
    let end = f.blocks[bb.index()].last_inst;
    let br = f.insts[end.index()];
    let &[c, t, e] = f.inst_raw_operands(&br) else {
        return None;
    };
    let (t, e) = (BlockId::new(t), BlockId::new(e));
    if br.op != Branch
        || t == e
        || f.blocks[bb.index()].region.is_valid()
        || [t, e].into_iter().any(|a| {
            a == bb
                || a.index() == 0
                || g.preds(a) != [bb]
                || f.blocks[a.index()].region.is_valid()
                || f.blocks[a.index()].cold
        })
    {
        return None;
    }
    let arm = |a| {
        f.block_insts(a)
            .take(5)
            .map(|id| f.insts[id.index()])
            .collect::<Vec<_>>()
    };
    let (yes, no) = (arm(t), arm(e));
    let (neg, cmp, sel, jmp, other, alt, j, flip) = match (&yes[..], &no[..]) {
        ([n, x, y, z], [a, b, d]) => (n, x, y, z, a, b, d, false),
        ([a, b, d], [n, x, y, z]) => (n, x, y, z, a, b, d, true),
        _ => return None,
    };
    if [neg.op, cmp.op, sel.op, jmp.op, other.op, alt.op, j.op]
        != [FNeg, FCmp, Select, Jump, FCmp, Select, Jump]
        || yes.iter().chain(&no).any(|i| i.flags != InstFlags::NONE)
        || cmp.aux != other.aux
        || f.inst_raw_operands(jmp) != f.inst_raw_operands(j)
    {
        return None;
    }
    let join = BlockId::new(f.inst_raw_operands(jmp)[0]);
    if join == bb || g.preds(join).len() != 2 || f.blocks[join.index()].region.is_valid() {
        return None;
    }
    let &[x] = f.inst_raw_operands(neg) else {
        return None;
    };
    let &[v, limit] = f.inst_raw_operands(cmp) else {
        return None;
    };
    let &[cond, a, b] = f.inst_raw_operands(sel) else {
        return None;
    };
    if v != neg.result.raw()
        || cond != cmp.result.raw()
        || f.inst_raw_operands(other) != [x, limit]
        || f.inst_raw_operands(alt) != [other.result.raw(), a, b]
        || f.value_type(neg.result)? != F
        || f.value_type(sel.result)? != F
    {
        return None;
    }
    let mut phis = Vec::new();
    for id in f.block_insts(join) {
        let phi = f.insts[id.index()];
        if phi.op != Phi {
            break;
        }
        let mut pair = [incoming(f, phi, t)?, incoming(f, phi, e)?];
        if flip {
            pair.reverse();
        }
        if phi.ops_len != 4 || phi.flags != InstFlags::NONE || phis.len() >= 2 {
            return None;
        }
        let is_input = pair == [neg.result, ValueId::new(x)];
        if !is_input && pair != [sel.result, alt.result] {
            return None;
        }
        phis.push((id, is_input));
    }
    if phis.is_empty() {
        return None;
    }
    let n = before(f, end, FNeg, F, &[x], 0);
    let args = if flip {
        [c, x, n.raw()]
    } else {
        [c, n.raw(), x]
    };
    let signed = before(f, end, Select, F, &args, 0);
    let test = before(f, end, FCmp, TypeId::I1, &[signed.raw(), limit], cmp.aux);
    let rate = before(f, end, Select, F, &[test.raw(), a, b], 0);
    // Leave the CFG intact until cleanup removes the now redundant arms.
    for (id, input) in phis {
        let r = if input { signed } else { rate };
        let ops = f.push_operands(&[t.raw(), r.raw(), e.raw(), r.raw()]);
        let phi = &mut f.insts[id.index()];
        (phi.ops_start, phi.ops_len) = ops;
    }
    Some(())
}

// Keep the previous sample as a vector when each extracted lane is
// carried into the next iteration to compute a squared difference.
// Only pack the independent subtractions and products. Scalar additions
// still consume the results in exactly the original order.
pub(super) fn squared_deltas(
    f: &mut Function,
    lp: &LoopInfo,
    counts: &mut Option<Vec<u32>>,
) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    let pre = lp.preheader?;
    let start = f.blocks[pre.index()].last_inst;
    if lp.blocks.len() != 1
        || lp.latches.as_slice() != [h]
        || f.insts[start.index()].op != Jump
        || [pre, h]
            .iter()
            .any(|bb| f.blocks[bb.index()].region.is_valid())
    {
        return None;
    }
    let mut lanes = [None, None];
    let mut sample = None;
    for id in f.block_insts(h) {
        let sq = f.insts[id.index()];
        if sq.op != FMul || sq.flags != InstFlags::NONE || f.value_type(sq.result)? != F {
            continue;
        }
        let &[x, y] = f.inst_raw_operands(&sq) else {
            return None;
        };
        if x != y {
            continue;
        }
        let diff = ValueId::new(x);
        let Some((cur, prev)) = binary_args(f, diff, FSub) else {
            continue;
        };
        let Some(ex) = def(f, cur) else { continue };
        let Some(phi) = def(f, prev) else { continue };
        if ex.op != VecExtractLane
            || ex.flags != InstFlags::NONE
            || ex.aux > 1
            || phi.op != Phi
            || phi.ops_len != 4
            || phi.flags != InstFlags::NONE
            || incoming(f, phi, h) != Some(cur)
            || [diff, cur, prev]
                .iter()
                .any(|v| f.inst_links[f.values[v.index()].def as usize].block != h)
        {
            continue;
        }
        let &[source] = f.inst_raw_operands(&ex) else {
            return None;
        };
        let vec = ValueId::new(source);
        if f.value_type(vec)? != V || sample.is_some_and(|old| old != vec) {
            continue;
        }
        let uses = counts.get_or_insert_with(|| value_use_counts(f));
        if uses[diff.index()] != 2 || uses[cur.index()] != 2 || uses[prev.index()] != 1 {
            continue;
        }
        sample = Some(vec);
        lanes[ex.aux as usize] = Some((id, incoming(f, phi, pre)?));
        if lanes.iter().all(Option::is_some) {
            break;
        }
    }
    let [(first, x), (second, y)] = [lanes[0]?, lanes[1]?];
    let pos = f.block_insts(h).find(|id| *id == first || *id == second)?;
    let vec = sample?;
    let lo = before(f, start, VecSplat, V, &[x.raw()], 0);
    let init = before(f, start, VecInsertLane, V, &[lo.raw(), y.raw()], 1);
    let prev = before(
        f,
        f.blocks[h.index()].first_inst,
        Phi,
        V,
        &[pre.raw(), init.raw(), h.raw(), vec.raw()],
        0,
    );
    let delta = before(f, pos, FSub, V, &[vec.raw(), prev.raw()], 0);
    let square = before(f, pos, FMul, V, &[delta.raw(), delta.raw()], 0);
    for (lane, id) in [first, second].into_iter().enumerate() {
        let args = f.push_operands(&[square.raw()]);
        let i = &mut f.insts[id.index()];
        i.op = VecExtractLane;
        i.aux = lane as u16;
        (i.ops_start, i.ops_len) = args;
    }
    Some(())
}
