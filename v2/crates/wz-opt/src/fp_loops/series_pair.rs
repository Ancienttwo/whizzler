//! Pack independent strict series in pairs. The integer induction and
//! the computation of both denominators are left for ordinary CSE.
use super::*;
use crate::passes::util::value_use_counts;
const F: TypeId = TypeId::F64;
const V: TypeId = TypeId::V128_F64;

pub(super) struct Lane {
    init: ValueId,
    scale: ValueId,
    denom: ValueId,
    total: ValueId,
    remove: [InstId; 5],
}

fn lane(f: &Function, s: &Series, uses: &[u32]) -> Option<Lane> {
    use Opcode::*;
    let mut states = f
        .block_insts(s.head)
        .take_while(|id| f.insts[id.index()].op == Phi)
        .filter(|&id| id != s.phi);
    let (mut ti, mut si) = (states.next()?, states.next()?);
    if states.next().is_some() {
        return None;
    }
    let back = |id: InstId| incoming(f, f.insts[id.index()], s.head);
    if def(f, back(ti)?)?.op == FAdd {
        std::mem::swap(&mut ti, &mut si)
    }
    let (t, u) = (f.insts[ti.index()], f.insts[si.index()]);
    let start = incoming(f, t, s.pre)?;
    if incoming(f, u, s.pre)? != start {
        return None;
    }
    let term = back(ti)?;
    let total = back(si)?;
    let local = |v: ValueId, op| {
        let i = def(f, v)?;
        let id = InstId::new(f.value_meta(v)?.def);
        (i.op == op && f.inst_links[id.index()].block == s.head).then_some((id, i))
    };
    let (add, a) = local(total, FAdd)?;
    if f.inst_raw_operands(&a) != [u.result.raw(), term.raw()] {
        return None;
    }
    let (mul, m) = local(term, FMul)?;
    let &[x, q] = f.inst_raw_operands(&m) else {
        return None;
    };
    if x != t.result.raw() {
        return None;
    }
    let (div, d) = local(ValueId::new(q), FDiv)?;
    let &[n, den] = f.inst_raw_operands(&d) else {
        return None;
    };
    let scale = ValueId::new(n);
    if f.value_meta(scale).is_some_and(|r| {
        !r.flags.contains(ValueFlags::IS_PARAM) && f.inst_links[r.def as usize].block == s.head
    }) {
        return None;
    }
    for (v, want) in [(t.result, 1), (u.result, 1), (term, 2), (d.result, 1)] {
        if uses[v.index()] != want {
            return None;
        }
    }
    // Only the sum may escape. Its other users must lie outside this
    // loop because the vector update is emitted just before the branch.
    for id in f.block_insts(s.head) {
        if id != si {
            let mut reads = false;
            for_each_inst_value_use(f, &f.insts[id.index()], |v| reads |= v == total);
            if reads {
                return None;
            }
        }
    }
    Some(Lane {
        init: start,
        scale,
        denom: ValueId::new(den),
        total,
        remove: [ti, si, div, mul, add],
    })
}

// A vector operation must not let an undefined input contaminate its
// sibling. The loop counter has a known seed, stride and bound. Remainder
// already observes both inputs and thus has a concrete result on success.
fn concrete(f: &Function, iv: ValueId, mut work: Vec<ValueId>) -> bool {
    use Opcode::*;
    let mut seen = FxHashSet::default();
    while let Some(v) = work.pop() {
        if v == iv || !seen.insert(v) {
            continue;
        }
        if seen.len() > 192 {
            return false;
        }
        if f.value_meta(v)
            .is_some_and(|m| m.flags.contains(ValueFlags::NO_UNDEF))
        {
            continue;
        }
        let Some(i) = def(f, v) else { return false };
        if i.flags != InstFlags::NONE {
            return false;
        }
        match i.op {
            ConstInt | ConstZero | ConstFloat | SRem | URem => continue,
            Load if f.value_type(v) == Some(F) => continue,
            Shl if const_int_of(f, ValueId::new(f.inst_raw_operands(&i)[1]))
                .is_some_and(|(n, _)| n < 64)
                && f.value_type(v) == Some(I) => {}
            FAdd | FSub | FMul | FDiv | FNeg | FAbs | FCmp | Select | Mul | Add | Sub | SIToFP
            | UIToFP | FPToSISat => {}
            _ => return false,
        }
        for_each_inst_value_use(f, &i, |x| work.push(x));
    }
    true
}

fn gather(f: &mut Function, at: InstId, a: ValueId, b: ValueId) -> ValueId {
    let x = before(f, at, Opcode::VecSplat, V, &[a.raw()], 0);
    if a == b {
        x
    } else {
        before(f, at, Opcode::VecInsertLane, V, &[x.raw(), b.raw()], 1)
    }
}

pub(super) fn analyze(f: &Function, root: &Series, second: &Series) -> Option<[Lane; 2]> {
    let uses = value_use_counts(f);
    let [a, b] = [lane(f, root, &uses)?, lane(f, second, &uses)?];
    // The second induction variable is about to be replaced with the first.
    if ![(&a, root.iv), (&b, second.iv)]
        .into_iter()
        .all(|(l, iv)| concrete(f, iv, vec![l.init, l.scale, l.denom]))
    {
        return None;
    }
    Some([a, b])
}
pub(super) fn emit(f: &mut Function, root: &Series, [a, b]: [Lane; 2]) {
    use Opcode::*;
    let at = f.blocks[root.pre.index()].last_inst;
    let top = first_non_phi_inst(f, root.head).unwrap();
    let end = f.blocks[root.head.index()].last_inst;
    let init = gather(f, at, a.init, b.init);
    let scale = gather(f, at, a.scale, b.scale);
    if expand(f, root, &[&a, &b], init, scale).is_some() {
        return;
    }
    let term = before(f, top, Phi, V, &[root.pre.raw(), init.raw()], 0);
    let sum = before(f, top, Phi, V, &[root.pre.raw(), init.raw()], 0);
    let denom = gather(f, end, a.denom, b.denom);
    let ratio = before(f, end, FDiv, V, &[scale.raw(), denom.raw()], 0);
    let step = before(f, end, FMul, V, &[term.raw(), ratio.raw()], 0);
    let total = before(f, end, FAdd, V, &[sum.raw(), step.raw()], 0);
    add_edge(f, term, root.head, step);
    add_edge(f, sum, root.head, total);
    let mut outputs = FxHashMap::default();
    outputs.insert(
        a.total,
        before(f, end, VecExtractLane, F, &[total.raw()], 0),
    );
    outputs.insert(
        b.total,
        before(f, end, VecExtractLane, F, &[total.raw()], 1),
    );
    batch_replace_uses(f, &outputs);
    batch_unlink_insts_clean(f, &[a.remove, b.remove].concat());
}
// Evaluate only wrapping i64 expressions rooted at the counted IV. Keep the
// work bounded even for expression DAGs with shared subexpressions.
fn divisor(f: &Function, v: ValueId, iv: ValueId, index: u64) -> Option<f64> {
    fn eval(f: &Function, v: ValueId, iv: ValueId, index: u64, fuel: &mut u32) -> Option<u64> {
        *fuel = fuel.checked_sub(1)?;
        if v == iv {
            return Some(index);
        }
        if f.value_type(v)? != I {
            return None;
        }
        if let Some((n, 64)) = const_int_of(f, v) {
            return Some(n as u64);
        }
        let i = def(f, v)?;
        if i.flags != InstFlags::NONE {
            return None;
        }
        let &[x, y] = f.inst_raw_operands(&i) else {
            return None;
        };
        let a = eval(f, ValueId::new(x), iv, index, fuel)?;
        let b = eval(f, ValueId::new(y), iv, index, fuel)?;
        match i.op {
            Opcode::Add => Some(a.wrapping_add(b)),
            Opcode::Sub => Some(a.wrapping_sub(b)),
            Opcode::Mul => Some(a.wrapping_mul(b)),
            Opcode::Shl if b < 64 => Some(a << b),
            _ => None,
        }
    }
    let cast = def(f, v)?;
    if cast.op != Opcode::SIToFP || cast.flags != InstFlags::NONE {
        return None;
    }
    let &[arg] = f.inst_raw_operands(&cast) else {
        return None;
    };
    Some(eval(f, ValueId::new(arg), iv, index, &mut 24)? as i64 as f64)
}

pub(super) fn single(f: &mut Function, root: &Series, counts: &mut Option<Vec<u32>>) -> Option<()> {
    if root.end - root.begin > 12 {
        return None;
    }
    let a = lane(f, root, counts.get_or_insert_with(|| value_use_counts(f)))?;
    expand(f, root, &[&a], a.init, a.scale)
}

// Keep all divisions independent. Only the products and sums are serial,
// and each lane retains the original order of multiplication and rounding.
fn expand(
    f: &mut Function,
    root: &Series,
    lanes: &[&Lane],
    init: ValueId,
    scale: ValueId,
) -> Option<()> {
    use Opcode::*;
    let ty = if lanes.len() == 1 { F } else { V };
    if root.end - root.begin > 12 {
        return None;
    }
    let denoms = (root.begin..root.end)
        .map(|n| {
            let x = divisor(f, lanes[0].denom, root.iv, n as u64)?;
            if let [_, b] = lanes
                && x != divisor(f, b.denom, root.iv, n as u64)?
            {
                return None;
            }
            Some(x)
        })
        .collect::<Option<Vec<_>>>()?;
    let end = f.blocks[root.head.index()].last_inst;
    let dead: Vec<_> = f
        .block_insts(root.head)
        .take_while(|&id| id != end)
        .collect();
    let mut uses = value_use_counts(f);
    for id in f.block_insts(root.head) {
        for_each_inst_value_use(f, &f.insts[id.index()], |v| uses[v.index()] -= 1);
    }
    // Eliminating the loop must not drop any live-outs, including the IV.
    if dead.iter().any(|id| {
        let v = f.insts[id.index()].result;
        !v.is_valid() || (lanes.iter().all(|l| v != l.total) && uses[v.index()] != 0)
    }) {
        return None;
    }
    let mut ratios = Vec::new();
    for d in denoms {
        let c = fraction::factor(f, end, d);
        let den = if ty == F {
            c
        } else {
            before(f, end, VecSplat, V, &[c.raw()], 0)
        };
        ratios.push(before(f, end, FDiv, ty, &[scale.raw(), den.raw()], 0));
    }
    let (mut term, mut sum) = (init, init);
    for ratio in ratios {
        term = before(f, end, FMul, ty, &[term.raw(), ratio.raw()], 0);
        sum = before(f, end, FAdd, ty, &[sum.raw(), term.raw()], 0);
    }
    let mut outputs = FxHashMap::default();
    for (n, l) in lanes.iter().enumerate() {
        outputs.insert(
            l.total,
            if ty == F {
                sum
            } else {
                before(f, end, VecExtractLane, F, &[sum.raw()], n as u16)
            },
        );
    }
    let (ops_start, ops_len) = f.push_operands(&[root.out.raw()]);
    f.insts[end.index()] = Inst {
        op: Jump,
        flags: InstFlags::NONE,
        result: ValueId::INVALID,
        ops_start,
        ops_len,
        aux: 0,
    };
    f.branch_weights.retain(|&(b, _, _)| b != root.head);
    batch_replace_uses(f, &outputs);
    batch_unlink_insts_clean(f, &dead);
    Some(())
}
