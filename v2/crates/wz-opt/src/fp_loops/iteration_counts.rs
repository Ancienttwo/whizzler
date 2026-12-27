//! Vectorize the iteration count of independent, bounded recurrences.
//! Each lane starts from the same expression evaluated for its own sample.
//! The scalar outer loop (including any dependent reduction) is retained.
use super::*;

struct Operation {
    out: ValueId,
    op: Opcode,
    aux: u16,
    args: Vec<ValueId>,
}

pub(super) struct Counts {
    outer_ops: Vec<Operation>,
    steps: Vec<Operation>,
    condition: ValueId,
}

fn external(f: &Function, parent: &LoopInfo, v: ValueId) -> bool {
    f.value_meta(v).is_some_and(|m| {
        m.flags.contains(ValueFlags::IS_PARAM)
            || !parent.blocks.contains(&f.inst_links[m.def as usize].block)
    })
}

fn record(
    f: &Function,
    parent: &LoopInfo,
    known: &mut FxHashSet<ValueId>,
    ops: &mut Vec<Operation>,
    inst: Inst,
) -> Option<()> {
    if inst.flags != InstFlags::NONE || ops.len() >= 20 {
        return None;
    }
    let op = match inst.op {
        Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv | Opcode::FNeg | Opcode::FAbs => {
            inst.op
        }
        Opcode::FCmp
            if matches!(
                FCmpPred::from_u16(inst.aux)?,
                FCmpPred::Ole | FCmpPred::Olt | FCmpPred::Oge | FCmpPred::Ogt
            ) =>
        {
            inst.op
        }
        Opcode::Select => Opcode::VecSelect,
        _ => return None,
    };
    let args: Vec<_> = f
        .inst_raw_operands(&inst)
        .iter()
        .copied()
        .map(ValueId::new)
        .collect();
    for (idx, &v) in args.iter().enumerate() {
        if op == Opcode::VecSelect && idx == 0 {
            if !known.contains(&v) || f.value_type(v) != Some(TypeId::I1) {
                return None;
            }
        } else if f.value_type(v) != Some(TypeId::F64)
            || (!known.contains(&v) && !external(f, parent, v))
        {
            return None;
        }
    }
    if op != Opcode::FCmp && f.value_type(inst.result) != Some(TypeId::F64) {
        return None;
    }
    known.insert(inst.result);
    ops.push(Operation {
        out: inst.result,
        op,
        aux: inst.aux,
        args,
    });
    Some(())
}

pub(super) fn analyze(
    f: &Function,
    g: &CfgInfo,
    lp: &LoopInfo,
    parent: &LoopInfo,
    entry: BlockId,
    join: BlockId,
) -> Option<Plan> {
    let outer = parent.header;
    let back = parent.latches[0];
    let init = lp.header;
    let (condition, body, finish) = branch(f, init)?;
    let (again, _, skip) = branch(f, body)?;
    if def(f, condition)?.op != Opcode::FCmp || join != back || g.preds(join).len() != 2 {
        return None;
    }
    let cmp = def(f, again)?;
    if cmp.flags != InstFlags::NONE
        || cmp.op != Opcode::ICmp
        || !matches!(ICmpPred::from_u16(cmp.aux)?, ICmpPred::Slt | ICmpPred::Ult)
    {
        return None;
    }
    let [next, count] = binary(f, cmp)?;
    if !matches!(const_int_of(f, count), Some((8..=255, 64))) || !external(f, parent, count) {
        return None;
    }
    let mut known = FxHashSet::default();
    let mut outer_ops = Vec::new();
    let mut induction = None;
    for id in f.block_insts(outer) {
        let inst = f.insts[id.index()];
        match inst.op {
            Opcode::Phi | Opcode::Jump | Opcode::Add => continue,
            Opcode::SIToFP | Opcode::UIToFP
                if induction.is_none()
                    && inst.flags == InstFlags::NONE
                    && f.value_type(inst.result) == Some(TypeId::F64) =>
            {
                let iv = ValueId::new(f.inst_raw_operands(&inst)[0]);
                let phi = def(f, iv)?;
                if phi.op != Opcode::Phi
                    || const_int_of(f, incoming(f, phi, entry)?) != Some((0, 64))
                    || def(f, incoming(f, phi, back)?)?.flags != InstFlags::NONE
                    || !increment(f, incoming(f, phi, back)?, iv)
                    || f.inst_links[f.values[iv.index()].def as usize].block != outer
                {
                    return None;
                }
                induction = Some((iv, inst.result));
                known.insert(inst.result);
            }
            _ => record(f, parent, &mut known, &mut outer_ops, inst)?,
        }
    }
    let (iv, convert) = induction?;
    let mut states = Vec::new();
    let mut dead = Vec::new();
    let mut counter = None;
    let mut steps = Vec::new();
    for id in f.block_insts(init) {
        let inst = f.insts[id.index()];
        dead.push(id);
        if inst.op == Opcode::Phi {
            let start = incoming(f, inst, outer)?;
            let end = incoming(f, inst, body)?;
            match f.value_type(inst.result)? {
                TypeId::I64
                    if counter.is_none()
                        && const_int_of(f, start) == Some((0, 64))
                        && end == next
                        && def(f, next)?.flags == InstFlags::NONE
                        && increment(f, next, inst.result) =>
                {
                    counter = Some(inst.result)
                }
                TypeId::F64 if known.contains(&start) || external(f, parent, start) => {
                    states.push((inst.result, start, end));
                    known.insert(inst.result);
                }
                _ => return None,
            }
        } else if inst.op != Opcode::Branch {
            record(f, parent, &mut known, &mut steps, inst)?;
        }
    }
    let counter = counter?;
    if !known.contains(&condition) || !(1..=3).contains(&states.len()) {
        return None;
    }
    for id in f.block_insts(body) {
        let inst = f.insts[id.index()];
        dead.push(id);
        if inst.op == Opcode::Branch || inst.result == next || inst.result == again {
            continue;
        }
        record(f, parent, &mut known, &mut steps, inst)?;
    }
    if states.iter().any(|s| !known.contains(&s.2)) {
        return None;
    }
    let id = f.blocks[join.index()].first_inst;
    let exit = f.insts[id.index()];
    if exit.op != Opcode::Phi
        || incoming(f, exit, finish)? != counter
        || incoming(f, exit, skip)? != next
    {
        return None;
    }
    let result = exit.result;
    dead.push(id);
    // Only the first-failure count may reach an observer outside this loop.
    let removed: FxHashSet<_> = dead.iter().copied().collect();
    for &bb in g.rpo() {
        for id in f.block_insts(bb) {
            if removed.contains(&id) {
                continue;
            }
            let mut bad = false;
            for_each_inst_value_use(f, &f.insts[id.index()], |v| {
                if v != result
                    && let Some(m) = f.value_meta(v)
                    && !m.flags.contains(ValueFlags::IS_PARAM)
                    && removed.contains(&InstId::new(m.def))
                {
                    bad = true;
                }
            });
            if bad {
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
        ops: Vec::new(),
        convert,
        test: [ValueId::INVALID; 2],
        limit: ValueId::INVALID,
        count,
        result,
        dead,
        counts: Some(Counts {
            outer_ops,
            steps,
            condition,
        }),
    })
}

impl Counts {
    fn emit(
        ops: &[Operation],
        f: &mut Function,
        pos: InstId,
        values: &mut FxHashMap<ValueId, ValueId>,
        splat: &mut impl FnMut(&mut Function, ValueId) -> ValueId,
    ) {
        for op in ops {
            let args: Vec<_> = op
                .args
                .iter()
                .map(|v| values.get(v).copied().unwrap_or_else(|| splat(f, *v)).raw())
                .collect();
            let ty = if op.op == Opcode::FCmp { MASK } else { V };
            values.insert(op.out, before(f, pos, op.op, ty, &args, op.aux));
        }
    }
    pub(super) fn outer(
        &self,
        f: &mut Function,
        pos: InstId,
        values: &mut FxHashMap<ValueId, ValueId>,
        splat: &mut impl FnMut(&mut Function, ValueId) -> ValueId,
    ) {
        Self::emit(&self.outer_ops, f, pos, values, splat)
    }
    pub(super) fn iteration(
        &self,
        f: &mut Function,
        pos: InstId,
        values: &mut FxHashMap<ValueId, ValueId>,
        splat: &mut impl FnMut(&mut Function, ValueId) -> ValueId,
    ) -> ValueId {
        Self::emit(&self.steps, f, pos, values, splat);
        values[&self.condition]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec};
    use wz_target::OptLevel;
    #[test]
    fn divergent_counts_keep_lane_order_with_a_partial_last_batch() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let float = TypeId::F64;
        for (limit, store) in [(19, false), (255, false), (256, false), (19, true)] {
            let mut m = ModuleBuilder::new(target);
            let fid = m.declare_function("decay", vec![I, float], vec![I], CallingConv::Rust);
            let mut b = m.build_function(fid);
            let [entry, outer, init, body, early, exhausted, join, done] =
                std::array::from_fn(|_| b.create_block());
            let n = b.param(0);
            let gain = b.param(1);
            b.switch_to_block(entry);
            let slot = b.create_slot(8, 8);
            let ptr = b.addr_of_slot(slot);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let max = b.const_int(I, limit);
            let bound = b.const_float_bits(float, 16f64.to_bits() as u128);
            b.jump(outer);
            b.switch_to_block(outer);
            let (xi, x) = b.phi(I, &[(entry, zero)]);
            let (ai, acc) = b.phi(I, &[(entry, zero)]);
            let inc = b.add(x, one);
            let sample = b.cast(Opcode::SIToFP, x, float);
            b.jump(init);
            b.switch_to_block(init);
            let (ki, k) = b.phi(I, &[(outer, zero)]);
            let (si, s) = b.phi(float, &[(outer, sample)]);
            let test = b.fcmp(FCmpPred::Ole, s, bound);
            b.branch(test, body, early);
            b.switch_to_block(body);
            let next = b.add(k, one);
            let v = b.binop(Opcode::FMul, InstFlags::NONE, s, gain);
            if store {
                b.store(ptr, k, 8);
            }
            b.add_phi_incoming(ki, body, next);
            b.add_phi_incoming(si, body, v);
            let again = b.icmp(ICmpPred::Slt, next, max);
            b.branch(again, init, exhausted);
            b.switch_to_block(early);
            b.jump(join);
            b.switch_to_block(exhausted);
            b.jump(join);
            b.switch_to_block(join);
            let (_, count) = b.phi(I, &[(early, k), (exhausted, next)]);
            let product = b.mul(acc, n);
            let sum = b.add(product, count);
            b.add_phi_incoming(xi, join, inc);
            b.add_phi_incoming(ai, join, sum);
            let more = b.icmp(ICmpPred::Ult, inc, n);
            b.branch(more, outer, done);
            b.switch_to_block(done);
            b.ret(&[sum]);
            b.finish();
            let module = m.finish();
            for (size, g) in [
                (1, 1.),
                (7, 2.),
                (8, -2.),
                (9, f64::NAN),
                (12, 0.0),
                (19, 1.2),
                (20, f64::INFINITY),
            ] {
                let after = diff_check_pass(
                    &module,
                    &FpLoops,
                    fid,
                    &[InterpValue::i64(size), InterpValue::f64(g)],
                    OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                    InterpConfig::default(),
                )
                .unwrap();
                let f = after.defined_func(fid).unwrap();
                assert_eq!(
                    f.insts.iter().any(|i| i.op == Opcode::VecExtractLane),
                    limit <= 255 && !store
                );
            }
        }
    }
}
