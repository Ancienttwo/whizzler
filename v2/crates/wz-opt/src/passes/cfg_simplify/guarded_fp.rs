use super::*;

// A clamp and a guarded running update share a branch. Speculating the
// multiply and update would put a select on the state dependency chain
// even on the path that leaves the accumulator unchanged.
pub(super) fn keep(
    f: &Function,
    cond: ValueId,
    phis: &[InstId],
    yes: &[InstId],
    no: &[InstId],
) -> bool {
    let (([mul, add], []) | ([], [mul, add])) = (yes, no) else {
        return false;
    };
    if phis.len() != 2 {
        return false;
    }
    let (m, a) = (f.insts[mul.index()], f.insts[add.index()]);
    if m.op != Opcode::FMul
        || !matches!(a.op, Opcode::FAdd | Opcode::FSub)
        || !f.inst_raw_operands(&a).contains(&m.result.raw())
    {
        return false;
    }
    let Some(v) = f.value_meta(cond) else {
        return false;
    };
    if v.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let cmp = f.insts[v.def as usize];
    if cmp.op != Opcode::FCmp {
        return false;
    }
    let mut clamp = false;
    let mut update = false;
    for &id in phis {
        let p = f.insts[id.index()];
        let &[_, x, _, y] = f.inst_raw_operands(&p) else {
            return false;
        };
        let args = f.inst_raw_operands(&cmp);
        clamp |= args == [x, y] || args == [y, x];
        let args = f.inst_raw_operands(&a);
        update |= (x == a.result.raw() && args.contains(&y))
            || (y == a.result.raw() && args.contains(&x));
    }
    clamp && update
}
