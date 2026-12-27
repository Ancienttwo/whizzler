//! Match the values observed on each exit of a bounded recurrence.
//! A state update commits after every guard succeeds. An iteration count
//! can increment between guards, so it may require a different lane mask.
use super::*;

pub(super) struct Exits {
    pub values: Vec<(ValueId, RecExit)>,
    pub counted_after: usize,
}

// Follow an early exit via a short sequence of forwarding jumps. A block
// may merge the loop counter from different guards, e.g. k vs k+1.
pub(super) fn forward(f: &Function, b: BlockId, ty: TypeId) -> Option<BlockId> {
    let mut it = f.block_insts(b);
    let mut i = f.insts[it.next()?.index()];
    if i.op == Opcode::Phi && f.value_type(i.result) == Some(ty) {
        i = f.insts[it.next()?.index()];
    }
    if i.op != Opcode::Jump || it.next().is_some() {
        return None;
    }
    Some(BlockId::new(f.inst_raw_operands(&i)[0]))
}

impl RecExit {
    pub(super) fn types(&self) -> (TypeId, TypeId) {
        match self {
            Self::Count(_) => (MASK, I),
            Self::State(_) => (V, F),
        }
    }
}

impl Exits {
    // On the exhausted edge all values must be the next iteration's.
    // At every guard exit the floating-point results must be the header
    // states. Count exits must be a prefix of k followed by a suffix of k+1.
    pub(super) fn analyze(f: &Function, plan: ExitPaths<'_>) -> Option<Self> {
        let ExitPaths {
            join,
            exhaust,
            guards,
            states,
            k,
            k_next,
            k_ty,
        } = plan;
        let mut values = Vec::new();
        let mut counted_after = None;
        for id in f.block_insts(join) {
            let i = f.insts[id.index()];
            if i.op != Opcode::Phi {
                break;
            }
            if values.len() > states.len() {
                return None;
            }
            let last = incoming(f, i, exhaust)?;
            let kind = if last == k_next {
                if counted_after.is_some() {
                    return None;
                }
                let mut n = 0;
                for (idx, &(pred, exit)) in guards.iter().enumerate() {
                    let value = early(f, i, join, pred, exit, k_ty)?;
                    if value == k && n == idx {
                        n += 1
                    } else if value != k_next {
                        return None;
                    }
                }
                counted_after = Some(n);
                RecExit::Count(k_ty)
            } else {
                let s = states.iter().position(|t| t.2 == last)?;
                for &(pred, exit) in guards {
                    if early(f, i, join, pred, exit, k_ty)? != states[s].0 {
                        return None;
                    }
                }
                RecExit::State(s)
            };
            values.push((i.result, kind));
        }
        if values.is_empty() {
            return None;
        }
        Some(Self {
            values,
            counted_after: counted_after.unwrap_or(guards.len()),
        })
    }
}

pub(super) struct ExitPaths<'a> {
    pub join: BlockId,
    pub exhaust: BlockId,
    pub guards: &'a [(BlockId, BlockId)],
    pub states: &'a [(ValueId, ValueId, ValueId)],
    pub k: ValueId,
    pub k_next: ValueId,
    pub k_ty: TypeId,
}

fn early(
    f: &Function,
    phi: Inst,
    join: BlockId,
    mut from: BlockId,
    mut to: BlockId,
    ty: TypeId,
) -> Option<ValueId> {
    let mut path = Vec::new();
    while to != join {
        if path.len() >= 3 {
            return None;
        }
        path.push((from, to));
        (from, to) = (to, forward(f, to, ty)?);
    }
    let mut v = incoming(f, phi, from)?;
    for (pred, bb) in path.into_iter().rev() {
        let i = f.insts[f.blocks[bb.index()].first_inst.index()];
        if i.op == Opcode::Phi && v == i.result {
            v = incoming(f, i, pred)?
        }
    }
    Some(v)
}
