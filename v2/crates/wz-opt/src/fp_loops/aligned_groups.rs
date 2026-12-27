//! Reuse expensive pure subexpressions indexed by the high bits of
//! a unit counter. Each group starts on a multiple of four, so masking
//! the counter and dropping at least two low bits gives the same key
//! in all four iterations. Keep the scalar recurrence in its original
//! order, including every intermediate rounding and integer wrap.
use super::*;
use crate::passes::util::{const_int_of, replace_use_in_inst};

const I: TypeId = TypeId::I64;

fn same_group(f: &Function, op: Inst, iv: ValueId) -> bool {
    let &[x, y] = f.inst_raw_operands(&op) else {
        return false;
    };
    let Some((k, 64)) = const_int_of(f, ValueId::new(y)) else {
        return false;
    };
    let input = ValueId::new(x);
    match op.op {
        Opcode::And => input == iv && k & 3 == 0,
        Opcode::LShr | Opcode::AShr if (2..64).contains(&k) => {
            input == iv
                || binary_args(f, input, Opcode::And)
                    .is_some_and(|(x, mask)| x == iv && const_int_of(f, mask).is_some())
        }
        _ => false,
    }
}

pub(super) fn run(f: &mut Function, lp: &LoopInfo) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    let pre = lp.preheader?;
    let (next, end, yes, _) = sparse_store::branch(f, h, ICmpPred::Slt)?;
    let (iv, unit) = binary_args(f, next, Add)?;
    if def(f, iv)?.op != Phi {
        return None;
    }
    let (n, 64) = const_int_of(f, end)? else {
        return None;
    };
    if yes != h
        || f.blocks[h.index()].region.is_valid()
        || !(64..=i64::MAX as u128).contains(&n)
        || n % 4 != 0
        || const_int_of(f, unit)? != (1, 64)
        || const_int_of(f, incoming(f, def(f, iv)?, pre)?)? != (0, 64)
    {
        return None;
    }
    let mut state = Vec::new();
    let mut varying = FxHashSet::default();
    let mut body = Vec::new();
    let mut savings = 0;
    let term = f.blocks[h.index()].last_inst;
    for id in f.block_insts(h).take_while(|&v| v != term) {
        let op = f.insts[id.index()];
        if op.flags != InstFlags::NONE || body.len() > 56 {
            return None;
        }
        match op.op {
            Phi if state.len() < 4 && op.ops_len == 4 => {
                let step = incoming(f, op, h)?;
                varying.insert(op.result);
                state.push((id, op.result, step));
                continue;
            }
            Add | Sub | Mul | Shl | AShr | LShr | And | Or | Xor | ICmp | Select | SIToFP
            | UIToFP | Bitcast | FAdd | FSub | FMul | FNeg | FDiv | SRem | URem => (),
            ConstInt | ConstZero | ConstFloat => continue,
            _ => return None,
        }
        if op.ops_len > 3 {
            return None;
        }
        let is_shared = same_group(f, op, iv)
            || !f
                .inst_raw_operands(&op)
                .iter()
                .any(|&v| varying.contains(&ValueId::new(v)));
        if is_shared {
            savings += match op.op {
                SRem | URem => 6,
                _ => 1,
            };
        } else {
            varying.insert(op.result);
            body.push((op, f.value_type(op.result)?));
        }
    }
    // A backedge carrying a phi directly could make the final substitution
    // cyclic. Leave permutations of loop-carried registers alone.
    if state
        .iter()
        .any(|&(_, _, step)| state.iter().any(|&(_, v, _)| v == step))
    {
        return None;
    }
    if !state.iter().any(|&(_, v, step)| v == iv && step == next)
        || savings < 24
        || savings < body.len()
        || f.value_type(iv)? != I
    {
        return None;
    }
    let map = |m: &FxHashMap<ValueId, ValueId>, v| m.get(&v).copied().unwrap_or(v);
    let mut remap = FxHashMap::default();
    for _ in 1..4 {
        // Update all incoming values together, including cross-coupled phis.
        let incoming: Vec<_> = state
            .iter()
            .map(|&(_, v, step)| (v, map(&remap, step)))
            .collect();
        remap.extend(incoming);
        for &(op, ty) in &body {
            let mut args = [0; 3];
            let src = f.inst_raw_operands(&op);
            let len = src.len();
            for (&v, to) in src.iter().zip(&mut args) {
                *to = map(&remap, ValueId::new(v)).raw();
            }
            let val = before(f, term, op.op, ty, &args[..len], op.aux);
            remap.insert(op.result, val);
        }
    }
    // Retarget the backedges, final branch and live-outs, leaving the
    // original first iteration and all its duplicated consumers alone.
    let mut uses = Vec::new();
    for (k, link) in f.inst_links.iter().enumerate() {
        if !link.block.is_valid() {
            continue;
        }
        let id = InstId::from_usize(k);
        let op = &f.insts[k];
        if link.block == h && id != term && op.op != Phi {
            continue;
        }
        for_each_inst_value_use(f, op, |v| {
            if let Some(&new) = remap.get(&v) {
                uses.push((id, v, new));
            }
        });
    }
    for (id, v, new) in uses {
        replace_use_in_inst(f, id, v, new);
    }
    Some(())
}
