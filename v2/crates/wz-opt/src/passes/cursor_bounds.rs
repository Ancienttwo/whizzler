//! Eliminate checks on a scan and a lagging write cursor.
//!
//! Both start at the same index. The scan advances by one each iteration,
//! the cursor by zero or one. A dominating unsigned bound on the scan end
//! and a nonempty same-sign interval prove cursor <= scan < end < len.
//! Neither increment can wrap. Retain the original loop for all other ranges.
use super::*;

fn definition(f: &Function, v: ValueId) -> Option<(BlockId, &Inst)> {
    let m = f
        .value_meta(v)
        .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
    Some((f.inst_links[m.def as usize].block, &f.insts[m.def as usize]))
}

pub(super) fn can_rotate(f: &Function, lp: &LoopInfo, iv_next: ValueId) -> bool {
    let Some((block, add)) = definition(f, iv_next) else {
        return false;
    };
    if add.flags != InstFlags::NONE || !lp.blocks.contains(&block) {
        return false;
    }
    for &bb in &lp.blocks {
        if f.blocks[bb.index()].region.is_valid() {
            return false;
        }
        for id in f.block_insts(bb) {
            let op = f.insts[id.index()].op;
            if bb == lp.header && !matches!(op, Opcode::Phi | Opcode::ICmp | Opcode::Branch) {
                return false;
            }
            if !matches!(
                op,
                Opcode::Phi
                    | Opcode::ICmp
                    | Opcode::Branch
                    | Opcode::Jump
                    | Opcode::Add
                    | Opcode::Load
                    | Opcode::Store
                    | Opcode::PtrOffset
                    | Opcode::Shl
            ) {
                return false;
            }
        }
    }
    true
}

pub(super) fn find(
    f: &Function,
    cfg: &CfgInfo,
    lp: &LoopInfo,
    ph: BlockId,
    start: ValueId,
    end: ValueId,
    iv: ValueId,
) -> Option<(ValueId, ValueId)> {
    let &[gate] = cfg.preds(ph) else { return None };
    let term = &f.insts[f.blocks[gate.index()].last_inst.index()];
    if term.op != Opcode::Branch || f.blocks[ph.index()].region.is_valid() {
        return None;
    }
    let &[cond, yes, no] = f.inst_raw_operands(term) else {
        return None;
    };
    if yes != ph.raw() || no == yes {
        return None;
    }
    let (_, cmp) = definition(f, ValueId::new(cond))?;
    if cmp.op != Opcode::ICmp || ICmpPred::from_u16(cmp.aux)? != ICmpPred::Ult {
        return None;
    }
    let &[limit, len] = f.inst_raw_operands(cmp) else {
        return None;
    };
    if limit != end.raw() {
        return None;
    }

    let latch = lp.latches[0];
    let mut other = None;
    for id in f.block_insts(lp.header) {
        let phi = &f.insts[id.index()];
        if phi.op != Opcode::Phi || phi.result == iv {
            continue;
        }
        if other.is_some() || f.value_type(phi.result) != f.value_type(iv) {
            return None;
        }
        let incomings = f.phi_incomings(phi);
        if incomings.len() != 2 || !incomings.contains(&(ph, start)) {
            return None;
        }
        let &(_, back) = incomings.iter().find(|(b, _)| *b == latch)?;
        other = Some((phi.result, back));
    }
    let (cursor, back) = other?;
    let (bb, merge) = definition(f, back)?;
    if bb != latch || merge.op != Opcode::Phi {
        return None;
    }
    let mut stays = false;
    let mut advances = false;
    for (_, next) in f.phi_incomings(merge) {
        if next == cursor {
            stays = true;
        } else {
            let (source, inc) = definition(f, next)?;
            if !lp.blocks.contains(&source)
                || inc.flags != InstFlags::NONE
                || !is_step_one(f, next, cursor)
            {
                return None;
            }
            advances = true;
        }
    }
    (advances && stays).then_some((cursor, ValueId::new(len)))
}

#[cfg(test)]
#[path = "cursor_bounds_tests.rs"]
mod tests;
