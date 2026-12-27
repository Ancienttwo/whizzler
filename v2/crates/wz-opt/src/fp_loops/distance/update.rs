//! Keep an adjacent difference in SIMD registers through two opposite
//! updates. The first update is optional. Never speculate a store.
use super::*;

pub(super) struct Update {
    term: InstId,
    scale: ValueId,
    arms: [Arm; 2],
}
struct Arm {
    old: [InstId; 6],
    ptr: ValueId,
    op: Opcode,
}

// Each component is a scaled delta, add/subtract and write back in place.
fn arm(
    f: &Function,
    uses: &[u32],
    bb: BlockId,
    values: [ValueId; 2],
    delta: [ValueId; 2],
    op: Opcode,
    scale: &mut Option<ValueId>,
) -> Option<Arm> {
    let mut iter = f.block_insts(bb);
    let mut old = [InstId::INVALID; 6];
    let mut ptr = ValueId::INVALID;
    for lane in 0..2 {
        let [mul, add, store] = [iter.next()?, iter.next()?, iter.next()?];
        let (m, a, s) = (
            f.insts[mul.index()],
            f.insts[add.index()],
            f.insts[store.index()],
        );
        let (d, k) = binary(f, m, Opcode::FMul)?;
        let load = def(f, values[lane])?;
        let loc = ValueId::new(f.inst_raw_operands(&load)[0]);
        if d != delta[lane]
            || *scale.get_or_insert(k) != k
            || binary(f, a, op)? != (values[lane], m.result)
            || uses[m.result.index()] != 1
            || uses[a.result.index()] != 1
            || s.op != Opcode::Store
            || s.flags != InstFlags::NONE
            || f.inst_raw_operands(&s) != [loc.raw(), a.result.raw(), 8]
        {
            return None;
        }
        if lane == 0 {
            ptr = loc;
        }
        old[3 * lane..3 * lane + 3].copy_from_slice(&[mul, add, store]);
    }
    Some(Arm { old, ptr, op })
}
pub(super) fn analyze(f: &Function, cfg: &CfgInfo, p: &Pair, uses: &[u32]) -> Option<Update> {
    let [_, _, s, t, a, b, c, d] = p.dead;
    if !p
        .dead
        .iter()
        .zip([1, 1, 4, 4, 2, 2, 2, 2])
        .all(|(v, count)| uses.get(v.index()) == Some(&count))
        || p.dead
            .iter()
            .enumerate()
            .any(|(i, v)| p.dead[..i].contains(v))
    {
        return None;
    }
    let bb = f.inst_links[p.site.index()].block;
    let term = f.blocks[bb.index()].last_inst;
    let br = &f.insts[term.index()];
    if br.op != Opcode::Branch {
        return None;
    }
    let &[_, yes, no] = f.inst_raw_operands(br) else {
        return None;
    };
    let (optional, join) = (BlockId::new(yes), BlockId::new(no));
    if bb == optional
        || bb == join
        || optional == join
        || cfg.preds(optional) != [bb]
        || cfg.preds(join).len() != 2
        || [optional, join]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let mut scale = None;
    let left = arm(f, uses, optional, [b, d], [s, t], Opcode::FAdd, &mut scale)?;
    let right = arm(f, uses, join, [a, c], [s, t], Opcode::FSub, &mut scale)?;
    let jump = f.blocks[optional.index()].last_inst;
    if f.inst_links[left.old[5].index()].next != jump
        || f.insts[jump.index()].op != Opcode::Jump
        || f.inst_raw_operands(&f.insts[jump.index()]) != [no]
    {
        return None;
    }
    let k = scale?;
    let m = f.value_meta(k)?;
    // Require the factor immediately before the branch. Once on either
    // edge, only the updates themselves may precede the second product.
    if m.flags.contains(ValueFlags::IS_PARAM)
        || f.inst_links[m.def as usize].block != bb
        || f.inst_links[m.def as usize].next != term
        || f.value_type(k) != Some(TypeId::F64)
        || f.insts[m.def as usize].op != Opcode::FMul
    {
        return None;
    }
    Some(Update {
        term,
        scale: k,
        arms: [left, right],
    })
}

impl Update {
    pub(super) fn emit(
        self,
        f: &mut Function,
        [a, b]: [ValueId; 2],
        delta: ValueId,
        remove: &mut Vec<InstId>,
    ) {
        let scale = before(f, self.term, Opcode::VecSplat, V, &[self.scale.raw()], 0);
        let change = before(
            f,
            self.term,
            Opcode::FMul,
            V,
            &[delta.raw(), scale.raw()],
            0,
        );
        for (arm, src) in self.arms.into_iter().zip([b, a]) {
            let next = before(f, arm.old[0], arm.op, V, &[src.raw(), change.raw()], 0);
            let (ops_start, ops_len) = f.push_operands(&[arm.ptr.raw(), next.raw(), 8]);
            f.insert_inst_before(
                arm.old[0],
                Inst {
                    op: Opcode::Store,
                    flags: InstFlags::NONE,
                    aux: 0,
                    result: ValueId::INVALID,
                    ops_start,
                    ops_len,
                },
            );
            remove.extend(arm.old);
        }
    }
}

#[cfg(test)]
#[path = "update_tests.rs"]
mod tests;
