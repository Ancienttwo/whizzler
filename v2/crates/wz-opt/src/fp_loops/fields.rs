//! Share a base address for fields of the same indexed record. For a
//! pointer-sized wrapping index, ((i + k) << s) == (i << s) + (k << s).
//! Reuse an existing dominating address so no load is newly speculated.
use super::*;
use crate::analysis::DomTree;
use crate::passes::util::{const_int_of, insert_const_int_before};

pub(super) fn parts(f: &Function, i: Inst) -> Option<(ValueId, ValueId, u32)> {
    if i.op != Opcode::PtrOffset || i.flags != InstFlags::NONE {
        return None;
    }
    let &[base, offset] = f.inst_raw_operands(&i) else {
        return None;
    };
    let shift = def(f, ValueId::new(offset))?;
    if shift.op != Opcode::Shl
        || shift.flags != InstFlags::NONE
        || f.value_type(shift.result) != Some(TypeId::I64)
    {
        return None;
    }
    let &[index, amount] = f.inst_raw_operands(&shift) else {
        return None;
    };
    let s = const_int_of(f, ValueId::new(amount))?.0;
    if !(1..=3).contains(&s) {
        return None;
    }
    Some((ValueId::new(base), ValueId::new(index), s as u32))
}
pub(super) fn share(f: &mut Function, lp: &LoopInfo, dom: &DomTree) -> bool {
    if lp.blocks.len() > 24 || lp.latches.len() < 2 {
        return false;
    }
    let mut bases = FxHashMap::default();
    let mut changes = Vec::new();
    for &bb in &lp.blocks {
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            let Some((base, index, s)) = parts(f, i) else {
                continue;
            };
            if let Some(add) = def(f, index)
                && add.op == Opcode::Add
                && add.flags == InstFlags::NONE
                && let &[x, k] = f.inst_raw_operands(&add)
                && let Some((offset @ 1..=64, 64)) = const_int_of(f, ValueId::new(k))
                && let Some(&(parent, addr)) = bases.get(&(base, ValueId::new(x), s))
                && dom.dominates(parent, bb)
            {
                changes.push((id, addr, offset << s));
            } else {
                bases.insert((base, index, s), (bb, i.result));
            }
        }
    }
    if changes.len() < 3 {
        return false;
    }
    for (id, addr, offset) in changes {
        let delta = insert_const_int_before(f, id, TypeId::I64, offset);
        let (start, len) = f.push_operands(&[addr.raw(), delta.raw()]);
        f.insts[id.index()].ops_start = start;
        f.insts[id.index()].ops_len = len;
    }
    true
}

// If-convert a short arithmetic-only arm feeding several loop-carried
// values. A select preserves the exact old value on a skipped update,
// including negative zero and NaNs. Never speculate a load.
pub(super) fn predicate(f: &mut Function, lp: &LoopInfo, g: &crate::analysis::CfgInfo) -> bool {
    for &merge in &lp.latches {
        let preds = g.preds(merge);
        if preds.len() != 2 {
            continue;
        }
        for &arm in preds {
            let &[head] = g.preds(arm) else { continue };
            if !preds.contains(&head)
                || head == arm
                || head == merge
                || f.blocks[arm.index()].cold
                || !lp.blocks.contains(&head)
                || g.succs(arm) != [merge]
                || arm == lp.header
                || merge == lp.header
            {
                continue;
            }
            let br = f.blocks[head.index()].last_inst;
            let end = f.blocks[arm.index()].last_inst;
            if f.insts[br.index()].op != Opcode::Branch || f.insts[end.index()].op != Opcode::Jump {
                continue;
            }
            let args = f.inst_raw_operands(&f.insts[br.index()]);
            let cond = ValueId::new(args[0]);
            let positive = args[1] == arm.raw();
            if !def(f, cond).is_some_and(|i| i.op == Opcode::FCmp) {
                continue;
            }
            let mut cost = 0;
            let pure = f.block_insts(arm).take_while(|&i| i != end).all(|id| {
                let i = f.insts[id.index()];
                cost += if i.op == Opcode::FDiv { 4 } else { 1 };
                cost <= 16
                    && i.flags == InstFlags::NONE
                    && matches!(
                        i.op,
                        Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv
                    )
            });
            if !pure {
                continue;
            }
            let phis: Vec<_> = f
                .block_insts(merge)
                .take_while(|id| f.insts[id.index()].op == Opcode::Phi)
                .collect();
            if !(1..=4).contains(&phis.len())
                || (phis.len() == 1 && cost > 3)
                || !phis.iter().all(|id| {
                    let i = f.insts[id.index()];
                    matches!(f.value_type(i.result), Some(TypeId::F32 | TypeId::F64))
                        && incoming(f, i, arm).is_some()
                        && incoming(f, i, head).is_some()
                })
            {
                continue;
            }
            let mut map = FxHashMap::default();
            for &id in &phis {
                let i = f.insts[id.index()];
                let x = incoming(f, i, arm).unwrap().raw();
                let y = incoming(f, i, head).unwrap().raw();
                let (a, b) = if positive { (x, y) } else { (y, x) };
                let ty = f.value_type(i.result).unwrap();
                map.insert(
                    i.result,
                    before(f, end, Opcode::Select, ty, &[cond.raw(), a, b], 0),
                );
            }
            let (ops_start, ops_len) = f.push_operands(&[arm.raw()]);
            f.insts[br.index()] = Inst {
                op: Opcode::Jump,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start,
                ops_len,
                aux: 0,
            };
            f.branch_weights.retain(|p| p.0 != head);
            batch_replace_uses(f, &map);
            crate::passes::util::batch_unlink_insts_clean(f, &phis);
            f.recompute_cfg();
            return true;
        }
    }
    false
}

// Merge continue and update edges before rotation so both paths share
// a single bottom-of-loop comparison. Identical incoming values (usually
// the index) need no extra phi.
pub(super) fn join_latches(f: &mut Function, lp: &LoopInfo, g: &crate::analysis::CfgInfo) {
    let [left, right] = lp.latches[..] else {
        return;
    };
    let h = lp.header;
    if g.preds(h).len() != 3
        || [left, right].iter().any(|&b| {
            b == h
                || f.insts[f.blocks[b.index()].last_inst.index()].op != Opcode::Jump
                || g.succs(b) != [h]
        })
    {
        return;
    }
    let Some(&pre) = g.preds(h).iter().find(|&&b| b != left && b != right) else {
        return;
    };
    let phis: Vec<_> = f
        .block_insts(h)
        .take_while(|id| f.insts[id.index()].op == Opcode::Phi)
        .collect();
    if phis.iter().any(|id| f.insts[id.index()].ops_len != 6) {
        return;
    }
    let latch = f.create_block();
    let (ops_start, ops_len) = f.push_operands(&[h.raw()]);
    let end = f.append_inst(
        latch,
        Inst {
            op: Opcode::Jump,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            flags: InstFlags::NONE,
            aux: 0,
        },
    );
    let uses = crate::passes::util::value_use_counts(f);
    let mut sink = Vec::new();
    for id in phis {
        let i = f.insts[id.index()];
        let x = incoming(f, i, left).unwrap();
        let y = incoming(f, i, right).unwrap();
        let start = incoming(f, i, pre).unwrap();
        let ty = f.value_type(i.result).unwrap();
        if x == y
            && uses[x.index()] == 2
            && let Some(add) = def(f, x)
            && add.op == Opcode::Add
            && f.inst_raw_operands(&add)[0] == i.result.raw()
            && const_int_of(f, ValueId::new(f.inst_raw_operands(&add)[1])).is_some()
            && lp
                .blocks
                .contains(&f.inst_links[f.values[x.index()].def as usize].block)
        {
            sink.push(x);
        }
        let next = if x == y {
            x
        } else {
            before(
                f,
                end,
                Opcode::Phi,
                ty,
                &[left.raw(), x.raw(), right.raw(), y.raw()],
                0,
            )
        };
        let (ops_start, ops_len) =
            f.push_operands(&[pre.raw(), start.raw(), latch.raw(), next.raw()]);
        f.insts[id.index()].ops_start = ops_start;
        f.insts[id.index()].ops_len = ops_len;
    }
    for x in sink {
        let id = InstId::new(f.values[x.index()].def);
        let add = f.insts[id.index()];
        f.unlink_inst(id);
        f.values[x.index()].def = f.insert_inst_before(end, add).raw();
    }
    for b in [left, right] {
        crate::passes::util::replace_terminator_target(f, b, h, latch);
    }
    f.recompute_cfg();
}
