//! Stop a checked argmin/argmax search when no later candidate can improve it.
//! E.g. the first integer greater than a floor is the best possible minimum.
//! Skip only up to the first possible failure of the invariant bounds check.
use super::*;
use crate::passes::util::insert_const_int_before;

const I: TypeId = TypeId::I64;

fn incoming(f: &Function, bb: BlockId, v: ValueId, from: BlockId) -> Option<ValueId> {
    let (id, i) = def(f, v)?;
    if i.op != Opcode::Phi || i.ops_len != 4 || f.inst_links[id.index()].block != bb {
        return None;
    }
    f.phi_incomings(&i)
        .iter()
        .find(|p| p.0 == from)
        .map(|p| p.1)
}

fn compare(f: &Function, c: ValueId) -> Option<(ICmpPred, ValueId, ValueId)> {
    let (_, i) = def(f, c)?;
    if i.op != Opcode::ICmp {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(&i) else {
        return None;
    };
    Some((ICmpPred::from_u16(i.aux)?, ValueId::new(a), ValueId::new(b)))
}

fn branch(f: &Function, b: BlockId) -> Option<(ICmpPred, ValueId, ValueId, BlockId, BlockId)> {
    let i = f.insts[f.blocks[b.index()].last_inst.index()];
    if i.op != Opcode::Branch {
        return None;
    }
    let &[c, t, e] = f.inst_raw_operands(&i) else {
        return None;
    };
    let (pred, a, x) = compare(f, ValueId::new(c))?;
    Some((pred, a, x, BlockId::new(t), BlockId::new(e)))
}

// Match the adjacent data and length fields consumed by a checked
// slice access. A bound from a different array cannot cover this load.
fn same_descriptor(f: &Function, ptr: &Inst, len: ValueId) -> bool {
    let field = |load: &Inst| {
        let &[src, _] = f.inst_raw_operands(load) else {
            return None;
        };
        let (_, addr) = def(f, ValueId::new(src))?;
        let &[base, off] = f.inst_raw_operands(&addr) else {
            return None;
        };
        (load.op == Opcode::Load && addr.op == Opcode::PtrOffset)
            .then_some((base, const_int_of(f, ValueId::new(off))?.0))
    };
    let Some((base, offset)) = field(ptr) else {
        return false;
    };
    def(f, len)
        .and_then(|(_, l)| field(&l))
        .is_some_and(|(q, k)| q == base && offset.checked_add(8) == Some(k))
}

pub(super) fn shorten(f: &mut Function, cfg: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    let h = lp.header;
    let pre = lp.preheader?;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let (ICmpPred::Slt | ICmpPred::Ult, iv, end, guard, out) = branch(f, h)? else {
        return None;
    };
    let (ICmpPred::Ult, idx, len, body, fail) = branch(f, guard)? else {
        return None;
    };
    let (bound, candidate, threshold, take, latch) = branch(f, body)?;
    if latch != back
        || idx != iv
        || cfg.succs(take) != [back]
        || cfg.succs(back) != [h]
        || lp.blocks.contains(&out)
        || lp.blocks.contains(&fail)
        || cfg.preds(guard) != [h]
        || cfg.preds(body) != [guard]
        || cfg.preds(take) != [body]
        || cfg.preds(latch).len() != 2
        || cfg.preds(h).len() != 2
        || ![guard, body, take, latch]
            .iter()
            .all(|b| lp.blocks.contains(b))
        || f.value_type(iv) != Some(I)
        || f.value_type(candidate) != Some(I)
        || const_int_of(f, incoming(f, h, iv, pre)?)?.0 != 0
        || !(64..=i64::MAX as u128).contains(&const_int_of(f, end)?.0)
    {
        return None;
    }
    let next = incoming(f, h, iv, latch)?;
    let (iv_id, _) = def(f, iv)?;
    let (_, add) = def(f, next)?;
    let &[a, b] = f.inst_raw_operands(&add) else {
        return None;
    };
    if add.op != Opcode::Add || a != iv.raw() || const_int_of(f, ValueId::new(b))?.0 != 1 {
        return None;
    }
    // The length can come from a nonvolatile invariant location in the guard.
    // No loop instruction is allowed to write to that location.
    let outside = |v| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    if !outside(len) {
        let (_, i) = def(f, len)?;
        if i.op != Opcode::Load || !outside(ValueId::new(*f.inst_raw_operands(&i).first()?)) {
            return None;
        }
    }
    let limit = const_int_of(f, threshold)?.0 as i64;
    let (pred, stop, optimal) = match bound {
        ICmpPred::Sgt => (ICmpPred::Slt, ICmpPred::Sle, limit.checked_add(1)?),
        ICmpPred::Slt => (ICmpPred::Sgt, ICmpPred::Sge, limit.checked_sub(1)?),
        _ => return None,
    };
    // Every other carried value must be updated by the same strict test.
    // Equal candidates may not change even the index of the first match.
    let mut phi_inputs = Vec::new();
    let mut best = None;
    let mut condition = None;
    for id in f.block_insts(h) {
        let phi = f.insts[id.index()];
        if phi.op != Opcode::Phi {
            break;
        }
        let old = phi.result;
        if old == iv {
            continue;
        }
        let updated = incoming(f, h, old, back)?;
        phi_inputs.push((id, updated));
        if incoming(f, back, updated, body)? != old {
            return None;
        }
        let (_, sel) = def(f, incoming(f, back, updated, take)?)?;
        let &[c, t, e] = f.inst_raw_operands(&sel) else {
            return None;
        };
        if sel.op != Opcode::Select || e != old.raw() || *condition.get_or_insert(c) != c {
            return None;
        }
        let (p, x, y) = compare(f, ValueId::new(c))?;
        if (p, x) != (pred, candidate) {
            return None;
        }
        if y == old {
            if t != candidate.raw() {
                return None;
            }
            best = Some(updated);
        }
    }
    let best = best?;
    // At the normal exit even the counter is identical. We set it to the
    // exact limit reached by the original unit steps and run the header
    // once more. Only the failing bounds edge can observe body-local
    // values. When len is too short, jump to the first failure at len, never past it.
    let mut array_load = false;
    for &bb in &lp.blocks {
        if f.blocks[bb.index()].region.is_valid() {
            return None;
        }
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.op == Opcode::Load {
                let &[ptr, _] = f.inst_raw_operands(&i) else {
                    return None;
                };
                let ptr = ValueId::new(ptr);
                // A guard can read invariant metadata. The body may
                // read one element at the checked index. Reject auxiliary
                // streams, offset indices, and loads in conditional arms.
                if bb == guard && outside(ptr) && i.flags == InstFlags::NONE {
                    continue;
                } else if bb == body && !array_load && f.value_type(i.result) == Some(I) {
                    let (_, addr) = def(f, ptr)?;
                    let &[base, offset] = f.inst_raw_operands(&addr) else {
                        return None;
                    };
                    let (read, ptr_load) = def(f, ValueId::new(base))?;
                    let (_, scale) = def(f, ValueId::new(offset))?;
                    let &[j, shift] = f.inst_raw_operands(&scale) else {
                        return None;
                    };
                    if addr.op != Opcode::PtrOffset
                        || ptr_load.op != Opcode::Load
                        || f.inst_links[read.index()].block != guard
                        || scale.op != Opcode::Shl
                        || j != iv.raw()
                        || const_int_of(f, ValueId::new(shift))?.0 != 3
                        || !same_descriptor(f, &ptr_load, len)
                    {
                        return None;
                    }
                    array_load = true;
                } else {
                    return None;
                }
            }
            if i.flags != InstFlags::NONE
                || !matches!(
                    i.op,
                    Opcode::Phi
                        | Opcode::ICmp
                        | Opcode::Branch
                        | Opcode::Jump
                        | Opcode::Select
                        | Opcode::Load
                        | Opcode::Add
                        | Opcode::Sub
                        | Opcode::Mul
                        | Opcode::And
                        | Opcode::Or
                        | Opcode::Xor
                        | Opcode::Shl
                        | Opcode::AShr
                        | Opcode::LShr
                        | Opcode::PtrOffset
                        | Opcode::ConstInt
                        | Opcode::ConstZero
                )
            {
                return None;
            }
        }
    }
    let site = f.blocks[back.index()].last_inst;
    let cut = insert_const_int_before(f, site, I, optimal as u64 as u128);
    let done = emit(
        f,
        site,
        Opcode::ICmp,
        TypeId::I1,
        stop as u16,
        &[best.raw(), cut.raw()],
    );
    let safe = emit(
        f,
        site,
        Opcode::ICmp,
        TypeId::I1,
        ICmpPred::Uge as u16,
        &[len.raw(), end.raw()],
    );
    let cut_end = emit(
        f,
        site,
        Opcode::Select,
        I,
        0,
        &[safe.raw(), end.raw(), len.raw()],
    );
    // A rare shortcut must not serialize the next load on the result
    // of the current load. Keep the ordinary backedge a unit stride.
    phi_inputs.push((iv_id, cut_end));
    f.unlink_inst(site);
    let mut b = FunctionBuilder::new(f);
    let shortcut = b.create_block();
    b.switch_to_block(back);
    b.branch(done, shortcut, h);
    b.switch_to_block(shortcut);
    b.jump(h);
    for (id, val) in phi_inputs {
        b.add_phi_incoming(id, shortcut, val);
    }
    Some(())
}
