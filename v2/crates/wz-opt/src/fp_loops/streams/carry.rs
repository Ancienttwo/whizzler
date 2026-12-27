//! Forward a store at index i into the read of i-1 on the next iteration.
//! The scalar recurrence is intentional. Adjacent iterations are dependent.
use super::*;

fn index(f: &Function, ptr: ValueId) -> Option<(ValueId, ValueId, ValueId)> {
    let (base, bytes) = binary(f, ptr, Opcode::PtrOffset)?;
    let (idx, shift) = binary(f, bytes, Opcode::Shl)?;
    (const_int_of(f, shift)? == (3, 64) && f.value_type(idx)? == I).then_some((base, idx, shift))
}

pub(super) fn forward(f: &mut Function, lp: &LoopInfo, p: &StreamPlan) -> Option<()> {
    // The preheader must unconditionally execute the first load. Only
    // one write, no metadata reads or side exits, no volatile operations.
    let pre = lp.preheader?;
    let pos = f.blocks[pre.index()].last_inst;
    if p.latch != p.header
        || p.second.is_some()
        || f.insts[pos.index()].op != Opcode::Jump
        || f.blocks[pre.index()].region.is_valid()
        || p.reads.iter().any(|&(_, varying)| !varying)
    {
        return None;
    }
    let (base, center, shift) = index(f, p.dst)?;
    let (a, b) = binary(f, center, Opcode::Add)?;
    let row = if a == p.iv {
        b
    } else if b == p.iv {
        a
    } else {
        return None;
    };
    let meta = f.value_meta(row)?;
    if !meta.flags.contains(ValueFlags::IS_PARAM)
        && f.inst_links[meta.def as usize].block == p.header
    {
        return None;
    }
    let (load, one) = p.ops.iter().find_map(|op| {
        if op.op != Opcode::Load {
            return None;
        }
        let ptr = ValueId::new(f.inst_raw_operands(op)[0]);
        let (src, idx, _) = index(f, ptr)?;
        let (x, one) = binary(f, idx, Opcode::Sub)?;
        (src == base && x == center && const_int_of(f, one)? == (1, 64)).then_some((op.result, one))
    })?;
    for v in [one, shift] {
        if f.inst_links[f.value_meta(v)?.def as usize].block == p.header {
            return None;
        }
    }
    let id = InstId::new(f.value_meta(load)?.def);
    let head = first_non_phi_inst(f, p.header)?;
    let start = before(f, pos, Opcode::Add, I, &[p.first.raw(), row.raw()], 0);
    let prev = before(f, pos, Opcode::Sub, I, &[start.raw(), one.raw()], 0);
    let bytes = before(f, pos, Opcode::Shl, I, &[prev.raw(), shift.raw()], 0);
    let ptr = before(
        f,
        pos,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[base.raw(), bytes.raw()],
        0,
    );
    let init = before(f, pos, Opcode::Load, F, &[ptr.raw(), 8], 0);
    let (ops_start, ops_len) =
        f.push_operands(&[pre.raw(), init.raw(), p.header.raw(), p.result.raw()]);
    f.insts[id.index()] = Inst {
        op: Opcode::Phi,
        flags: InstFlags::NONE,
        aux: 0,
        result: load,
        ops_start,
        ops_len,
    };
    latch_iv::move_inst_before(f, id, head);
    Some(())
}
