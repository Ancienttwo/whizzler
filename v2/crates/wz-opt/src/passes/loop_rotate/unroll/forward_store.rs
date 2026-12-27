//! Carry the previous store across a unit-stride loop instead of loading
//! it again. Seed from the first element only for a guaranteed first trip.
use super::*;

const I: TypeId = TypeId::I64;

fn binary(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let (_, i) = def(f, v)?;
    if i.op != op {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(&i) else {
        return None;
    };
    Some((ValueId::new(a), ValueId::new(b)))
}

fn address(f: &Function, ptr: u32) -> Option<(ValueId, ValueId)> {
    let (base, offset) = binary(f, ValueId::new(ptr), Opcode::PtrOffset)?;
    let (idx, k) = binary(f, offset, Opcode::Shl)?;
    (const_int_of(f, k)?.0 == 3 && f.value_type(idx) == Some(I)).then_some((base, idx))
}

// A rolling update often reads or initializes element zero just before
// entering the loop. Reuse that exact value, stopping at any unknown
// memory effect. This avoids speculating a load past another operation.
fn seed(f: &Function, at: InstId, base: ValueId, ty: TypeId) -> Option<ValueId> {
    let mut prev = f.inst_links[at.index()].prev;
    for _ in 0..12 {
        let i = f.insts.get(prev.index())?;
        if i.flags != InstFlags::NONE {
            return None;
        }
        match i.op {
            Opcode::Load | Opcode::Store => {
                let ops = f.inst_raw_operands(i);
                let ptr = ValueId::new(ops[0]);
                let same = ptr == base
                    || binary(f, ptr, Opcode::PtrOffset).is_some_and(|(b, k)| {
                        b == base && const_int_of(f, k).is_some_and(|v| v.0 == 0)
                    });
                if same {
                    let v = if i.op == Opcode::Load {
                        i.result
                    } else {
                        ValueId::new(ops[1])
                    };
                    return (f.value_type(v) == Some(ty)).then_some(v);
                }
                if i.op == Opcode::Store {
                    return None;
                }
            }
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Shl
            | Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::PtrOffset => {}
            _ => return None,
        }
        prev = f.inst_links[prev.index()].prev;
    }
    None
}

pub(super) fn run(f: &mut Function, cfg: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    let h = lp.header;
    let p = lp.preheader?;
    let &[b] = lp.latches.as_slice() else {
        return None;
    };
    let at = f.blocks[p.index()].last_inst;
    if cfg.preds(h).len() != 2
        || cfg.preds(b) != [h]
        || cfg.succs(b) != [h]
        || f.insts[at.index()].op != Opcode::Jump
        || f.blocks[p.index()].region.is_valid()
        || lp
            .blocks
            .iter()
            .any(|q| f.blocks[q.index()].region.is_valid())
    {
        return None;
    }
    let mut header = f
        .block_insts(h)
        .skip_while(|id| f.insts[id.index()].op == Opcode::Phi);
    let cmpid = header.next()?;
    let cmp = f.insts[cmpid.index()];
    let br = f.insts[header.next()?.index()];
    if header.next().is_some()
        || cmp.op != Opcode::ICmp
        || br.op != Opcode::Branch
        || !matches!(ICmpPred::from_u16(cmp.aux)?, ICmpPred::Slt | ICmpPred::Ult)
    {
        return None;
    }
    let &[c, y, n] = f.inst_raw_operands(&br) else {
        return None;
    };
    if c != cmp.result.raw() || y != b.raw() || lp.blocks.contains(&BlockId::new(n)) {
        return None;
    }
    let &[x, end] = f.inst_raw_operands(&cmp) else {
        return None;
    };
    if !(2..=i64::MAX as u128).contains(&const_int_of(f, ValueId::new(end))?.0) {
        return None;
    }
    let iv = ValueId::new(x);
    let (id, phi) = def(f, iv)?;
    if phi.op != Opcode::Phi || phi.ops_len != 4 || f.inst_links[id.index()].block != h {
        return None;
    }
    let inc = f.phi_incomings(&phi);
    let get = |bb| inc.iter().find(|e| e.0 == bb).map(|e| e.1);
    if const_int_of(f, get(p)?)? != (1, 64) {
        return None;
    }
    let (counter, step) = binary(f, get(b)?, Opcode::Add)?;
    if counter != iv || const_int_of(f, step)?.0 != 1 {
        return None;
    }

    // No other effects, including fences or potentially unwinding calls,
    // can intervene between the store and the load on the next iteration.
    let mut store = None;
    for id in f.block_insts(b) {
        let i = f.insts[id.index()];
        if i.flags != InstFlags::NONE {
            return None;
        }
        match i.op {
            Opcode::Store if store.is_none() => store = Some(i),
            Opcode::Load
            | Opcode::Select
            | Opcode::Jump
            | Opcode::ICmp
            | Opcode::FCmp
            | Opcode::PtrOffset
            | Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::ConstFloat
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Neg
            | Opcode::And
            | Opcode::Xor
            | Opcode::Or
            | Opcode::FAdd
            | Opcode::FSub
            | Opcode::FMul
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr => {}
            _ => return None,
        }
    }
    let &[ptr, value, _] = f.inst_raw_operands(&store?) else {
        return None;
    };
    let (base, index) = address(f, ptr)?;
    let meta = f.value_meta(base)?;
    if iv != index
        || (!meta.flags.contains(ValueFlags::IS_PARAM)
            && lp.blocks.contains(&f.inst_links[meta.def as usize].block))
    {
        return None;
    }
    let ty = f.value_type(ValueId::new(value))?;
    if !matches!(ty, TypeId::I64 | TypeId::F64) {
        return None;
    }
    let (site, load, align) = f.block_insts(b).find_map(|id| {
        let i = f.insts[id.index()];
        if i.op != Opcode::Load || f.value_type(i.result) != Some(ty) {
            return None;
        }
        let &[ptr, align] = f.inst_raw_operands(&i) else {
            return None;
        };
        let (src, k) = address(f, ptr)?;
        let (idx, one) = binary(f, k, Opcode::Sub)?;
        (src == base && idx == iv && const_int_of(f, one)?.0 == 1).then_some((id, i.result, align))
    })?;
    let mut earlier_load = false;
    for id in f.block_insts(b).take_while(|&id| id != site) {
        match f.insts[id.index()].op {
            Opcode::Store => return None,
            Opcode::Load => earlier_load = true,
            _ => {}
        }
    }
    let init = if let Some(v) = seed(f, at, base, ty) {
        v
    } else if earlier_load {
        return None;
    } else {
        emit(f, at, Opcode::Load, ty, 0, &[base.raw(), align])
    };
    let carried = emit(
        f,
        cmpid,
        Opcode::Phi,
        ty,
        0,
        &[p.raw(), init.raw(), b.raw(), value],
    );
    // The only edge out is the header's zero-trip test, so there can be
    // no uses of the original body-local load outside these two blocks.
    for bb in [h, b] {
        for id in f.block_insts(bb).collect::<Vec<_>>() {
            replace_use_in_inst(f, id, load, carried);
        }
    }
    unlink_inst_clean(f, site);
    Some(())
}
