//! Convert a hot conditional exchange into two predicated addresses.
//! Stores through the skipped arm must not access the original pointers,
//! even when writing back the same bits. Direct them to a private slot.
use super::*;

fn inst(f: &Function, raw: u32) -> Option<&Inst> {
    let m = f.value_meta(ValueId::new(raw))?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    f.insts.get(m.def as usize)
}

fn compared(f: &Function, c: u32, a: u32, b: u32) -> bool {
    let Some(i) = inst(f, c) else { return false };
    if i.op != Opcode::ICmp || i.flags != InstFlags::NONE {
        return false;
    }
    let args = f.inst_raw_operands(i);
    args == [a, b] || args == [b, a]
}

fn find(f: &Function, g: &CfgInfo, bb: BlockId) -> Option<(u32, bool, [InstId; 2])> {
    let b = &f.blocks[bb.index()];
    let br = f.insts.get(b.last_inst.index())?;
    if br.op != Opcode::Branch || b.cold || b.region.is_valid() {
        return None;
    }
    let &[c, t, e] = f.inst_raw_operands(br) else {
        return None;
    };
    let t = BlockId::new(t);
    let e = BlockId::new(e);
    if t == e
        || t == bb
        || e == bb
        || g.preds(t) != [bb]
        || g.preds(e) != [bb]
        || t.index() == 0
        || e.index() == 0
    {
        return None;
    }
    let &[join] = g.succs(t) else { return None };
    if g.succs(e) != [join]
        || [t, e].iter().any(|&arm| {
            let blk = &f.blocks[arm.index()];
            blk.region.is_valid() || f.insts[blk.last_inst.index()].op != Opcode::Jump
        })
        || f.insts[f.blocks[join.index()].first_inst.index()].op == Opcode::Phi
    {
        return None;
    }
    let on_true = f.blocks[e.index()].first_inst == f.blocks[e.index()].last_inst;
    let (effect, empty) = if on_true { (t, e) } else { (e, t) };
    if f.blocks[empty.index()].first_inst != f.blocks[empty.index()].last_inst {
        return None;
    }
    let mut ids = f.block_insts(effect);
    let stores = [ids.next()?, ids.next()?];
    if ids.next()? != f.blocks[effect.index()].last_inst {
        return None;
    }
    let pair = |id: InstId| {
        let i = f.insts[id.index()];
        if i.op != Opcode::Store || i.flags != InstFlags::NONE {
            return None;
        }
        let &[ptr, val, align] = f.inst_raw_operands(&i) else {
            return None;
        };
        if align > 8
            || !matches!(
                f.value_type(ValueId::new(val)),
                Some(TypeId::I64 | TypeId::I32)
            )
        {
            return None;
        }
        let load = inst(f, val)?;
        if load.op != Opcode::Load || load.flags != InstFlags::NONE {
            return None;
        }
        Some((ptr, val, f.inst_raw_operands(load)[0]))
    };
    let (p, a, x) = pair(stores[0])?;
    let (q, b, y) = pair(stores[1])?;
    if p != y || q != x || p == q {
        return None;
    }
    // Unpredictable data-dependent order, possibly reversed by a second
    // boolean comparison. Both values must already feed the condition.
    let cond = inst(f, c)?;
    if !compared(f, c, a, b)
        && !(cond.op == Opcode::ICmp
            && cond.flags == InstFlags::NONE
            && f.inst_raw_operands(cond)
                .iter()
                .any(|&v| compared(f, v, a, b)))
    {
        return None;
    }
    Some((c, on_true, stores))
}

pub(super) fn convert(f: &mut Function, g: &CfgInfo, loops: &LoopForest) -> bool {
    let mut scratch = None;
    for lp in &loops.loops {
        if !lp.children.is_empty() || lp.parent.is_none() {
            continue;
        }
        for &bb in &lp.blocks {
            let Some((c, on_true, stores)) = find(f, g, bb) else {
                continue;
            };
            let term = f.blocks[bb.index()].last_inst;
            let sink = *scratch.get_or_insert_with(|| {
                let slot = f.create_slot(wz_ir::StackSlot {
                    size: 8,
                    align: 8,
                    addr_taken: true,
                    name: None,
                    scalable: false,
                });
                let result = f.alloc_value(f.insts.len() as u32, TypeId::PTR, ValueFlags::NONE);
                let (ops_start, ops_len) = f.push_operands(&[slot.raw()]);
                f.insert_inst_before(
                    f.blocks[0].last_inst,
                    Inst {
                        op: Opcode::AddrOfSlot,
                        flags: InstFlags::NONE,
                        aux: 0,
                        result,
                        ops_start,
                        ops_len,
                    },
                );
                result.raw()
            });
            for id in stores {
                let mut args = f.inst_raw_operands(&f.insts[id.index()]).to_vec();
                let ptr = args[0];
                let result = f.alloc_value(f.insts.len() as u32, TypeId::PTR, ValueFlags::NONE);
                let (ops_start, ops_len) = f.push_operands(&if on_true {
                    [c, ptr, sink]
                } else {
                    [c, sink, ptr]
                });
                f.insert_inst_before(
                    term,
                    Inst {
                        op: Opcode::Select,
                        flags: InstFlags::NONE,
                        aux: 0,
                        result,
                        ops_start,
                        ops_len,
                    },
                );
                args[0] = result.raw();
                let (start, len) = f.push_operands(&args);
                f.insts[id.index()].ops_start = start;
                f.insts[id.index()].ops_len = len;
            }
            let arm = f.inst_links[stores[0].index()].block;
            let (ops_start, ops_len) = f.push_operands(&[arm.raw()]);
            f.insts[term.index()] = Inst {
                op: Opcode::Jump,
                result: ValueId::INVALID,
                flags: InstFlags::NONE,
                aux: 0,
                ops_start,
                ops_len,
            };
            f.branch_weights.retain(|p| p.0 != bb);
        }
    }
    if scratch.is_some() {
        f.recompute_cfg();
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder};
    use wz_target::TargetSpec;

    #[test]
    fn both_exchange_directions_skip_original_stores_when_inactive() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let i = TypeId::I64;
        for (reverse, volatile) in [(false, false), (true, false), (false, true)] {
            let mut m = ModuleBuilder::new(target);
            let fid = m.declare_function("exchange", vec![i, i], vec![i], CallingConv::Rust);
            let mut b = m.build_function(fid);
            let [pre, outer, h, swap, skip, next, latch, exit] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let slot = b.create_slot(16, 8);
            let p = b.addr_of_slot(slot);
            let stride = b.const_int(i, 8);
            let q = b.ptr_offset(p, stride);
            let (a, c) = (b.param(0), b.param(1));
            b.store(p, a, 8);
            b.store(q, c, 8);
            let zero = b.const_int(i, 0);
            let one = b.const_int(i, 1);
            let count = b.const_int(i, 3);
            b.jump(outer);
            b.switch_to_block(outer);
            let (j_id, j) = b.phi(i, &[(pre, zero)]);
            b.jump(h);
            b.switch_to_block(h);
            let (k_id, k) = b.phi(i, &[(outer, zero)]);
            let x = b.load(p, i, 8);
            let y = b.load(q, i, 8);
            let cmp = b.icmp(ICmpPred::Slt, x, y);
            if reverse {
                b.branch(cmp, skip, swap);
            } else {
                b.branch(cmp, swap, skip);
            }
            b.switch_to_block(swap);
            b.store_with_flags(
                p,
                y,
                8,
                if volatile {
                    InstFlags::VOLATILE
                } else {
                    InstFlags::NONE
                },
            );
            b.store(q, x, 8);
            b.jump(next);
            b.switch_to_block(skip);
            b.jump(next);
            b.switch_to_block(next);
            let more = b.add(k, one);
            b.add_phi_incoming(k_id, next, more);
            let c = b.icmp(ICmpPred::Ult, more, count);
            b.branch(c, h, latch);
            b.switch_to_block(latch);
            let more = b.add(j, one);
            b.add_phi_incoming(j_id, latch, more);
            let c = b.icmp(ICmpPred::Ult, more, count);
            b.branch(c, outer, exit);
            b.switch_to_block(exit);
            let a = b.load(p, i, 8);
            let c = b.load(q, i, 8);
            let diff = b.sub(a, c);
            b.ret(&[diff]);
            b.finish();
            let module = m.finish();
            for args in [[1, 4], [7, 2], [-1, -1]] {
                let post = diff_check_pass(
                    &module,
                    &RangeInclusiveOptPass,
                    fid,
                    &args.map(InterpValue::i64),
                    OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                    InterpConfig::default(),
                )
                .unwrap();
                let f = post.defined_func(fid).unwrap();
                let selections = f
                    .insts
                    .iter()
                    .filter(|inst| {
                        inst.op == Opcode::Select && f.value_type(inst.result) == Some(TypeId::PTR)
                    })
                    .count();
                assert_eq!(selections, if volatile { 0 } else { 2 });
            }
        }
    }
}
