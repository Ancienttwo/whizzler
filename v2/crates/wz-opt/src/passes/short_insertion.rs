//! A bounded insertion loop builds a sorted prefix one item at a time.
//! With a small fixed upper bound, carry that prefix in registers and
//! insert by compare/select. Publish it before each following input read,
//! so a source overlapping the destination still sees the same values.
use super::*;
use crate::passes::util::rename_phi_pred;

const I: TypeId = TypeId::I64;
struct Plan {
    header: BlockId,
    exit: BlockId,
    index: ValueId,
    count: usize,
    source: Vec<Inst>,
    item: ValueId,
    base: ValueId,
    order: u16,
}

fn analyze(f: &Function, cfg: &CfgInfo, lp: &LoopInfo) -> Option<Plan> {
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    if lp.blocks.len() != 8
        || lp.children.len() != 1
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid() || f.blocks[b.index()].cold)
    {
        return None;
    }
    let h = lp.header;
    let &[p, q] = cfg.preds(h) else { return None };
    let pre = if p == latch {
        q
    } else if q == latch {
        p
    } else {
        return None;
    };
    let defs = |v: ValueId| {
        let m = f.value_meta(v)?;
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        f.insts.get(m.def as usize)
    };
    let jump = |bb: BlockId| {
        let t = f.insts[f.blocks[bb.index()].last_inst.index()];
        (t.op == Opcode::Jump).then(|| BlockId::new(f.inst_raw_operands(&t)[0]))
    };
    let cmp = |bb: BlockId| {
        let t = f.insts[f.blocks[bb.index()].last_inst.index()];
        let &[c, a, b] = f.inst_raw_operands(&t) else {
            return None;
        };
        let i = defs(ValueId::new(c))?;
        if t.op != Opcode::Branch || i.op != Opcode::ICmp {
            return None;
        }
        let &[x, y] = f.inst_raw_operands(i) else {
            return None;
        };
        Some((
            ICmpPred::from_u16(i.aux)?,
            ValueId::new(x),
            ValueId::new(y),
            BlockId::new(a),
            BlockId::new(b),
        ))
    };
    let phi = |bb: BlockId, init: BlockId, back: BlockId| {
        let i = f.insts[f.blocks[bb.index()].first_inst.index()];
        if i.op != Opcode::Phi || i.ops_len != 4 || f.value_type(i.result) != Some(I) {
            return None;
        }
        let inc = f.phi_incomings(&i);
        Some((
            i.result,
            inc.iter().find(|p| p.0 == init)?.1,
            inc.iter().find(|p| p.0 == back)?.1,
        ))
    };
    let bin = |v, op| {
        let i = defs(v)?;
        let &[a, b] = f.inst_raw_operands(i) else {
            return None;
        };
        (i.op == op && i.flags == InstFlags::NONE).then_some((ValueId::new(a), ValueId::new(b)))
    };
    let one = |v| const_int_of(f, v) == Some((1, 64));
    let zero = |v| const_int_of(f, v) == Some((0, 64));
    let (index, first, next) = phi(h, pre, latch)?;
    let (pred, x, n, source, exit) = cmp(h)?;
    let count = const_int_of(f, n)?.0;
    if !matches!(pred, ICmpPred::Slt | ICmpPred::Ult)
        || !zero(first)
        || x != index
        || !(3..=12).contains(&count)
        || !bin(next, Opcode::Add).is_some_and(|(x, y)| x == index && one(y))
        || lp.blocks.contains(&exit)
        || cfg.preds(exit) != [h]
        || jump(latch) != Some(h)
        || !lp.blocks.contains(&source)
    {
        return None;
    }
    let inner = jump(source)?;
    let (pred, j, z, check, empty) = cmp(inner)?;
    if !matches!(pred, ICmpPred::Sgt | ICmpPred::Ugt) || !zero(z) || jump(empty) != Some(latch) {
        return None;
    }
    let (order, item, old, shift, stop) = cmp(check)?;
    if !matches!(
        order,
        ICmpPred::Slt | ICmpPred::Ult | ICmpPred::Sgt | ICmpPred::Ugt
    ) || jump(stop) != Some(latch)
        || jump(shift) != Some(inner)
    {
        return None;
    }
    let shape = [h, source, inner, check, empty, stop, shift, latch];
    if shape.iter().copied().collect::<FxHashSet<_>>().len() != 8
        || !lp.blocks.iter().all(|b| shape.contains(b))
    {
        return None;
    }
    let (counter, start, previous) = phi(inner, source, shift)?;
    if counter != j
        || start != index
        || !bin(previous, Opcode::Sub).is_some_and(|(a, b)| a == j && one(b))
    {
        return None;
    }
    let address = |addr, idx| {
        let (base, scaled) = bin(addr, Opcode::PtrOffset)?;
        let (v, scale) = bin(scaled, Opcode::Shl)?;
        (v == idx && const_int_of(f, scale) == Some((3, 64))).then_some(base)
    };
    let load = defs(old)?;
    if load.op != Opcode::Load
        || f.inst_links[f.value_meta(old)?.def as usize].block != check
        || f.value_type(old) != Some(I)
        || f.value_type(item) != Some(I)
    {
        return None;
    }
    let base = address(ValueId::new(f.inst_raw_operands(load)[0]), previous)?;
    if let Some(m) = f.value_meta(base)
        && !m.flags.contains(ValueFlags::IS_PARAM)
        && lp.blocks.contains(&f.inst_links[m.def as usize].block)
    {
        return None;
    }
    // Require the exact read/shift/insert effect sequence. Every element
    // of the prefix has already been written by this same loop. There are
    // no intervening calls, fences, volatile accesses or other writes.
    let mut inputs = Vec::new();
    let mut stores = 0;
    for &bb in &lp.blocks {
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.flags != InstFlags::NONE {
                return None;
            }
            match i.op {
                Opcode::Jump | Opcode::Branch => continue,
                Opcode::Store => {
                    let &[addr, val, 8] = f.inst_raw_operands(&i) else {
                        return None;
                    };
                    let want = if bb == shift {
                        old
                    } else if bb == latch {
                        item
                    } else {
                        return None;
                    };
                    if val != want.raw() || address(ValueId::new(addr), j) != Some(base) {
                        return None;
                    }
                    stores += 1;
                    continue;
                }
                Opcode::Load => {
                    if !((bb == check && i.result == old) || (bb == source && i.result == item)) {
                        return None;
                    }
                }
                Opcode::Phi if i.result == j || i.result == index => {}
                Opcode::PtrOffset
                | Opcode::Shl
                | Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::ICmp
                | Opcode::And
                | Opcode::Or
                | Opcode::Xor => {}
                Opcode::SDiv | Opcode::UDiv | Opcode::SRem | Opcode::URem if bb == source => {}
                _ => return None,
            }
            if bb == source {
                // Source expressions may depend only on the outer index
                // and values available at entry to this insertion loop.
                let mut valid = true;
                for_each_inst_value_use(f, &i, |v| {
                    if let Some(m) = f.value_meta(v)
                        && !m.flags.contains(ValueFlags::IS_PARAM)
                        && lp.blocks.contains(&f.inst_links[m.def as usize].block)
                        && v != index
                        && f.inst_links[m.def as usize].block != source
                    {
                        valid = false;
                    }
                });
                if !valid {
                    return None;
                }
                inputs.push(i);
            }
        }
    }
    if stores != 2
        || !inputs
            .iter()
            .any(|i| i.result == item && i.op == Opcode::Load)
        || inputs.len() > 20
        || f.block_insts(shift)
            .filter(|id| f.insts[id.index()].op == Opcode::Store)
            .count()
            != 1
    {
        return None;
    }
    for &bb in cfg.rpo() {
        if lp.blocks.contains(&bb) {
            continue;
        }
        for id in f.block_insts(bb) {
            let mut used = false;
            for_each_inst_value_use(f, &f.insts[id.index()], |v| {
                if let Some(m) = f.value_meta(v)
                    && !m.flags.contains(ValueFlags::IS_PARAM)
                    && lp.blocks.contains(&f.inst_links[m.def as usize].block)
                {
                    used = true;
                }
            });
            if used {
                return None;
            }
        }
    }
    Some(Plan {
        header: h,
        exit,
        index,
        count: count as usize,
        source: inputs,
        item,
        base,
        order: order as u16,
    })
}

fn emit(f: &mut Function, p: Plan) {
    let bb = f.create_block();
    rename_phi_pred(f, p.exit, p.header, bb);
    replace_terminator_target(f, p.header, p.exit, bb);
    // The header has no effects. Redirect the first test to the straight
    // line block, leaving the old body to the ordinary CFG cleanup.
    let term = f.blocks[p.header.index()].last_inst;
    let zero = insert_const_int_before(f, term, TypeId::I1, 0);
    f.operand_pool[f.insts[term.index()].ops_start as usize] = zero.raw();
    let emit = |f: &mut Function, op: Opcode, ty: TypeId, args: &[u32], aux| {
        let result = if ty == TypeId::VOID {
            ValueId::INVALID
        } else {
            f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE)
        };
        let (ops_start, ops_len) = f.push_operands(args);
        f.append_inst(
            bb,
            Inst {
                op,
                result,
                flags: InstFlags::NONE,
                aux,
                ops_start,
                ops_len,
            },
        );
        result
    };
    let mut prefix = vec![];
    let mut ptrs = vec![];
    for k in 0..p.count {
        let idx = insert_const_int_before(f, term, I, k as u128);
        let offset = insert_const_int_before(f, term, I, (k * 8) as u128);
        let mut map = FxHashMap::default();
        map.insert(p.index, idx);
        for &inst in &p.source {
            clone_inst_into(f, bb, inst, &mut map);
        }
        let mut x = map[&p.item];
        ptrs.push(emit(
            f,
            Opcode::PtrOffset,
            TypeId::PTR,
            &[p.base.raw(), offset.raw()],
            0,
        ));
        prefix.push(x);
        for j in (0..k).rev() {
            let y = prefix[j];
            let c = emit(f, Opcode::ICmp, TypeId::I1, &[x.raw(), y.raw()], p.order);
            prefix[j + 1] = emit(f, Opcode::Select, I, &[c.raw(), y.raw(), x.raw()], 0);
            x = emit(f, Opcode::Select, I, &[c.raw(), x.raw(), y.raw()], 0);
        }
        prefix[0] = x;
        for (&addr, &v) in ptrs.iter().zip(&prefix) {
            emit(f, Opcode::Store, TypeId::VOID, &[addr.raw(), v.raw(), 8], 0);
        }
    }
    emit(f, Opcode::Jump, TypeId::VOID, &[p.exit.raw()], 0);
    f.recompute_cfg();
}

pub(super) fn run(f: &mut Function, analyses: &mut FunctionAnalysisCache) -> bool {
    let (cfg, _, loops) = analyses.cfg_dom_loops(f);
    for lp in &loops.loops {
        if let Some(plan) = analyze(f, cfg, lp) {
            emit(f, plan);
            analyses.invalidate(PreservedAnalyses::NONE);
            return true;
        }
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
    fn fixed_insertion_matches_overlapping_and_separate_sources() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (n, volatile, order) in [
            (3, false, ICmpPred::Sgt),
            (8, false, ICmpPred::Slt),
            (12, false, ICmpPred::Ult),
            (13, false, ICmpPred::Slt),
            (8, true, ICmpPred::Slt),
        ] {
            let mut m = ModuleBuilder::new(target);
            let fid = m.declare_function("ordered", vec![I, I], vec![I], CallingConv::Rust);
            let mut b = m.build_function(fid);
            let [entry, h, read, inner, check, shift, done, stop, write, exit] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let limit = b.const_int(I, n);
            let slot = b.create_slot(32 * 8, 8);
            let base = b.addr_of_slot(slot);
            let mut locs = vec![];
            for j in 0..32 {
                let k = b.const_int(I, j * 8);
                let p = b.ptr_offset(base, k);
                let v = b.const_int(I, (((19 * j) % 13) as i64 - 6) as u64 as u128);
                b.store(p, v, 8);
                locs.push(p);
            }
            let src = b.ptr_offset(base, b.param(0));
            let dst = b.ptr_offset(base, b.param(1));
            b.jump(h);
            b.switch_to_block(h);
            let (id, i) = b.phi(I, &[(entry, zero)]);
            let more = b.icmp(ICmpPred::Slt, i, limit);
            b.branch(more, read, exit);
            b.switch_to_block(read);
            let next = b.add(i, one);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, i, three);
            let from = b.ptr_offset(src, off);
            let value = b.load(from, I, 8);
            b.jump(inner);
            b.switch_to_block(inner);
            let (jid, j) = b.phi(I, &[(read, i)]);
            let nonzero = b.icmp(ICmpPred::Sgt, j, zero);
            b.branch(nonzero, check, done);
            b.switch_to_block(check);
            let before = b.sub(j, one);
            let offset = b.binop(Opcode::Shl, InstFlags::NONE, before, three);
            let ptr = b.ptr_offset(dst, offset);
            let old = b.load(ptr, I, 8);
            let swap = b.icmp(order, value, old);
            b.branch(swap, shift, stop);
            b.switch_to_block(shift);
            let offset = b.binop(Opcode::Shl, InstFlags::NONE, j, three);
            let ptr = b.ptr_offset(dst, offset);
            b.store_with_flags(
                ptr,
                old,
                8,
                if volatile {
                    InstFlags::VOLATILE
                } else {
                    InstFlags::NONE
                },
            );
            b.jump(inner);
            b.add_phi_incoming(jid, shift, before);
            b.switch_to_block(done);
            b.jump(write);
            b.switch_to_block(stop);
            b.jump(write);
            b.switch_to_block(write);
            let offset = b.binop(Opcode::Shl, InstFlags::NONE, j, three);
            let ptr = b.ptr_offset(dst, offset);
            b.store(ptr, value, 8);
            b.jump(h);
            b.add_phi_incoming(id, write, next);
            b.switch_to_block(exit);
            let mut result = zero;
            for ptr in locs {
                let v = b.load(ptr, I, 8);
                let a = b.mul(result, limit);
                result = b.add(a, v);
            }
            b.ret(&[result]);
            b.finish();
            let m = m.finish();
            for (a, d) in [(0, 0), (8, 0), (0, 8), (128, 0), (0, 128)] {
                let after = diff_check_pass(
                    &m,
                    &SmallConstLoopUnrollPass,
                    fid,
                    &[InterpValue::i64(a), InterpValue::i64(d)],
                    OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                    InterpConfig::default(),
                )
                .unwrap();
                let f = after.defined_func(fid).unwrap();
                assert_eq!(
                    f.insts.iter().any(|i| i.op == Opcode::Select),
                    n <= 12 && !volatile
                );
            }
        }
    }
}
