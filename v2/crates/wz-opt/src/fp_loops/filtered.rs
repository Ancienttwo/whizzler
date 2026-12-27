//! Reuse an immutable filter across adjacent small counted loops. Record
//! successful indices in a bitset on the first pass and visit them in order
//! on the second. Always include the last index so exhausting the search
//! preserves *all* final scalar definitions, even when the mask was empty.
use super::*;
use crate::analysis::{CfgInfo, LoopForest};
use crate::passes::util::{const_int_of, insert_const_int_before};
const I: TypeId = TypeId::I64;

struct Fold {
    entry: BlockId,
    head: BlockId,
    latch: BlockId,
    exit: BlockId,
    iv: InstId,
    cond: ValueId,
    base: ValueId,
    bound: u128,
}

fn fold(f: &Function, g: &CfgInfo, lp: &LoopInfo) -> Option<Fold> {
    let head = lp.header;
    let entry = lp.preheader?;
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    if !(4..=12).contains(&lp.blocks.len())
        || !lp.children.is_empty()
        || g.preds(head).len() != 2
        || f.blocks[entry.index()].region.is_valid()
        || f.insts[f.blocks[entry.index()].last_inst.index()].op != Opcode::Jump
    {
        return None;
    }
    let mut code = f.block_insts(head);
    let iv = code.next()?;
    let phi = f.insts[iv.index()];
    let state = f.insts[code.next()?.index()];
    let [inc, shift, ptr, load, test, br] = code
        .take(7)
        .map(|id| f.insts[id.index()])
        .collect::<Vec<_>>()[..]
    else {
        return None;
    };
    if phi.op != Opcode::Phi
        || state.op != Opcode::Phi
        || f.value_type(phi.result)? != I
        || const_int_of(f, incoming(f, phi, entry)?)? != (0, 64)
        || incoming(f, phi, latch)? != inc.result
        || inc.op != Opcode::Add
        || shift.op != Opcode::Shl
        || load.op != Opcode::Load
        || f.value_type(load.result)? != I
        || test.op != Opcode::ICmp
        || test.aux != ICmpPred::Eq as u16
        || br.op != Opcode::Branch
    {
        return None;
    }
    let &[v, k] = f.inst_raw_operands(&inc) else {
        return None;
    };
    let (base, index, 3) = fields::parts(f, ptr)? else {
        return None;
    };
    let &[lhs, rhs] = f.inst_raw_operands(&test) else {
        return None;
    };
    let &[c, active, skip] = f.inst_raw_operands(&br) else {
        return None;
    };
    let skip = BlockId::new(skip);
    if v != phi.result.raw()
        || const_int_of(f, ValueId::new(k))? != (1, 64)
        || index != phi.result
        || f.inst_raw_operands(&load) != [ptr.result.raw(), 8]
        || lhs != load.result.raw()
        || const_int_of(f, ValueId::new(rhs))? != (0, 64)
        || c != test.result.raw()
        || active == skip.raw()
        || !lp.blocks.contains(&skip)
        || g.preds(skip) != [head]
        || f.block_insts(skip).count() != 1
    {
        return None;
    }
    let miss = f.insts[f.blocks[skip.index()].last_inst.index()];
    if miss.op != Opcode::Jump || f.inst_raw_operands(&miss) != [latch.raw()] {
        return None;
    }
    let [merge, cmp, back] = f
        .block_insts(latch)
        .take(4)
        .map(|id| f.insts[id.index()])
        .collect::<Vec<_>>()[..]
    else {
        return None;
    };
    if merge.op != Opcode::Phi
        || incoming(f, merge, skip)? != state.result
        || incoming(f, state, latch)? != merge.result
        || cmp.op != Opcode::ICmp
        || cmp.aux != ICmpPred::Slt as u16
        || back.op != Opcode::Branch
    {
        return None;
    }
    let &[next, end] = f.inst_raw_operands(&cmp) else {
        return None;
    };
    let &[cond, target, exit] = f.inst_raw_operands(&back) else {
        return None;
    };
    let (bound, 64) = const_int_of(f, ValueId::new(end))? else {
        return None;
    };
    if next != inc.result.raw()
        || cond != cmp.result.raw()
        || target != head.raw()
        || !(8..=64).contains(&bound)
        || lp.blocks.contains(&BlockId::new(exit))
    {
        return None;
    }
    Some(Fold {
        head,
        entry,
        latch,
        exit: BlockId::new(exit),
        iv,
        cond: test.result,
        base,
        bound,
    })
}

fn read_only(f: &Function, bb: BlockId) -> bool {
    !f.blocks[bb.index()].region.is_valid()
        && f.block_insts(bb).all(|id| {
            let i = f.insts[id.index()];
            i.flags == InstFlags::NONE
                && matches!(
                    i.op,
                    Opcode::Phi
                        | Opcode::Add
                        | Opcode::Sub
                        | Opcode::Mul
                        | Opcode::Shl
                        | Opcode::PtrOffset
                        | Opcode::Load
                        | Opcode::SIToFP
                        | Opcode::FAdd
                        | Opcode::FSub
                        | Opcode::FMul
                        | Opcode::FDiv
                        | Opcode::ICmp
                        | Opcode::FCmp
                        | Opcode::Branch
                        | Opcode::Jump
                        | Opcode::SRem
                )
        })
}

fn emit(f: &mut Function, a: Fold, b: Fold) {
    let first = f.blocks[a.entry.index()].last_inst;
    let marker = insert_const_int_before(f, first, I, 1 << (a.bound - 1));
    let one = insert_const_int_before(f, first, I, 1);
    let ph = first_non_phi_inst(f, a.head).unwrap();
    let bits = before(f, ph, Opcode::Phi, I, &[a.entry.raw(), marker.raw()], 0);
    let last = f.blocks[a.head.index()].last_inst;
    let flag = before(f, last, Opcode::ZExt, I, &[a.cond.raw()], 0);
    let idx = f.insts[a.iv.index()].result;
    let bit = before(f, last, Opcode::Shl, I, &[flag.raw(), idx.raw()], 0);
    let mask = before(f, last, Opcode::Or, I, &[bits.raw(), bit.raw()], 0);
    add_edge(f, bits, a.latch, mask);

    let setup = f.blocks[b.entry.index()].last_inst;
    let start = before(f, setup, Opcode::Ctz, I, &[mask.raw()], 0);
    let pos = first_non_phi_inst(f, b.head).unwrap();
    let live = before(f, pos, Opcode::Phi, I, &[b.entry.raw(), mask.raw()], 0);
    let dec = before(f, pos, Opcode::Sub, I, &[live.raw(), one.raw()], 0);
    let rest = before(f, pos, Opcode::And, I, &[live.raw(), dec.raw()], 0);
    let next = before(f, pos, Opcode::Ctz, I, &[rest.raw()], 0);
    add_edge(f, live, b.latch, rest);
    let (ops_start, ops_len) =
        f.push_operands(&[b.entry.raw(), start.raw(), b.latch.raw(), next.raw()]);
    f.insts[b.iv.index()].ops_start = ops_start;
    f.insts[b.iv.index()].ops_len = ops_len;
}

pub(super) fn transform(
    f: &mut Function,
    g: &CfgInfo,
    loops: &LoopForest,
    lp: &LoopInfo,
) -> Option<()> {
    lp.parent?;
    let b = fold(f, g, lp)?;
    let &[last] = g.preds(b.entry) else {
        return None;
    };
    let first = &loops.loops[loops.block_loop[last.index()]?.index()];
    if first.parent != lp.parent || first.id == lp.id {
        return None;
    }
    let a = fold(f, g, first)?;
    // Only the producer's normal latch may enter the second preheader.
    // Calls, writes and volatile reads anywhere in either scan rule out reuse.
    if a.exit != b.entry
        || a.latch != last
        || a.bound != b.bound
        || a.base != b.base
        || !read_only(f, b.entry)
        || !first
            .blocks
            .iter()
            .chain(&lp.blocks)
            .all(|&bb| read_only(f, bb))
    {
        return None;
    }
    emit(f, a, b);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::DomTree;
    use crate::fuzz::diff_check_module;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::TargetSpec;

    #[test]
    fn skips_only_unchanged_masks_and_keeps_the_last_iteration() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (n, clobber) in [(8, false), (64, false), (16, true), (65, false)] {
            let mut m = ModuleBuilder::new(target);
            let fid = m.declare_function("filtered", vec![I], vec![I], CallingConv::Rust);
            let mut b = m.build_function(fid);
            let [entry, pre, between, finish, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let pattern = b.param(0);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let two = b.const_int(I, 2);
            let three = b.const_int(I, 3);
            let k = b.const_int(I, 137);
            let bound = b.const_int(I, n);
            let slot = b.create_slot(n as u32 * 8, 8);
            let base = b.addr_of_slot(slot);
            for j in 0..n {
                let off = b.const_int(I, j * 8);
                let ptr = b.ptr_offset(base, off);
                let mask = b.const_int(I, 1 << (j % 64));
                let x = b.binop(Opcode::And, InstFlags::NONE, pattern, mask);
                b.store(ptr, x, 8);
            }
            b.jump(pre);
            b.switch_to_block(pre);
            let (it, round) = b.phi(I, &[(entry, zero)]);
            let mut seed = zero;
            let mut final_index = zero;
            let mut second = pre;
            for (from, to) in [(pre, between), (between, finish)] {
                let [head, yes, no, latch] = std::array::from_fn(|_| b.create_block());
                if from == between {
                    second = head;
                    if clobber {
                        b.store(base, zero, 8);
                    }
                }
                b.jump(head);
                b.switch_to_block(head);
                let (ix, i) = b.phi(I, &[(from, zero)]);
                let (acc, h) = b.phi(I, &[(from, seed)]);
                let next = b.add(i, one);
                let offset = b.binop(Opcode::Shl, InstFlags::NONE, i, three);
                let ptr = b.ptr_offset(base, offset);
                let value = b.load(ptr, I, 8);
                let ok = b.icmp(ICmpPred::Eq, value, zero);
                b.branch(ok, yes, no);
                b.switch_to_block(yes);
                let product = b.mul(h, k);
                let hash = b.add(product, i);
                b.jump(latch);
                b.switch_to_block(no);
                b.jump(latch);
                b.switch_to_block(latch);
                let (_, s) = b.phi(I, &[(yes, hash), (no, h)]);
                let cont = b.icmp(ICmpPred::Slt, next, bound);
                b.branch(cont, head, to);
                b.add_phi_incoming(ix, latch, next);
                b.add_phi_incoming(acc, latch, s);
                b.switch_to_block(to);
                seed = s;
                final_index = i;
            }
            let next = b.add(round, one);
            let cont = b.icmp(ICmpPred::Slt, next, two);
            b.branch(cont, pre, exit);
            b.add_phi_incoming(it, finish, next);
            b.switch_to_block(exit);
            let result = b.add(seed, final_index);
            b.ret(&[result]);
            b.finish();
            let original = m.finish();
            let mut after = original.clone();
            let f = after.defined_func_mut(fid).unwrap();
            let cfg = CfgInfo::compute(f);
            let dom = DomTree::compute(f, &cfg);
            let loops = LoopForest::compute(f, &cfg, &dom);
            let lp = &loops.loops[loops.block_loop[second.index()].unwrap().index()];
            assert_eq!(
                transform(f, &cfg, &loops, lp).is_some(),
                !clobber && n <= 64
            );
            verify_module(&after).unwrap();
            for pattern in [0, -1, 1, -2, 0x5555_5555_5555_5555, i64::MIN, i64::MAX] {
                diff_check_module(
                    &original,
                    &after,
                    fid,
                    &[InterpValue::i64(pattern)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
