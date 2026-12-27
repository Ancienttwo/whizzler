//! Repack consecutive read-modify-writes on aligned rows of one buffer.
//! The two row indices have enough zero low bits to prove the ranges
//! either coincide or do not overlap. In particular, a previous store
//! cannot change the next source element even when both rows are equal.
use super::*;
use crate::passes::util::{
    batch_unlink_insts_clean, const_int_of, insert_const_int_before, value_use_counts,
};
const V: TypeId = TypeId::V128_I64;
const I: TypeId = TypeId::I64;

struct Row {
    start: ValueId,
    base: ValueId,
    index: ValueId,
    len: u128,
}

fn row(f: &Function, ptr: ValueId) -> Option<Row> {
    let (base, index, 3) = fields::parts(f, def(f, ptr)?)? else {
        return None;
    };
    let shift = def(f, index)?;
    if shift.op != Opcode::Shl || shift.flags != InstFlags::NONE || f.value_type(index)? != I {
        return None;
    }
    let &[_, k] = f.inst_raw_operands(&shift) else {
        return None;
    };
    let (bits, _) = const_int_of(f, ValueId::new(k))?;
    if !(1..=60).contains(&bits) {
        return None;
    }
    Some(Row {
        start: ptr,
        base,
        index,
        len: 1 << bits,
    })
}

impl Row {
    fn matches(&self, f: &Function, ptr: ValueId, n: u128) -> Option<()> {
        if n == 0 {
            return (ptr == self.start).then_some(());
        }
        let (base, index, 3) = fields::parts(f, def(f, ptr)?)? else {
            return None;
        };
        let add = def(f, index)?;
        if self.base != base
            || n >= self.len
            || add.op != Opcode::Add
            || add.flags != InstFlags::NONE
        {
            return None;
        }
        let &[a, b] = f.inst_raw_operands(&add) else {
            return None;
        };
        let (x, y) = if a == self.index.raw() {
            (a, b)
        } else {
            (b, a)
        };
        (x == self.index.raw() && const_int_of(f, ValueId::new(y))? == (n, 64)).then_some(())
    }
}

struct Plan {
    op: Opcode,
    dst: ValueId,
    src: ValueId,
    dead: Vec<InstId>,
}

fn analyze(f: &Function, bb: BlockId, counts: &mut Option<Vec<u32>>) -> Option<Plan> {
    use Opcode::*;
    let mut rows = None;
    let mut dead = Vec::new();
    let mut n = 0;
    let mut iter = f.block_insts(bb);
    while let Some(id) = iter.next() {
        let x = f.insts[id.index()];
        if x.flags != InstFlags::NONE {
            return None;
        }
        match x.op {
            Add | PtrOffset | Shl | ConstInt | ConstZero => continue,
            Jump => break,
            Load => {}
            _ => return None,
        }
        let (right, join, store) = (iter.next()?, iter.next()?, iter.next()?);
        let [y, z, s] = [right, join, store].map(|v| f.insts[v.index()]);
        if y.op != Load
            || !matches!(z.op, Or | Xor | And)
            || s.op != Store
            || [y, z, s].iter().any(|i| i.flags != InstFlags::NONE)
            || f.value_type(x.result)? != I
            || f.inst_raw_operands(&z) != [x.result.raw(), y.result.raw()]
        {
            return None;
        }
        let &[a, 8] = f.inst_raw_operands(&x) else {
            return None;
        };
        let &[b, 8] = f.inst_raw_operands(&y) else {
            return None;
        };
        if f.inst_raw_operands(&s) != [a, z.result.raw(), 8] {
            return None;
        }
        let (a, b) = (ValueId::new(a), ValueId::new(b));
        if rows.is_none() {
            rows = Some((row(f, a)?, row(f, b)?, z.op));
        }
        let (dst, src, op) = rows.as_ref()?;
        if *op != z.op || dst.base != src.base || n >= 32 {
            return None;
        }
        dst.matches(f, a, n)?;
        src.matches(f, b, n)?;
        dead.extend([id, right, join, store]);
        n += 1;
    }
    let (dst, src, op) = rows?;
    if n % 2 != 0 || n < 2 {
        return None;
    }
    let uses = counts.get_or_insert_with(|| value_use_counts(f));
    for &id in &dead {
        let v = f.insts[id.index()].result;
        if v.is_valid() && uses[v.index()] != 1 {
            return None;
        }
    }
    Some(Plan {
        op,
        dst: dst.start,
        src: src.start,
        dead,
    })
}

pub(super) fn run(f: &mut Function, hot: impl Iterator<Item = BlockId>) -> bool {
    let mut counts = None;
    let mut remove = Vec::new();
    for bb in hot {
        if f.blocks[bb.index()].region.is_valid() || f.blocks[bb.index()].cold {
            continue;
        }
        let Some(p) = analyze(f, bb, &mut counts) else {
            continue;
        };
        let pos = p.dead[0];
        // Keep each pair of adjacent loads together for AArch64 LDP.
        // Limit the number of simultaneously live vectors on long rows.
        let count = p.dead.len() / 8;
        let mut results = Vec::with_capacity(count);
        for group in (0..count).step_by(4) {
            let [dst, src] = [p.dst, p.src].map(|base| {
                (group..(group + 4).min(count))
                    .map(|k| {
                        let ptr = if k == 0 {
                            base
                        } else {
                            let off = insert_const_int_before(f, pos, I, (k * 16) as u128);
                            before(
                                f,
                                pos,
                                Opcode::PtrOffset,
                                TypeId::PTR,
                                &[base.raw(), off.raw()],
                                0,
                            )
                        };
                        let v = before(f, pos, Opcode::Load, V, &[ptr.raw(), 8], 0);
                        (ptr, v)
                    })
                    .collect::<Vec<_>>()
            });
            for ((x, a), (_, b)) in dst.into_iter().zip(src) {
                let v = before(f, pos, p.op, V, &[a.raw(), b.raw()], 0);
                results.push((x, v));
            }
        }
        for (x, v) in results {
            let (ops_start, ops_len) = f.push_operands(&[x.raw(), v.raw(), 8]);
            f.insert_inst_before(
                pos,
                Inst {
                    op: Opcode::Store,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
        }
        remove.extend(p.dead);
    }
    batch_unlink_insts_clean(f, &remove);
    !remove.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_module;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::TargetSpec;

    #[test]
    fn row_updates_allow_identical_rows_and_refuse_partial_overlap() {
        use Opcode::*;
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (bits, op) in [(1, Or), (2, Or), (2, Xor), (3, And)] {
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("rows", vec![I, I], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let [init, body, end] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(init);
            let slot = b.create_slot(128, 8);
            let base = b.addr_of_slot(slot);
            let mut ptrs = Vec::new();
            for k in 0..16 {
                let off = b.const_int(I, k * 8);
                let p = b.ptr_offset(base, off);
                let v = b.const_int(I, k * 231 + 75);
                b.store(p, v, 8);
                ptrs.push(p);
            }
            let shift = b.const_int(I, bits);
            let three = b.const_int(I, 3);
            let rows = [0, 1].map(|n| {
                let v = b.param(n);
                b.binop(Shl, InstFlags::NONE, v, shift)
            });
            let addresses = [0, 1, 2, 3].map(|k| {
                let c = b.const_int(I, k);
                rows.map(|r| {
                    let idx = if k == 0 { r } else { b.add(r, c) };
                    let offset = b.binop(Shl, InstFlags::NONE, idx, three);
                    b.ptr_offset(base, offset)
                })
            });
            b.jump(body);
            b.switch_to_block(body);
            for [dst, src] in addresses {
                let a = b.load(dst, I, 8);
                let d = b.load(src, I, 8);
                let v = b.binop(op, InstFlags::NONE, a, d);
                b.store(dst, v, 8);
            }
            b.jump(end);
            b.switch_to_block(end);
            let mut sum = b.const_int(I, 0);
            let scale = b.const_int(I, 17);
            for ptr in ptrs {
                let v = b.load(ptr, I, 8);
                let prod = b.mul(sum, scale);
                sum = b.add(prod, v);
            }
            b.ret(&[sum]);
            b.finish();
            let m = mb.finish();
            let mut after = m.clone();
            assert_eq!(
                run(after.defined_func_mut(id).unwrap(), [body].into_iter()),
                bits >= 2
            );
            verify_module(&after).unwrap();
            for x in 0..2 {
                for y in 0..2 {
                    diff_check_module(
                        &m,
                        &after,
                        id,
                        &[InterpValue::i64(x), InterpValue::i64(y)],
                        InterpConfig::default(),
                    )
                    .unwrap();
                }
            }
        }
    }
}

// Scan until the first hit before reading the source. Each store is an
// idempotent operation on two aligned rows: a write to the source row
// itself leaves it unchanged. This does not hold for XOR or partial overlap.
pub(super) fn cache(f: &mut Function, g: &crate::analysis::CfgInfo, lp: &LoopInfo) -> Option<()> {
    use super::sparse_store::{args, branch};
    use Opcode::*;
    use wz_ir::FunctionBuilder;
    let pre = lp.preheader?;
    let h = lp.header;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let (test, z, miss, hit) = branch(f, h, ICmpPred::Eq)?;
    let (next, end, again, out) = branch(f, back, ICmpPred::Slt)?;
    if h.index() == 0
        || g.preds(h).len() != 2
        || g.preds(back).len() != 2
        || again != h
        || lp.blocks.contains(&out)
        || f.insts[f.blocks[out.index()].first_inst.index()].op == Phi
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
        || f.blocks[pre.index()].region.is_valid()
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
        || [hit, miss].iter().any(|&b| {
            !lp.blocks.contains(&b)
                || b == h
                || b == back
                || g.preds(b) != [h]
                || g.succs(b) != [back]
                || f.insts[f.blocks[b.index()].last_inst.index()].op != Jump
        })
        || f.blocks[miss.index()].first_inst != f.blocks[miss.index()].last_inst
    {
        return None;
    }
    let (iv, step) = args(f, next, Add)?;
    let phi = def(f, iv)?;
    let (n, 64) = const_int_of(f, end)? else {
        return None;
    };
    if !(32..=0x7fff_ffff).contains(&n)
        || const_int_of(f, z)? != (0, 64)
        || const_int_of(f, step)? != (1, 64)
        || phi.op != Phi
        || phi.ops_len != 4
        || incoming(f, phi, back)? != next
        || const_int_of(f, incoming(f, phi, pre)?)? != (0, 64)
        || f.inst_links[f.value_meta(iv)?.def as usize].block != h
    {
        return None;
    }
    let (word, mask) = args(f, test, And)?;
    let load = def(f, word)?;
    if load.op != Load || f.inst_links[f.value_meta(word)?.def as usize].block != h {
        return None;
    }
    let &[p, 8] = f.inst_raw_operands(&load) else {
        return None;
    };
    let (base, index, 3) = fields::parts(f, def(f, ValueId::new(p))?)? else {
        return None;
    };
    let (row_start, col) = args(f, index, Add)?;
    let (counter, _) = args(f, row_start, Shl)?;
    if counter != iv {
        return None;
    }
    let plan = analyze(f, hit, &mut None)?;
    let dst = row(f, plan.dst)?;
    let count = plan.dead.len() / 8;
    if !matches!(plan.op, Or | And)
        || !(1..=4).contains(&count)
        || dst.index != row_start
        || dst.base != base
        || dst.len > 4096
    {
        return None;
    }
    let local = |v: ValueId| {
        f.value_meta(v).is_some_and(|m| {
            !m.flags.contains(ValueFlags::IS_PARAM)
                && lp.blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    if [base, col, mask, plan.src].into_iter().any(local) {
        return None;
    }
    let dead: Vec<_> = lp.blocks.iter().flat_map(|&bb| f.block_insts(bb)).collect();
    for &id in &dead {
        let i = f.insts[id.index()];
        if f.inst_links[id.index()].block == hit {
            continue;
        }
        if i.flags != InstFlags::NONE
            || !(matches!(
                i.op,
                ConstInt | ConstZero | Phi | Add | Shl | ICmp | PtrOffset | And | Jump | Branch
            ) || (i.op == Load && i.result == word))
        {
            return None;
        }
    }
    for (op, link) in f.insts.iter().zip(&f.inst_links) {
        if link.block.is_valid() && !lp.blocks.contains(&link.block) {
            let mut escapes = false;
            for_each_inst_value_use(f, op, |v| escapes |= local(v));
            if escapes {
                return None;
            }
        }
    }

    batch_unlink_insts_clean(f, &dead);
    f.branch_weights
        .retain(|&(bb, _, _)| !lp.blocks.contains(&bb));
    let [ready, check, advance] = std::array::from_fn(|_| f.create_block());
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(h);
    let (scan, ptr) = b.phi(TypeId::PTR, &[(pre, base)]);
    let k = b.const_int(I, 3);
    let offset = b.binop(Shl, InstFlags::NONE, col, k);
    let stride = b.const_int(I, dst.len * 8);
    let span = b.const_int(I, dst.len * 8 * n);
    let stop = b.ptr_offset(base, span);
    let zero = b.const_int(I, 0);
    let empty = |b: &mut FunctionBuilder<'_>, ptr| {
        let addr = b.ptr_offset(ptr, offset);
        let x = b.load(addr, I, 8);
        let bits = b.binop(And, InstFlags::NONE, x, mask);
        b.icmp(ICmpPred::Eq, bits, zero)
    };
    let skip = empty(&mut b, ptr);
    b.branch(skip, miss, ready);
    b.switch_to_block(miss);
    let next = b.ptr_offset(ptr, stride);
    b.add_phi_incoming(scan, miss, next);
    let more = b.icmp(ICmpPred::Ne, next, stop);
    b.branch(more, h, out);

    b.switch_to_block(ready);
    let chunks = |b: &mut FunctionBuilder<'_>, base| {
        (0..count)
            .map(|j| {
                let off = b.const_int(I, (j * 16) as u128);
                let addr = if j == 0 {
                    base
                } else {
                    b.ptr_offset(base, off)
                };
                (addr, b.load(addr, V, 8))
            })
            .collect::<Vec<_>>()
    };
    let src = chunks(&mut b, plan.src);
    b.jump(hit);
    b.switch_to_block(hit);
    let (on_hit, current) = b.phi(TypeId::PTR, &[(ready, ptr)]);
    for ((addr, x), (_, y)) in chunks(&mut b, current).into_iter().zip(src) {
        let value = b.binop(plan.op, InstFlags::NONE, x, y);
        b.store(addr, value, 8);
    }
    b.jump(back);
    b.switch_to_block(back);
    let (resume, last) = b.phi(TypeId::PTR, &[(hit, current)]);
    let after = b.ptr_offset(last, stride);
    let more = b.icmp(ICmpPred::Ne, after, stop);
    b.branch(more, check, out);
    b.switch_to_block(check);
    let skip = empty(&mut b, after);
    b.branch(skip, advance, hit);
    b.add_phi_incoming(on_hit, check, after);
    b.switch_to_block(advance);
    b.jump(back);
    b.add_phi_incoming(resume, advance, after);
    Some(())
}

#[cfg(test)]
#[test]
fn delayed_read_requires_idempotence_and_skips_unused_sources() {
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for op in [Opcode::Or, Opcode::And, Opcode::Xor] {
        let mut m = ModuleBuilder::new(target);
        let id = m.declare_function("update", vec![I, I], vec![I], CallingConv::Rust);
        let mut b = m.build_function(id);
        let [pre, h, yes, no, back, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let mask = b.param(0);
        let src = b.param(1);
        let slot = b.create_slot(33 * 32, 8);
        let base = b.addr_of_slot(slot);
        let [z, one, two, three, n] = [0, 1, 2, 3, 33].map(|v| b.const_int(I, v));
        let mut ptrs = vec![];
        for k in 0..132 {
            let off = b.const_int(I, k * 8);
            let ptr = b.ptr_offset(base, off);
            let v = b.const_int(I, (k * 37 + 51) % 257);
            b.store(ptr, v, 8);
            ptrs.push(ptr);
        }
        let row = b.binop(Opcode::Shl, InstFlags::NONE, src, two);
        let cols = [z, one, two, three];
        let sources = cols.map(|col| {
            let idx = if col == z { row } else { b.add(row, col) };
            let bytes = b.binop(Opcode::Shl, InstFlags::NONE, idx, three);
            b.ptr_offset(base, bytes)
        });
        b.jump(h);
        b.switch_to_block(h);
        let (counter, i) = b.phi(I, &[(pre, z)]);
        let r = b.binop(Opcode::Shl, InstFlags::NONE, i, two);
        let x = b.add(r, one);
        let bytes = b.binop(Opcode::Shl, InstFlags::NONE, x, three);
        let p = b.ptr_offset(base, bytes);
        let word = b.load(p, I, 8);
        let test = b.binop(Opcode::And, InstFlags::NONE, word, mask);
        let skip = b.icmp(ICmpPred::Eq, test, z);
        b.branch(skip, no, yes);
        b.switch_to_block(no);
        b.jump(back);
        b.switch_to_block(yes);
        for (col, addr) in cols.into_iter().zip(sources) {
            let idx = if col == z { r } else { b.add(r, col) };
            let bytes = b.binop(Opcode::Shl, InstFlags::NONE, idx, three);
            let dest = b.ptr_offset(base, bytes);
            let l = b.load(dest, I, 8);
            let y = b.load(addr, I, 8);
            let v = b.binop(op, InstFlags::NONE, l, y);
            b.store(dest, v, 8);
        }
        b.jump(back);
        b.switch_to_block(back);
        let next = b.add(i, one);
        b.add_phi_incoming(counter, back, next);
        let more = b.icmp(ICmpPred::Slt, next, n);
        b.branch(more, h, out);
        b.switch_to_block(out);
        let mut sum = z;
        for ptr in ptrs {
            let v = b.load(ptr, I, 8);
            let prev = b.mul(sum, n);
            sum = b.add(prev, v);
        }
        b.ret(&[sum]);
        b.finish();
        let orig = m.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &orig,
            &FpLoops,
            id,
            &[InterpValue::i64(1), InterpValue::i64(12)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        verify_module(&after).unwrap();
        assert_eq!(
            after.defined_func(id).unwrap().blocks.len() > 6,
            op != Opcode::Xor
        );
        for (mask, src) in [
            (0, 99),
            (-1, 0),
            (16, 5),
            (1, 32),
            (4, 8),
            (64, 11),
            (127, 16),
        ] {
            diff_check_module(
                &orig,
                &after,
                id,
                &[InterpValue::i64(mask), InterpValue::i64(src)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
