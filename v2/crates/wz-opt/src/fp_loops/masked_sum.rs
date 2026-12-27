//! Convert conditional summation and argmin to an ordered walk over a predicate
//! bitmap. Only the mask is read in vectors. Reading an unselected data
//! element could fault, so reductions still use guarded loads.
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use wz_ir::FunctionBuilder;
const I: TypeId = TypeId::I64;
const V: TypeId = TypeId::V128_I64;

fn read(f: &Function, bb: BlockId, value: ValueId) -> Option<(ValueId, ValueId)> {
    let op = def(f, value)?;
    let &[p, 8] = f.inst_raw_operands(&op) else {
        return None;
    };
    if op.op != Opcode::Load
        || f.value_type(value)? != I
        || f.inst_links[f.values[value.index()].def as usize].block != bb
    {
        return None;
    }
    let (base, i, 3) = fields::parts(f, def(f, ValueId::new(p))?)? else {
        return None;
    };
    Some((base, i))
}

// Repeated narrowing keeps one byte per all-zero or all-one lane.
fn pack(b: &mut FunctionBuilder<'_>, base: ValueId, zero: ValueId, offset: u128) -> ValueId {
    const EVEN: [u8; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];
    let mut bits: [ValueId; 8] = std::array::from_fn(|j| {
        let off = b.const_int(I, offset + 16 * j as u128);
        let p = b.ptr_offset(base, off);
        let v = b.load(p, V, 8);
        b.icmp(ICmpPred::Eq, v, zero)
    });
    for (ty, n) in [
        (TypeId::V128_I32, 4),
        (TypeId::V128_I16, 8),
        (TypeId::V128_I8, 16),
    ] {
        for k in 0..16 / n {
            let [x, y] = [bits[2 * k], bits[2 * k + 1]].map(|v| b.cast(Opcode::Bitcast, v, ty));
            bits[k] = b.vec_shuffle(x, y, &EVEN[..n]);
        }
    }
    b.vec_movemask(bits[0], I)
}

pub(super) fn run(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    use super::sparse_store::{args, branch};
    use Opcode::*;
    let h = lp.header;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let pre = lp.preheader?;
    if lp.blocks.len() != 4
        || g.preds(h).len() != 2
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
        || f.blocks[pre.index()].region.is_valid()
        || f.aux_shuffles.len() + 14 > u16::MAX as usize
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let (mask, zero, yes, no) = branch(f, h, ICmpPred::Eq)?;
    let (next, end, again, exit) = branch(f, back, ICmpPred::Slt)?;
    let (n, 64) = const_int_of(f, end)? else {
        return None;
    };
    if again != h
        || lp.blocks.contains(&exit)
        || const_int_of(f, zero)? != (0, 64)
        || !(64..=1 << 20).contains(&n)
        || !n.is_multiple_of(32)
        || [yes, no]
            .iter()
            .any(|&bb| !lp.blocks.contains(&bb) || g.preds(bb) != [h] || g.succs(bb) != [back])
        || g.preds(back).len() != 2
        || f.block_insts(no).count() != 1
    {
        return None;
    }
    let (iv, one) = args(f, next, Add)?;
    let phi = def(f, iv)?;
    let mut states = f
        .block_insts(h)
        .take_while(|id| f.insts[id.index()].op == Phi);
    let state = states.find(|id| f.insts[id.index()].result != iv)?;
    let acc = f.insts[state.index()];
    let init = incoming(f, acc, pre)?;
    let merge = incoming(f, acc, back)?;
    let m = def(f, merge)?;
    let accepted = incoming(f, m, yes)?;
    let (table, index) = read(f, h, mask)?;
    let offset = if index == iv {
        zero
    } else {
        let (u, v) = args(f, index, Add)?;
        if u == iv {
            v
        } else if v == iv {
            u
        } else {
            return None;
        }
    };
    let (term, pair) = if let Some((sum, x)) = args(f, accepted, Add) {
        if sum != acc.result {
            return None;
        }
        (x, None)
    } else {
        let select = |v| {
            let i = def(f, v)?;
            let &[c, a, b] = f.inst_raw_operands(&i) else {
                return None;
            };
            (i.op == Select && i.flags == InstFlags::NONE).then_some((
                ValueId::new(c),
                ValueId::new(a),
                ValueId::new(b),
            ))
        };
        let less = |v, x, y| {
            args(f, v, ICmp) == Some((x, y))
                && def(f, v).is_some_and(|c| c.aux == ICmpPred::Slt as u16)
        };
        let (improve, key, old) = select(accepted)?;
        let (compare, x, y) = select(key)?;
        let weight = f.insts[states.find(|&id| f.insts[id.index()].result != iv)?.index()];
        let seed = incoming(f, weight, pre)?;
        let update = incoming(f, weight, back)?;
        let join = def(f, update)?;
        if old != acc.result
            || !less(improve, key, old)
            || !less(compare, x, y)
            || weight.ops_len != 4
            || join.op != Phi
            || join.ops_len != 4
            || f.inst_links[f.values[update.index()].def as usize].block != back
            || incoming(f, join, no)? != weight.result
            || select(incoming(f, join, yes)?)? != (improve, iv, weight.result)
        {
            return None;
        }
        let (other, j) = read(f, yes, y)?;
        if j != iv {
            return None;
        }
        (x, Some((y, other, weight.result, seed, update)))
    };
    if phi.op != Phi
        || phi.ops_len != 4
        || acc.ops_len != 4
        || m.op != Phi
        || m.ops_len != 4
        || f.inst_links[f.values[iv.index()].def as usize].block != h
        || f.inst_links[f.values[merge.index()].def as usize].block != back
        || const_int_of(f, one)? != (1, 64)
        || const_int_of(f, incoming(f, phi, pre)?)? != (0, 64)
        || incoming(f, phi, back)? != next
        || incoming(f, m, no)? != acc.result
    {
        return None;
    }
    let (data, x) = read(f, yes, term)?;
    if x != iv {
        return None;
    }
    for operand in [offset, data, table, zero, one]
        .into_iter()
        .chain(pair.map(|p| p.1))
    {
        let meta = f.value_meta(operand)?;
        if !meta.flags.contains(ValueFlags::IS_PARAM)
            && lp.blocks.contains(&f.inst_links[meta.def as usize].block)
        {
            return None;
        }
    }
    for &bb in &lp.blocks {
        for id in f.block_insts(bb) {
            let op = f.insts[id.index()];
            if op.flags != InstFlags::NONE
                || !match op.op {
                    Phi => {
                        [iv, acc.result, merge].contains(&op.result)
                            || pair.is_some_and(|p| p.2 == op.result || p.4 == op.result)
                    }
                    Load => {
                        op.result == mask
                            || op.result == term
                            || pair.is_some_and(|p| p.0 == op.result)
                    }
                    Select => true,
                    Shl | Add | PtrOffset | ICmp | Jump | Branch => true,
                    _ => false,
                }
            {
                return None;
            }
        }
    }
    let [enter, scan, consume, tail, resume] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, enter);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(enter);
    let three = b.const_int(I, 3);
    let width = b.const_int(I, 32);
    let last = b.const_int(I, n - 1);
    let group = b.const_int(I, n - 32);
    let low = b.const_int(I, 0x7fff_ffff);
    let all = b.const_int(I, 0xffff_ffff);
    let z = b.vec_splat(zero, V);
    let start = b.binop(Shl, InstFlags::NONE, offset, three);
    let row = b.ptr_offset(table, start);
    b.jump(scan);
    b.switch_to_block(scan);
    let (i_id, i) = b.phi(I, &[(enter, zero)]);
    let (total_id, total) = b.phi(I, &[(enter, init)]);
    let winner = pair.map(|p| b.phi(I, &[(enter, p.3)]));
    let bytes = b.binop(Shl, InstFlags::NONE, i, three);
    let ptr = b.ptr_offset(row, bytes);
    let a = pack(&mut b, ptr, z, 0);
    let c = pack(&mut b, ptr, z, 128);
    let sixteen = b.const_int(I, 16);
    let hi = b.binop(Shl, InstFlags::NONE, c, sixteen);
    let bits = b.binop(Or, InstFlags::NONE, a, hi);
    // Leave the final iteration to provide all live-outs.
    let another = b.icmp(ICmpPred::Ult, i, group);
    let keep = b.select(another, all, low);
    let bits = b.binop(And, InstFlags::NONE, bits, keep);
    let any = b.icmp(ICmpPred::Ne, bits, zero);
    b.branch(any, consume, tail);
    b.switch_to_block(consume);
    let (word_id, word) = b.phi(I, &[(scan, bits)]);
    let (part_id, part) = b.phi(I, &[(scan, total)]);
    let carried = winner.map(|(_, old)| b.phi(I, &[(scan, old)]));
    let pos = b.unop(Ctz, InstFlags::NONE, word);
    let j = b.add(i, pos);
    let bytes = b.binop(Shl, InstFlags::NONE, j, three);
    let ptr = b.ptr_offset(data, bytes);
    let x = b.load(ptr, I, 8);
    let (plus, chosen) = if let (Some(p), Some((id, idx))) = (pair, carried) {
        let other = b.ptr_offset(p.1, bytes);
        let y = b.load(other, I, 8);
        let smaller = b.icmp(ICmpPred::Slt, x, y);
        let key = b.select(smaller, x, y);
        let improve = b.icmp(ICmpPred::Slt, key, part);
        let best = b.select(improve, key, part);
        let pos = b.select(improve, j, idx);
        b.add_phi_incoming(id, consume, pos);
        (best, Some(pos))
    } else {
        (b.add(part, x), None)
    };
    let dec = b.sub(word, one);
    let rest = b.binop(And, InstFlags::NONE, word, dec);
    b.add_phi_incoming(word_id, consume, rest);
    b.add_phi_incoming(part_id, consume, plus);
    let more = b.icmp(ICmpPred::Ne, rest, zero);
    b.branch(more, consume, tail);
    b.switch_to_block(tail);
    let (_, prefix) = b.phi(I, &[(scan, total), (consume, plus)]);
    let extra = if let (Some((id, old)), Some(pos), Some(p)) = (winner, chosen, pair) {
        let (_, latest) = b.phi(I, &[(scan, old), (consume, pos)]);
        b.add_phi_incoming(id, tail, latest);
        Some((p.2, latest, p.4))
    } else {
        None
    };
    let step = b.add(i, width);
    b.add_phi_incoming(i_id, tail, step);
    b.add_phi_incoming(total_id, tail, prefix);
    b.branch(another, scan, resume);
    b.switch_to_block(resume);
    b.jump(h);
    for (val, start, end) in [(iv, last, next), (acc.result, prefix, merge)]
        .into_iter()
        .chain(extra)
    {
        let id = f.values[val.index()].def as usize;
        let ops = f.push_operands(&[resume.raw(), start.raw(), back.raw(), end.raw()]);
        (f.insts[id].ops_start, f.insts[id].ops_len) = ops;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};
    #[test]
    fn mask_boundaries_empty_dense_and_volatile() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (n, vol, minimum) in [
            (64, false, false),
            (96, false, false),
            (63, false, false),
            (64, true, false),
            (64, false, true),
            (96, false, true),
            (63, false, true),
            (64, true, true),
        ] {
            let mut m = ModuleBuilder::new(target);
            let fid = m.declare_function("masked", vec![I], vec![I], CallingConv::Rust);
            let mut b = m.build_function(fid);
            let [entry, h, take, skip, tail, out] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let arg = b.param(0);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let end = b.const_int(I, n);
            let flag_offset = b.const_int(I, n * 8);
            let table_size = b.const_int(I, 2 * n * 8);
            let large = b.const_int(I, 99999);
            let slot = b.create_slot((n * 24) as u32, 8);
            let table = b.addr_of_slot(slot);
            let flags = b.ptr_offset(table, flag_offset);
            let other = b.ptr_offset(table, table_size);
            for k in 0..n {
                let shift = b.const_int(I, k % 64);
                let bits = b.binop(Opcode::LShr, InstFlags::NONE, arg, shift);
                let cond = b.binop(Opcode::And, InstFlags::NONE, bits, one);
                let off = b.const_int(I, k * 8);
                let p = b.ptr_offset(table, off);
                let value = b.const_int(I, k * 131 + 1);
                b.store(p, value, 8);
                let off = b.const_int(I, (k + n) * 8);
                let p = b.ptr_offset(table, off);
                b.store(p, cond, 8);
                let off = b.const_int(I, k * 8);
                let p = b.ptr_offset(other, off);
                let second = b.const_int(I, ((k + 7) * 3) % 23);
                b.store(p, second, 8);
            }
            b.jump(h);
            b.switch_to_block(h);
            let (iv, i) = b.phi(I, &[(entry, zero)]);
            let (acc, s) = b.phi(I, &[(entry, if minimum { large } else { arg })]);
            let position = minimum.then(|| b.phi(I, &[(entry, arg)]));
            let idx = if minimum { i } else { b.add(i, end) };
            let off = b.binop(Opcode::Shl, InstFlags::NONE, idx, three);
            let p = b.ptr_offset(if minimum { flags } else { table }, off);
            let mask = b.load(p, I, 8);
            let yes = b.icmp(ICmpPred::Eq, mask, zero);
            b.branch(yes, take, skip);
            b.switch_to_block(take);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, i, three);
            let p = b.ptr_offset(table, off);
            let data = b.load_with_flags(
                p,
                I,
                8,
                if vol {
                    InstFlags::VOLATILE
                } else {
                    InstFlags::NONE
                },
            );
            let (plus, changed) = if let Some((_, idx)) = position {
                let ptr = b.ptr_offset(other, off);
                let y = b.load(ptr, I, 8);
                let a = b.icmp(ICmpPred::Slt, data, y);
                let key = b.select(a, data, y);
                let yes = b.icmp(ICmpPred::Slt, key, s);
                (b.select(yes, key, s), Some(b.select(yes, i, idx)))
            } else {
                (b.add(s, data), None)
            };
            b.jump(tail);
            b.switch_to_block(skip);
            b.jump(tail);
            b.switch_to_block(tail);
            let (_, sum) = b.phi(I, &[(take, plus), (skip, s)]);
            let index = if let (Some((id, idx)), Some(update)) = (position, changed) {
                let (_, merged) = b.phi(I, &[(take, update), (skip, idx)]);
                b.add_phi_incoming(id, tail, merged);
                Some(merged)
            } else {
                None
            };
            let next = b.add(i, one);
            b.add_phi_incoming(iv, tail, next);
            b.add_phi_incoming(acc, tail, sum);
            let more = b.icmp(ICmpPred::Slt, next, end);
            b.branch(more, h, out);
            b.switch_to_block(out);
            let result = if let Some(idx) = index {
                let x = b.mul(idx, large);
                b.add(x, sum)
            } else {
                sum
            };
            b.ret(&[result]);
            b.finish();
            let orig = m.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &orig,
                &FpLoops,
                fid,
                &[InterpValue::i64(17)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            assert_eq!(
                after
                    .defined_func(fid)
                    .unwrap()
                    .insts
                    .iter()
                    .any(|i| i.op == Opcode::VecMovemask),
                n >= 64 && !vol
            );
            for seed in [
                0,
                -1,
                1,
                -2,
                i64::MIN,
                i64::MAX,
                0xaaaa_5555_ffff,
                0x1587_cedd_8000_0001,
            ] {
                diff_check_module(
                    &orig,
                    &after,
                    fid,
                    &[InterpValue::i64(seed)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
