//! Scan changes in a cyclic threshold predicate. Pack the predicates for
//! a read-only traversal into a word, then enumerate neighboring differences
//! in order. Keep the last iteration even for a uniform word so the original
//! loop produces every live-out, including the final index and element.

use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, insert_const_int_before, unlink_inst_clean};
use wz_ir::{FCmpPred, ShuffleMask};
const I: TypeId = TypeId::I64;

fn pair(f: &Function, x: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let i = def(f, x)?;
    let &[a, b] = f.inst_raw_operands(&i) else {
        return None;
    };
    (i.op == op && i.flags == InstFlags::NONE).then_some((ValueId::new(a), ValueId::new(b)))
}

fn test(
    f: &Function,
    bb: BlockId,
    p: ICmpPred,
) -> Option<(ValueId, ValueId, ValueId, BlockId, BlockId)> {
    let i = f.insts[f.blocks[bb.index()].last_inst.index()];
    let &[c, t, n] = f.inst_raw_operands(&i) else {
        return None;
    };
    let c = ValueId::new(c);
    if t == n || i.op != Opcode::Branch || def(f, c)?.aux != p as u16 {
        return None;
    }
    let (a, b) = pair(f, c, Opcode::ICmp)?;
    Some((c, a, b, BlockId::new(t), BlockId::new(n)))
}

fn read(f: &Function, bb: BlockId, idx: ValueId) -> Option<(ValueId, ValueId)> {
    f.block_insts(bb).find_map(|id| {
        let i = f.insts[id.index()];
        if i.op != Opcode::Load
            || i.flags != InstFlags::NONE
            || f.value_type(i.result)? != TypeId::F64
        {
            return None;
        }
        let &[addr, 8] = f.inst_raw_operands(&i) else {
            return None;
        };
        let (base, bytes) = pair(f, ValueId::new(addr), Opcode::PtrOffset)?;
        let (v, n) = pair(f, bytes, Opcode::Shl)?;
        (idx == v && const_int_of(f, n)?.0 == 3).then_some((i.result, base))
    })
}

pub(super) fn run(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    if h == latch || g.preds(h).len() != 2 || lp.blocks.len() > 12 {
        return None;
    }
    let &pre = g.preds(h).iter().find(|&&p| p != latch)?;
    let at = f.blocks[pre.index()].last_inst;
    if lp.blocks.contains(&pre)
        || f.blocks[pre.index()].region.is_valid()
        || f.insts[at.index()].op != Jump
    {
        return None;
    }
    let (cond, lag, len, body, fail) = test(f, h, ICmpPred::Ult)?;
    let (_, next, limit, again, exit) = test(f, latch, ICmpPred::Slt)?;
    let (n, 64) = const_int_of(f, len)? else {
        return None;
    };
    if !lp.blocks.contains(&body)
        || g.preds(body) != [h]
        || lp.blocks.contains(&fail)
        || lp.blocks.contains(&exit)
        || again != h
        || !matches!(n, 16 | 32 | 64)
        || const_int_of(f, limit)? != (n, 64)
    {
        return None;
    }
    let (iv, step) = pair(f, next, Add)?;
    let [lag_phi, driver] = [lag, iv].map(|v| def(f, v));
    let (lag_phi, driver) = (lag_phi?, driver?);
    if [lag_phi, driver].iter().any(|op| {
        op.op != Phi
            || f.inst_links[f.values[op.result.index()].def as usize].block != h
            || f.inst_raw_operands(op).len() != 4
    }) || incoming(f, lag_phi, latch)? != iv
        || incoming(f, driver, latch)? != next
        || const_int_of(f, incoming(f, driver, pre)?)?.0 != 0
        || const_int_of(f, step)?.0 != 1
    {
        return None;
    }
    let (first, 64) = const_int_of(f, incoming(f, lag_phi, pre)?)? else {
        return None;
    };
    if first != n - 1 {
        return None;
    }
    let (current, base) = read(f, h, iv)?;
    let (old, other) = read(f, body, lag)?;
    let ty = f.value_type(current)?;
    let meta = f.value_meta(base)?;
    if ty != TypeId::F64
        || base != other
        || f.value_type(old)? != ty
        || (!meta.flags.contains(ValueFlags::IS_PARAM)
            && lp.blocks.contains(&f.inst_links[meta.def as usize].block))
    {
        return None;
    }
    let (_, c, d, yes, skip) = test(f, body, ICmpPred::Ne)?;
    let a = def(f, c)?;
    let b = def(f, d)?;
    let (x, threshold) = pair(f, c, FCmp)?;
    let (y, other_threshold) = pair(f, d, FCmp)?;
    if x != current
        || y != old
        || threshold != other_threshold
        || a.aux != b.aux
        || a.aux != FCmpPred::Ogt as u16
        || f.value_type(threshold)? != ty
        || !lp.blocks.contains(&yes)
        || !lp.blocks.contains(&skip)
        || f.aux_shuffles.len() + 12 > u16::MAX as usize
    {
        return None;
    }
    let m = f.value_meta(threshold)?;
    if !m.flags.contains(ValueFlags::IS_PARAM)
        && lp.blocks.contains(&f.inst_links[m.def as usize].block)
    {
        return None;
    }
    let idle = if skip == latch {
        body
    } else {
        if g.succs(skip) != [latch]
            || g.preds(skip) != [body]
            || f.block_insts(skip).count() != 1
            || f.insts[f.blocks[skip.index()].last_inst.index()].op != Jump
        {
            return None;
        }
        skip
    };
    // Any state other than the two indices must pass unchanged along
    // the skip edge. The active edge can update it in arbitrary order.
    let pos = first_non_phi_inst(f, h)?;
    for id in f.block_insts(h).take_while(|&id| id != pos) {
        let i = f.insts[id.index()];
        if i.op != Phi {
            return None;
        }
        if i.result == iv || i.result == lag {
            continue;
        }
        let back = incoming(f, i, latch)?;
        if back != i.result
            && (def(f, back)?.op != Phi
                || f.inst_links[f.values[back.index()].def as usize].block != latch
                || incoming(f, def(f, back)?, idle)? != i.result)
        {
            return None;
        }
    }
    for &bb in &lp.blocks {
        // Every iteration must reach the latch. Exclude secondary
        // cycles and early exits before speculating the later loads.
        if bb != h && bb != latch {
            for &succ in g.succs(bb) {
                if !lp.blocks.contains(&succ) || g.rpo_index(succ)? <= g.rpo_index(bb)? {
                    return None;
                }
            }
        }
        if f.blocks[bb.index()].region.is_valid() {
            return None;
        }
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.flags != InstFlags::NONE
                || !matches!(
                    i.op,
                    Phi | PtrOffset
                        | Load
                        | Shl
                        | ICmp
                        | FCmp
                        | Add
                        | Sub
                        | Mul
                        | FAdd
                        | FSub
                        | FMul
                        | FDiv
                        | Select
                        | Jump
                        | Branch
                )
            {
                return None;
            }
        }
    }
    let start = mask(f, at, base, threshold, n);
    let one = insert_const_int_before(f, at, I, 1);
    let wrap = insert_const_int_before(f, at, I, n - 1);
    let bits = before(
        f,
        pos,
        Phi,
        I,
        &[pre.raw(), start.raw(), latch.raw(), start.raw()],
        0,
    );
    let idx = before(f, pos, Ctz, I, &[bits.raw()], 0);
    let prev = before(f, pos, Sub, I, &[idx.raw(), one.raw()], 0);
    let wrapped = before(f, pos, And, I, &[prev.raw(), wrap.raw()], 0);
    let dec = before(f, pos, Sub, I, &[bits.raw(), one.raw()], 0);
    let rest = before(f, pos, And, I, &[dec.raw(), bits.raw()], 0);
    let phi = f.insts[f.values[bits.index()].def as usize];
    f.operand_pool[phi.ops_start as usize + 3] = rest.raw();
    let term = f.blocks[h.index()].last_inst;
    let ok = insert_const_int_before(f, term, TypeId::I1, 1);
    debug_assert_eq!(f.inst_raw_operands(&f.insts[term.index()])[0], cond.raw());
    f.operand_pool[f.insts[term.index()].ops_start as usize] = ok.raw();
    batch_replace_uses(f, &FxHashMap::from_iter([(iv, idx), (lag, wrapped)]));
    for dead in [iv, lag] {
        unlink_inst_clean(f, InstId::new(f.values[dead.index()].def));
    }
    Some(())
}

// Narrow all-ones or all-zero masks by selecting even half-lanes. Each
// pair of masks becomes one UZP1 without changing the traversal order.
fn mask(f: &mut Function, at: InstId, base: ValueId, threshold: ValueId, n: u128) -> ValueId {
    use Opcode::*;
    let v = TypeId::V128_F64;
    let splat = before(f, at, VecSplat, v, &[threshold.raw()], 0);
    let mut joined = None;
    for block in (0..n).step_by(16) {
        let mut a: [ValueId; 8] = std::array::from_fn(|k| {
            let off = insert_const_int_before(f, at, I, (block + 2 * k as u128) * 8);
            let ptr = before(f, at, PtrOffset, TypeId::PTR, &[base.raw(), off.raw()], 0);
            let lanes = before(f, at, Load, v, &[ptr.raw(), 8], 0);
            before(
                f,
                at,
                FCmp,
                TypeId::V128_I64,
                &[lanes.raw(), splat.raw()],
                FCmpPred::Ogt as u16,
            )
        });
        const EVEN: [u8; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];
        for (ty, lanes) in [
            (TypeId::V128_I32, 4),
            (TypeId::V128_I16, 8),
            (TypeId::V128_I8, 16),
        ] {
            let index = f.aux_shuffles.len() as u16;
            f.aux_shuffles
                .push(ShuffleMask::from_slice(&EVEN[..lanes]).unwrap());
            for k in 0..16 / lanes {
                let [x, y] =
                    [a[2 * k], a[2 * k + 1]].map(|m| before(f, at, Bitcast, ty, &[m.raw()], 0));
                a[k] = before(f, at, VecShuffle, ty, &[x.raw(), y.raw()], index);
            }
        }
        let chunk = before(f, at, VecMovemask, I, &[a[0].raw()], 0);
        joined = Some(match joined {
            None => chunk,
            Some(lo) => {
                let by = insert_const_int_before(f, at, I, block);
                let hi = before(f, at, Shl, I, &[chunk.raw(), by.raw()], 0);
                before(f, at, Or, I, &[ValueId::raw(lo), hi.raw()], 0)
            }
        });
    }
    let word = joined.unwrap();
    let one = insert_const_int_before(f, at, I, 1);
    let left = before(f, at, Shl, I, &[word.raw(), one.raw()], 0);
    let shift = insert_const_int_before(f, at, I, n - 1);
    let right = before(f, at, LShr, I, &[word.raw(), shift.raw()], 0);
    let prev = before(f, at, Or, I, &[left.raw(), right.raw()], 0);
    let changes = before(f, at, Xor, I, &[word.raw(), prev.raw()], 0);
    let last = insert_const_int_before(f, at, I, 1 << (n - 1));
    before(f, at, Or, I, &[changes.raw(), last.raw()], 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn ordered_threshold_changes_preserve_final_values() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (n, update_on_skip, volatile) in [
            (16, false, false),
            (32, false, false),
            (64, false, false),
            (16, true, false),
            (16, false, true),
            (24, false, false),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function("transitions", vec![I], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(fid);
            let [entry, head, body, fail, yes, no, latch, exit] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let arg = b.param(0);
            let threshold = b.cast(Opcode::Bitcast, arg, TypeId::F64);
            let slot = b.create_slot(64 * 8, 8);
            let base = b.addr_of_slot(slot);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let last = b.const_int(I, n - 1);
            let limit = b.const_int(I, n);
            for k in 0..n {
                let off = b.const_int(I, k * 8);
                let ptr = b.ptr_offset(base, off);
                let x = match k % 11 {
                    0 => f64::NAN,
                    1 => -0.0,
                    _ => ((17 * k) % 13) as f64 - 6.0,
                };
                let val = b.const_float_bits(TypeId::F64, x.to_bits() as u128);
                b.store(ptr, val, 8);
            }
            b.jump(head);
            b.switch_to_block(head);
            let (driver, i) = b.phi(I, &[(entry, zero)]);
            let (lag, j) = b.phi(I, &[(entry, last)]);
            let (state, acc) = b.phi(I, &[(entry, one)]);
            let next = b.add(i, one);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, i, three);
            let p = b.ptr_offset(base, off);
            let v = b.load_with_flags(
                p,
                TypeId::F64,
                8,
                if volatile {
                    InstFlags::VOLATILE
                } else {
                    InstFlags::NONE
                },
            );
            let above = b.fcmp(FCmpPred::Ogt, v, threshold);
            let valid = b.icmp(ICmpPred::Ult, j, limit);
            b.branch(valid, body, fail);
            b.switch_to_block(fail);
            b.ret(&[zero]);
            b.switch_to_block(body);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, j, three);
            let p = b.ptr_offset(base, off);
            let prev = b.load(p, TypeId::F64, 8);
            let prior = b.fcmp(FCmpPred::Ogt, prev, threshold);
            let change = b.icmp(ICmpPred::Ne, above, prior);
            b.branch(change, yes, no);
            b.switch_to_block(yes);
            let hash = b.mul(acc, three);
            let changed = b.add(hash, i);
            b.jump(latch);
            b.switch_to_block(no);
            b.jump(latch);
            b.switch_to_block(latch);
            let (_, out) = b.phi(
                I,
                &[(yes, changed), (no, if update_on_skip { one } else { acc })],
            );
            b.add_phi_incoming(driver, latch, next);
            b.add_phi_incoming(lag, latch, i);
            b.add_phi_incoming(state, latch, out);
            let more = b.icmp(ICmpPred::Slt, next, limit);
            b.branch(more, head, exit);
            b.switch_to_block(exit);
            let end = b.add(out, i);
            let end = b.add(end, j);
            b.ret(&[end]);
            b.finish();
            let before = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &before,
                &FpLoops,
                fid,
                &[InterpValue::i64(0)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(fid).unwrap();
            assert_eq!(
                f.insts.iter().any(|i| i.op == Opcode::VecMovemask),
                !volatile && !update_on_skip && n != 24
            );
            for t in [
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                0.0,
                -0.0,
                -1.2,
                3.0,
                4.1,
                5.9,
            ] {
                diff_check_module(
                    &before,
                    &after,
                    fid,
                    &[InterpValue::i64(t.to_bits() as i64)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
