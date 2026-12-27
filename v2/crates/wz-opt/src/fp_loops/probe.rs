//! Batch the rejection test of a pure strided minimum search. The
//! threshold and its payloads are unchanged on a miss. If any lower
//! bound passes, replay *one* iteration in the original loop, retaining
//! its conditional loads, signed wraparound, tie rule and side values.
use super::sparse_store::{args, branch};
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use wz_ir::FunctionBuilder;

const I: TypeId = TypeId::I64;
const WIDTH: u128 = 4;

pub(super) fn run(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    let pre = lp.preheader?;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    if lp.blocks.len() != 4
        || g.preds(h).len() != 2
        || h.index() == 0
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
        || f.blocks[pre.index()].region.is_valid()
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let (next, end, again, out) = branch(f, back, ICmpPred::Slt)?;
    let (iv, step) = args(f, next, Add)?;
    let (n, 64) = const_int_of(f, end)? else {
        return None;
    };
    if !(64..=0x7fff_ffff).contains(&n)
        || const_int_of(f, step)? != (1, 64)
        || again != h
        || lp.blocks.contains(&out)
    {
        return None;
    }
    let (square, best, hit, miss) = branch(f, h, ICmpPred::Slt)?;
    if [hit, miss].into_iter().any(|b| {
        b == h || b == back || !lp.blocks.contains(&b) || g.preds(b) != [h] || g.succs(b) != [back]
    }) || g.preds(back).len() != 2
        || f.blocks[miss.index()].first_inst != f.blocks[miss.index()].last_inst
    {
        return None;
    }
    // Every header load in this group would execute, independently of
    // the accepted path. No intervening writes, fences or side exits.
    for &bb in &lp.blocks {
        for id in f.block_insts(bb) {
            let inst = f.insts[id.index()];
            if inst.flags != InstFlags::NONE
                || !matches!(
                    inst.op,
                    Phi | Load | Shl | PtrOffset | Add | Sub | Mul | ICmp | Select | Jump | Branch
                )
            {
                return None;
            }
        }
    }
    let (a, b) = args(f, square, Mul)?;
    let (val, origin) = args(f, a, Sub)?;
    let load = def(f, val)?;
    let &[ptr, 8] = f.inst_raw_operands(&load) else {
        return None;
    };
    if a != b
        || load.op != Load
        || f.value_type(val)? != I
        || f.inst_links[f.value_meta(val)?.def as usize].block != h
    {
        return None;
    }
    let (base, bytes) = args(f, ValueId::new(ptr), PtrOffset)?;
    let (index, shift) = args(f, bytes, Shl)?;
    let (v, stride) = args(f, index, Shl)?;
    if v != iv
        || const_int_of(f, shift)? != (3, 64)
        || !matches!(const_int_of(f, stride), Some((1..=3, 64)))
    {
        return None;
    }
    for value in [base, origin] {
        let m = f.value_meta(value)?;
        if !m.flags.contains(ValueFlags::IS_PARAM)
            && lp.blocks.contains(&f.inst_links[m.def as usize].block)
        {
            return None;
        }
    }
    let mut carry = Vec::new();
    for id in f
        .block_insts(h)
        .take_while(|id| f.insts[id.index()].op == Phi)
    {
        let phi = f.insts[id.index()];
        if f.value_type(phi.result)? != I || phi.ops_len != 4 || carry.len() >= 4 {
            return None;
        }
        let exit = incoming(f, phi, back)?;
        if phi.result == iv {
            if exit != next {
                return None;
            }
        } else {
            let join = def(f, exit)?;
            if join.op != Phi
                || f.inst_links[f.value_meta(exit)?.def as usize].block != back
                || incoming(f, join, miss)? != phi.result
            {
                return None;
            }
            if phi.result == best {
                let updated = def(f, incoming(f, join, hit)?)?;
                if updated.op != Select || f.inst_raw_operands(&updated)[2] != best.raw() {
                    return None;
                }
            }
        }
        carry.push((id, phi.result, incoming(f, phi, pre)?, exit));
    }
    let driver = carry.iter().position(|&(_, v, _, _)| v == iv)?;
    let threshold = carry.iter().position(|&(_, v, _, _)| v == best)?;
    if driver == threshold {
        return None;
    }
    let scale_bits = const_int_of(f, stride)?.0;
    let check = f.create_block();
    let probe = f.create_block();
    replace_terminator_target(f, pre, h, check);
    replace_terminator_target(f, back, h, check);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(check);
    let rolling: Vec<_> = carry
        .iter()
        .map(|&(_, _, x, y)| b.phi(I, &[(pre, x), (back, y)]))
        .collect();
    let i = rolling[driver].1;
    let key = rolling[threshold].1;
    // Leave at least one original trip to define every live-out.
    let bound = b.const_int(I, n - WIDTH);
    let enough = b.icmp(ICmpPred::Slt, i, bound);
    b.branch(enough, probe, h);
    b.switch_to_block(probe);
    let bits = b.const_int(I, 3);
    let scale = b.const_int(I, scale_bits);
    let tests = [0, 1, 2, 3].map(|j| {
        let off = b.const_int(I, j);
        let k = b.add(i, off);
        let index = b.binop(Shl, InstFlags::NONE, k, scale);
        let offset = b.binop(Shl, InstFlags::NONE, index, bits);
        let addr = b.ptr_offset(base, offset);
        let x = b.load(addr, I, 8);
        let d = b.sub(x, origin);
        let dist = b.mul(d, d);
        b.icmp(ICmpPred::Slt, dist, key)
    });
    let lo = b.binop(Or, InstFlags::NONE, tests[0], tests[1]);
    let hi = b.binop(Or, InstFlags::NONE, tests[2], tests[3]);
    let any = b.binop(Or, InstFlags::NONE, lo, hi);
    let span = b.const_int(I, WIDTH);
    let advanced = b.add(i, span);
    b.branch(any, h, check);
    for (k, &(phi, current)) in rolling.iter().enumerate() {
        b.add_phi_incoming(phi, probe, if k == driver { advanced } else { current });
    }
    for ((id, ..), (_, value)) in carry.into_iter().zip(rolling) {
        let args = f.push_operands(&[check.raw(), value.raw(), probe.raw(), value.raw()]);
        (f.insts[id.index()].ops_start, f.insts[id.index()].ops_len) = args;
    }
    f.branch_weights.retain(|&(bb, _, _)| bb != back);
    Some(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};
    #[test]
    fn scan_retains_first_tie_conditional_load_and_last_scalar_result() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for writes in [false, true] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("search", vec![I], vec![I], CallingConv::Rust);
            let mut b = m.build_function(id);
            let [pre, h, yes, no, back, out] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let origin = b.param(0);
            let slot = b.create_slot(67 * 16, 8);
            let base = b.addr_of_slot(slot);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let end = b.const_int(I, 67);
            let three = b.const_int(I, 3);
            let best = b.const_int(I, 10000);
            for k in 0..67 {
                for (offset, value) in [(16 * k, (k * 13) % 29), (16 * k + 8, k % 3)] {
                    let off = b.const_int(I, offset);
                    let addr = b.ptr_offset(base, off);
                    let val = b.const_int(I, value);
                    b.store(addr, val, 8);
                }
            }
            b.jump(h);
            b.switch_to_block(h);
            let (counter, i) = b.phi(I, &[(pre, zero)]);
            let (record, index) = b.phi(I, &[(pre, zero)]);
            let (minimum, score) = b.phi(I, &[(pre, best)]);
            let row = b.binop(Opcode::Shl, InstFlags::NONE, i, one);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, row, three);
            let addr = b.ptr_offset(base, off);
            let x = b.load(addr, I, 8);
            let delta = b.sub(x, origin);
            let square = b.mul(delta, delta);
            let might = b.icmp(ICmpPred::Slt, square, score);
            b.branch(might, yes, no);
            b.switch_to_block(no);
            b.jump(back);
            b.switch_to_block(yes);
            if writes {
                b.store(addr, origin, 8);
            }
            let second = b.add(row, one);
            let bytes = b.binop(Opcode::Shl, InstFlags::NONE, second, three);
            let p = b.ptr_offset(base, bytes);
            let adjust = b.load(p, I, 8);
            let total = b.add(square, adjust);
            let better = b.icmp(ICmpPred::Slt, total, score);
            let winner = b.select(better, i, index);
            let value = b.select(better, total, score);
            b.jump(back);
            b.switch_to_block(back);
            let (_, idx) = b.phi(I, &[(yes, winner), (no, index)]);
            let (_, new) = b.phi(I, &[(yes, value), (no, score)]);
            let next = b.add(i, one);
            b.add_phi_incoming(counter, back, next);
            b.add_phi_incoming(record, back, idx);
            b.add_phi_incoming(minimum, back, new);
            let more = b.icmp(ICmpPred::Slt, next, end);
            b.branch(more, h, out);
            b.switch_to_block(out);
            let scaled = b.mul(idx, best);
            let result = b.add(scaled, new);
            let hash = b.add(result, square);
            b.ret(&[hash]);
            b.finish();
            let orig = m.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &orig,
                &FpLoops,
                id,
                &[InterpValue::i64(11)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            assert_eq!(after.defined_func(id).unwrap().blocks.len() > 6, !writes);
            for v in [-500, -1, 0, 2, 3, 16, 19, 28, 70, i64::MIN, i64::MAX] {
                diff_check_module(
                    &orig,
                    &after,
                    id,
                    &[InterpValue::i64(v)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
