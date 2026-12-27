//! Compute consecutive sliding-window scores in parallel. The samples in
//! a window are accumulated in their original order. Compare the finished
//! scores in order too, including ties, NaNs and a nonzero starting key.
//! Keep the final group scalar so all original live-outs remain defined.
use super::sparse_store::{args, branch};
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use wz_ir::{FCmpPred, FunctionBuilder};
const I: TypeId = TypeId::I64;
const F: TypeId = TypeId::F64;
const V: TypeId = TypeId::V128_F64;
const GROUP: u128 = 8;

fn load(f: &Function, v: ValueId) -> Option<(ValueId, ValueId)> {
    let i = def(f, v)?;
    if i.op != Opcode::Load || f.value_type(v)? != F || i.flags != InstFlags::NONE {
        return None;
    }
    let &[ptr, 8] = f.inst_raw_operands(&i) else {
        return None;
    };
    let (base, index, 3) = fields::parts(f, def(f, ValueId::new(ptr))?)? else {
        return None;
    };
    Some((base, index))
}
pub(super) fn run(f: &mut Function, g: &CfgInfo, inner: &LoopInfo, outer: &LoopInfo) -> Option<()> {
    use Opcode::*;
    if outer.blocks.len() != 3 || inner.blocks.len() != 1 {
        return None;
    }
    let h = outer.header;
    let pre = outer.preheader?;
    let body = inner.header;
    let &[back] = outer.latches.as_slice() else {
        return None;
    };
    if h == body
        || back == body
        || h == back
        || g.preds(h).len() != 2
        || g.preds(body).len() != 2
        || g.preds(back) != [body]
        || g.succs(h) != [body]
        || f.insts[f.blocks[h.index()].last_inst.index()].op != Jump
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
        || f.blocks[pre.index()].region.is_valid()
        || outer
            .blocks
            .iter()
            .any(|b| b.index() == 0 || f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let (inc, end, again, exit) = branch(f, back, ICmpPred::Slt)?;
    let (next, len, recur, done) = branch(f, body, ICmpPred::Slt)?;
    if again != h || outer.blocks.contains(&exit) || recur != body || done != back {
        return None;
    }
    let (lag, step) = args(f, inc, Add)?;
    let (j, one) = args(f, next, Add)?;
    let initial = |v: ValueId, head: BlockId, pre: BlockId, back: BlockId, update: ValueId| {
        let i = def(f, v)?;
        if i.op != Phi
            || i.ops_len != 4
            || f.inst_links[f.value_meta(v)?.def as usize].block != head
            || incoming(f, i, back)? != update
        {
            return None;
        }
        incoming(f, i, pre)
    };
    let start = initial(lag, h, pre, back, inc)?;
    let begin = initial(j, body, h, body, next)?;
    let (low, 64) = const_int_of(f, start)? else {
        return None;
    };
    let (high, 64) = const_int_of(f, end)? else {
        return None;
    };
    if high > i64::MAX as u128
        || high <= low
        || high - low <= GROUP
        || const_int_of(f, step)? != (1, 64)
        || const_int_of(f, one)? != (1, 64)
        || const_int_of(f, begin)? != (0, 64)
        || !matches!(const_int_of(f, len), Some((8..=0x7fff_ffff, 64)))
    {
        return None;
    }
    let mut it = f.block_insts(back);
    let [cmp, min, idx] = [it.next()?, it.next()?, it.next()?].map(|id| f.insts[id.index()]);
    if cmp.op != FCmp || cmp.aux != FCmpPred::Olt as u16 || min.op != Select || idx.op != Select {
        return None;
    }
    let (score, best) = args(f, cmp.result, FCmp)?;
    let &[test, key, prev] = f.inst_raw_operands(&idx) else {
        return None;
    };
    let prev = ValueId::new(prev);
    if test != cmp.result.raw()
        || key != lag.raw()
        || f.inst_raw_operands(&min) != [test, score.raw(), best.raw()]
    {
        return None;
    }
    let bound = initial(best, h, pre, back, min.result)?;
    let seed = initial(prev, h, pre, back, idx.result)?;
    let (acc, square) = args(f, score, FAdd)?;
    let init = initial(acc, body, h, body, score)?;
    let (delta, d) = args(f, square, FMul)?;
    if d != delta {
        return None;
    }
    let (x, y) = args(f, delta, FSub)?;
    let (left, base_idx) = load(f, x)?;
    let (right, shifted) = load(f, y)?;
    let (sample, origin) = args(f, base_idx, Add)?;
    if sample != j || args(f, shifted, Add)? != (lag, base_idx) {
        return None;
    }
    let invariant = |v: ValueId| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || !outer.blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    if ![left, right, origin, init, begin, len, one]
        .into_iter()
        .all(invariant)
    {
        return None;
    }
    for &block in &outer.blocks {
        for at in f.block_insts(block) {
            let i = f.insts[at.index()];
            if i.flags != InstFlags::NONE {
                return None;
            }
            match i.op {
                Load if (i.result == x || i.result == y) && block == body => (),
                Phi if [lag, best, prev, j, acc].contains(&i.result) => (),
                Add | Shl | PtrOffset | FSub | FAdd | FMul | FCmp | ICmp | Jump | Branch
                | Select => (),
                _ => return None,
            }
        }
    }
    // Keep both sample addresses dependent on this inner iteration:
    // an invariant pre-loop load must never be moved or multiplied.
    if [x, y]
        .into_iter()
        .any(|v| f.inst_links[f.values[v.index()].def as usize].block != body)
    {
        return None;
    }
    let prefix = low + (high - low - 1) / GROUP * GROUP;
    let [group, reduce, fold] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, group);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(group);
    let (pos, i) = b.phi(I, &[(pre, start)]);
    let (carry, mut current) = b.phi(F, &[(pre, bound)]);
    let (payload, mut winner) = b.phi(I, &[(pre, seed)]);
    let initial = b.vec_splat(init, V);
    let shift = b.const_int(I, 3);
    let step = b.const_int(I, GROUP);
    let stop = b.const_int(I, prefix);
    b.jump(reduce);
    b.switch_to_block(reduce);
    let (counter, k) = b.phi(I, &[(group, begin)]);
    let sums: [_; GROUP as usize / 2] = std::array::from_fn(|_| b.phi(V, &[(group, initial)]));
    let off = b.add(k, origin);
    let bytes = b.binop(Shl, InstFlags::NONE, off, shift);
    let a = b.ptr_offset(left, bytes);
    let v = b.load(a, F, 8);
    let broadcast = b.vec_splat(v, V);
    let offset = b.add(i, off);
    let bytes = b.binop(Shl, InstFlags::NONE, offset, shift);
    let start_ptr = b.ptr_offset(right, bytes);
    let mut values = Vec::new();
    for (lane, (phi, old)) in sums.into_iter().enumerate() {
        let advance = b.const_int(I, 16 * lane as u128);
        let addr = b.ptr_offset(start_ptr, advance);
        let pair = b.load(addr, V, 8);
        let diff = b.binop(FSub, InstFlags::NONE, broadcast, pair);
        let sq = b.binop(FMul, InstFlags::NONE, diff, diff);
        let sum = b.binop(FAdd, InstFlags::NONE, old, sq);
        b.add_phi_incoming(phi, reduce, sum);
        values.push(sum);
    }
    let advanced = b.add(k, one);
    b.add_phi_incoming(counter, reduce, advanced);
    let more = b.icmp(ICmpPred::Slt, advanced, len);
    b.branch(more, reduce, fold);
    b.switch_to_block(fold);
    for n in 0..GROUP {
        let value = b.vec_extract_lane(values[n as usize / 2], (n % 2) as u8);
        let offset = b.const_int(I, n);
        let id = b.add(i, offset);
        let improve = b.fcmp(FCmpPred::Olt, value, current);
        current = b.select(improve, value, current);
        winner = b.select(improve, id, winner);
    }
    let advanced = b.add(i, step);
    b.add_phi_incoming(pos, fold, advanced);
    b.add_phi_incoming(carry, fold, current);
    b.add_phi_incoming(payload, fold, winner);
    let more = b.icmp(ICmpPred::Slt, advanced, stop);
    b.branch(more, group, h);
    for (v, first, last) in [
        (lag, advanced, inc),
        (best, current, min.result),
        (prev, winner, idx.result),
    ] {
        let id = f.values[v.index()].def as usize;
        let (start, len) = f.push_operands(&[fold.raw(), first.raw(), back.raw(), last.raw()]);
        f.insts[id].ops_start = start;
        f.insts[id].ops_len = len;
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
    fn adjacent_scores_keep_first_tie_and_handle_a_partial_tail() {
        use Opcode::*;
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (end, write, pack) in [
            (11, false, false),
            (12, false, true),
            (22, false, true),
            (22, true, false),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("window", vec![F, F], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let [pre, h, body, back, out] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let [zero, one, three, origin, start, limit, len, seed] =
                [0, 1, 3, 2, 3, end, 11, 997].map(|n| b.const_int(I, n));
            let init = b.const_f64(0.);
            let bound = b.param(0);
            let sample = b.param(1);
            let slot = b.create_slot(40 * 8, 8);
            let base = b.addr_of_slot(slot);
            for n in 0..40 {
                let val = if n == 14 {
                    sample
                } else {
                    b.const_f64((n % 5) as f64)
                };
                let off = b.const_int(I, n * 8);
                let ptr = b.ptr_offset(base, off);
                b.store(ptr, val, 8);
            }
            b.jump(h);
            b.switch_to_block(h);
            let (pos, i) = b.phi(I, &[(pre, start)]);
            let (minphi, best) = b.phi(F, &[(pre, bound)]);
            let (keyphi, key) = b.phi(I, &[(pre, seed)]);
            let inc = b.add(i, one);
            b.jump(body);
            b.switch_to_block(body);
            let (ctr, j) = b.phi(I, &[(h, zero)]);
            let (acc, t) = b.phi(F, &[(h, init)]);
            let next = b.add(j, one);
            let index = b.add(j, origin);
            let offset = b.binop(Shl, InstFlags::NONE, index, three);
            let addr = b.ptr_offset(base, offset);
            let left = b.load(addr, F, 8);
            let shifted = b.add(i, index);
            let offset = b.binop(Shl, InstFlags::NONE, shifted, three);
            let addr = b.ptr_offset(base, offset);
            let right = b.load(addr, F, 8);
            if write {
                b.store(addr, init, 8);
            }
            let d = b.binop(FSub, InstFlags::NONE, left, right);
            let sq = b.binop(FMul, InstFlags::NONE, d, d);
            let score = b.binop(FAdd, InstFlags::NONE, t, sq);
            b.add_phi_incoming(ctr, body, next);
            b.add_phi_incoming(acc, body, score);
            let more = b.icmp(ICmpPred::Slt, next, len);
            b.branch(more, body, back);
            b.switch_to_block(back);
            let improve = b.fcmp(FCmpPred::Olt, score, best);
            let m = b.select(improve, score, best);
            let k = b.select(improve, i, key);
            b.add_phi_incoming(pos, back, inc);
            b.add_phi_incoming(minphi, back, m);
            b.add_phi_incoming(keyphi, back, k);
            let more = b.icmp(ICmpPred::Slt, inc, limit);
            b.branch(more, h, out);
            b.switch_to_block(out);
            let bits = b.cast(Bitcast, m, I);
            let answer = b.binop(Xor, InstFlags::NONE, bits, k);
            b.ret(&[answer]);
            b.finish();
            let input = |a, b| [InterpValue::f64(a), InterpValue::f64(b)];
            let old = mb.finish();
            verify_module(&old).unwrap();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let new = diff_check_pass(
                &old,
                &FpLoops,
                id,
                &input(1., 4.),
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&new).unwrap();
            assert_eq!(
                new.defined_func(id).unwrap().blocks.len() > 5,
                pack,
                "end={end} write={write}"
            );
            for bound in [-0., 5., f64::INFINITY, f64::NAN] {
                for sample in [4., -0., 3.7, f64::NAN, f64::INFINITY] {
                    diff_check_module(
                        &old,
                        &new,
                        id,
                        &input(bound, sample),
                        InterpConfig::default(),
                    )
                    .unwrap();
                }
            }
        }
    }
}
