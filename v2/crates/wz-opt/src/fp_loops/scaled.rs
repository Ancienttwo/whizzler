//! Use an element offset as the induction variable of a counted loop.
//! This is profitable when the unscaled counter is dead and multiple
//! addresses share the same shift. Preserve the terminating comparison
//! by requiring that even the final step fits in signed i64.
use super::sparse_store::{args, branch};
use super::*;
use crate::passes::util::{
    const_int_of, insert_const_int_before, replace_use_in_inst, value_use_counts,
};
const I: TypeId = TypeId::I64;

pub(super) fn run(
    f: &mut Function,
    lp: &LoopInfo,
    uses: &mut Option<Vec<u32>>,
) -> Option<(ValueId, ValueId)> {
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let h = lp.header;
    let pre = lp.preheader?;
    if f.insts[f.blocks[pre.index()].last_inst.index()].op != Opcode::Jump
        || f.blocks[pre.index()].region.is_valid()
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let (next, end, again, out) = branch(f, back, ICmpPred::Slt)?;
    let (iv, step) = args(f, next, Opcode::Add)?;
    let (n, 64) = const_int_of(f, end)? else {
        return None;
    };
    let phi = def(f, iv)?;
    if again != h
        || lp.blocks.contains(&out)
        || phi.op != Opcode::Phi
        || phi.ops_len != 4
        || f.inst_links[f.values[iv.index()].def as usize].block != h
        || incoming(f, phi, back)? != next
        || const_int_of(f, incoming(f, phi, pre)?)? != (0, 64)
        || const_int_of(f, step)? != (1, 64)
        || n < 16
    {
        return None;
    }
    let sh = f.block_insts(h).find_map(|id| {
        let op = f.insts[id.index()];
        (op.op == Opcode::Shl && f.inst_raw_operands(&op)[0] == iv.raw()).then_some(op.result)
    })?;
    let (_, bits) = args(f, sh, Opcode::Shl)?;
    let (k, _) = const_int_of(f, bits)?;
    if !(1..=8).contains(&k) || n > (i64::MAX as u128 >> k) {
        return None;
    }
    let counts = uses.get_or_insert_with(|| value_use_counts(f));
    if counts[iv.index()] != 2 || counts[next.index()] != 2 || counts[sh.index()] < 2 {
        return None;
    }
    let update = InstId::new(f.value_meta(next)?.def);
    let term = f.insts[f.blocks[back.index()].last_inst.index()];
    let cond = ValueId::new(f.inst_raw_operands(&term)[0]);
    let cmp = InstId::new(f.value_meta(cond)?.def);
    if f.inst_links[cmp.index()].block != back
        || !lp.blocks.contains(&f.inst_links[update.index()].block)
    {
        return None;
    }
    let at = f.blocks[pre.index()].last_inst;
    let stride = insert_const_int_before(f, at, I, 1 << k);
    let limit = insert_const_int_before(f, at, I, n << k);
    replace_use_in_inst(f, update, step, stride);
    replace_use_in_inst(f, cmp, end, limit);
    Some((sh, iv))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};
    #[test]
    fn shared_row_scale_requires_no_other_counter_user() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for live in [false, true] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("offset", vec![I], vec![I], CallingConv::Rust);
            let mut b = m.build_function(id);
            let [pre, h, yes, no, back, out] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let seed = b.param(0);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let bound = b.const_int(I, 97);
            b.jump(h);
            b.switch_to_block(h);
            let (counter, i) = b.phi(I, &[(pre, zero)]);
            let (acc, x) = b.phi(I, &[(pre, seed)]);
            let row = b.binop(Opcode::Shl, InstFlags::NONE, i, three);
            let small = b.icmp(ICmpPred::Slt, row, seed);
            b.branch(small, yes, no);
            b.switch_to_block(yes);
            let a = b.add(x, row);
            b.jump(back);
            b.switch_to_block(no);
            let c = b.sub(x, row);
            b.jump(back);
            b.switch_to_block(back);
            let (_, merged) = b.phi(I, &[(yes, a), (no, c)]);
            let next = b.add(i, one);
            b.add_phi_incoming(counter, back, next);
            b.add_phi_incoming(acc, back, merged);
            let more = b.icmp(ICmpPred::Slt, next, bound);
            b.branch(more, h, out);
            b.switch_to_block(out);
            let result = b.add(merged, if live { i } else { row });
            b.ret(&[result]);
            b.finish();
            let orig = m.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &orig,
                &FpLoops,
                id,
                &[InterpValue::i64(117)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(id).unwrap();
            let (_, stride) = args(f, next, Opcode::Add).unwrap();
            assert_eq!(const_int_of(f, stride).unwrap().0, if live { 1 } else { 8 });
            for v in [i64::MIN, -1, 0, 8, 115, 768, i64::MAX] {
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
