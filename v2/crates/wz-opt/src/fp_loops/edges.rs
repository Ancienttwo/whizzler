//! Sink a trailing set of scalar floating-point operations onto the edge
//! whose PHIs use them. Only move an instruction after all its users have
//! been accounted for. Shared inputs and the branch predicate stay put.
use super::*;
use crate::analysis::{CfgInfo, ColdTierMap, DomTree};
use crate::passes::util::{rename_phi_pred, replace_terminator_target, value_use_counts};
use wz_ir::FunctionBuilder;
const F: TypeId = TypeId::F64;

fn suffix(
    f: &Function,
    from: BlockId,
    to: BlockId,
    counts: &mut Option<Vec<u32>>,
) -> Option<Vec<InstId>> {
    let mut needed = FxHashMap::<ValueId, u32>::default();
    for id in f.block_insts(to).take(12) {
        let i = f.insts[id.index()];
        if i.op != Opcode::Phi {
            break;
        }
        if f.value_type(i.result) == Some(F) && i.ops_len == 4 {
            let v = incoming(f, i, from)?;
            *needed.entry(v).or_default() += 1;
        }
    }
    if needed.len() < 2 {
        return None;
    }
    let mut id = f.inst_links[f.blocks[from.index()].last_inst.index()].prev;
    let mut work = Vec::new();
    while id.is_valid() && work.len() < 32 {
        let i = f.insts[id.index()];
        if i.flags != InstFlags::NONE
            || !matches!(
                i.op,
                Opcode::FSub | Opcode::FAdd | Opcode::FMul | Opcode::FNeg | Opcode::FAbs
            )
            || f.value_type(i.result) != Some(F)
        {
            break;
        }
        let Some(&n) = needed.get(&i.result) else {
            break;
        };
        if counts.get_or_insert_with(|| value_use_counts(f))[i.result.index()] != n {
            break;
        }
        work.push(id);
        for_each_inst_value_use(f, &i, |v| *needed.entry(v).or_default() += 1);
        id = f.inst_links[id.index()].prev;
    }
    (work.len() >= 6).then_some(work)
}

pub(super) fn run(f: &mut Function, g: &CfgInfo, dom: &DomTree, tiers: &ColdTierMap) -> bool {
    let mut counts = None;
    for &from in g.rpo() {
        let block = &f.blocks[from.index()];
        if block.region.is_valid()
            || block.cold
            || tiers.tier(from) == crate::Tier::Cold
            || !block.last_inst.is_valid()
        {
            continue;
        }
        let term = f.insts[block.last_inst.index()];
        if term.op != Opcode::Branch || g.succs(from).len() != 2 {
            continue;
        }
        let prev = f.inst_links[block.last_inst.index()].prev;
        if !prev.is_valid()
            || !matches!(
                f.insts[prev.index()].op,
                Opcode::FSub | Opcode::FAdd | Opcode::FMul
            )
        {
            continue;
        }
        for &to in g.succs(from) {
            if g.preds(to).len() != 2
                || f.blocks[to.index()].region.is_valid()
                || dom.dominates(to, from)
            {
                continue;
            }
            let Some(work) = suffix(f, from, to, &mut counts) else {
                continue;
            };
            let [a, b] = [g.succs(from)[0], g.succs(from)[1]];
            let _ = share_step(f, dom, from, a, b);
            let mut b = FunctionBuilder::new(f);
            let edge = b.create_block();
            b.switch_to_block(edge);
            let jump = b.jump(to);
            replace_terminator_target(f, from, to, edge);
            rename_phi_pred(f, to, from, edge);
            for id in work.into_iter().rev() {
                latch_iv::move_inst_before(f, id, jump);
            }
            return true;
        }
    }
    false
}

// Two paths reaching the same join sometimes recompute the same
// integer step. On the bypass this is the first remainder at the join.
// On the other edge it is the first remainder before leaving that block.
// Hoist only when both edges must execute it, with identical SSA inputs.
fn first_step(f: &Function, block: BlockId) -> Option<(InstId, InstId)> {
    use Opcode::*;
    for id in f.block_insts(block).take(32) {
        let i = f.insts[id.index()];
        if i.flags != InstFlags::NONE {
            return None;
        }
        match i.op {
            SRem | URem => {
                let &[p, _] = f.inst_raw_operands(&i) else {
                    return None;
                };
                let m = f.value_meta(ValueId::new(p))?;
                if m.flags.contains(ValueFlags::IS_PARAM) {
                    return None;
                }
                let mul = InstId::new(m.def);
                if f.insts[mul.index()].op != Mul || f.inst_links[mul.index()].block != block {
                    return None;
                }
                return Some((mul, id));
            }
            Phi | ConstFloat | ConstInt | ConstZero | Mul | SIToFP | UIToFP | FDiv | FAdd
            | FSub | FMul | FSqrt | FNeg | FAbs => {}
            _ => return None,
        }
    }
    None
}
fn share_step(
    f: &mut Function,
    dom: &DomTree,
    from: BlockId,
    a: BlockId,
    b: BlockId,
) -> Option<()> {
    use crate::passes::util::batch_unlink_insts_clean;
    if a == b
        || a == from
        || b == from
        || !dom.dominates(from, a)
        || !dom.dominates(from, b)
        || f.blocks[a.index()].region.is_valid()
        || f.blocks[b.index()].region.is_valid()
    {
        return None;
    }
    let (ma, ra) = first_step(f, a)?;
    let (mb, rb) = first_step(f, b)?;
    let mul = f.insts[ma.index()];
    let (left, right) = (f.insts[ra.index()], f.insts[rb.index()]);
    let args = f.inst_raw_operands(&mul);
    let d = f.inst_raw_operands(&left)[1];
    if left.op != right.op
        || f.inst_raw_operands(&right)[1] != d
        || f.inst_raw_operands(&f.insts[mb.index()]) != args
    {
        return None;
    }
    for &r in args.iter().chain([&d]) {
        let m = f.value_meta(ValueId::new(r))?;
        if !m.flags.contains(ValueFlags::IS_PARAM)
            && !dom.dominates(f.inst_links[m.def as usize].block, from)
        {
            return None;
        }
    }
    let term = f.blocks[from.index()].last_inst;
    latch_iv::move_inst_before(f, ma, term);
    latch_iv::move_inst_before(f, ra, term);
    batch_replace_uses(
        f,
        &[
            (right.result, left.result),
            (f.insts[mb.index()].result, mul.result),
        ]
        .into_iter()
        .collect(),
    );
    batch_unlink_insts_clean(f, &[rb, mb]);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::TargetSpec;
    #[test]
    fn conditional_arithmetic_respects_shared_operands_and_different_moduli() {
        use Opcode::*;
        let i = TypeId::I64;
        for (expose, different) in [(false, false), (true, false), (false, true)] {
            let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
            let id = mb.declare_function("project", vec![i, F], vec![i], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let [entry, arm, join] = std::array::from_fn(|_| b.create_block());
            let (seed, x) = (b.param(0), b.param(1));
            let strict = InstFlags::NONE;
            b.switch_to_block(entry);
            let [mul, d, d2, z] = [13, 41, 47, 0].map(|k| b.const_int(i, k));
            let choose = b.icmp(ICmpPred::Slt, seed, z);
            let mut a = x;
            let mut t = x;
            for _ in 0..4 {
                a = b.binop(FMul, strict, a, x);
                t = b.binop(FAdd, strict, t, a);
            }
            b.branch(choose, arm, join);
            b.switch_to_block(arm);
            let prod = b.mul(seed, mul);
            let next = b.binop(SRem, strict, prod, d);
            let y = b.cast(SIToFP, next, F);
            b.jump(join);
            b.switch_to_block(join);
            let l = b.phi(F, &[(entry, a), (arm, y)]).1;
            let r = b.phi(F, &[(entry, t), (arm, x)]).1;
            let prod = b.mul(seed, mul);
            let last = b.binop(SRem, strict, prod, if different { d2 } else { d });
            let sum = b.binop(FSub, strict, l, r);
            let obs = if expose {
                b.binop(FAdd, strict, sum, t)
            } else {
                sum
            };
            let bits = b.cast(Bitcast, obs, i);
            let out = b.add(bits, last);
            b.ret(&[out]);
            b.finish();
            let m = mb.finish();
            verify_module(&m).unwrap();
            let mut actual = m.clone();
            let f = actual.defined_func_mut(id).unwrap();
            let mut ac = FunctionAnalysisCache::new();
            let (g, dom, _, tiers) = ac.cfg_dom_loops_cold_tiers(f, None);
            assert_eq!(run(f, g, dom, tiers), !expose);
            f.recompute_cfg();
            assert_eq!(
                f.block_insts(entry)
                    .any(|id| f.insts[id.index()].op == SRem),
                !expose && !different
            );
            verify_module(&actual).unwrap();
            for s in [i64::MIN, -57, 0, 13, 830, i64::MAX] {
                let args = [InterpValue::i64(s), InterpValue::f64(-0.75125)];
                crate::fuzz::diff_check_module(&m, &actual, id, &args, InterpConfig::default())
                    .unwrap();
            }
        }
    }
}
