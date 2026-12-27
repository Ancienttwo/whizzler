//! Keep a dynamic upper bound across a descending induction variable.
//! The initial unsigned check must also cover paths that skip the body.
use super::*;

/// An edge fact applies only where its unique target dominates the use.
fn guard(
    f: &Function,
    cfg: &CfgInfo,
    bb: BlockId,
) -> Option<(ICmpPred, ValueId, ValueId, BlockId)> {
    let i = &f.insts[f.blocks[bb.index()].last_inst.index()];
    if i.op != Opcode::Branch {
        return None;
    }
    let &[c, y, n] = f.inst_raw_operands(i) else {
        return None;
    };
    let yes = BlockId::new(y);
    if y == n || y == 0 || cfg.preds(yes) != [bb] {
        return None;
    }
    let c = ValueId::new(c);
    let (x, y) = operands(f, c, Opcode::ICmp)?;
    let cmp = f.insts[f.value_meta(c)?.def as usize];
    Some((ICmpPred::from_u16(cmp.aux)?, x, y, yes))
}

fn checked_before(f: &Function, cfg: &CfgInfo, pre: BlockId, init: ValueId) -> Option<ValueId> {
    let &[p] = cfg.preds(pre) else { return None };
    let (ICmpPred::Ult, v, len, t) = guard(f, cfg, p)? else {
        return None;
    };
    (t == pre && init == v).then_some(len)
}

pub(super) fn simplify(f: &mut Function, cfg: &CfgInfo, dom: &DomTree, loops: &LoopForest) -> bool {
    // Index successful guards once, only for functions with a subtraction cycle.
    if loops.loops.is_empty() || !f.insts.iter().any(|i| i.op == Opcode::Sub) {
        return false;
    }
    let mut positives = FxHashMap::<_, Vec<_>>::default();
    let mut checked = FxHashMap::<_, Vec<_>>::default();
    for &bb in cfg.rpo() {
        let Some((pred, x, y, yes)) = guard(f, cfg, bb) else {
            continue;
        };
        if pred == ICmpPred::Ult {
            checked.entry((x, y)).or_default().push(yes);
        } else if pred == ICmpPred::Sgt && const_int_of(f, y).is_some_and(|(n, _)| n == 0) {
            positives.entry(x).or_default().push(yes);
        }
    }
    let mut proven = FxHashSet::default();
    let mut folds = Vec::new();
    for lp in &loops.loops {
        let h = lp.header;
        let (Some(pre), &[back]) = (lp.preheader, lp.latches.as_slice()) else {
            continue;
        };
        if cfg.preds(h).len() != 2 || !dom.dominates(h, back) {
            continue;
        }
        for id in f.block_insts(h) {
            let i = &f.insts[id.index()];
            if i.op != Opcode::Phi {
                break;
            }
            let j = i.result;
            if f.inst_raw_operands(i).len() != 4
                || !matches!(f.value_type(j), Some(TypeId::I32 | TypeId::I64))
            {
                continue;
            }
            let (mut init, mut next) = (None, None);
            f.for_each_phi_incoming(i, |b, v| {
                if b == pre {
                    init = Some(v);
                } else if b == back {
                    next = Some(v);
                }
            });
            let (Some(init), Some(next)) = (init, next) else {
                continue;
            };
            // An increasing, signed unit-step counter may feed the
            // starting index of a descending loop. Inside the true arm
            // its sign bit stays clear: the entry is positive and each
            // backedge adds one to a value strictly below a signed bound.
            // Only the check in this guarded block may be replaced.
            if is_step_plus_one(f, j, next)
                && let Some((ICmpPred::Slt, x, limit, body)) = guard(f, cfg, h)
                && x == j
                && body != h
                && dom.dominates(body, back)
                && positives
                    .get(&init)
                    .is_some_and(|bs| bs.iter().take(8).any(|&b| dom.dominates(b, h)))
            {
                for id in f.block_insts(body) {
                    let inst = f.insts[id.index()];
                    if inst.op == Opcode::ICmp
                        && inst.aux == ICmpPred::Ult as u16
                        && operands(f, inst.result, inst.op) == Some((j, limit))
                    {
                        folds.push(id);
                    }
                }
                continue;
            }
            let Some((v, step)) = operands(f, next, Opcode::Sub) else {
                continue;
            };
            if v != j {
                continue;
            }
            let Some(len) = checked_before(f, cfg, pre, init) else {
                continue;
            };
            // A checked incoming value on both edges suffices for j alone.
            if checked
                .get(&(next, len))
                .is_some_and(|bs| bs.iter().take(8).any(|&b| dom.dominates(b, back)))
            {
                proven.insert((j, len));
            }
            // Prove the subtraction itself only on a path with 0 < step <= j.
            // A negative init, even if below len unsigned, cannot enter here.
            let Some((pred, l, r, body)) = guard(f, cfg, h) else {
                continue;
            };
            if j != l
                || body == h
                || !dom.dominates(body, back)
                || !dom.dominates(
                    body,
                    f.inst_links[f.value_meta(next).unwrap().def as usize].block,
                )
            {
                continue;
            }
            let positive = const_int_of(f, step).is_some_and(|(n, w)| n > 0 && n < sign_bit(w))
                || positives
                    .get(&step)
                    .is_some_and(|bs| bs.iter().take(8).any(|&b| dom.dominates(b, h)));
            let nonnegative = pred == ICmpPred::Sge && step == r && positive;
            let decrement = pred == ICmpPred::Sgt
                && const_int_of(f, r).is_some_and(|(n, _)| n == 0)
                && const_int_of(f, step).is_some_and(|(n, _)| n == 1);
            if nonnegative || decrement {
                proven.insert((j, len));
                proven.insert((next, len));
            }
        }
    }
    if proven.is_empty() && folds.is_empty() {
        return false;
    }
    for &bb in cfg.rpo() {
        for id in f.block_insts(bb) {
            let i = &f.insts[id.index()];
            if i.op == Opcode::ICmp
                && i.aux == ICmpPred::Ult as u16
                && operands(f, i.result, i.op).is_some_and(|p| proven.contains(&p))
            {
                folds.push(id);
            }
        }
    }
    for &id in &folds {
        let i = &mut f.insts[id.index()];
        i.op = Opcode::ConstInt;
        i.ops_start = f.aux_consts.len() as u32;
        i.aux = 0;
        i.ops_len = 0;
        f.aux_consts.push(wz_ir::ConstData::Int(1));
        f.values[i.result.index()].flags = ValueFlags::CONST;
    }
    !folds.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::TargetSpec;

    #[test]
    fn descending_variable_step_with_halving_outer_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let i = TypeId::I64;
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function("halving_desc", vec![i], vec![i], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let [
            entry,
            outer_h,
            outer_body,
            outer_latch,
            mid_h,
            mid_chk,
            mid_body,
            mid_latch,
            inner_h,
            inner_exit_pre,
            inner_step,
            inner_cmp,
            inner_break,
            inner_body_chk,
            inner_latch,
            inner_exit,
            fail,
            done,
        ] = std::array::from_fn(|_| b.create_block());

        b.switch_to_block(entry);
        let stop = b.param(0);
        let zero = b.const_int(i, 0);
        let one = b.const_int(i, 1);
        let two = b.const_int(i, 2);
        let init_gap = b.const_int(i, 16);
        let n = b.const_int(i, 32);
        let neg1 = b.const_int(i, u64::MAX as u128);
        b.jump(outer_h);

        b.switch_to_block(outer_h);
        let (gap_phi, gap) = b.phi(i, &[(entry, init_gap)]);
        let (acc_o_phi, acc_o) = b.phi(i, &[(entry, zero)]);
        let c_gap = b.icmp(ICmpPred::Sgt, gap, zero);
        b.branch(c_gap, outer_body, done);

        b.switch_to_block(outer_body);
        b.jump(mid_h);

        b.switch_to_block(mid_h);
        let (i_phi, iv) = b.phi(i, &[(outer_body, gap)]);
        let (acc_m_phi, acc_m) = b.phi(i, &[(outer_body, acc_o)]);
        let c_i = b.icmp(ICmpPred::Slt, iv, n);
        b.branch(c_i, mid_chk, outer_latch);

        b.switch_to_block(outer_latch);
        let next_gap = b.binop(Opcode::SDiv, InstFlags::NONE, gap, two);
        b.add_phi_incoming(gap_phi, outer_latch, next_gap);
        b.add_phi_incoming(acc_o_phi, outer_latch, acc_m);
        b.jump(outer_h);

        b.switch_to_block(mid_chk);
        let i_next = b.add(iv, one);
        let chk_outer = b.icmp(ICmpPred::Ult, iv, n);
        b.branch(chk_outer, mid_body, fail);

        b.switch_to_block(mid_body);
        b.jump(inner_h);

        b.switch_to_block(inner_h);
        let (j_phi, j) = b.phi(i, &[(mid_body, iv)]);
        let c_j = b.icmp(ICmpPred::Sge, j, gap);
        b.branch(c_j, inner_step, inner_exit_pre);

        b.switch_to_block(inner_exit_pre);
        b.jump(inner_exit);

        b.switch_to_block(inner_step);
        let j_next = b.sub(j, gap);
        let chk_step = b.icmp(ICmpPred::Ult, j_next, n);
        b.branch(chk_step, inner_cmp, fail);

        b.switch_to_block(inner_cmp);
        let c_cont = b.icmp(ICmpPred::Sgt, j_next, stop);
        b.branch(c_cont, inner_body_chk, inner_break);

        b.switch_to_block(inner_break);
        b.jump(inner_exit);

        b.switch_to_block(inner_body_chk);
        let chk_body = b.icmp(ICmpPred::Ult, j, n);
        b.branch(chk_body, inner_latch, fail);

        b.switch_to_block(inner_latch);
        b.add_phi_incoming(j_phi, inner_latch, j_next);
        b.jump(inner_h);

        b.switch_to_block(inner_exit);
        let chk_exit = b.icmp(ICmpPred::Ult, j, n);
        b.branch(chk_exit, mid_latch, fail);

        b.switch_to_block(mid_latch);
        let acc_next = b.add(acc_m, j);
        b.add_phi_incoming(i_phi, mid_latch, i_next);
        b.add_phi_incoming(acc_m_phi, mid_latch, acc_next);
        b.jump(mid_h);

        b.switch_to_block(fail);
        b.ret(&[neg1]);

        b.switch_to_block(done);
        b.ret(&[acc_o]);
        b.finish();

        let module = mb.finish();
        let mut after = module.clone();
        let fun = after.defined_func_mut(id).unwrap();
        let graph = CfgInfo::compute(fun);
        let dom = DomTree::compute(fun, &graph);
        let loops = LoopForest::compute(fun, &graph, &dom);
        assert!(simplify(fun, &graph, &dom, &loops));
        for c in [chk_outer, chk_step, chk_body, chk_exit] {
            assert_eq!(const_int_of(fun, c), Some((1, 1)));
        }
        verify_module(&after).unwrap();
        for x in [-1, 5, 32] {
            diff_check_pass(
                &module,
                &RangeInclusiveOptPass,
                id,
                &[InterpValue::i64(x)],
                OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
