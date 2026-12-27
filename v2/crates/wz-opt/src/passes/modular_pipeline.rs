//! Pipeline repeated modular scaling in long loops. Keep the first few
//! results in a queue of phis. Each iteration takes its result from the
//! front and independently produces the value several iterations ahead.
//! No memory accesses or exit tests move across iterations.
use super::*;
use crate::analysis::LoopInfo;

const DISTANCE: usize = 4;
const MAX_STEPS: usize = 4;
const I: TypeId = TypeId::I64;
struct Step {
    id: InstId,
    result: ValueId,
    factor: u128,
}
struct Stream {
    header: BlockId,
    back: BlockId,
    pre: BlockId,
    seed: ValueId,
    steps: Vec<Step>,
    modulus: u128,
    op: Opcode,
}

fn analyze(f: &Function, cfg: &CfgInfo, dom: &DomTree, lp: &LoopInfo) -> Option<Stream> {
    if !lp.children.is_empty() || lp.blocks.len() > 16 || cfg.preds(lp.header).len() != 2 {
        return None;
    }
    let (_, range) = index_ranges::counter(f, cfg, dom, lp)?;
    if range.hi - range.lo < 256 {
        return None;
    }
    let header = lp.header;
    let back = lp.latches[0];
    let pre = *cfg.preds(header).iter().find(|&&p| p != back)?;
    if f.insts[f.blocks[pre.index()].last_inst.index()].op != Opcode::Jump
        || f.blocks[pre.index()].region.is_valid()
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let def = |v: ValueId| {
        let m = f.value_meta(v)?;
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let i = InstId::new(m.def);
        let inst = &f.insts[i.index()];
        (inst.flags == InstFlags::NONE).then_some((i, inst))
    };
    'phis: for id in f.block_insts(header) {
        let phi = &f.insts[id.index()];
        if phi.op != Opcode::Phi {
            break;
        }
        if f.value_type(phi.result) != Some(I) || phi.ops_len != 4 {
            continue;
        }
        let inc = f.phi_incomings(phi);
        let seed = inc.iter().find(|p| p.0 == pre)?.1;
        let mut x = inc.iter().find(|p| p.0 == back)?.1;
        let Some((_, last)) = def(x) else { continue };
        let op = last.op;
        if !matches!(op, Opcode::SRem | Opcode::URem) {
            continue;
        }
        let mut steps = Vec::new();
        let mut modulus = 0;
        while x != phi.result {
            if steps.len() == MAX_STEPS {
                continue 'phis;
            }
            let Some((rid, rem)) = def(x) else {
                continue 'phis;
            };
            if rem.op != op || !lp.blocks.contains(&f.inst_links[rid.index()].block) {
                continue 'phis;
            }
            let &[prod, d] = f.inst_raw_operands(rem) else {
                continue 'phis;
            };
            let Some((m, 64)) = const_int_of(f, ValueId::new(d)) else {
                continue 'phis;
            };
            if steps.is_empty() {
                if !(3..=i32::MAX as u128).contains(&m) || m.is_power_of_two() {
                    continue 'phis;
                }
                modulus = m;
            } else if modulus != m {
                continue 'phis;
            }
            let Some((_, mul)) = def(ValueId::new(prod)) else {
                continue 'phis;
            };
            if mul.op != Opcode::Mul {
                continue 'phis;
            }
            let &[a, b] = f.inst_raw_operands(mul) else {
                continue 'phis;
            };
            let (factor, prev) = if let Some((k, 64)) = const_int_of(f, ValueId::new(b)) {
                (k, a)
            } else if let Some((k, 64)) = const_int_of(f, ValueId::new(a)) {
                (k, b)
            } else {
                continue 'phis;
            };
            // Any initial multiplication may wrap. Use the original operation
            // when priming. Afterwards |state| < modulus. All products fit i64
            // and positive factors preserve the sign of a signed remainder.
            if factor <= 1 || factor >= modulus {
                continue 'phis;
            }
            steps.push(Step {
                id: rid,
                result: x,
                factor,
            });
            x = ValueId::new(prev);
        }
        steps.reverse();
        return Some(Stream {
            header,
            back,
            pre,
            seed,
            steps,
            modulus,
            op,
        });
    }
    None
}

fn before(f: &mut Function, site: InstId, op: Opcode, args: &[u32]) -> ValueId {
    let result = f.alloc_value(f.insts.len() as u32, I, ValueFlags::NONE);
    let (ops_start, ops_len) = f.push_operands(args);
    f.insert_inst_before(
        site,
        Inst {
            op,
            flags: InstFlags::NONE,
            aux: 0,
            result,
            ops_start,
            ops_len,
        },
    );
    result
}

pub(super) fn run(f: &mut Function, cfg: &CfgInfo, dom: &DomTree, loops: &LoopForest) -> bool {
    if !f
        .insts
        .iter()
        .any(|i| matches!(i.op, Opcode::SRem | Opcode::URem))
    {
        return false;
    }
    let mut shortened = false;
    let mut swaps = FxHashMap::default();
    let mut tails = Vec::new();
    for lp in &loops.loops {
        let Some(p) = analyze(f, cfg, dom, lp) else {
            shortened |= flatten(f, dom, lp);
            continue;
        };
        let jump = f.blocks[p.pre.index()].last_inst;
        let start = f.blocks[p.header.index()].first_inst;
        let m = insert_const_int_before(f, jump, I, p.modulus);
        let mut initial = p.seed;
        let mut advance = 1;
        // A whole number of cycles gives the same multiplier at every
        // position, even when factors differ. Bound the number of phis.
        let n = p.steps.len();
        let depth = DISTANCE.min(8 / n);
        let mut lanes = Vec::with_capacity(n * depth);
        let factors: Vec<_> = p
            .steps
            .iter()
            .map(|s| insert_const_int_before(f, jump, I, s.factor))
            .collect();
        for _ in 0..depth {
            for (step, k) in p.steps.iter().zip(&factors) {
                let prod = before(f, jump, Opcode::Mul, &[initial.raw(), k.raw()]);
                initial = before(f, jump, p.op, &[prod.raw(), m.raw()]);
                lanes.push(before(
                    f,
                    start,
                    Opcode::Phi,
                    &[p.pre.raw(), initial.raw(), p.back.raw(), step.result.raw()],
                ));
                advance = advance * step.factor % p.modulus;
            }
        }
        for (&a, &b) in lanes.iter().zip(&lanes[n..]) {
            let phi = f.insts[f.value_meta(a).unwrap().def as usize];
            f.operand_pool[phi.ops_start as usize + 3] = b.raw();
        }
        let stride = insert_const_int_before(f, jump, I, advance);
        for (idx, step) in p.steps.iter().enumerate() {
            let across = before(f, step.id, Opcode::Mul, &[lanes[idx].raw(), stride.raw()]);
            let (ops_start, ops_len) = f.push_operands(&[across.raw(), m.raw()]);
            let rem = &mut f.insts[step.id.index()];
            rem.ops_start = ops_start;
            rem.ops_len = ops_len;
            swaps.insert(step.result, lanes[idx]);
            tails.push((lanes[lanes.len() - n + idx], step.result));
        }
    }
    if swaps.is_empty() {
        return shortened;
    }
    batch_replace_uses(f, &swaps);
    for (last, next) in tails {
        let phi = f.insts[f.value_meta(last).unwrap().def as usize];
        f.operand_pool[phi.ops_start as usize + 3] = next.raw();
    }
    true
}

// Turn serial reductions ((s*a)%m*b)%m into (s*(a*b%m))%m.
// Require that s is itself a remainder, so neither multiplication
// can wrap. Positive factors also preserve the sign for signed %.
fn flatten(f: &mut Function, dom: &DomTree, lp: &LoopInfo) -> bool {
    if !lp.children.is_empty() || lp.blocks.len() > 32 {
        return false;
    }
    let mut plans = Vec::new();
    for &b in &lp.blocks {
        for id in f.block_insts(b) {
            let i = f.insts[id.index()];
            if !matches!(i.op, Opcode::SRem | Opcode::URem)
                || i.flags != InstFlags::NONE
                || f.value_type(i.result) != Some(I)
            {
                continue;
            }
            let &[_, k] = f.inst_raw_operands(&i) else {
                continue;
            };
            let Some((m @ 3..=2147483647, 64)) = const_int_of(f, ValueId::new(k)) else {
                continue;
            };
            if m.is_power_of_two() {
                continue;
            }
            let def = |v| {
                let meta = f.value_meta(v)?;
                if meta.flags.contains(ValueFlags::IS_PARAM) {
                    return None;
                }
                let inst = f.insts[meta.def as usize];
                (inst.flags == InstFlags::NONE)
                    .then_some((inst, f.inst_links[meta.def as usize].block))
            };
            let rem = |v| {
                let (r, bb) = def(v)?;
                let &[mul, modulus] = f.inst_raw_operands(&r) else {
                    return None;
                };
                (r.op == i.op && const_int_of(f, ValueId::new(modulus))?.0 == m)
                    .then_some((ValueId::new(mul), bb))
            };
            let step = |v| {
                let (mul, _) = rem(v)?;
                let (prod, _) = def(mul)?;
                if prod.op != Opcode::Mul {
                    return None;
                }
                let &[x, factor] = f.inst_raw_operands(&prod) else {
                    return None;
                };
                let (a, _) = const_int_of(f, ValueId::new(factor))?;
                (a > 1 && a < m).then_some((ValueId::new(x), a))
            };
            let previous = |v| {
                if let Some(pair) = step(v) {
                    return Some(pair);
                }
                // Control flow sometimes duplicates an identical step in
                // the two arms of a diamond. Require the original input
                // to be available before the merge, never on a backedge.
                let (phi, block) = def(v)?;
                if phi.op != Opcode::Phi || phi.ops_len != 4 {
                    return None;
                }
                let inc = f.phi_incomings(&phi);
                let (x, a) = step(inc[0].1)?;
                if step(inc[1].1)? != (x, a) {
                    return None;
                }
                let (_, origin) = rem(x)?;
                (origin != block && dom.dominates(origin, block)).then_some((x, a))
            };
            let Some((mut src, mut factor)) = step(i.result) else {
                continue;
            };
            let mut changed = false;
            for _ in 0..3 {
                let Some((prev, a)) = previous(src) else {
                    break;
                };
                if rem(prev).is_none() {
                    break;
                }
                src = prev;
                factor = factor * a % m;
                changed = true;
            }
            if changed {
                plans.push((id, src, factor, k))
            }
        }
    }
    for &(id, x, a, m) in &plans {
        let c = insert_const_int_before(f, id, I, a);
        let prod = before(f, id, Opcode::Mul, &[x.raw(), c.raw()]);
        let (ops_start, ops_len) = f.push_operands(&[prod.raw(), m]);
        let i = &mut f.insts[id.index()];
        i.ops_start = ops_start;
        i.ops_len = ops_len;
    }
    !plans.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder};
    use wz_target::TargetSpec;

    #[test]
    fn pipelines_only_bounded_products_and_preserves_intermediate_uses() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (op, mods, factors, len, expected) in [
            (Opcode::SRem, [101, 101], [31, 17], 263, true),
            (Opcode::URem, [101, 101], [3, 9], 257, true),
            (Opcode::SRem, [15, 15], [3, 5], 259, true),
            (Opcode::SRem, [101, 103], [3, 9], 263, false),
            (Opcode::SRem, [256, 256], [3, 9], 263, false),
            (Opcode::SRem, [101, 101], [3, u64::MAX], 263, false),
            (Opcode::SRem, [101, 101], [3, 9], 255, false),
            (Opcode::SRem, [i32::MAX as u64 + 2; 2], [3, 9], 256, false),
        ] {
            let mut m = ModuleBuilder::new(target);
            let fid = m.declare_function("mod_steps", vec![I], vec![I], CallingConv::Rust);
            let mut b = m.build_function(fid);
            let [entry, h, body, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let seed = b.param(0);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let limit = b.const_int(I, len);
            let k = factors.map(|a| b.const_int(I, a as u128));
            let m1 = mods.map(|a| b.const_int(I, a as u128));
            b.jump(h);
            b.switch_to_block(h);
            let (iv_id, iv) = b.phi(I, &[(entry, zero)]);
            let (s_id, s) = b.phi(I, &[(entry, seed)]);
            let (a_id, acc) = b.phi(I, &[(entry, zero)]);
            let c = b.icmp(ICmpPred::Ult, iv, limit);
            b.branch(c, body, exit);
            b.switch_to_block(body);
            let p = b.mul(s, k[0]);
            let x = b.binop(op, InstFlags::NONE, p, m1[0]);
            let q = b.mul(x, k[1]);
            let y = b.binop(op, InstFlags::NONE, q, m1[1]);
            let temp = b.add(acc, x);
            let v = b.sub(temp, y);
            let next = b.add(iv, one);
            b.add_phi_incoming(iv_id, body, next);
            b.add_phi_incoming(s_id, body, y);
            b.add_phi_incoming(a_id, body, v);
            b.jump(h);
            b.switch_to_block(exit);
            let answer = b.add(s, acc);
            b.ret(&[answer]);
            b.finish();
            let module = m.finish();
            for arg in [i64::MIN, i64::MAX, -99, -1, 0, 1, 89] {
                let post = diff_check_pass(
                    &module,
                    &RangeInclusiveOptPass,
                    fid,
                    &[InterpValue::i64(arg)],
                    OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                    InterpConfig::default(),
                )
                .unwrap();
                let f = post.defined_func(fid).unwrap();
                let phis = f
                    .block_insts(h)
                    .filter(|i| f.insts[i.index()].op == Opcode::Phi)
                    .count();
                assert_eq!(phis > 3, expected, "{op:?} {mods:?} {factors:?} {len}");
            }
        }
    }

    #[test]
    fn pipeline_survives_data_dependent_diamonds_and_early_exit() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = ModuleBuilder::new(target);
        let id = m.declare_function("diamond", vec![I], vec![I], CallingConv::C);
        let mut b = m.build_function(id);
        let [entry, h, body, stop, path, yes, no, join, back, out] =
            std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let seed = b.param(0);
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let factor = b.const_int(I, 23);
        let modulus = b.const_int(I, 509);
        b.jump(h);
        b.switch_to_block(h);
        let (counter, idx) = b.phi(I, &[(entry, zero)]);
        let (state, s) = b.phi(I, &[(entry, seed)]);
        let (sum, a) = b.phi(I, &[(entry, zero)]);
        let more = b.icmp(ICmpPred::Slt, idx, modulus);
        b.branch(more, body, out);
        b.switch_to_block(body);
        let x = b.mul(s, factor);
        let y = b.binop(Opcode::SRem, InstFlags::NONE, x, modulus);
        let done = b.icmp(ICmpPred::Eq, y, one);
        b.branch(done, stop, path);
        b.switch_to_block(stop);
        let early = b.add(a, y);
        b.ret(&[early]);
        b.switch_to_block(path);
        let pos = b.icmp(ICmpPred::Sgt, y, idx);
        b.branch(pos, yes, no);
        b.switch_to_block(yes);
        let add = b.add(a, y);
        b.jump(join);
        b.switch_to_block(no);
        let sub = b.sub(a, y);
        b.jump(join);
        b.switch_to_block(join);
        let (_, value) = b.phi(I, &[(yes, add), (no, sub)]);
        b.jump(back);
        b.switch_to_block(back);
        let next = b.add(idx, one);
        b.add_phi_incoming(counter, back, next);
        b.add_phi_incoming(state, back, y);
        b.add_phi_incoming(sum, back, value);
        b.jump(h);
        b.switch_to_block(out);
        let end = b.add(a, s);
        b.ret(&[end]);
        b.finish();
        let module = m.finish();
        for input in [i64::MAX, 1, 0, 100, -77, i64::MIN] {
            let after = diff_check_pass(
                &module,
                &RangeInclusiveOptPass,
                id,
                &[InterpValue::i64(input)],
                OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(id).unwrap();
            assert!(
                f.block_insts(h)
                    .filter(|id| f.insts[id.index()].op == Opcode::Phi)
                    .count()
                    > 3
            );
        }
    }
}

#[cfg(test)]
#[test]
fn compose_identical_modular_steps_across_diamonds() {
    use crate::fuzz::diff_check_module;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module};
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (op, m, k, other, expected) in [
        (Opcode::SRem, 15, 3, 3, true),
        (Opcode::URem, 21, 4, 4, true),
        (Opcode::SRem, 101, 3, 4, false),
        (Opcode::SRem, 101, u64::MAX, u64::MAX, false),
        (Opcode::SRem, 2147483649, 9, 9, false),
    ] {
        let mut mbuild = ModuleBuilder::new(target);
        let id = mbuild.declare_function("diamond", vec![I], vec![I], CallingConv::Rust);
        let mut b = mbuild.build_function(id);
        let [entry, h, body, left, right, join, out] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let seed = b.param(0);
        let md = b.const_int(I, m);
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let five = b.const_int(I, 5);
        let a = b.const_int(I, k as u128);
        let z = b.const_int(I, other as u128);
        b.jump(h);
        b.switch_to_block(h);
        let (iv, n) = b.phi(I, &[(entry, zero)]);
        let (acc, x) = b.phi(I, &[(entry, seed)]);
        let more = b.icmp(ICmpPred::Ult, n, five);
        b.branch(more, body, out);
        b.switch_to_block(body);
        let rem = b.binop(op, InstFlags::NONE, x, md);
        let low = b.binop(Opcode::And, InstFlags::NONE, n, one);
        let cond = b.icmp(ICmpPred::Eq, low, zero);
        b.branch(cond, left, right);
        b.switch_to_block(left);
        let prod = b.mul(rem, a);
        let l = b.binop(op, InstFlags::NONE, prod, md);
        b.jump(join);
        b.switch_to_block(right);
        let prod = b.mul(rem, z);
        let r = b.binop(op, InstFlags::NONE, prod, md);
        b.jump(join);
        b.switch_to_block(join);
        let (_, y) = b.phi(I, &[(left, l), (right, r)]);
        let prod = b.mul(y, five);
        let q = b.binop(op, InstFlags::NONE, prod, md);
        let next = b.add(n, one);
        b.add_phi_incoming(iv, join, next);
        b.add_phi_incoming(acc, join, q);
        b.jump(h);
        b.switch_to_block(out);
        b.ret(&[x]);
        b.finish();
        let before = mbuild.finish();
        let mut after = before.clone();
        let f = after.defined_func_mut(id).unwrap();
        let graph = CfgInfo::compute(f);
        let dom = DomTree::compute(f, &graph);
        let loops = LoopForest::compute(f, &graph, &dom);
        assert_eq!(flatten(f, &dom, &loops.loops[0]), expected);
        verify_module(&after).unwrap();
        for s in [i64::MIN, -103, -7, 0, 7, 103, i64::MAX] {
            diff_check_module(
                &before,
                &after,
                id,
                &[InterpValue::i64(s)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
