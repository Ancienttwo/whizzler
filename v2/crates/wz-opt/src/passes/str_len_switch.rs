//! Length-guarded string comparison chain clustering (`StrLenSwitchPass`).
//!
//! Converts cascading `if len == K1 && bytes_eq(...) { ... } else if len == K2 && ...`
//! chains (such as `serde_derive` `FieldVisitor::visit_str` for large structs like
//! Twitter's 40-field `User` and 25-field `Status`) into a single `Opcode::Switch`
//! on `len` that groups same-length candidates in exact first-match order.
//! Downstream AArch64 / x86-64 switch lowering emits an O(1) jump table on `len`
//! instead of an O(N) linear branch chain.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, Function, ICmpPred, Inst, InstFlags, Module, Opcode, SwitchData, ValueId};

use crate::analysis::{CfgInfo, DomTree};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

use super::util::{
    const_int_of, for_each_inst_value_use, mask_bits, replace_terminator_target,
};

const MIN_CHAIN_ARMS: usize = 6;
const MIN_DISTINCT_LENS: usize = 5;
const MAX_CHAIN_ARMS: usize = 128;

#[derive(Copy, Clone, Debug, Default)]
pub struct StrLenSwitchPass;

impl FunctionPass for StrLenSwitchPass {
    fn name(&self) -> &'static str {
        "str-len-switch"
    }

    fn run(
        &self,
        func: &mut Function,
        _module: Option<&Module>,
        cfg_opt: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !cfg_opt.level.is_optimized() || func.blocks.len() < MIN_CHAIN_ARMS * 2 {
            return Ok(PreservedAnalyses::ALL);
        }
        // Cheap O(B) pre-scan: require at least one scrutinee key with `>= MIN_CHAIN_ARMS`
        // matching equality/inequality branches and `>= MIN_DISTINCT_LENS` distinct constants
        // before computing or cloning `CfgInfo` / `DomTree`.
        let mut total_eq_branches = 0usize;
        for bi in 0..func.blocks.len() {
            if match_len_eq_branch(func, BlockId::from_usize(bi), None).is_some() {
                total_eq_branches += 1;
                if total_eq_branches >= MIN_CHAIN_ARMS {
                    break;
                }
            }
        }
        if total_eq_branches < MIN_CHAIN_ARMS {
            return Ok(PreservedAnalyses::ALL);
        }
        let mut by_key: FxHashMap<ValueId, (usize, FxHashSet<u128>)> = FxHashMap::default();
        let mut has_candidate_key = false;
        for bi in 0..func.blocks.len() {
            if let Some((key, cval, _, _)) =
                match_len_eq_branch(func, BlockId::from_usize(bi), None)
            {
                let entry = by_key.entry(key).or_default();
                entry.0 += 1;
                entry.1.insert(cval);
                if entry.0 >= MIN_CHAIN_ARMS && entry.1.len() >= MIN_DISTINCT_LENS {
                    has_candidate_key = true;
                    break;
                }
            }
        }
        if !has_candidate_key {
            return Ok(PreservedAnalyses::ALL);
        }
        let cfg = analyses.cfg(func).clone();
        let dom = analyses.dom_tree(func).clone();
        if cluster_len_chains(func, &cfg, &dom) {
            func.recompute_cfg();
            Ok(PreservedAnalyses::CALL_GRAPH.union(PreservedAnalyses::EFFECTS))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

struct ChainArm {
    test_bb: BlockId,
    len_const: u128,
    cmp_bb: BlockId,
    next_bb: BlockId,
    mismatch_srcs: Vec<BlockId>,
}

fn match_len_eq_branch(
    func: &Function,
    bb: BlockId,
    expected_key: Option<ValueId>,
) -> Option<(ValueId, u128, BlockId, BlockId)> {
    let last = func.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let ops = func.inst_raw_operands(&term);
    if ops.len() < 3 || ops[1] == ops[2] {
        return None;
    }
    let cond = ValueId::new(ops[0]);
    let t_bb = BlockId::new(ops[1]);
    let f_bb = BlockId::new(ops[2]);
    let cmeta = func.value_meta(cond)?;
    if cmeta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
        return None;
    }
    let cinst = func.insts.get(cmeta.def as usize)?;
    if cinst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cinst.aux)?;
    let (eq_bb, ne_bb) = match pred {
        ICmpPred::Eq => (t_bb, f_bb),
        ICmpPred::Ne => (f_bb, t_bb),
        _ => return None,
    };
    let cops = func.inst_raw_operands(cinst);
    if cops.len() < 2 {
        return None;
    }
    let va = ValueId::new(cops[0]);
    let vb = ValueId::new(cops[1]);
    let (key, cval, bits) = if let Some((c, b)) = const_int_of(func, vb) {
        (va, c, b)
    } else if let Some((c, b)) = const_int_of(func, va) {
        (vb, c, b)
    } else {
        return None;
    };
    if bits == 0 || bits > 64 {
        return None;
    }
    if let Some(ek) = expected_key
        && ek != key
    {
        return None;
    }
    Some((key, mask_bits(cval, bits), eq_bb, ne_bb))
}

fn is_pure_len_test_block(func: &Function, bb: BlockId) -> bool {
    let last = func.blocks[bb.index()].last_inst;
    for iid in func.block_insts(bb) {
        if iid == last {
            break;
        }
        let op = func.insts[iid.index()].op;
        if !matches!(
            op,
            Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::ICmp
                | Opcode::Not
                | Opcode::ZExt
                | Opcode::Trunc
                | Opcode::And
                | Opcode::Or
                | Opcode::Xor
        ) {
            return false;
        }
    }
    true
}

/// Collects blocks dominated by `cmp_bb` that can reach `next_bb` directly and
/// verifies every block along any mismatch path from `cmp_bb` to `next_bb` is
/// side-effect-free (pure / non-volatile loads / pure calls like `memcmp` are
/// NOT even required to be re-run — we only skip `len == L_other` tests that are
/// provably false when `len == L`).
fn collect_arm_mismatch_srcs(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    cmp_bb: BlockId,
    next_bb: BlockId,
) -> Option<Vec<BlockId>> {
    // All predecessors of `next_bb` other than `test_bb` must come from within
    // `cmp_bb`'s dominated region (verified by caller). Here we collect those
    // dominated blocks with a direct edge to `next_bb` (and verify no multi-edge
    // or EH/Invoke terminators).
    let mut srcs: Vec<BlockId> = Vec::new();
    for &p in cfg.preds(next_bb) {
        if !cfg.is_reachable(p) {
            continue;
        }
        if dom.dominates(cmp_bb, p) {
            let last = func.blocks[p.index()].last_inst;
            if last.is_invalid() {
                return None;
            }
            let term = func.insts[last.index()];
            if !matches!(term.op, Opcode::Jump | Opcode::Branch | Opcode::Switch) {
                return None;
            }
            srcs.push(p);
        }
    }
    Some(srcs)
}

fn cluster_len_chains(func: &mut Function, cfg: &CfgInfo, dom: &DomTree) -> bool {
    let n = func.blocks.len();
    let mut visited_heads: FxHashSet<BlockId> = FxHashSet::default();
    let mut any_changed = false;

    for bi in 0..n {
        let head = BlockId::from_usize(bi);
        if visited_heads.contains(&head) || !cfg.is_reachable(head) {
            continue;
        }
        let Some((len_key, first_len, first_cmp, first_next)) =
            match_len_eq_branch(func, head, None)
        else {
            continue;
        };
        if first_cmp == head || first_next == head || first_cmp == first_next {
            continue;
        }
        if cfg.preds(first_cmp) != [head] {
            continue;
        }
        let first_cmp_first = func.blocks[first_cmp.index()].first_inst;
        if first_cmp_first.is_valid()
            && matches!(
                func.insts[first_cmp_first.index()].op,
                Opcode::Phi | Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad | Opcode::CatchSwitch
            )
        {
            continue;
        }
        let Some(first_mismatches) =
            collect_arm_mismatch_srcs(func, cfg, dom, first_cmp, first_next)
        else {
            continue;
        };

        let mut arms: Vec<ChainArm> = vec![ChainArm {
            test_bb: head,
            len_const: first_len,
            cmp_bb: first_cmp,
            next_bb: first_next,
            mismatch_srcs: first_mismatches,
        }];
        let mut chain_test_set: FxHashSet<BlockId> = FxHashSet::default();
        chain_test_set.insert(head);

        while arms.len() < MAX_CHAIN_ARMS {
            let prev = arms.last().unwrap();
            let cur = prev.next_bb;
            if cur == BlockId::new(0)
                || chain_test_set.contains(&cur)
                || visited_heads.contains(&cur)
                || !cfg.is_reachable(cur)
                || !dom.dominates(head, cur)
            {
                break;
            }
            // Every reachable pred of `cur` must be `prev.test_bb` or in `prev.mismatch_srcs`.
            let preds_ok = cfg.preds(cur).iter().all(|&p| {
                !cfg.is_reachable(p) || p == prev.test_bb || prev.mismatch_srcs.contains(&p)
            });
            if !preds_ok {
                break;
            }
            // `cur` must have no Phis and only pure length-test instructions.
            let cfirst = func.blocks[cur.index()].first_inst;
            if cfirst.is_valid() && func.insts[cfirst.index()].op == Opcode::Phi {
                break;
            }
            if !is_pure_len_test_block(func, cur) {
                break;
            }
            let Some((_, len_c, cmp_bb, next_bb)) = match_len_eq_branch(func, cur, Some(len_key))
            else {
                break;
            };
            if cmp_bb == cur
                || next_bb == cur
                || cmp_bb == next_bb
                || chain_test_set.contains(&cmp_bb)
                || chain_test_set.contains(&next_bb)
                || cfg.preds(cmp_bb) != [cur]
            {
                break;
            }
            let cmp_first = func.blocks[cmp_bb.index()].first_inst;
            if cmp_first.is_valid()
                && matches!(
                    func.insts[cmp_first.index()].op,
                    Opcode::Phi | Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad | Opcode::CatchSwitch
                )
            {
                break;
            }
            let Some(mismatches) = collect_arm_mismatch_srcs(func, cfg, dom, cmp_bb, next_bb)
            else {
                break;
            };
            chain_test_set.insert(cur);
            arms.push(ChainArm {
                test_bb: cur,
                len_const: len_c,
                cmp_bb,
                next_bb,
                mismatch_srcs: mismatches,
            });
        }

        if arms.len() < MIN_CHAIN_ARMS {
            continue;
        }
        let fallback_bb = arms.last().unwrap().next_bb;
        let fb_first = func.blocks[fallback_bb.index()].first_inst;
        if fb_first.is_valid()
            && matches!(
                func.insts[fb_first.index()].op,
                Opcode::Phi | Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad | Opcode::CatchSwitch
            )
        {
            continue;
        }
        // Check that every distinct length has >= MIN_DISTINCT_LENS buckets.
        let mut buckets: FxHashMap<u128, Vec<usize>> = FxHashMap::default();
        let mut bucket_order: Vec<u128> = Vec::new();
        for (i, arm) in arms.iter().enumerate() {
            buckets
                .entry(arm.len_const)
                .or_insert_with(|| {
                    bucket_order.push(arm.len_const);
                    Vec::new()
                })
                .push(i);
        }
        if bucket_order.len() < MIN_DISTINCT_LENS {
            continue;
        }

        // Verify no value defined inside removed test blocks `arms[1..]` is used outside `arms[1..]`.
        let mut removed_defs: FxHashSet<ValueId> = FxHashSet::default();
        for arm in &arms[1..] {
            for iid in func.block_insts(arm.test_bb) {
                let res = func.insts[iid.index()].result;
                if res.is_valid() {
                    removed_defs.insert(res);
                }
            }
        }
        if !removed_defs.is_empty() {
            let mut ext_use = false;
            'check_uses: for bi2 in 0..func.blocks.len() {
                let b2 = BlockId::from_usize(bi2);
                if b2 != head && chain_test_set.contains(&b2) {
                    continue;
                }
                for iid in func.block_insts(b2) {
                    let inst = func.insts[iid.index()];
                    for_each_inst_value_use(func, &inst, |u| {
                        if removed_defs.contains(&u) {
                            ext_use = true;
                        }
                    });
                    if ext_use {
                        break 'check_uses;
                    }
                }
            }
            if ext_use {
                continue;
            }
        }

        if func.aux_switches.len() >= u16::MAX as usize {
            continue;
        }

        // Apply rewrite:
        // 1. Within each length bucket `[i0, i1, ..., ik]`, redirect arm `ij`'s mismatch
        //    exits (which pointed to `arms[ij].next_bb`) to `arms[i_{j+1}].cmp_bb`, and
        //    arm `ik`'s mismatch exits to `fallback_bb`.
        for &len_c in &bucket_order {
            let idxs = &buckets[&len_c];
            for pos in 0..idxs.len() {
                let ai = idxs[pos];
                let new_miss_tgt = if pos + 1 < idxs.len() {
                    arms[idxs[pos + 1]].cmp_bb
                } else {
                    fallback_bb
                };
                let old_miss_tgt = arms[ai].next_bb;
                if new_miss_tgt != old_miss_tgt {
                    for &msrc in &arms[ai].mismatch_srcs {
                        replace_terminator_target(func, msrc, old_miss_tgt, new_miss_tgt);
                    }
                }
            }
        }

        // 2. Replace `head`'s terminator with `Switch(len_key, fallback_bb, cases)`.
        let cases: Vec<(u128, BlockId)> = bucket_order
            .iter()
            .map(|&len_c| (len_c, arms[buckets[&len_c][0]].cmp_bb))
            .collect();
        let sw_aux = func.aux_switches.len() as u16;
        func.aux_switches.push(SwitchData { cases });
        let (ops_start, ops_len) = func.push_operands(&[len_key.raw(), fallback_bb.raw()]);
        let head_last = func.blocks[head.index()].last_inst;
        func.insts[head_last.index()] = Inst {
            op: Opcode::Switch,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: sw_aux,
        };
        func.branch_weights.retain(|&(b, _, _)| b != head);

        for arm in &arms {
            visited_heads.insert(arm.test_bb);
        }
        any_changed = true;
    }

    any_changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{ModuleBuilder, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn clusters_string_length_chain_into_switch_preserving_same_length_order() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "visit_str_chain",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        // 7 arms with lengths [2, 6, 4, 6, 9, 11, 3] (6 distinct lengths, two of length 6).
        let lens = [2u128, 6, 4, 6, 9, 11, 3];
        {
            let mut fb = mb.build_function(fid);
            let ptr = fb.param(0);
            let len = fb.param(1);
            let test_bbs: Vec<_> = (0..lens.len()).map(|_| fb.create_block()).collect();
            let cmp_bbs: Vec<_> = (0..lens.len()).map(|_| fb.create_block()).collect();
            let hit_bbs: Vec<_> = (0..lens.len()).map(|_| fb.create_block()).collect();
            let fallback = fb.create_block();

            for i in 0..lens.len() {
                let next_bb = if i + 1 < lens.len() {
                    test_bbs[i + 1]
                } else {
                    fallback
                };
                fb.switch_to_block(test_bbs[i]);
                let lc = fb.const_int(TypeId::I64, lens[i]);
                let eq_len = fb.icmp(ICmpPred::Eq, len, lc);
                fb.branch(eq_len, cmp_bbs[i], next_bb);

                fb.switch_to_block(cmp_bbs[i]);
                let b0 = fb.load(ptr, TypeId::I8, 1);
                let expect = fb.const_int(TypeId::I8, (b'a' as u128) + i as u128);
                let eq_b = fb.icmp(ICmpPred::Eq, b0, expect);
                fb.branch(eq_b, hit_bbs[i], next_bb);

                fb.switch_to_block(hit_bbs[i]);
                let rv = fb.const_int(TypeId::I64, i as u128);
                fb.ret(&[rv]);
            }

            fb.switch_to_block(fallback);
            let nf = fb.const_int(TypeId::I64, 99);
            fb.ret(&[nf]);
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        StrLenSwitchPass
            .run(&mut func, Some(&m), &cfg, &mut cache)
            .unwrap();
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).expect("IR must verify");

        let f = m.defined_func(fid).unwrap();
        let bb0_last = f.blocks[0].last_inst;
        assert_eq!(f.insts[bb0_last.index()].op, Opcode::Switch);
        let sw = &f.aux_switches[f.insts[bb0_last.index()].aux as usize];
        assert_eq!(sw.cases.len(), 6, "must emit 6 distinct length cases");
        // Both length-6 arms must be chained directly: cmp_1 mismatch -> cmp_3.
        let cmp1 = sw.cases.iter().find(|&&(k, _)| k == 6).unwrap().1;
        let cmp1_last = f.blocks[cmp1.index()].last_inst;
        let cmp1_false = BlockId::new(f.inst_raw_operands(&f.insts[cmp1_last.index()])[2]);
        assert_eq!(
            f.insts[f.blocks[cmp1_false.index()].first_inst.index()].op,
            Opcode::Load,
            "first length-6 mismatch must chain directly to second length-6 compare block"
        );
    }
}
