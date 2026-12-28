//! After range analysis has removed side exits, give each position in
//! a repeated short dispatch its own branch history. Limit the extra
//! expansion to one inner loop with alternative writes to a common slot.
use super::*;

pub(crate) fn late_unroll(
    f: &mut Function,
    module: Option<&Module>,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    let (g, d, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
    for lp in &loops.loops {
        if lp.parent.is_none()
            && lp.children.is_empty()
            && lp.blocks.len() <= MAX_LOOP_BLOCKS
            && tiers.tier(lp.header) == Tier::Hot
            && lp.blocks.iter().any(|&bb| {
                f.block_insts(bb)
                    .any(|id| is_plain_direct_self_call(f, &f.insts[id.index()]))
            })
            && let Some(plan) =
                analyze_small_const_loop(f, g, d, lp, tiers, wz_target::Arch::AArch64, true)
            && (2..=4).contains(&plan.trip)
        {
            emit_unrolled_small_loop(f, &plan);
            f.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
            return true;
        }
        if lp.parent.is_some()
            && lp.blocks.len() > MAX_LOOP_BLOCKS
            && lp.children.is_empty()
            && tiers.tier(lp.header) == Tier::Hot
            && let Some(plan) =
                analyze_small_const_loop(f, g, d, lp, tiers, wz_target::Arch::AArch64, true)
            && (2..=4).contains(&plan.trip)
        {
            emit_unrolled_small_loop(f, &plan);
            f.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
            return true;
        }
        if lp.parent.is_none()
            || !lp.children.is_empty()
            || !(4..=12).contains(&lp.blocks.len())
            || tiers.tier(lp.header) != Tier::Hot
        {
            continue;
        }
        if lp.blocks.iter().any(|b| {
            f.blocks[b.index()].region.is_valid()
                || g.succs(*b)
                    .iter()
                    .any(|t| !lp.blocks.contains(t) && !lp.latches.contains(b))
        }) {
            continue;
        }
        let mut slot = None;
        let mut stores = 0;
        let mut branches = 0;
        if lp.blocks.iter().flat_map(|b| f.block_insts(*b)).any(|id| {
            let i = &f.insts[id.index()];
            match i.op {
                Opcode::Branch => {
                    branches += 1;
                    false
                }
                Opcode::Store => {
                    let dest = f.inst_raw_operands(i)[0];
                    stores += 1;
                    *slot.get_or_insert(dest) != dest
                }
                Opcode::Call => true,
                _ => false,
            }
        }) || stores < 2
            || branches < 3
        {
            continue;
        }
        if let Some(plan) =
            analyze_small_const_loop(f, g, d, lp, tiers, wz_target::Arch::AArch64, true)
            && plan.trip > NORMAL_TRIP
            && plan.blocks.len() * plan.trip <= 192
        {
            emit_unrolled_small_loop(f, &plan);
            f.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
            return true;
        }
    }
    false
}
