//! Late ARM64 vectorization of hot memory loops and strict FP recurrences.
//! Run after unrolling and memory promotion have exposed the register updates.
use crate::analysis::LoopInfo;
use crate::passes::util::{batch_replace_uses, first_non_phi_inst, for_each_inst_value_use};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses, allow_loop_expansion,
};
use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags,
    ValueId,
};

#[path = "fp_loops/best_key.rs"]
mod best_key;
#[path = "fp_loops/copy.rs"]
mod copy;
#[path = "fp_loops/distance.rs"]
mod distance;
#[path = "fp_loops/escape.rs"]
mod escape;
#[path = "fp_loops/excluded.rs"]
mod excluded;
#[path = "fp_loops/fields.rs"]
mod fields;
#[path = "fp_loops/latch_iv.rs"]
mod latch_iv;
#[path = "fp_loops/nested.rs"]
mod nested;
#[path = "fp_loops/pairs.rs"]
mod pairs;
#[path = "fp_loops/recurrence.rs"]
mod recurrence;
#[path = "fp_loops/remat.rs"]
mod remat;
#[path = "fp_loops/root_guard.rs"]
mod root_guard;
#[path = "fp_loops/streams.rs"]
mod streams;
#[path = "fp_loops/strict_vec.rs"]
mod strict_vec;
#[path = "fp_loops/wrapped_rows.rs"]
mod wrapped_rows;

pub(crate) struct FpLoops;
impl FunctionPass for FpLoops {
    fn name(&self) -> &'static str {
        "fp-loops"
    }

    fn run(
        &self,
        f: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level != wz_target::OptLevel::Aggressive
            || cfg.target.target.arch != wz_target::Arch::AArch64
            || f.meta.cold
            || f.blocks.len() < 3
        {
            return Ok(PreservedAnalyses::ALL);
        }
        if !crate::pipeline::cfg_has_rpo_back_edge(analyses.cfg(f)) {
            return Ok(PreservedAnalyses::ALL);
        }
        // Let the vectorizers see the original induction variables first.
        // Recompute the graph only when a preceding rewrite changed it.
        let preserved = Self::run_core(f, module, cfg, analyses)?;
        if preserved != PreservedAnalyses::ALL {
            f.recompute_cfg();
            analyses.invalidate(preserved);
        }
        if latch_iv::run(f, module, analyses) {
            return Ok(preserved.intersect(
                PreservedAnalyses::CFG_ONLY
                    .union(PreservedAnalyses::CALL_GRAPH)
                    .union(PreservedAnalyses::EFFECTS)
                    .union(PreservedAnalyses::COLD_TIER),
            ));
        }
        Ok(preserved)
    }
}

impl FpLoops {
    fn run_core(
        f: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        let products = f.insts.iter().any(|i| i.op == Opcode::FMul);
        let keys = f.blocks.len() >= 19
            && f.insts
                .iter()
                .filter(|i| i.op == Opcode::FCmp)
                .nth(2)
                .is_some();
        let copies = cfg.target.target.max_simd_width().bytes() >= 16 && copy::has_candidate(f);
        let grids = cfg.target.target.max_simd_width().bytes() >= 16
            && f.insts.len() >= 40
            && f.insts.iter().any(|i| i.op == Opcode::LShr)
            && f.insts.iter().any(|i| i.op == Opcode::Store);
        let mut changed = remat::run(f, module, analyses);
        if products && f.insts.iter().any(|i| i.op == Opcode::FNeg) {
            changed |= strict_vec::fold_fcmp_abs(f, analyses.cfg(f).rpo());
        }
        if !(changed || products || keys || copies || grids) {
            return Ok(PreservedAnalyses::ALL);
        }
        if grids {
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            let mut escaping = None;
            for lp in loops.loops.iter().rev() {
                let tier = tiers.tier(lp.header);
                if lp.children.is_empty()
                    && tier == crate::Tier::Hot
                    && !f.blocks[lp.header.index()].cold
                    && allow_loop_expansion(cfg.level, tier, 64, 280)
                    && wrapped_rows::transform(f, graph, lp, &mut escaping)
                {
                    changed = true;
                    f.recompute_cfg();
                    analyses.invalidate(PreservedAnalyses::NONE);
                    break;
                }
            }
        }
        if copies {
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            if copy::transform_all(f, graph, loops, tiers, cfg) {
                f.recompute_cfg();
                analyses.invalidate(PreservedAnalyses::NONE);
                changed = true;
            }
        }
        let preserved = if changed {
            PreservedAnalyses::NONE
        } else {
            PreservedAnalyses::ALL
        };
        if !products && !keys {
            return Ok(preserved);
        }
        let (graph, dom, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
        for lp in loops.loops.iter().rev() {
            let tier = tiers.tier(lp.header);
            if !lp.children.is_empty()
                || f.blocks[lp.header.index()].cold
                || tier != crate::Tier::Hot
                || lp
                    .blocks
                    .iter()
                    .any(|bb| f.blocks[bb.index()].region.is_valid())
            {
                continue;
            }
            // Three guarded updates require at least a header plus
            // three sets of five arms and a join.
            if keys
                && (19..=80).contains(&lp.blocks.len())
                && allow_loop_expansion(cfg.level, tier, 64, 96)
                && best_key::transform(f, graph, dom, lp)
            {
                return Ok(PreservedAnalyses::NONE);
            }
            if !products {
                continue;
            }
            if lp.blocks.len() == 3
                && allow_loop_expansion(cfg.level, tier, 64, 320)
                && excluded::transform(f, graph, lp)
            {
                return Ok(PreservedAnalyses::NONE);
            }
            if lp.blocks.len() == 2
                && let Some(parent) = lp.parent
                && allow_loop_expansion(cfg.level, tier, 64, 768)
                && escape::try_batch(f, graph, lp, &loops.loops[parent.index()])
            {
                return Ok(PreservedAnalyses::NONE);
            }
            if (2..=12).contains(&lp.blocks.len())
                && lp.latches.len() == 1
                && cfg.target.target.max_simd_width().bytes() >= 16
                && let Some(parent) = lp.parent
                && allow_loop_expansion(cfg.level, tier, 64, 768)
                && recurrence::batch_recurrence(f, graph, dom, lp, &loops.loops[parent.index()])
            {
                return Ok(PreservedAnalyses::NONE);
            }
            if lp.blocks.len() == 1
                && cfg.target.target.max_simd_width().bytes() >= 16
                && let Some(parent) = lp.parent
                && allow_loop_expansion(cfg.level, tier, 64, 512)
                && nested::batch_nested(f, graph, dom, lp, &loops.loops[parent.index()])
            {
                return Ok(PreservedAnalyses::NONE);
            }
            if lp.latches.len() == 2
                && allow_loop_expansion(cfg.level, tier, 64, 96)
                && fields::share(f, lp, dom)
            {
                fields::predicate(f, lp, graph);
                fields::join_latches(f, lp, graph);
                return Ok(PreservedAnalyses::NONE);
            }
            if lp.blocks.len() == 1
                && allow_loop_expansion(cfg.level, tier, 64, 128)
                && pairs::try_pack(f, lp, graph.preds(lp.header))
            {
                return Ok(PreservedAnalyses::NONE);
            }
        }
        if !products {
            return Ok(preserved);
        }
        if cfg.target.target.max_simd_width().bytes() >= 16 {
            let mut uses = None;
            for lp in loops.loops.iter().rev() {
                if lp.blocks.len() == 1
                    && tiers.tier(lp.header) == crate::Tier::Hot
                    && !f.blocks[lp.header.index()].cold
                    && !f.blocks[lp.header.index()].region.is_valid()
                    && strict_vec::slp_block(f, dom, lp, &mut uses)
                {
                    return Ok(PreservedAnalyses::NONE);
                }
            }
        }
        let mut pair_counts = None;
        let mut counts = None;
        for lp in loops.loops.iter().rev() {
            if !lp.children.is_empty()
                || tiers.tier(lp.header) != crate::Tier::Hot
                || f.blocks[lp.header.index()].cold
                || lp
                    .blocks
                    .iter()
                    .any(|b| f.blocks[b.index()].region.is_valid())
            {
                continue;
            }
            if distance::pack(f, graph, &lp.blocks, &mut pair_counts) {
                changed = true;
            }
            if lp.blocks.len() == 4 && root_guard::sink(f, graph, lp, &mut counts).is_some() {
                changed = true;
            }
            if lp.blocks.len() == 3 && lp.latches.len() == 1 && fields::predicate(f, lp, graph) {
                return Ok(PreservedAnalyses::NONE);
            }
        }

        for lp in loops.loops.iter().rev() {
            let tier = tiers.tier(lp.header);
            if lp.children.is_empty()
                && tier == crate::Tier::Hot
                && !lp
                    .blocks
                    .iter()
                    .any(|bb| f.blocks[bb.index()].region.is_valid())
                && allow_loop_expansion(cfg.level, tier, 64, 128)
                && streams::transform(f, graph, lp)
            {
                changed = true;
            }
        }
        if changed {
            f.recompute_cfg();
            return Ok(PreservedAnalyses::NONE);
        }
        Ok(PreservedAnalyses::ALL)
    }
}

fn def(f: &Function, v: ValueId) -> Option<Inst> {
    let m = f.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    f.insts.get(m.def as usize).copied()
}

fn before(
    f: &mut Function,
    pos: InstId,
    op: Opcode,
    ty: TypeId,
    args: &[u32],
    aux: u16,
) -> ValueId {
    let (ops_start, ops_len) = f.push_operands(args);
    let result = f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE);
    f.insert_inst_before(
        pos,
        Inst {
            op,
            flags: InstFlags::NONE,
            result,
            ops_start,
            ops_len,
            aux,
        },
    );
    result
}

fn incoming(f: &Function, i: Inst, pred: BlockId) -> Option<ValueId> {
    f.inst_raw_operands(&i)
        .as_chunks::<2>()
        .0
        .iter()
        .find(|p| p[0] == pred.raw())
        .map(|p| ValueId::new(p[1]))
}

fn add_edge(f: &mut Function, phi: ValueId, bb: BlockId, v: ValueId) {
    let id = f.values[phi.index()].def as usize;
    let mut args = f.inst_raw_operands(&f.insts[id]).to_vec();
    args.extend([bb.raw(), v.raw()]);
    let (start, len) = f.push_operands(&args);
    f.insts[id].ops_start = start;
    f.insts[id].ops_len = len;
}

/// A fast path may skip the entire scalar block only if it produces
/// no value used in a different block. Compute this lazily once for all
/// candidate single-block loops in the same version of the function.
fn live_out_blocks(f: &Function) -> Vec<bool> {
    let mut escapes = vec![false; f.blocks.len()];
    for (i, link) in f.insts.iter().zip(&f.inst_links) {
        if !link.block.is_valid() {
            continue;
        }
        for_each_inst_value_use(f, i, |v| {
            if let Some(meta) = f.value_meta(v)
                && !meta.flags.contains(ValueFlags::IS_PARAM)
            {
                let bb = f.inst_links[meta.def as usize].block;
                if bb.is_valid() && bb != link.block {
                    escapes[bb.index()] = true;
                }
            }
        });
    }
    escapes
}

fn swap_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
        ICmpPred::Eq => ICmpPred::Eq,
        ICmpPred::Ne => ICmpPred::Ne,
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
    }
}

fn invert_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
    }
}

#[cfg(test)]
#[path = "fp_loops/tests.rs"]
mod tests;
