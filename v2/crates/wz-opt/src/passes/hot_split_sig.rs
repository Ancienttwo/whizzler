//! Helper signature construction and SRet parameter preservation for
//! [`HotFastPathSplitPass`](super::hot_split::HotFastPathSplitPass).
//!
//! When an outlined cold region terminates via `TailReturn` and the caller has a
//! `ParamKind::SRet` parameter that is live-in to the outlined region, placing
//! that SRet parameter at index 0 with `ParamKind::SRet` (and preserving
//! `caller.sig.ret_attrs`) allows `TailRecPass` to convert the cold trampoline
//! `Call; Return` into a true `TailCall` on both AArch64 and x86-64. This lets
//! hot fast-path parsers like `has_next_key` and `has_next_element` stay
//! zero-frame leaf functions.

use rustc_hash::FxHashSet;
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, Inst, Module, Opcode, ParamAttrs, ParamKind, Signature,
    TypeId, ValueId,
};
use wz_runtime::ContentCache;
use wz_target::CallingConv;

use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses};

/// Thresholds `(min_region_insts, min_substantive_insts, min_net_saved)` for cold-region
/// outlining. Relaxed when outlining a cold tail-return region removes the sole call(s)
/// from the caller, enabling `TailRecPass` -> sibling `TailCall` -> zero-frame leaf codegen.
pub(super) const fn cold_region_thresholds(enables_leaf: bool) -> (usize, usize, usize) {
    if enables_leaf { (4, 3, 1) } else { (8, 6, 6) }
}

/// Returns `true` iff `bb` is a pure 1-instruction void `Return` block (zero Phis, zero
/// return operands — the shared return block used by `SRet` visitors like `__FieldVisitor::visit_str`).
pub(super) fn is_pure_void_return_block(func: &Function, bb: BlockId) -> bool {
    let b = &func.blocks[bb.index()];
    b.first_inst.is_valid()
        && b.first_inst == b.last_inst
        && func.insts[b.first_inst.index()].op == Opcode::Return
        && func.insts[b.first_inst.index()].ops_len == 0
}

/// Returns `true` iff `PreInlineHotSplitPass` should defer splitting `func` until after
/// cross-CGU `InlinePass` rounds: `func` is a small/medium inlinable `SRet` callee
/// (`<= 320` live insts) whose `SRet` pointer does NOT already escape into any non-cold
/// call (so keeping its cold error blocks unsplit avoids creating a `no_inline` cold
/// helper that would escape the caller's `Result`/`Option` `SRet` slot before SROA).
pub(crate) fn should_defer_pre_inline_sret(
    func: &Function,
    cold_or_noreturn: &FxHashSet<FuncId>,
) -> bool {
    let Some(sret_idx) = func.sig.sret_index() else {
        return false;
    };
    if func.meta.no_inline {
        return false;
    }
    let Some(&sret_val) = func.params.get(sret_idx) else {
        return false;
    };
    let mut live_insts = 0usize;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            live_insts += 1;
            if live_insts > 560 {
                return false;
            }
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Call | Opcode::TailCall | Opcode::Invoke | Opcode::IndirectCall
            ) {
                let is_cold_call = inst.op != Opcode::IndirectCall
                    && func
                        .aux_calls
                        .get(inst.aux as usize)
                        .is_some_and(|cd| match cd.target {
                            CallTarget::Direct(cid) => cold_or_noreturn.contains(&cid),
                            CallTarget::Indirect(_) => false,
                        });
                if !is_cold_call && func.inst_raw_operands(&inst).contains(&sret_val.raw()) {
                    return false;
                }
            }
        }
    }
    true
}

/// Pre-inline variant of [`HotFastPathSplitPass`](super::hot_split::HotFastPathSplitPass)
/// used before cross-CGU `InlinePass` rounds: skips small/medium inlinable `SRet`
/// callees (`<= 320` insts) so outlining their cold error blocks does not prematurely
/// escape the caller's `Result`/`Option` `SRet` slot across a `no_inline` boundary
/// before inlining, SROA, and jump-threading run. Non-inlined `SRet` functions are
/// still split by the post-inline `HotFastPathSplitPass`.
pub struct PreInlineHotSplitPass;

impl ModulePass for PreInlineHotSplitPass {
    fn name(&self) -> &'static str {
        "pre-inline-hot-split"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        super::hot_split::run_hot_split(module, cfg, analyses, true)
    }
}

/// Returns `true` iff `merge_bb` reaches a trivial void-`Return` block through
/// zero or more `LifetimeEnd* + Jump(next)` trampoline blocks (`caller` has no
/// direct return values), meaning a cold trampoline `call helper; jmp merge_bb`
/// is eligible for `TailRecPass` SRet tail-call conversion after CFG cleanup.
pub(crate) fn is_trivial_void_ret_merge(caller: &Function, merge_bb: BlockId) -> bool {
    if !caller.sig.returns.is_empty() {
        return false;
    }
    let mut cur = merge_bb;
    let mut visited = [BlockId::INVALID; 8];
    for hop in 0..8 {
        if visited[..hop].contains(&cur) || cur.index() >= caller.blocks.len() {
            return false;
        }
        visited[hop] = cur;
        let last = caller.blocks[cur.index()].last_inst;
        if last.is_invalid() {
            return false;
        }
        for iid in caller.block_insts(cur) {
            if iid == last {
                break;
            }
            if caller.insts[iid.index()].op != Opcode::LifetimeEnd {
                return false;
            }
        }
        let term = caller.insts[last.index()];
        match term.op {
            Opcode::Return => return caller.inst_raw_operands(&term).is_empty(),
            Opcode::Jump => {
                let Some(&raw_next) = caller.inst_raw_operands(&term).first() else {
                    return false;
                };
                cur = BlockId::new(raw_next);
            }
            _ => return false,
        }
    }
    false
}

/// Checks whether a `Jump(target)` from `bb` reaches a `Return` block suitable
/// for sibling tail-call conversion in `TailRecPass`:
/// - Direct 1-hop `target` containing only leading `Phi`s, optional `LifetimeEnd`s,
///   and a terminating `Return` (value or void), OR
/// - For void-return callers (`func.sig.returns.is_empty()`), a multi-hop chain of
///   up to 8 `LifetimeEnd* + Jump(next)` blocks ending in `Return []`.
pub(crate) fn find_tail_merge_return_block(
    func: &Function,
    bb: BlockId,
    target: BlockId,
    in_eh: impl Fn(BlockId) -> bool,
) -> Option<(BlockId, Inst)> {
    if target.is_invalid()
        || target == bb
        || target.index() >= func.blocks.len()
        || in_eh(target)
    {
        return None;
    }
    let mut seen_non_phi = false;
    let mut has_phi = false;
    let mut found_term: Option<Inst> = None;
    for m_iid in func.block_insts(target) {
        if found_term.is_some() {
            return None;
        }
        let m_inst = func.insts[m_iid.index()];
        match m_inst.op {
            Opcode::Phi => {
                if seen_non_phi {
                    return None;
                }
                has_phi = true;
            }
            Opcode::LifetimeEnd => seen_non_phi = true,
            Opcode::Return | Opcode::Jump => {
                seen_non_phi = true;
                found_term = Some(m_inst);
            }
            _ => return None,
        }
    }
    let term = found_term?;
    if term.op == Opcode::Return {
        return Some((target, term));
    }
    // Multi-hop void-return trampoline chain (`lifetime_end*; jmp ... -> ret`).
    if has_phi || !func.sig.returns.is_empty() {
        return None;
    }
    let mut cur = BlockId::new(*func.inst_raw_operands(&term).first()?);
    let mut visited = [BlockId::INVALID; 8];
    visited[0] = target;
    for hop in 1..8 {
        if cur.is_invalid()
            || cur == bb
            || cur.index() >= func.blocks.len()
            || visited[..hop].contains(&cur)
            || in_eh(cur)
        {
            return None;
        }
        visited[hop] = cur;
        let last = func.blocks[cur.index()].last_inst;
        if last.is_invalid() {
            return None;
        }
        for iid in func.block_insts(cur) {
            if iid == last {
                break;
            }
            if func.insts[iid.index()].op != Opcode::LifetimeEnd {
                return None;
            }
        }
        let t = func.insts[last.index()];
        match t.op {
            Opcode::Return if func.inst_raw_operands(&t).is_empty() => return Some((target, t)),
            Opcode::Jump => cur = BlockId::new(*func.inst_raw_operands(&t).first()?),
            _ => return None,
        }
    }
    None
}

/// Builds the outlined helper [`Signature`] and (for `TailReturn` or trivial
/// void-return `SingleExit` regions whose caller has an SRet parameter in
/// `live_in`) moves the SRet `ValueId` to `live_in[0]` with `ParamKind::SRet`
/// so `TailRecPass` can tail-call the cold helper on all ABIs.
pub(crate) fn build_helper_signature_and_order(
    caller: &Function,
    is_tail_return: bool,
    void_ret_merge: Option<BlockId>,
    live_out_ty: Option<TypeId>,
    live_in: &mut Vec<ValueId>,
) -> Signature {
    let tail_eligible = is_tail_return
        || (live_out_ty.is_none()
            && void_ret_merge.is_some_and(|mbb| is_trivial_void_ret_merge(caller, mbb)));
    let mut propagate_sret = false;
    if tail_eligible
        && let Some(caller_sret_idx) = caller
            .sig
            .param_attrs
            .iter()
            .position(|a| a.kind == ParamKind::SRet)
        && let Some(&sret_val) = caller.params.get(caller_sret_idx)
        && let Some(pos) = live_in.iter().position(|&v| v == sret_val)
    {
        if pos != 0 {
            let v = live_in.remove(pos);
            live_in.insert(0, v);
        }
        propagate_sret = true;
    }

    let param_tys: Vec<TypeId> = live_in
        .iter()
        .map(|&v| caller.value_type(v).unwrap())
        .collect();
    let ret_tys: Vec<TypeId> = if is_tail_return {
        caller.sig.returns.clone()
    } else if let Some(ty) = live_out_ty {
        vec![ty]
    } else {
        Vec::new()
    };

    let mut sig = Signature::new(param_tys, ret_tys, CallingConv::Rust);
    if tail_eligible {
        if is_tail_return {
            sig.ret_attrs = caller.sig.ret_attrs.clone();
        }
        if propagate_sret {
            let mut attrs = vec![ParamAttrs::default(); live_in.len()];
            attrs[0].kind = ParamKind::SRet;
            sig.param_attrs = attrs;
        }
    }
    sig
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{FunctionMeta, ModuleBuilder};
    use wz_target::TargetSpec;

    #[test]
    fn tail_return_moves_sret_param_to_index_zero_and_marks_sret() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let mut sig = Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust);
        sig.param_attrs = vec![
            ParamAttrs {
                kind: ParamKind::SRet,
                ..ParamAttrs::default()
            },
            ParamAttrs::default(),
        ];
        let fid = mb.declare_function_with_meta("sret_caller", sig, FunctionMeta::new(target.features));
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.ret(&[]);
        }
        let m = mb.finish();
        let f = m.defined_func(fid).unwrap();
        let mut live_in = vec![f.params[1], f.params[0]];
        let hsig = build_helper_signature_and_order(f, true, None, None, &mut live_in);
        assert_eq!(live_in, vec![f.params[0], f.params[1]]);
        assert_eq!(hsig.param_attrs.len(), 2);
        assert_eq!(hsig.param_attrs[0].kind, ParamKind::SRet);
        assert_eq!(hsig.param_attrs[1].kind, ParamKind::Plain);
    }

    #[test]
    fn heap_opt_summary_recognizes_tailcall_buffer_only_drop_glue() {
        use crate::passes::heap_opt::HeapOptSummary;
        use crate::passes::tail_rec::TailRecPass;
        use crate::pipeline::{OptPipeline, OptPipelineConfig};
        use wz_ir::Linkage;
        use wz_target::OptLevel;

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let dealloc = mb.declare_extern(
            "__rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::Rust,
            ),
        );
        let mut meta = FunctionMeta::new(target.features);
        meta.linkage = Linkage::Internal;
        let drop_fid = mb.declare_function_with_meta(
            "drop_glue_vec_usize",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
            meta,
        );
        {
            let mut fb = mb.build_function(drop_fid);
            let bb0 = fb.create_block();
            let bb_free = fb.create_block();
            let bb_ret = fb.create_block();
            fb.switch_to_block(bb0);
            let p = fb.param(0);
            let cap = fb.load(p, TypeId::I64, 8);
            let zero = fb.const_int(TypeId::I64, 0);
            let has_cap = fb.icmp(wz_ir::ICmpPred::Ne, cap, zero);
            fb.branch(has_cap, bb_free, bb_ret);

            fb.switch_to_block(bb_free);
            let off8 = fb.const_int(TypeId::I64, 8);
            let ptr_field = fb.ptr_offset(p, off8);
            let buf = fb.load(ptr_field, TypeId::PTR, 8);
            let three = fb.const_int(TypeId::I64, 3);
            let bytes = fb.binop(Opcode::Shl, wz_ir::InstFlags::NONE, cap, three);
            let align = fb.const_int(TypeId::I64, 8);
            fb.call(dealloc, &[buf, bytes, align], TypeId::VOID, None, None);
            fb.jump(bb_ret);

            fb.switch_to_block(bb_ret);
            fb.ret(&[]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(TailRecPass);
        pipe.run_module(&mut module, None).unwrap();
        let f = module.defined_func(drop_fid).unwrap();
        assert!(
            f.blocks[1].last_inst.is_valid()
                && f.insts[f.blocks[1].last_inst.index()].op == Opcode::TailCall,
            "TailRecPass should convert dealloc + jump->ret into TailCall"
        );
        let summary = HeapOptSummary::compute(&module);
        assert!(
            summary.buffer_only_drop_glue.contains(&drop_fid),
            "HeapOptSummary must still recognize TailCall-terminated buffer-only drop_glue"
        );
    }

    #[test]
    fn hot_split_does_not_outline_balanced_unannotated_non_loop_branches() {
        use crate::passes::HotFastPathSplitPass;
        use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig};
        use wz_target::OptLevel;

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "zmij_like_format",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (x, is_fixed) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let fixed_bb = fb.create_block();
            let sci_bb = fb.create_block();
            let merge = fb.create_block();

            fb.switch_to_block(entry);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut pre = x;
            for _ in 0..30 {
                pre = fb.add(pre, c1);
            }
            fb.branch(is_fixed, fixed_bb, sci_bb);

            // Balanced ~60-inst fixed-point arm vs ~35-inst scientific arm (zero cold calls).
            fb.switch_to_block(fixed_bb);
            let mut f = pre;
            for _ in 0..60 {
                f = fb.add(f, c1);
            }
            fb.jump(merge);

            fb.switch_to_block(sci_bb);
            let mut s = pre;
            for _ in 0..35 {
                s = fb.add(s, c1);
            }
            fb.jump(merge);

            fb.switch_to_block(merge);
            let (_, res) = fb.phi(TypeId::I64, &[(fixed_bb, f), (sci_bb, s)]);
            fb.ret(&[res]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        HotFastPathSplitPass
            .run(&mut module, &cfg, &mut cache, None)
            .unwrap();
        assert_eq!(
            module.functions.len(),
            1,
            "balanced non-cold 2-way branch (60 vs 35 insts) must NOT be mis-outlined"
        );
    }

    #[test]
    fn pre_inline_hot_split_defers_small_sret_callee_until_post_inline() {
        use crate::passes::{HotFastPathSplitPass, PreInlineHotSplitPass};
        use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig};
        use wz_target::OptLevel;

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let mut cold_meta = FunctionMeta::new(target.features);
        cold_meta.cold = true;
        cold_meta.no_inline = true;
        let cold_err = mb.declare_function_with_meta(
            "make_cold_err",
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust),
            cold_meta,
        );
        {
            let mut fb = mb.build_function(cold_err);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (sret, code) = (fb.param(0), fb.param(1));
            fb.store(sret, code, 8);
            fb.ret(&[]);
            fb.finish();
        }
        let mut sret_sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I1],
            vec![],
            CallingConv::Rust,
        );
        sret_sig.param_attrs = vec![
            ParamAttrs {
                kind: ParamKind::SRet,
                ..ParamAttrs::default()
            },
            ParamAttrs::default(),
            ParamAttrs::default(),
        ];
        let callee_fid = mb.declare_function_with_meta(
            "small_sret_parser_helper",
            sret_sig,
            FunctionMeta::new(target.features),
        );
        {
            let mut fb = mb.build_function(callee_fid);
            let (sret, x, is_err) = (fb.param(0), fb.param(1), fb.param(2));
            let entry = fb.create_block();
            let err_bb = fb.create_block();
            let ok_bb = fb.create_block();
            let ret_bb = fb.create_block();
            fb.switch_to_block(entry);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut v = x;
            for _ in 0..40 {
                v = fb.add(v, c1);
            }
            fb.branch(is_err, err_bb, ok_bb);

            fb.switch_to_block(err_bb);
            let mut ev = v;
            for _ in 0..20 {
                ev = fb.add(ev, c1);
            }
            fb.call(cold_err, &[sret, ev], TypeId::VOID, None, None);
            fb.jump(ret_bb);

            fb.switch_to_block(ok_bb);
            fb.store(sret, v, 8);
            fb.jump(ret_bb);

            fb.switch_to_block(ret_bb);
            fb.ret(&[]);
            fb.finish();
        }
        let orig = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        let mut pre_mod = orig.clone();
        let mut cache = AnalysisCache::new();
        PreInlineHotSplitPass
            .run(&mut pre_mod, &cfg, &mut cache, None)
            .unwrap();
        assert_eq!(
            pre_mod.functions.len(),
            2,
            "PreInlineHotSplitPass must defer small inlinable SRet callee"
        );

        let mut post_mod = orig;
        let mut post_cache = AnalysisCache::new();
        HotFastPathSplitPass
            .run(&mut post_mod, &cfg, &mut post_cache, None)
            .unwrap();
        assert_eq!(
            post_mod.functions.len(),
            3,
            "post-inline HotFastPathSplitPass must still split non-inlined SRet callee"
        );
    }

    #[test]
    fn pre_inline_hot_split_still_splits_sret_callee_forwarding_sret_to_hot_call() {
        use crate::passes::PreInlineHotSplitPass;
        use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig};
        use wz_target::OptLevel;

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let mut cold_meta = FunctionMeta::new(target.features);
        cold_meta.cold = true;
        cold_meta.no_inline = true;
        let cold_err = mb.declare_function_with_meta(
            "make_cold_err",
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust),
            cold_meta,
        );
        {
            let mut fb = mb.build_function(cold_err);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (sret, code) = (fb.param(0), fb.param(1));
            fb.store(sret, code, 8);
            fb.ret(&[]);
            fb.finish();
        }
        let hot_tail = mb.declare_extern(
            "hot_parse_number",
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust),
        );
        let mut sret_sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I1],
            vec![],
            CallingConv::Rust,
        );
        sret_sig.param_attrs = vec![
            ParamAttrs {
                kind: ParamKind::SRet,
                ..ParamAttrs::default()
            },
            ParamAttrs::default(),
            ParamAttrs::default(),
        ];
        let callee_fid = mb.declare_function_with_meta(
            "parse_int_like_sret_forwarding",
            sret_sig,
            FunctionMeta::new(target.features),
        );
        {
            let mut fb = mb.build_function(callee_fid);
            let (sret, x, is_err) = (fb.param(0), fb.param(1), fb.param(2));
            let entry = fb.create_block();
            let err_bb = fb.create_block();
            let ok_bb = fb.create_block();
            let ret_bb = fb.create_block();
            fb.switch_to_block(entry);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut v = x;
            for _ in 0..40 {
                v = fb.add(v, c1);
            }
            fb.branch(is_err, err_bb, ok_bb);

            fb.switch_to_block(err_bb);
            let mut ev = v;
            for _ in 0..20 {
                ev = fb.add(ev, c1);
            }
            fb.call(cold_err, &[sret, ev], TypeId::VOID, None, None);
            fb.jump(ret_bb);

            fb.switch_to_block(ok_bb);
            fb.call(hot_tail, &[sret, v], TypeId::VOID, None, None);
            fb.jump(ret_bb);

            fb.switch_to_block(ret_bb);
            fb.ret(&[]);
            fb.finish();
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        PreInlineHotSplitPass
            .run(&mut m, &cfg, &mut cache, None)
            .unwrap();
        assert_eq!(
            m.functions.len(),
            3,
            "PreInlineHotSplitPass must still split SRet callee whose SRet already escapes to a hot call"
        );
    }

    #[test]
    fn leaf_enabling_small_cold_tail_return_splits_for_frameless_tailcall() {
        use crate::passes::{HotFastPathSplitPass, TailRecPass};
        use crate::pipeline::{AnalysisCache, FunctionAnalysisCache, FunctionPass, ModulePass, OptPipelineConfig};
        use wz_target::OptLevel;

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let unknown_field = mb.declare_extern(
            "unknown_field_err",
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );
        let mut vis_meta = FunctionMeta::new(target.features);
        vis_meta.opt_level = OptLevel::Aggressive;
        let vis_fid = mb.declare_function_with_meta(
            "visit_str_like",
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            vis_meta,
        );
        {
            let mut fb = mb.build_function(vis_fid);
            let (ptr, len) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let hit1 = fb.create_block();
            let chk2 = fb.create_block();
            let hit2 = fb.create_block();
            let err_bb = fb.create_block();
            fb.switch_to_block(entry);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let mut acc = len;
            for _ in 0..55 {
                acc = fb.add(acc, c1);
            }
            let eq1 = fb.icmp(wz_ir::ICmpPred::Eq, len, c1);
            fb.branch(eq1, hit1, chk2);

            fb.switch_to_block(hit1);
            fb.ret(&[acc]);

            fb.switch_to_block(chk2);
            let eq2 = fb.icmp(wz_ir::ICmpPred::Eq, len, c2);
            fb.branch(eq2, hit2, err_bb);

            fb.switch_to_block(hit2);
            let r2 = fb.add(acc, c2);
            fb.ret(&[r2]);

            // 5-inst cold TailReturn block (below standard 8-inst threshold, but sole call in fn).
            fb.switch_to_block(err_bb);
            let c99 = fb.const_int(TypeId::I64, 99);
            let arg = fb.add(len, c99);
            let err_v = fb.call(unknown_field, &[ptr, arg], TypeId::I64, None, None).unwrap();
            fb.ret(&[err_v]);
            fb.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(vis_fid).unwrap().blocks[4].cold = true;
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        HotFastPathSplitPass.run(&mut m, &cfg, &mut cache, None).unwrap();
        assert_eq!(m.functions.len(), 2, "leaf-enabling 5-inst cold TailReturn must split");
        let sigs: rustc_hash::FxHashMap<_, _> = m
            .functions
            .iter()
            .map(|f| (f.id, f.sig.clone()))
            .collect();
        let mut fcache = FunctionAnalysisCache::default();
        fcache.set_func_sigs(Some(std::sync::Arc::new(sigs)));
        TailRecPass
            .run(m.defined_func_mut(vis_fid).unwrap(), None, &cfg, &mut fcache)
            .unwrap();
        let caller = m.defined_func(vis_fid).unwrap();
        let has_non_tail_call = caller
            .blocks
            .iter()
            .enumerate()
            .any(|(bi, _)| caller.block_insts(BlockId::from_usize(bi)).any(|iid| caller.insts[iid.index()].op == Opcode::Call));
        let has_tail_call = caller
            .blocks
            .iter()
            .enumerate()
            .any(|(bi, _)| caller.block_insts(BlockId::from_usize(bi)).any(|iid| caller.insts[iid.index()].op == Opcode::TailCall));
        assert!(!has_non_tail_call && has_tail_call, "caller must become call-free via TailCall");
    }

    #[test]
    fn leaf_enabling_small_cold_sret_void_merge_return_splits_to_tailcall() {
        use crate::passes::{HotFastPathSplitPass, TailRecPass};
        use crate::pipeline::{
            AnalysisCache, FunctionAnalysisCache, FunctionPass, ModulePass, OptPipelineConfig,
        };
        use wz_target::OptLevel;

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let unknown_field = mb.declare_extern(
            "unknown_field_sret",
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );
        let mut sret_sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        sret_sig.param_attrs = vec![
            ParamAttrs {
                kind: ParamKind::SRet,
                ..ParamAttrs::default()
            },
            ParamAttrs::default(),
            ParamAttrs::default(),
        ];
        let mut vis_meta = FunctionMeta::new(target.features);
        vis_meta.opt_level = OptLevel::Aggressive;
        let vis_fid = mb.declare_function_with_meta("visit_str_sret_merge", sret_sig, vis_meta);
        {
            let mut fb = mb.build_function(vis_fid);
            let (sret, ptr, len) = (fb.param(0), fb.param(1), fb.param(2));
            let entry = fb.create_block();
            let hit1 = fb.create_block();
            let err_bb = fb.create_block();
            let ret_bb = fb.create_block();
            fb.switch_to_block(entry);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = len;
            for _ in 0..55 {
                acc = fb.add(acc, c1);
            }
            let eq1 = fb.icmp(wz_ir::ICmpPred::Eq, len, c1);
            fb.branch(eq1, hit1, err_bb);

            fb.switch_to_block(hit1);
            fb.store(sret, acc, 8);
            fb.jump(ret_bb);

            // 5-inst cold block jumping to shared void `ret_bb` (like `User::__FieldVisitor::visit_str`).
            fb.switch_to_block(err_bb);
            let err_v = fb.call(unknown_field, &[ptr, len], TypeId::I64, None, None).unwrap();
            fb.store(sret, err_v, 8);
            let c9 = fb.const_int(TypeId::I64, 9);
            let p8 = fb.ptr_offset(sret, c9);
            fb.store(p8, c9, 1);
            fb.jump(ret_bb);

            fb.switch_to_block(ret_bb);
            fb.ret(&[]);
            fb.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(vis_fid).unwrap().blocks[2].cold = true;
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        HotFastPathSplitPass.run(&mut m, &cfg, &mut cache, None).unwrap();
        assert_eq!(m.functions.len(), 2, "leaf-enabling small cold void-merge block must split");
        let sigs: rustc_hash::FxHashMap<_, _> = m
            .functions
            .iter()
            .map(|f| (f.id, f.sig.clone()))
            .collect();
        let mut fcache = FunctionAnalysisCache::default();
        fcache.set_func_sigs(Some(std::sync::Arc::new(sigs)));
        TailRecPass
            .run(m.defined_func_mut(vis_fid).unwrap(), None, &cfg, &mut fcache)
            .unwrap();
        let caller = m.defined_func(vis_fid).unwrap();
        let has_call = caller.blocks.iter().enumerate().any(|(bi, _)| {
            caller.block_insts(BlockId::from_usize(bi)).any(|iid| caller.insts[iid.index()].op == Opcode::Call)
        });
        let has_tail = caller.blocks.iter().enumerate().any(|(bi, _)| {
            caller.block_insts(BlockId::from_usize(bi)).any(|iid| caller.insts[iid.index()].op == Opcode::TailCall)
        });
        assert!(!has_call && has_tail, "SRet caller must become call-free via TailCall");
    }
}
