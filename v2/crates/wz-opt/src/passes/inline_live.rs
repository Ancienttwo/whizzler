//! Liveness helpers for [`super::inline::InlinePass`]:
//! - `compute_live_stack_bytes`: sums only stack slots still referenced by a live
//!   `Opcode::AddrOfSlot` instruction (ignoring dead slots already promoted by SROA).
//! - `prune_consumed_internal_funcs`: replaces `Internal`/`Private` functions that had
//!   callers before inlining, dropped to zero live direct callers after inlining, and
//!   have no non-call references with a 1-block `unreachable` stub so subsequent
//!   inlining rounds see true live caller counts and late passes skip dead wrappers.
//! - `has_rodata_const_slice_arg`: detects call sites passing a compile-time constant
//!   data pointer plus a small constant length `1..=32` (e.g. constant JSON field keys).

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, EhAux, FuncEntry, FuncId, Function, GlobalRef, Inst, InstFlags, Linkage,
    Module, Opcode, TypeId, ValueFlags, ValueId,
};

use crate::passes::util::const_int_of;
use crate::pipeline::{AnalysisCache, PreservedAnalyses};

/// Counts live direct `Call`/`Invoke` sites in `call_insts` grouped by callee `FuncId`
/// so `inline_into_caller` can query `same_caller_sites` in `O(1)` instead of `O(C^2)`.
pub(super) fn count_direct_call_sites(
    caller: &Function,
    call_insts: &[wz_ir::InstId],
) -> FxHashMap<FuncId, usize> {
    let mut counts: FxHashMap<FuncId, usize> = FxHashMap::default();
    for &ci in call_insts {
        if caller.inst_links[ci.index()].block.is_valid()
            && matches!(caller.insts[ci.index()].op, Opcode::Call | Opcode::Invoke)
            && let Some(cd) = caller.aux_calls.get(caller.insts[ci.index()].aux as usize)
            && let CallTarget::Direct(cid) = cd.target
        {
            *counts.entry(cid).or_insert(0) += 1;
        }
    }
    counts
}

/// Sums `func.slots[s].size` only over slots referenced by at least one live
/// `Opcode::AddrOfSlot` instruction in `func`.
pub(super) fn compute_live_stack_bytes(func: &Function) -> u64 {
    let n_slots = func.slots.len();
    if n_slots == 0 {
        return 0;
    }
    let mut inline_bits = [0u64; 2];
    let mut heap_bits: Vec<bool> = if n_slots > 128 {
        vec![false; n_slots]
    } else {
        Vec::new()
    };
    let mut total = 0u64;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::AddrOfSlot || inst.ops_len == 0 {
                continue;
            }
            let slot_idx = func.operand_pool[inst.ops_start as usize] as usize;
            if slot_idx >= n_slots {
                continue;
            }
            let newly_marked = if n_slots <= 128 {
                let word = &mut inline_bits[slot_idx >> 6];
                let mask = 1u64 << (slot_idx & 63);
                if (*word & mask) == 0 {
                    *word |= mask;
                    true
                } else {
                    false
                }
            } else if !heap_bits[slot_idx] {
                heap_bits[slot_idx] = true;
                true
            } else {
                false
            };
            if newly_marked {
                total = total.saturating_add(u64::from(func.slots[slot_idx].size));
            }
        }
    }
    total
}

/// Returns `true` when `call_args` includes both a global data address (`AddrOfGlobal`
/// without `GLOBAL_IS_FUNC`, e.g. an immutable rodata byte string) and a small constant
/// integer length in `1..=32`.
pub(super) fn has_rodata_const_slice_arg(caller: &Function, call_args: &[u32]) -> bool {
    let mut has_data_ptr = false;
    let mut has_small_len = false;
    for &raw_arg in call_args {
        let v = ValueId::new(raw_arg);
        if !has_small_len && const_int_of(caller, v).is_some_and(|(c, _)| (1..=32).contains(&c)) {
            has_small_len = true;
        }
        if !has_data_ptr
            && let Some(meta) = caller.values.get(v.index())
            && !meta.flags.contains(ValueFlags::IS_PARAM)
            && let Some(def_inst) = caller.insts.get(meta.def as usize)
            && def_inst.op == Opcode::AddrOfGlobal
            && !def_inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
        {
            has_data_ptr = true;
        }
        if has_data_ptr && has_small_len {
            return true;
        }
    }
    false
}

/// Replaces `Internal`/`Private` functions that had `>= 1` direct caller at the start of
/// `InlinePass::run`, dropped to `0` live direct callers after inlining (including
/// transitively through other pruned wrappers), and have no non-call references anywhere
/// in `module` with a minimal 1-block `bb0: unreachable` stub.
///
/// Synthetic 0-caller internal test fixtures (`initial_callers == 0`) are never touched.
pub(super) fn prune_consumed_internal_funcs(
    module: &mut Module,
    initial_callers: &FxHashMap<FuncId, usize>,
    inlined_callees: &FxHashSet<FuncId>,
    analyses: &mut AnalysisCache,
) -> usize {
    if inlined_callees.is_empty() || !module.global_asm.is_empty() {
        return 0;
    }

    // 1. Collect all non-call FuncId roots (`DataReloc`, `FuncAlias`, `personality`,
    //    `AddrOfGlobal(GLOBAL_IS_FUNC)`, `EhAux::LandingPad`) and live direct call counts.
    let mut non_call_refs: FxHashSet<FuncId> = FxHashSet::default();
    for data in &module.data_objects {
        for reloc in &data.relocs {
            if let GlobalRef::Func(fid) = reloc.target {
                non_call_refs.insert(fid);
            }
        }
    }
    for alias in &module.aliases {
        non_call_refs.insert(alias.target);
    }

    let mut live_callers: FxHashMap<FuncId, usize> = FxHashMap::default();
    for func in &module.functions {
        if let Some(pers) = func.meta.personality {
            non_call_refs.insert(pers);
        }
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                match inst.op {
                    Opcode::AddrOfGlobal
                        if inst.ops_len == 1 && inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) =>
                    {
                        non_call_refs.insert(FuncId::new(func.operand_pool[inst.ops_start as usize]));
                    }
                    Opcode::Call | Opcode::Invoke | Opcode::TailCall | Opcode::IndirectCall => {
                        if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                            && let CallTarget::Direct(cid) = cd.target
                        {
                            *live_callers.entry(cid).or_insert(0) += 1;
                        }
                    }
                    Opcode::LandingPad => {
                        if let Some(EhAux::LandingPad { personality, .. }) =
                            func.aux_eh.get(inst.aux as usize)
                        {
                            non_call_refs.insert(*personality);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let is_prunable = |module: &Module,
                       fid: FuncId,
                       live_callers: &FxHashMap<FuncId, usize>,
                       non_call_refs: &FxHashSet<FuncId>|
     -> bool {
        if initial_callers.get(&fid).copied().unwrap_or(0) == 0 {
            return false;
        }
        if live_callers.get(&fid).copied().unwrap_or(0) != 0 || non_call_refs.contains(&fid) {
            return false;
        }
        let Some(f) = module.defined_func(fid) else {
            return false;
        };
        matches!(f.meta.linkage, Linkage::Internal | Linkage::Private)
            && !f.meta.pin_identity
            && !(f.blocks.len() == 1
                && f.insts.len() == 1
                && f.insts[0].op == Opcode::Unreachable)
    };

    let mut worklist: VecDeque<FuncId> = VecDeque::new();
    let mut queued: FxHashSet<FuncId> = FxHashSet::default();
    for &fid in inlined_callees {
        if is_prunable(module, fid, &live_callers, &non_call_refs) && queued.insert(fid) {
            worklist.push_back(fid);
        }
    }

    let mut pruned = 0usize;
    while let Some(fid) = worklist.pop_front() {
        if !is_prunable(module, fid, &live_callers, &non_call_refs) {
            continue;
        }
        let Some(FuncEntry::Defined(fi)) = module.func_index.get(fid.index()).copied() else {
            continue;
        };
        // Collect outgoing direct callees before clearing `func`'s body.
        let mut outgoing: Vec<FuncId> = Vec::new();
        {
            let func = &module.functions[fi as usize];
            for bi in 0..func.blocks.len() {
                for iid in func.block_insts(BlockId::from_usize(bi)) {
                    let inst = func.insts[iid.index()];
                    if matches!(
                        inst.op,
                        Opcode::Call | Opcode::Invoke | Opcode::TailCall | Opcode::IndirectCall
                    ) && let Some(cd) = func.aux_calls.get(inst.aux as usize)
                        && let CallTarget::Direct(cid) = cd.target
                    {
                        outgoing.push(cid);
                    }
                }
            }
        }
        stub_dead_function(&mut module.functions[fi as usize]);
        analyses.func_cache(fid).invalidate(PreservedAnalyses::NONE);
        pruned += 1;

        for cid in outgoing {
            if let Some(cnt) = live_callers.get_mut(&cid) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0
                    && is_prunable(module, cid, &live_callers, &non_call_refs)
                    && queued.insert(cid)
                {
                    worklist.push_back(cid);
                }
            }
        }
    }

    pruned
}

fn stub_dead_function(func: &mut Function) {
    let mut fresh = Function::new(
        func.id,
        std::mem::take(&mut func.name),
        func.sig.clone(),
        func.meta.clone(),
    );
    fresh.param_deref = std::mem::take(&mut func.param_deref);
    let bb0 = fresh.create_block();
    fresh.append_inst(
        bb0,
        Inst {
            op: Opcode::Unreachable,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        },
    );
    fresh.recompute_cfg();
    *func = fresh;
}

/// Returns `true` if `func` has any floating-point parameter, return type, or live
/// instruction result, indicating the caller actively manipulates floating-point values.
pub(super) fn func_has_fp(func: &Function) -> bool {
    if func
        .sig
        .params
        .iter()
        .chain(func.sig.returns.iter())
        .any(|&t| matches!(t, TypeId::F16 | TypeId::F32 | TypeId::F64))
    {
        return true;
    }
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.result.is_valid()
                && matches!(
                    func.value_type(inst.result),
                    Some(TypeId::F16 | TypeId::F32 | TypeId::F64)
                )
            {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if `func` contains any live floating-point arithmetic, math,
/// comparison, or conversion instruction (distinguishing active FP computation from
/// integer helpers that merely transport an `f64` payload to a cold error path).
pub(super) fn func_has_fp_arith(func: &Function) -> bool {
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            if matches!(
                func.insts[iid.index()].op,
                Opcode::FAdd
                    | Opcode::FSub
                    | Opcode::FMul
                    | Opcode::FDiv
                    | Opcode::FRem
                    | Opcode::FNeg
                    | Opcode::FAbs
                    | Opcode::FSqrt
                    | Opcode::FMin
                    | Opcode::FMax
                    | Opcode::FCeil
                    | Opcode::FFloor
                    | Opcode::FTrunc
                    | Opcode::FRound
                    | Opcode::FCopySign
                    | Opcode::Fma
                    | Opcode::FCmp
                    | Opcode::FPTrunc
                    | Opcode::FPExt
                    | Opcode::SIToFP
                    | Opcode::UIToFP
                    | Opcode::FPToSI
                    | Opcode::FPToUI
                    | Opcode::FPToSISat
                    | Opcode::FPToUISat
            ) {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::inline::InlinePass;
    use crate::pipeline::{ModulePass, OptPipelineConfig};
    use wz_ir::{FunctionMeta, ModuleBuilder, Signature, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn compute_live_stack_bytes_ignores_dead_promoted_slots() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("f", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let _dead_big = fb.create_slot(4096, 8);
            let live_small = fb.create_slot(16, 8);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.addr_of_slot(live_small);
            fb.store(p, x, 8);
            let v = fb.load(p, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }
        let module = mb.finish();
        assert_eq!(compute_live_stack_bytes(module.defined_func(fid).unwrap()), 16);
    }

    #[test]
    fn inline_prunes_consumed_internal_wrapper_so_next_round_sees_true_single_caller() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let mut int_meta = FunctionMeta::new(target.features);
        int_meta.linkage = Linkage::Internal;

        let leaf = mb.declare_function_with_meta(
            "shared_leaf",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            int_meta.clone(),
        );
        {
            let mut fb = mb.build_function(leaf);
            let mut x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            for _ in 0..80 {
                x = fb.add(x, c1);
            }
            fb.ret(&[x]);
            fb.finish();
        }
        let wrapper = mb.declare_function_with_meta(
            "consumed_wrapper",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            int_meta.clone(),
        );
        {
            let mut fb = mb.build_function(wrapper);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let r = fb.call(leaf, &[x], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let uncalled_fixture = mb.declare_function_with_meta(
            "uncalled_fixture",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            int_meta,
        );
        {
            let mut fb = mb.build_function(uncalled_fixture);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let r = fb.call(leaf, &[x], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let root = mb.declare_function("root", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(root);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let r = fb.call(wrapper, &[x], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
        verify_module(&module).unwrap();

        // `wrapper` was consumed by `root` and must be stubbed to 0 calls.
        let wf = module.defined_func(wrapper).unwrap();
        assert!(wf.aux_calls.is_empty(), "consumed internal wrapper must be stubbed");
        assert_eq!(wf.blocks.len(), 1);
        // `uncalled_fixture` had 0 initial callers and must stay un-stubbed (not 1-inst unreachable).
        let uf = module.defined_func(uncalled_fixture).unwrap();
        assert!(uf.insts.len() > 1, "0-caller fixture must not be stubbed");
    }
}
