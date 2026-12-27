//! `-O3` Constant-Argument Function Specialization (`ConstSpecializePass`).
//!
//! Clones internal/private callees at direct `Call`/`Invoke` sites that supply
//! compile-time constant integer arguments feeding control flow (`Branch`, `Switch`,
//! `ICmp`, `Select`) or memory fills (`Store`, `Memset`, nested calls). Keeping the
//! cloned function's ABI signature intact avoids parameter-attribute churn while
//! allowing downstream SCCP, CFG simplification, fill-to-memset, and inlining to
//! eliminate dead paths (e.g., `bfs(..., record = false)` and `from_elem(usize::MAX, n)`).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, ConstData, DataId, DataSection, EhAux, EhClause, FuncId,
    Function, GlobalRef, Inst, InstFlags, InstId, Linkage, Module, Opcode, TypeId, ValueFlags,
    ValueId, Visibility,
};
use wz_runtime::ContentCache;
use wz_target::{CallingConv, OptLevel};

use crate::Tier;

use crate::passes::util::{const_int_of, inst_value_uses, replace_all_uses_with};
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses};

/// Maximum live instruction count of a callee eligible for cloning at `Tier::Hot`.
const MAX_CALLEE_INSTS: usize = 450;
/// Live instruction cap for `Tier::Hot` constant `.rodata` slice `(ptr, len)` specialization,
/// where compile-time scan folding collapses the specialized clone dramatically.
const MAX_CALLEE_INSTS_RODATA_SLICE: usize = 550;
/// Tight live instruction cap for `Tier::Default` specialization sites to prevent code bloat.
const MAX_CALLEE_INSTS_DEFAULT_TIER: usize = 80;
/// Maximum specialized clones created per original callee (general integer specialization).
const MAX_CLONES_PER_CALLEE: usize = 8;
/// Maximum specialized clones created per callee for `Tier::Hot` constant `.rodata` slices,
/// where compile-time scan folding collapses each clone by 65–80%.
const MAX_CLONES_PER_CALLEE_RODATA: usize = 24;
/// Maximum total non-rodata specialized clones created across one module run.
const MAX_TOTAL_CLONES: usize = 36;
/// Maximum total `Tier::Hot` `.rodata`-slice clones created across one module run.
const MAX_TOTAL_RODATA_CLONES: usize = 120;

/// Constant argument value materialized into a specialized clone or IPCP target.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum SpecConstVal {
    Int(u128, TypeId),
    RoData(DataId),
}

/// `-O3`-only module pass cloning internal callees on constant integer arguments.
pub struct ConstSpecializePass;

impl ModulePass for ConstSpecializePass {
    fn name(&self) -> &'static str {
        "const-specialize"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level != OptLevel::Aggressive || crate::optimize_for_size(cfg.level) {
            return Ok(PreservedAnalyses::ALL);
        }
        if module.functions.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Zero-bloat uniform Interprocedural Constant Propagation (IPCP): when every
        // call site of a non-address-taken internal/private function passes the exact
        // same integer constant for a parameter (and either multiple sites call it or
        // the callee exceeds the clone size cap), materialize that constant in place
        // without creating any clone.
        let ipcp_mutated = propagate_uniform_const_params(module);
        let ipcp_changed = !ipcp_mutated.is_empty();
        for &fid in &ipcp_mutated {
            analyses.func_cache(fid).invalidate(PreservedAnalyses::NONE);
        }

        // Snapshot existing defined function IDs before adding clones.
        let caller_ids: Vec<FuncId> = module.functions.iter().map(|f| f.id).collect();

        // Collect candidate `(caller_id, call_iid, callee_id, spec_args, is_hot)` sites with
        // per-module memoization so large modules never re-scan callee bodies per call site.
        type SpecCandidate = (FuncId, InstId, FuncId, Vec<(usize, SpecConstVal)>, bool);
        let mut candidates: Vec<SpecCandidate> = Vec::new();
        let mut callee_insts_cache: FxHashMap<FuncId, Option<usize>> = FxHashMap::default();
        let mut param_benefit_cache: FxHashMap<(FuncId, usize), bool> = FxHashMap::default();
        let mut ptr_benefit_cache: FxHashMap<(FuncId, usize), bool> = FxHashMap::default();
        for &caller_id in &caller_ids {
            let Some(caller) = module.defined_func(caller_id) else {
                continue;
            };
            if caller.blocks.is_empty() || caller.aux_calls.is_empty() {
                continue;
            }
            for bi in 0..caller.blocks.len() {
                if caller.blocks[bi].cold {
                    continue;
                }
                let bb = BlockId::from_usize(bi);
                let mut block_tier: Option<Tier> = None;
                for iid in caller.block_insts(bb) {
                    let inst = caller.insts[iid.index()];
                    if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
                        continue;
                    }
                    let Some(cd) = caller.aux_calls.get(inst.aux as usize) else {
                        continue;
                    };
                    let CallTarget::Direct(callee_id) = cd.target else {
                        continue;
                    };
                    if callee_id == caller_id {
                        continue;
                    }
                    let Some(callee) = module.defined_func(callee_id) else {
                        continue;
                    };
                    let Some(callee_live_insts) = *callee_insts_cache
                        .entry(callee_id)
                        .or_insert_with(|| callee_eligible_live_insts(callee))
                    else {
                        continue;
                    };
                    let args = call_arg_slice(caller, &inst);
                    if args.len() != callee.params.len() {
                        continue;
                    }
                    let mut spec_args: Vec<(usize, SpecConstVal)> = Vec::new();
                    let mut rodata_ptrs: Vec<(usize, DataId)> = Vec::new();
                    let mut has_small_len = false;
                    let mut types_match = true;
                    for (idx, &raw_arg) in args.iter().enumerate() {
                        let arg_v = ValueId::new(raw_arg);
                        let Some(arg_ty) = caller.value_type(arg_v) else {
                            types_match = false;
                            break;
                        };
                        if callee.sig.params.get(idx).copied() != Some(arg_ty) {
                            types_match = false;
                            break;
                        }
                        if arg_ty.int_bits().is_some()
                            && let Some((bits, _width)) = const_int_of(caller, arg_v)
                            && *param_benefit_cache
                                .entry((callee_id, idx))
                                .or_insert_with(|| {
                                    param_benefits_from_const(callee, callee.params[idx])
                                })
                        {
                            if (1..=64).contains(&bits) {
                                has_small_len = true;
                            }
                            spec_args.push((idx, SpecConstVal::Int(bits, arg_ty)));
                        } else if arg_ty == TypeId::PTR
                            && let Some(did) = rodata_global_of(module, caller, arg_v)
                            && *ptr_benefit_cache
                                .entry((callee_id, idx))
                                .or_insert_with(|| {
                                    param_benefits_from_rodata_ptr(callee, callee.params[idx])
                                })
                        {
                            rodata_ptrs.push((idx, did));
                        }
                    }
                    let has_rodata_slice = has_small_len && !rodata_ptrs.is_empty();
                    if has_rodata_slice {
                        for (idx, did) in rodata_ptrs {
                            spec_args.push((idx, SpecConstVal::RoData(did)));
                        }
                        spec_args.sort_by_key(|&(idx, _)| idx);
                    }
                    if types_match && !spec_args.is_empty() {
                        let tier = *block_tier.get_or_insert_with(|| {
                            analyses
                                .func_cache(caller_id)
                                .cold_tiers(caller, Some(module))
                                .tier(bb)
                        });
                        if cfg.cold_tier_enabled && tier == Tier::Cold {
                            break;
                        }
                        if callee_live_insts > MAX_CALLEE_INSTS
                            && !(tier == Tier::Hot && has_rodata_slice)
                        {
                            continue;
                        }
                        if tier != Tier::Hot
                            && callee_live_insts > MAX_CALLEE_INSTS_DEFAULT_TIER
                            && !(spec_args.len() >= 2 && callee_live_insts <= 260)
                        {
                            continue;
                        }
                        candidates.push((caller_id, iid, callee_id, spec_args, tier == Tier::Hot));
                    }
                }
            }
        }

        if candidates.is_empty() {
            return Ok(if ipcp_changed {
                PreservedAnalyses::NONE
            } else {
                PreservedAnalyses::ALL
            });
        }

        // Lazily snapshot only existing `.__wz_spec_` symbol names to guarantee fresh clone
        // names never collide without cloning the entire module symbol table on no-op runs.
        let mut used_names: FxHashSet<String> = FxHashSet::default();
        for f in &module.functions {
            if f.name.contains(".__wz_spec_") {
                used_names.insert(f.name.clone());
            }
        }
        for e in &module.extern_funcs {
            if e.name.contains(".__wz_spec_") {
                used_names.insert(e.name.clone());
            }
        }
        for a in &module.aliases {
            if a.name.contains(".__wz_spec_") {
                used_names.insert(a.name.clone());
            }
        }
        for d in &module.data_objects {
            if d.name.contains(".__wz_spec_") {
                used_names.insert(d.name.clone());
            }
        }

        // Prioritize `Tier::Hot` specialization groups ahead of `Tier::Default`, then by
        // `(site_count * int_arg_count)` so hot loop helpers (e.g. `serialize_entry`,
        // `RawVecInner::try_allocate_in`) never lose clone budget to top-level sites.
        type SpecKeyArgs = Vec<(usize, SpecConstVal)>;
        let mut group_counts: FxHashMap<(FuncId, SpecKeyArgs), usize> = FxHashMap::default();
        let mut hot_groups: FxHashSet<(FuncId, SpecKeyArgs)> = FxHashSet::default();
        let mut key_args_list: Vec<SpecKeyArgs> = Vec::with_capacity(candidates.len());
        for (_, _, callee_id, spec_args, is_hot) in &candidates {
            let key_args: SpecKeyArgs = spec_args.clone();
            *group_counts.entry((*callee_id, key_args.clone())).or_insert(0) += 1;
            if *is_hot {
                hot_groups.insert((*callee_id, key_args.clone()));
            }
            key_args_list.push(key_args);
        }
        let mut scored: Vec<(bool, usize, SpecCandidate, SpecKeyArgs)> = candidates
            .into_iter()
            .zip(key_args_list)
            .map(|(cand, key_args)| {
                let int_args = cand
                    .3
                    .iter()
                    .filter(|&&(_, v)| matches!(v, SpecConstVal::Int(_, _)))
                    .count()
                    .max(1);
                let is_hot_group = hot_groups.contains(&(cand.2, key_args.clone()));
                let score =
                    group_counts.get(&(cand.2, key_args.clone())).copied().unwrap_or(1)
                        * int_args;
                (is_hot_group, score, cand, key_args)
            })
            .collect();
        scored.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.2.cmp(&b.2.2))
                .then_with(|| a.2.0.cmp(&b.2.0))
                .then_with(|| a.2.1.cmp(&b.2.1))
        });

        // Deduplicate clones by `(callee_id, [(param_idx, bits)])`.
        let mut clone_map: FxHashMap<(FuncId, SpecKeyArgs), FuncId> = FxHashMap::default();
        let mut clones_per_callee: FxHashMap<FuncId, usize> = FxHashMap::default();
        let mut mutated_callers: FxHashSet<FuncId> = FxHashSet::default();
        let mut total_clones = 0usize;
        let mut total_rodata_clones = 0usize;
        let mut name_seq = 0usize;
        let mut changed = false;

        for (is_hot_group, _, (caller_id, call_iid, callee_id, spec_args, _), key_args) in scored {
            let key = (callee_id, key_args);
            let is_hot_rodata_clone = is_hot_group
                && spec_args
                    .iter()
                    .any(|&(_, v)| matches!(v, SpecConstVal::RoData(_)));

            let target_fid = if let Some(&existing) = clone_map.get(&key) {
                existing
            } else {
                if is_hot_rodata_clone {
                    if total_rodata_clones >= MAX_TOTAL_RODATA_CLONES {
                        continue;
                    }
                } else if total_clones >= MAX_TOTAL_CLONES {
                    continue;
                }
                let per_callee_cap = if is_hot_rodata_clone {
                    MAX_CLONES_PER_CALLEE_RODATA
                } else {
                    MAX_CLONES_PER_CALLEE
                };
                let per_callee = clones_per_callee.get(&callee_id).copied().unwrap_or(0);
                if per_callee >= per_callee_cap {
                    continue;
                }
                let Some(orig_callee) = module.defined_func(callee_id) else {
                    continue;
                };
                let mut cloned = orig_callee.clone();
                let base_name = cloned.name.clone();
                let mut fresh_name = format!("{base_name}.__wz_spec_{name_seq}");
                name_seq += 1;
                while !used_names.insert(fresh_name.clone()) {
                    fresh_name = format!("{base_name}.__wz_spec_{name_seq}");
                    name_seq += 1;
                }
                cloned.name = fresh_name.clone();
                cloned.meta.linkage = Linkage::Internal;
                cloned.meta.address_significant = false;

                materialize_const_params(&mut cloned, &spec_args);

                let new_fid = module.define_function(
                    fresh_name,
                    cloned.sig.clone(),
                    Some(cloned.meta.clone()),
                );
                cloned.id = new_fid;
                *module.defined_func_mut(new_fid).unwrap() = cloned;
                analyses.copy_effect_summary(callee_id, new_fid);
                if spec_args
                    .iter()
                    .any(|&(_, v)| matches!(v, SpecConstVal::RoData(_)))
                {
                    analyses.mark_rodata_read_non_readnone(&[new_fid]);
                }

                clone_map.insert(key, new_fid);
                clones_per_callee.insert(callee_id, per_callee + 1);
                if is_hot_rodata_clone {
                    total_rodata_clones += 1;
                } else {
                    total_clones += 1;
                }
                new_fid
            };

            if let Some(caller) = module.defined_func_mut(caller_id) {
                let aux = caller.insts[call_iid.index()].aux as usize;
                if let Some(cd) = caller.aux_calls.get_mut(aux) {
                    cd.target = CallTarget::Direct(target_fid);
                    mutated_callers.insert(caller_id);
                    changed = true;
                }
            }
        }

        if ipcp_changed {
            for caller_id in mutated_callers {
                analyses
                    .func_cache(caller_id)
                    .invalidate(PreservedAnalyses::NONE);
            }
            Ok(PreservedAnalyses::NONE)
        } else if changed {
            // Specialized clones inherit their original callee's effect summary and only
            // mutated callers redirect direct call targets; keep untouched functions' caches.
            let preserved = PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::COLD_TIER)
                .union(PreservedAnalyses::EFFECTS);
            for caller_id in mutated_callers {
                analyses.func_cache(caller_id).invalidate(preserved);
            }
            Ok(preserved.union(PreservedAnalyses::FUNC_CACHES_MANAGED))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

fn call_arg_slice<'a>(func: &'a Function, inst: &Inst) -> &'a [u32] {
    let ops = func.inst_raw_operands(inst);
    if inst.op == Opcode::Invoke {
        ops.get(2..).unwrap_or(&[])
    } else {
        ops
    }
}

fn callee_eligible_live_insts(callee: &Function) -> Option<usize> {
    let link_ok = matches!(
        callee.meta.linkage,
        Linkage::Internal | Linkage::Private | Linkage::AvailableExternally
    ) || (callee.meta.linkage == Linkage::External
        && callee.meta.visibility == Visibility::Hidden);
    if callee.blocks.is_empty()
        || callee.sig.variadic
        || callee.meta.no_inline
        || callee.meta.calling_conv == CallingConv::Naked
        || !link_ok
    {
        return None;
    }
    let live_insts: usize = (0..callee.blocks.len())
        .map(|bi| callee.block_insts(BlockId::from_usize(bi)).count())
        .sum();
    (live_insts > 0 && live_insts <= MAX_CALLEE_INSTS_RODATA_SLICE).then_some(live_insts)
}

/// Returns `Some(did)` when `v` is defined by an `AddrOfGlobal` pointing to an immutable,
/// relocation-free, non-interposable `.rodata` object.
fn rodata_global_of(module: &Module, func: &Function, v: ValueId) -> Option<DataId> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op != Opcode::AddrOfGlobal
        || inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
        || inst.ops_len == 0
    {
        return None;
    }
    let did = DataId::new(func.operand_pool[inst.ops_start as usize]);
    let obj = module.data_objects.get(did.index())?;
    if obj.section != DataSection::Rodata
        || obj.writable
        || obj.bytes.is_empty()
        || !obj.relocs.is_empty()
        || matches!(
            obj.linkage,
            Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
        )
    {
        return None;
    }
    Some(did)
}

/// Returns `true` when pointer `param` flows within 2 hops (`Bitcast`/`PtrOffset`) into
/// a `Load`, `Memcpy`, or nested `Call`/`Invoke` (where an immutable `.rodata` global
/// unlocks compile-time constant evaluation or byte-scan folding).
fn param_benefits_from_rodata_ptr(func: &Function, param: ValueId) -> bool {
    let mut tracked: FxHashSet<ValueId> = FxHashSet::default();
    tracked.insert(param);
    for hop in 0..3 {
        let mut next_layer: Vec<ValueId> = Vec::new();
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::Load => {
                        if ops.first().is_some_and(|&w| tracked.contains(&ValueId::new(w))) {
                            return true;
                        }
                    }
                    Opcode::Memcpy => {
                        if ops.get(1).is_some_and(|&w| tracked.contains(&ValueId::new(w))) {
                            return true;
                        }
                    }
                    Opcode::Call | Opcode::Invoke => {
                        if call_arg_slice(func, &inst)
                            .iter()
                            .any(|&w| tracked.contains(&ValueId::new(w)))
                        {
                            return true;
                        }
                    }
                    Opcode::Bitcast | Opcode::PtrOffset
                        if hop < 2
                            && inst.result.is_valid()
                            && ops.first().is_some_and(|&w| tracked.contains(&ValueId::new(w)))
                            && !tracked.contains(&inst.result) =>
                    {
                        next_layer.push(inst.result);
                    }
                    _ => {}
                }
            }
        }
        if next_layer.is_empty() {
            break;
        }
        tracked.extend(next_layer);
    }
    false
}

/// Returns `true` when `param` flows within 2 pure hops into a branch, switch,
/// select, comparison, store value, memset fill byte, or nested call argument.
fn param_benefits_from_const(func: &Function, param: ValueId) -> bool {
    let mut tracked: FxHashSet<ValueId> = FxHashSet::default();
    tracked.insert(param);

    for hop in 0..3 {
        let mut next_layer: Vec<ValueId> = Vec::new();
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::Branch | Opcode::Switch => {
                        if ops
                            .first()
                            .is_some_and(|&w| tracked.contains(&ValueId::new(w)))
                        {
                            return true;
                        }
                    }
                    Opcode::Select => {
                        if ops
                            .first()
                            .is_some_and(|&w| tracked.contains(&ValueId::new(w)))
                        {
                            return true;
                        }
                    }
                    Opcode::Store => {
                        if ops
                            .get(1)
                            .is_some_and(|&w| tracked.contains(&ValueId::new(w)))
                        {
                            return true;
                        }
                    }
                    Opcode::Memset => {
                        if ops
                            .get(1)
                            .is_some_and(|&w| tracked.contains(&ValueId::new(w)))
                        {
                            return true;
                        }
                    }
                    Opcode::Call | Opcode::Invoke => {
                        let args = call_arg_slice(func, &inst);
                        if args.iter().any(|&w| tracked.contains(&ValueId::new(w))) {
                            return true;
                        }
                    }
                    Opcode::ICmp
                    | Opcode::ZExt
                    | Opcode::SExt
                    | Opcode::Trunc
                    | Opcode::Bitcast
                    | Opcode::And
                    | Opcode::Or
                    | Opcode::Xor
                    | Opcode::Add
                    | Opcode::Sub
                    | Opcode::Mul
                    | Opcode::AddOverflow
                    | Opcode::SubOverflow
                    | Opcode::MulOverflow
                    | Opcode::ExtractResult
                        if hop < 2
                            && inst.result.is_valid()
                            && inst_value_uses(func, &inst)
                                .iter()
                                .any(|v| tracked.contains(v))
                            && !tracked.contains(&inst.result) =>
                    {
                        next_layer.push(inst.result);
                    }
                    _ => {}
                }
            }
        }
        if next_layer.is_empty() {
            break;
        }
        tracked.extend(next_layer);
    }
    false
}

/// Collects every defined function whose address may escape (including vtable relocs,
/// aliases, global_asm, personalities, `AddrOfGlobal(GLOBAL_IS_FUNC)`, `InlineAsm`, and
/// `LandingPad` clauses) or whose linkage is externally visible.
fn collect_ipcp_addr_taken(module: &Module) -> FxHashSet<FuncId> {
    let mut addr_taken: FxHashSet<FuncId> = FxHashSet::default();
    let has_global_asm = !module.global_asm.is_empty();

    for alias in &module.aliases {
        addr_taken.insert(alias.target);
    }
    for data in &module.data_objects {
        for reloc in &data.relocs {
            if let GlobalRef::Func(fid) = reloc.target {
                addr_taken.insert(fid);
            }
        }
    }
    for func in &module.functions {
        if !matches!(func.meta.linkage, Linkage::Internal | Linkage::Private)
            || func.meta.pin_identity
        {
            addr_taken.insert(func.id);
        }
        if has_global_asm
            && module
                .global_asm
                .iter()
                .any(|asm| asm.contains(func.name.as_str()))
        {
            addr_taken.insert(func.id);
        }
        if let Some(pers) = func.meta.personality {
            addr_taken.insert(pers);
        }
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                match inst.op {
                    Opcode::AddrOfGlobal
                        if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
                            && inst.ops_len >= 1 =>
                    {
                        addr_taken.insert(FuncId::new(func.operand_pool[inst.ops_start as usize]));
                    }
                    Opcode::InlineAsm => {
                        if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                            for op in &asm.operands {
                                if let AsmOperandKind::Sym(GlobalRef::Func(fid)) = *op {
                                    addr_taken.insert(fid);
                                }
                            }
                        }
                    }
                    Opcode::LandingPad => {
                        if let Some(EhAux::LandingPad {
                            personality,
                            clauses,
                            ..
                        }) = func.aux_eh.get(inst.aux as usize)
                        {
                            addr_taken.insert(*personality);
                            for clause in clauses {
                                match clause {
                                    EhClause::Catch(GlobalRef::Func(fid)) => {
                                        addr_taken.insert(*fid);
                                    }
                                    EhClause::Filter(grefs) => {
                                        for gref in grefs {
                                            if let GlobalRef::Func(fid) = gref {
                                                addr_taken.insert(*fid);
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    addr_taken
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParamConstState {
    Unseen,
    Const(SpecConstVal),
    Varying,
}

/// Propagates integer arguments that are identical constants across 100% of direct call
/// sites of a non-address-taken `Internal`/`Private` function, rewriting the callee in
/// place with zero code duplication (for multi-caller callees or callees exceeding
/// `MAX_CALLEE_INSTS`). Returns mutated `FuncId`s.
fn propagate_uniform_const_params(module: &mut Module) -> Vec<FuncId> {
    let addr_taken = collect_ipcp_addr_taken(module);
    let mut eligible: FxHashMap<FuncId, (usize, usize, Vec<ParamConstState>)> =
        FxHashMap::default();
    for f in &module.functions {
        if addr_taken.contains(&f.id)
            || f.blocks.is_empty()
            || f.params.is_empty()
            || f.sig.variadic
            || f.meta.no_inline
            || f.meta.calling_conv == CallingConv::Naked
        {
            continue;
        }
        let live_insts: usize = (0..f.blocks.len())
            .map(|bi| f.block_insts(BlockId::from_usize(bi)).count())
            .sum();
        if live_insts == 0 {
            continue;
        }
        eligible.insert(
            f.id,
            (live_insts, 0, vec![ParamConstState::Unseen; f.params.len()]),
        );
    }
    if eligible.is_empty() {
        return Vec::new();
    }

    for caller in &module.functions {
        if caller.blocks.is_empty() || caller.aux_calls.is_empty() {
            continue;
        }
        for bi in 0..caller.blocks.len() {
            for iid in caller.block_insts(BlockId::from_usize(bi)) {
                let inst = caller.insts[iid.index()];
                if !matches!(inst.op, Opcode::Call | Opcode::Invoke | Opcode::TailCall) {
                    continue;
                }
                let Some(cd) = caller.aux_calls.get(inst.aux as usize) else {
                    continue;
                };
                let CallTarget::Direct(callee_id) = cd.target else {
                    continue;
                };
                let Some((_, site_count, states)) = eligible.get_mut(&callee_id) else {
                    continue;
                };
                *site_count += 1;
                let args = call_arg_slice(caller, &inst);
                if args.len() != states.len() {
                    states.fill(ParamConstState::Varying);
                    continue;
                }
                for (idx, (&raw_arg, state)) in args.iter().zip(states.iter_mut()).enumerate() {
                    if *state == ParamConstState::Varying {
                        continue;
                    }
                    let arg_v = ValueId::new(raw_arg);
                    // Self-recursive pass-through of the same parameter preserves uniformity.
                    if caller.id == callee_id && caller.params.get(idx).copied() == Some(arg_v) {
                        continue;
                    }
                    let Some(arg_ty) = caller.value_type(arg_v) else {
                        *state = ParamConstState::Varying;
                        continue;
                    };
                    let val = if arg_ty.int_bits().is_some() {
                        const_int_of(caller, arg_v)
                            .map(|(bits, _)| SpecConstVal::Int(bits, arg_ty))
                    } else if arg_ty == TypeId::PTR {
                        rodata_global_of(module, caller, arg_v).map(SpecConstVal::RoData)
                    } else {
                        None
                    };
                    let Some(cval) = val else {
                        *state = ParamConstState::Varying;
                        continue;
                    };
                    match *state {
                        ParamConstState::Unseen => *state = ParamConstState::Const(cval),
                        ParamConstState::Const(prev) if prev == cval => {}
                        _ => *state = ParamConstState::Varying,
                    }
                }
            }
        }
    }

    type UniformApply = (FuncId, Vec<(usize, SpecConstVal)>);
    let mut to_apply: Vec<UniformApply> = Vec::new();
    for (callee_id, (live_insts, site_count, states)) in eligible {
        let has_rodata = states
            .iter()
            .any(|s| matches!(s, ParamConstState::Const(SpecConstVal::RoData(_))));
        let has_small_int = states
            .iter()
            .any(|s| matches!(s, ParamConstState::Const(SpecConstVal::Int(b, _)) if (1..=64).contains(b)));
        if site_count == 0
            || (site_count < 2 && live_insts <= MAX_CALLEE_INSTS && !(has_rodata && has_small_int))
        {
            continue;
        }
        let Some(callee) = module.defined_func(callee_id) else {
            continue;
        };
        let mut uniform_args = Vec::new();
        for (idx, state) in states.into_iter().enumerate() {
            let ParamConstState::Const(cval) = state else {
                continue;
            };
            match cval {
                SpecConstVal::Int(_, ty) => {
                    if callee.sig.params.get(idx).copied() == Some(ty)
                        && param_benefits_from_const(callee, callee.params[idx])
                    {
                        uniform_args.push((idx, cval));
                    }
                }
                SpecConstVal::RoData(_) if has_small_int => {
                    if callee.sig.params.get(idx).copied() == Some(TypeId::PTR)
                        && param_benefits_from_rodata_ptr(callee, callee.params[idx])
                    {
                        uniform_args.push((idx, cval));
                    }
                }
                SpecConstVal::RoData(_) => {}
            }
        }
        if !uniform_args.is_empty() {
            to_apply.push((callee_id, uniform_args));
        }
    }
    to_apply.sort_by_key(|(fid, _)| *fid);

    let mut mutated = Vec::with_capacity(to_apply.len());
    for (callee_id, uniform_args) in to_apply {
        if let Some(callee) = module.defined_func_mut(callee_id) {
            materialize_const_params(callee, &uniform_args);
            mutated.push(callee_id);
        }
    }
    mutated
}

/// Inserts `ConstInt` / `AddrOfGlobal` definitions at the top of `bb0` for each
/// specialized parameter and rewrites all uses of `func.params[param_idx]`.
fn materialize_const_params(func: &mut Function, spec_args: &[(usize, SpecConstVal)]) {
    let entry = BlockId::new(0);
    for &(param_idx, val) in spec_args {
        let param_vid = func.params[param_idx];
        let next_iid = func.insts.len() as u32;
        let (c_vid, c_inst) = match val {
            SpecConstVal::Int(bits, ty) => {
                let cidx = func.aux_consts.len() as u32;
                func.aux_consts.push(ConstData::Int(bits));
                let vid = func.alloc_value(next_iid, ty, ValueFlags::CONST);
                let inst = Inst {
                    op: Opcode::ConstInt,
                    flags: InstFlags::NONE,
                    aux: 0,
                    ops_start: cidx,
                    ops_len: 0,
                    result: vid,
                };
                (vid, inst)
            }
            SpecConstVal::RoData(did) => {
                let op_start = func.operand_pool.len() as u32;
                func.operand_pool.push(did.raw());
                let vid = func.alloc_value(next_iid, TypeId::PTR, ValueFlags::NONE);
                let inst = Inst {
                    op: Opcode::AddrOfGlobal,
                    flags: InstFlags::NONE,
                    aux: 0,
                    ops_start: op_start,
                    ops_len: 1,
                    result: vid,
                };
                (vid, inst)
            }
        };
        let first = func.blocks[entry.index()].first_inst;
        let inserted = if first.is_valid() {
            func.insert_inst_before(first, c_inst)
        } else {
            func.append_inst(entry, c_inst)
        };
        func.values[c_vid.index()].def = inserted.raw();
        replace_all_uses_with(func, param_vid, c_vid);
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, InstFlags, InterpConfig, InterpValue, Interpreter, Linkage, ModuleBuilder,
        Opcode, TargetSpec, TypeId, verify_module,
    };
    use wz_target::OptLevel;

    use super::ConstSpecializePass;
    use crate::passes::{CfgSimplifyPass, SccpPass};
    use crate::pipeline::{AnalysisCache, ModulePass, OptPipeline, OptPipelineConfig};

    #[test]
    fn const_specialize_clones_branching_callee_and_preserves_semantics() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // internal helper(x: i64, flag: i1) -> i64 { if flag { x + 10 } else { x * 3 } }
        let helper_id = mb.declare_function(
            "helper",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(helper_id);
            let bb0 = fb.create_block();
            let then_bb = fb.create_block();
            let else_bb = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let flag = fb.param(1);
            fb.branch(flag, then_bb, else_bb);

            fb.switch_to_block(then_bb);
            let c10 = fb.const_int(TypeId::I64, 10);
            let r1 = fb.binop(Opcode::Add, InstFlags::NONE, x, c10);
            fb.ret(&[r1]);

            fb.switch_to_block(else_bb);
            let c3 = fb.const_int(TypeId::I64, 3);
            let r2 = fb.binop(Opcode::Mul, InstFlags::NONE, x, c3);
            fb.ret(&[r2]);
        }

        // entry(x: i64) -> i64 { helper(x, true) + helper(x, false) }
        let entry_id = mb.declare_function(
            "entry",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(entry_id);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let t = fb.const_int(TypeId::I1, 1);
            let f = fb.const_int(TypeId::I1, 0);
            let a = fb.call(helper_id, &[x, t], TypeId::I64, None, None).unwrap();
            let b = fb.call(helper_id, &[x, f], TypeId::I64, None, None).unwrap();
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, a, b);
            fb.ret(&[sum]);
        }

        let mut module = mb.finish();
        module.defined_func_mut(helper_id).unwrap().meta.linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let before = Interpreter::new(&module, InterpConfig::default())
            .run(entry_id, &[InterpValue::i64(7)])
            .unwrap();

        // Must be a no-op under -O2.
        let cfg_o2 = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut cache = AnalysisCache::new();
        ConstSpecializePass
            .run(&mut module, &cfg_o2, &mut cache, None)
            .unwrap();
        assert_eq!(module.functions.len(), 2);

        // Under -O3, creates 2 specialized clones and folds each branch cleanly.
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_module_pass(ConstSpecializePass);
        pipe.add_function_pass(SccpPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        assert_eq!(module.functions.len(), 4);
        let after = Interpreter::new(&module, InterpConfig::default())
            .run(entry_id, &[InterpValue::i64(7)])
            .unwrap();
        assert_eq!(before, after);

        // Verify each specialized clone folded its branch into a single block.
        let spec_fns: Vec<_> = module
            .functions
            .iter()
            .filter(|f| f.name.contains(".__wz_spec_"))
            .collect();
        assert_eq!(spec_fns.len(), 2);
        for sf in spec_fns {
            let has_branch = (0..sf.blocks.len()).any(|bi| {
                sf.block_insts(wz_ir::BlockId::from_usize(bi))
                    .any(|iid| sf.insts[iid.index()].op == wz_ir::Opcode::Branch)
            });
            assert!(
                !has_branch,
                "expected specialized clone {} to fold branch",
                sf.name
            );
        }
    }

    #[test]
    fn const_specialize_caps_default_tier_callee_size_while_keeping_hot_budget() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let helper_id = mb.declare_function(
            "large_branching_helper",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(helper_id);
            let bb0 = fb.create_block();
            let then_bb = fb.create_block();
            let else_bb = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let flag = fb.param(1);
            fb.branch(flag, then_bb, else_bb);

            fb.switch_to_block(then_bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = x;
            for _ in 0..95 {
                acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, c1);
            }
            fb.ret(&[acc]);

            fb.switch_to_block(else_bb);
            let c2 = fb.const_int(TypeId::I64, 2);
            let r2 = fb.binop(Opcode::Mul, InstFlags::NONE, x, c2);
            fb.ret(&[r2]);
        }

        let default_caller = mb.declare_function(
            "default_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(default_caller);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let t = fb.const_int(TypeId::I1, 1);
            let r = fb
                .call(helper_id, &[fb.param(0), t], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[r]);
        }

        let mut default_only = mb.finish();
        default_only
            .defined_func_mut(helper_id)
            .unwrap()
            .meta
            .linkage = Linkage::Internal;
        verify_module(&default_only).unwrap();

        let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        ConstSpecializePass
            .run(&mut default_only, &cfg_o3, &mut cache, None)
            .unwrap();
        assert_eq!(
            default_only.functions.len(),
            2,
            "Tier::Default must NOT specialize >80-inst callee"
        );

        // Now call the same >80-inst callee inside a loop (`Tier::Hot`).
        let mut mb2 = ModuleBuilder::new(target);
        let h2 = mb2.declare_function(
            "large_branching_helper_hot",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb2.build_function(h2);
            let bb0 = fb.create_block();
            let then_bb = fb.create_block();
            let else_bb = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let flag = fb.param(1);
            fb.branch(flag, then_bb, else_bb);

            fb.switch_to_block(then_bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = x;
            for _ in 0..95 {
                acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, c1);
            }
            fb.ret(&[acc]);

            fb.switch_to_block(else_bb);
            let c2 = fb.const_int(TypeId::I64, 2);
            let r2 = fb.binop(Opcode::Mul, InstFlags::NONE, x, c2);
            fb.ret(&[r2]);
        }
        let hot_caller = mb2.declare_function(
            "hot_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb2.build_function(hot_caller);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            let n = fb.param(0);
            fb.switch_to_block(ph);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let t = fb.const_int(TypeId::I1, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (ip, i) = fb.phi(TypeId::I64, &[(ph, z)]);
            let (ap, acc) = fb.phi(TypeId::I64, &[(ph, z)]);
            let more = fb.icmp(wz_ir::ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let next_a = fb.call(h2, &[acc, t], TypeId::I64, None, None).unwrap();
            let next_i = fb.binop(Opcode::Add, InstFlags::NONE, i, one);
            fb.add_phi_incoming(ip, body, next_i);
            fb.add_phi_incoming(ap, body, next_a);
            fb.jump(hdr);
            fb.switch_to_block(exit);
            fb.ret(&[acc]);
        }
        let mut hot_mod = mb2.finish();
        hot_mod.defined_func_mut(h2).unwrap().meta.linkage = Linkage::Internal;
        verify_module(&hot_mod).unwrap();

        let mut hot_cache = AnalysisCache::new();
        ConstSpecializePass
            .run(&mut hot_mod, &cfg_o3, &mut hot_cache, None)
            .unwrap();
        assert_eq!(
            hot_mod.functions.len(),
            3,
            "Tier::Hot loop site must retain full 450-inst specialization budget"
        );
    }

    #[test]
    fn uniform_ipcp_folds_large_multi_caller_internal_callee_in_place() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // Large internal callee (>450 insts) called from 2 sites, both passing flag=1.
        let callee_id = mb.declare_function(
            "large_uniform_callee",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(callee_id);
            let entry = fb.create_block();
            let fast = fb.create_block();
            let dead = fb.create_block();
            fb.switch_to_block(entry);
            let x = fb.param(0);
            let flag = fb.param(1);
            fb.branch(flag, fast, dead);

            fb.switch_to_block(fast);
            let c7 = fb.const_int(TypeId::I64, 7);
            let r = fb.binop(Opcode::Add, InstFlags::NONE, x, c7);
            fb.ret(&[r]);

            fb.switch_to_block(dead);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = x;
            for _ in 0..480 {
                acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, c1);
            }
            fb.ret(&[acc]);
        }

        let caller_id = mb.declare_function(
            "caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller_id);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            let t = fb.const_int(TypeId::I1, 1);
            let a = fb.call(callee_id, &[x, t], TypeId::I64, None, None).unwrap();
            let b = fb.call(callee_id, &[a, t], TypeId::I64, None, None).unwrap();
            fb.ret(&[b]);
        }

        let mut module = mb.finish();
        module.defined_func_mut(callee_id).unwrap().meta.linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let before = Interpreter::new(&module, InterpConfig::default())
            .run(caller_id, &[InterpValue::i64(5)])
            .unwrap();

        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_module_pass(ConstSpecializePass);
        pipe.add_function_pass(SccpPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        assert_eq!(module.functions.len(), 2, "uniform IPCP must not clone");
        let after = Interpreter::new(&module, InterpConfig::default())
            .run(caller_id, &[InterpValue::i64(5)])
            .unwrap();
        assert_eq!(before, after);
        let callee = module.defined_func(callee_id).unwrap();
        assert_eq!(
            callee.blocks.len(),
            1,
            "dead 480-inst branch must fold away completely via uniform IPCP"
        );
    }
}
