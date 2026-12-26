//! Entry-switch fast tail-call dispatcher splitting (`FastTailDispatchPass`).
//!
//! When a large, call-heavy function (`>= 120` non-cold instructions, which saves
//! many callee-saved registers in its prologue) begins with an entry `Switch`
//! whose scrutinee is computed purely from incoming parameters and `<= 2`
//! non-volatile loads, and one case targets a tiny (`<= 6` instructions, zero
//! stack slots) direct `TailCall` arm (for example `serde_json::Value::serialize`
//! dispatching `Value::Number` to `Number::serialize`), this pass splits the
//! heavy body into an internal `no_inline` helper `"{name}.__wz_slow_body"` and
//! rewrites the entry function into a frameless 2-way leaf dispatcher:
//!
//! ```text
//! if tag == FAST_CASE { tailcall FastCallee(...) }
//! else                { tailcall SlowBody(params...) }
//! ```
//!
//! All callers (including recursive calls inside `SlowBody`) then execute zero
//! frame setup and zero callee-saved spills/reloads on the fast tail-call arm.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallData, CallTarget, Function, Inst, InstFlags, InstId, Linkage, Module, Opcode,
    ParamKind, ValueFlags, ValueId, Visibility, verify_function,
};

use crate::analysis::CfgInfo;
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses};
use wz_runtime::ContentCache;
use wz_target::CallingConv;

use super::util::for_each_inst_value_use;

const MIN_HEAVY_NON_COLD_INSTS: usize = 120;
const MAX_FAST_ARM_INSTS: usize = 6;
const MAX_DISPATCH_PARAMS: usize = 6;

#[derive(Copy, Clone, Debug, Default)]
pub struct FastTailDispatchPass;

impl ModulePass for FastTailDispatchPass {
    fn name(&self) -> &'static str {
        "fast-tail-dispatch"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if !cfg.level.is_optimized() || cfg.level.optimize_for_size() {
            return Ok(PreservedAnalyses::ALL);
        }

        let candidates: Vec<_> = module
            .functions
            .iter()
            .filter_map(|func| find_fast_tail_dispatch_plan(func).map(|plan| (func.id, plan)))
            .collect();

        if candidates.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut used_names: FxHashSet<String> = module
            .functions
            .iter()
            .map(|f| f.name.clone())
            .collect();

        let mut mutated: Vec<wz_ir::FuncId> = Vec::new();
        for (fid, plan) in candidates {
            if apply_fast_tail_dispatch(module, fid, &plan, &mut used_names) {
                mutated.push(fid);
            }
        }

        if !mutated.is_empty() {
            for fid in mutated {
                analyses.func_cache(fid).invalidate(PreservedAnalyses::NONE);
            }
            Ok(PreservedAnalyses::FUNC_CACHES_MANAGED)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

struct FastTailPlan {
    tag_val: ValueId,
    tag_ty: wz_ir::TypeId,
    fast_case_key: u128,
    fast_bb: BlockId,
    bb0_slice: Vec<InstId>,
}

fn find_fast_tail_dispatch_plan(func: &Function) -> Option<FastTailPlan> {
    if func.meta.cold
        || func.meta.calling_conv == CallingConv::Naked
        || func.meta.personality.is_some()
        || func.sig.variadic
        || func.sig.params.len() > MAX_DISPATCH_PARAMS
        || func.blocks.len() < 4
        || func.name.contains(".__wz_slow_body")
        || func.name.contains(".__wz_cold_")
    {
        return None;
    }
    if !func
        .sig
        .param_attrs
        .iter()
        .all(|a| matches!(a.kind, ParamKind::Plain | ParamKind::SRet))
    {
        return None;
    }

    let bb0 = BlockId::new(0);
    let bb0_last = func.blocks[0].last_inst;
    if bb0_last.is_invalid() || func.insts[bb0_last.index()].op != Opcode::Switch {
        return None;
    }
    let sw_term = func.insts[bb0_last.index()];
    let sw_ops = func.inst_raw_operands(&sw_term);
    if sw_ops.len() < 2 {
        return None;
    }
    let tag_val = ValueId::new(sw_ops[0]);
    let default_bb = BlockId::new(sw_ops[1]);
    let tag_ty = func.value_type(tag_val)?;
    if tag_ty.int_bits().is_none_or(|w| w == 0 || w > 64) {
        return None;
    }
    let sw_data = func.aux_switches.get(sw_term.aux as usize)?;
    if sw_data.cases.len() < 3 {
        return None;
    }
    // Cheap O(cases) pre-check: require at least one tiny pure TailCall case target
    // before scanning the full function body or computing CfgInfo.
    if !sw_data
        .cases
        .iter()
        .any(|&(_, tgt)| tgt != default_bb && tgt != bb0 && is_tiny_pure_tailcall_arm(func, tgt, func.id))
    {
        return None;
    }

    // Require heavy function body (>= 120 non-cold insts and >= 2 non-cold calls, no EH pads).
    let mut non_cold_insts = 0usize;
    let mut non_cold_calls = 0usize;
    for bi in 0..func.blocks.len() {
        let is_cold = func.blocks[bi].cold;
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let op = func.insts[iid.index()].op;
            if op.is_eh_pad() || matches!(op, Opcode::Invoke | Opcode::Resume | Opcode::CatchSwitch)
            {
                return None;
            }
            if !is_cold {
                non_cold_insts += 1;
                if matches!(op, Opcode::Call | Opcode::IndirectCall) {
                    non_cold_calls += 1;
                }
            }
        }
    }
    if non_cold_insts < MIN_HEAVY_NON_COLD_INSTS || non_cold_calls < 2 {
        return None;
    }

    let cfg = CfgInfo::compute(func);

    // Find a unique single-predecessor pure tiny TailCall case arm (`fast_bb`).
    let mut fast_candidate: Option<(u128, BlockId)> = None;
    let mut other_targets: FxHashSet<BlockId> = FxHashSet::default();
    other_targets.insert(default_bb);
    for &(k, tgt) in &sw_data.cases {
        if tgt == default_bb || tgt == bb0 {
            continue;
        }
        other_targets.insert(tgt);
        if fast_candidate.is_some() || cfg.preds(tgt) != [bb0] {
            continue;
        }
        if is_tiny_pure_tailcall_arm(func, tgt, func.id) {
            fast_candidate = Some((k, tgt));
        }
    }
    let (fast_case_key, fast_bb) = fast_candidate?;
    if other_targets.len() < 3 {
        return None;
    }

    // Collect the backward slice inside `bb0` required by `tag_val` and values
    // used in `fast_bb` that are defined outside `fast_bb`.
    let mut fast_defs: FxHashSet<ValueId> = FxHashSet::default();
    for iid in func.block_insts(fast_bb) {
        let res = func.insts[iid.index()].result;
        if res.is_valid() {
            fast_defs.insert(res);
        }
    }
    let mut needed: FxHashSet<ValueId> = FxHashSet::default();
    needed.insert(tag_val);
    for iid in func.block_insts(fast_bb) {
        let inst = func.insts[iid.index()];
        for_each_inst_value_use(func, &inst, |u| {
            if !fast_defs.contains(&u) {
                needed.insert(u);
            }
        });
    }

    let bb0_insts: Vec<InstId> = func
        .block_insts(bb0)
        .take_while(|&iid| iid != bb0_last)
        .collect();
    let mut slice_set: FxHashSet<InstId> = FxHashSet::default();
    let mut load_count = 0usize;
    for &iid in bb0_insts.iter().rev() {
        let inst = func.insts[iid.index()];
        if !inst.result.is_valid() || !needed.contains(&inst.result) {
            continue;
        }
        match inst.op {
            Opcode::Load => {
                if inst.flags.contains(InstFlags::VOLATILE) || load_count >= 2 {
                    return None;
                }
                load_count += 1;
            }
            Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::PtrOffset
            | Opcode::Bitcast
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Trunc
            | Opcode::Add
            | Opcode::Sub
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr => {}
            _ => return None,
        }
        slice_set.insert(iid);
        for_each_inst_value_use(func, &inst, |u| {
            needed.insert(u);
        });
    }

    // Every remaining needed value must be a function parameter or defined in `slice_set`.
    let param_set: FxHashSet<ValueId> = func.params.iter().copied().collect();
    let mut slice_defs: FxHashSet<ValueId> = FxHashSet::default();
    for &iid in &bb0_insts {
        if slice_set.contains(&iid) && func.insts[iid.index()].result.is_valid() {
            slice_defs.insert(func.insts[iid.index()].result);
        }
    }
    for &v in &needed {
        if !param_set.contains(&v) && !slice_defs.contains(&v) {
            return None;
        }
    }

    let bb0_slice: Vec<InstId> = bb0_insts
        .into_iter()
        .filter(|iid| slice_set.contains(iid))
        .collect();

    Some(FastTailPlan {
        tag_val,
        tag_ty,
        fast_case_key,
        fast_bb,
        bb0_slice,
    })
}

fn is_tiny_pure_tailcall_arm(func: &Function, bb: BlockId, self_fid: wz_ir::FuncId) -> bool {
    let last = func.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return false;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::TailCall {
        return false;
    }
    let Some(cd) = func.aux_calls.get(term.aux as usize) else {
        return false;
    };
    let CallTarget::Direct(callee) = cd.target else {
        return false;
    };
    if callee == self_fid {
        return false;
    }
    let mut count = 0usize;
    for iid in func.block_insts(bb) {
        count += 1;
        if count > MAX_FAST_ARM_INSTS {
            return false;
        }
        if iid == last {
            break;
        }
        let op = func.insts[iid.index()].op;
        if !matches!(
            op,
            Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::PtrOffset
                | Opcode::Bitcast
                | Opcode::ZExt
                | Opcode::SExt
                | Opcode::Trunc
                | Opcode::Add
                | Opcode::Sub
        ) {
            return false;
        }
    }
    true
}

fn apply_fast_tail_dispatch(
    module: &mut Module,
    fid: wz_ir::FuncId,
    plan: &FastTailPlan,
    used_names: &mut FxHashSet<String>,
) -> bool {
    let orig = module.defined_func(fid).unwrap().clone();
    let mut slow_name = format!("{}.__wz_slow_body", orig.name);
    let mut idx = 0u32;
    while !used_names.insert(slow_name.clone()) {
        idx += 1;
        slow_name = format!("{}.__wz_slow_body_{idx}", orig.name);
    }

    // 1. Build `slow_fid` as a clone of `orig` with `Internal` + `no_inline`.
    let mut slow_meta = orig.meta.clone();
    slow_meta.linkage = Linkage::Internal;
    slow_meta.visibility = Visibility::Default;
    slow_meta.no_inline = true;
    slow_meta.inline_hint = false;
    slow_meta.always_inline = false;
    slow_meta.address_significant = false;
    slow_meta.pin_identity = false;

    let slow_fid = module.define_function(slow_name.clone(), orig.sig.clone(), Some(slow_meta.clone()));
    let mut slow_fn = orig.clone();
    slow_fn.id = slow_fid;
    slow_fn.name = slow_name;
    slow_fn.meta = slow_meta;
    // Remove the peeled fast case from `slow_fn`'s entry switch (it is unreachable in `slow_fn`
    // because the dispatcher already routed `fast_case_key` to `fast_bb`).
    let slow_last = slow_fn.blocks[0].last_inst;
    let sw_aux = slow_fn.insts[slow_last.index()].aux as usize;
    slow_fn.aux_switches[sw_aux]
        .cases
        .retain(|&(k, _)| k != plan.fast_case_key);
    slow_fn.recompute_cfg();
    *module.defined_func_mut(slow_fid).unwrap() = slow_fn;

    // 2. Rebuild `orig` as a 3-block frameless leaf dispatcher.
    let mut disp = Function::new(fid, orig.name.clone(), orig.sig.clone(), orig.meta.clone());
    disp.param_deref = orig.param_deref.clone();
    for (p_idx, &old_p) in orig.params.iter().enumerate() {
        if let Some(old_meta) = orig.value_meta(old_p)
            && let Some(&new_p) = disp.params.get(p_idx)
        {
            disp.values[new_p.index()].flags = old_meta.flags;
        }
    }

    let d_bb0 = disp.create_block();
    let d_fast = disp.create_block();
    let d_slow = disp.create_block();

    let mut vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for (&op, &np) in orig.params.iter().zip(disp.params.iter()) {
        vmap.insert(op, np);
    }

    for &iid in &plan.bb0_slice {
        clone_inst_into(&orig, &mut disp, d_bb0, iid, &mut vmap);
    }

    let mapped_tag = vmap[&plan.tag_val];
    let key_c = append_const_int(&mut disp, d_bb0, plan.tag_ty, plan.fast_case_key);
    let cmp_iid_est = disp.insts.len() as u32;
    let cmp_v = disp.alloc_value(cmp_iid_est, wz_ir::TypeId::I1, ValueFlags::NONE);
    let (c_os, c_ol) = disp.push_operands(&[mapped_tag.raw(), key_c.raw()]);
    let cmp_iid = disp.append_inst(
        d_bb0,
        Inst {
            op: Opcode::ICmp,
            flags: InstFlags::NONE,
            result: cmp_v,
            ops_start: c_os,
            ops_len: c_ol,
            aux: wz_ir::ICmpPred::Eq as u16,
        },
    );
    disp.values[cmp_v.index()].def = cmp_iid.raw();

    let (b_os, b_ol) = disp.push_operands(&[cmp_v.raw(), d_fast.raw(), d_slow.raw()]);
    disp.append_inst(
        d_bb0,
        Inst {
            op: Opcode::Branch,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: b_os,
            ops_len: b_ol,
            aux: 0,
        },
    );

    // Clone `fast_bb` into `d_fast`.
    for iid in orig.block_insts(plan.fast_bb) {
        clone_inst_into(&orig, &mut disp, d_fast, iid, &mut vmap);
    }

    // Emit `TailCall slow_fid(params...)` in `d_slow`.
    let slow_aux = disp.aux_calls.len() as u16;
    disp.aux_calls.push(CallData {
        target: CallTarget::Direct(slow_fid),
        fixed_arg_count: None,
        funclet: None,
    });
    let param_raws: Vec<u32> = disp.params.iter().map(|v| v.raw()).collect();
    let (tc_os, tc_ol) = disp.push_operands(&param_raws);
    disp.append_inst(
        d_slow,
        Inst {
            op: Opcode::TailCall,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: tc_os,
            ops_len: tc_ol,
            aux: slow_aux,
        },
    );

    disp.recompute_cfg();
    *module.defined_func_mut(fid).unwrap() = disp;

    debug_assert!(
        verify_function(module, fid).is_ok(),
        "fast-tail-dispatch produced invalid dispatcher {}: {:?}",
        fid,
        verify_function(module, fid)
    );
    debug_assert!(
        verify_function(module, slow_fid).is_ok(),
        "fast-tail-dispatch produced invalid slow body {}: {:?}",
        slow_fid,
        verify_function(module, slow_fid)
    );
    true
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: wz_ir::TypeId, bits: u128) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(wz_ir::ConstData::Int(bits));
    let est = func.insts.len() as u32;
    let v = func.alloc_value(est, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: v,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[v.index()].def = iid.raw();
    v
}

fn clone_inst_into(
    orig: &Function,
    dst: &mut Function,
    dst_bb: BlockId,
    iid: InstId,
    vmap: &mut FxHashMap<ValueId, ValueId>,
) {
    let inst = orig.insts[iid.index()];
    let new_res = if inst.result.is_valid() {
        let om = orig.values[inst.result.index()];
        dst.alloc_value(0, om.ty, om.flags.without(ValueFlags::IS_PARAM))
    } else {
        ValueId::INVALID
    };
    let ops = orig.inst_raw_operands(&inst);
    let new_inst = match inst.op {
        Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstVec => {
            let cidx = dst.aux_consts.len() as u32;
            dst.aux_consts
                .push(orig.aux_consts[inst.ops_start as usize]);
            Inst {
                op: inst.op,
                flags: inst.flags,
                result: new_res,
                ops_start: cidx,
                ops_len: 0,
                aux: inst.aux,
            }
        }
        Opcode::ConstZero => Inst {
            op: inst.op,
            flags: inst.flags,
            result: new_res,
            ops_start: 0,
            ops_len: 0,
            aux: inst.aux,
        },
        Opcode::Load => {
            let ptr = vmap[&ValueId::new(ops[0])];
            let align = ops.get(1).copied().unwrap_or(1);
            let (os, ol) = dst.push_operands(&[ptr.raw(), align]);
            Inst {
                op: Opcode::Load,
                flags: inst.flags,
                result: new_res,
                ops_start: os,
                ops_len: ol,
                aux: inst.aux,
            }
        }
        Opcode::TailCall => {
            let cd = orig.aux_calls[inst.aux as usize].clone();
            let aux = dst.aux_calls.len() as u16;
            dst.aux_calls.push(cd);
            let mapped: Vec<u32> = ops.iter().map(|&w| vmap[&ValueId::new(w)].raw()).collect();
            let (os, ol) = dst.push_operands(&mapped);
            Inst {
                op: Opcode::TailCall,
                flags: inst.flags,
                result: ValueId::INVALID,
                ops_start: os,
                ops_len: ol,
                aux,
            }
        }
        _ => {
            let mapped: Vec<u32> = ops.iter().map(|&w| vmap[&ValueId::new(w)].raw()).collect();
            let (os, ol) = dst.push_operands(&mapped);
            Inst {
                op: inst.op,
                flags: inst.flags,
                result: new_res,
                ops_start: os,
                ops_len: ol,
                aux: inst.aux,
            }
        }
    };
    let actual_iid = dst.append_inst(dst_bb, new_inst);
    if new_res.is_valid() {
        dst.values[new_res.index()].def = actual_iid.raw();
        vmap.insert(inst.result, new_res);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{ModuleBuilder, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn splits_heavy_value_serialize_like_switch_into_frameless_tail_dispatcher() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let sig2 = wz_ir::Signature::new(
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::PTR],
            CallingConv::Rust,
        );
        let fast_callee = mb.declare_extern("Number_serialize", sig2.clone());
        let slow_helper = mb.declare_extern("slow_write", sig2);
        let fid = mb.declare_function(
            "Value_serialize",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::PTR],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let val_p = fb.param(0);
            let ser_p = fb.param(1);
            let bb0 = fb.create_block();
            let bb_null = fb.create_block();
            let bb_num = fb.create_block();
            let bb_arr = fb.create_block();
            let bb_obj = fb.create_block();

            fb.switch_to_block(bb0);
            let tag = fb.load(val_p, TypeId::I8, 1);
            fb.switch(tag, bb_null, vec![(1, bb_arr), (2, bb_num), (3, bb_obj)]);

            fb.switch_to_block(bb_num);
            let c8 = fb.const_int(TypeId::I64, 8);
            let payload = fb.ptr_offset(val_p, c8);
            fb.tail_call(fast_callee, &[payload, ser_p], None);

            // Heavy slow arms (>= 120 non-cold insts + >= 2 calls).
            for (bb, n_insts) in [(bb_null, 45), (bb_arr, 45), (bb_obj, 45)] {
                fb.switch_to_block(bb);
                let mut acc = fb.const_int(TypeId::I64, 1);
                for k in 0..n_insts {
                    let c = fb.const_int(TypeId::I64, k as u128);
                    acc = fb.add(acc, c);
                }
                let p2 = fb.ptr_offset(val_p, acc);
                let r = fb.call(slow_helper, &[p2, ser_p], TypeId::PTR, None, None).unwrap();
                fb.ret(&[r]);
            }
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        FastTailDispatchPass.run(&mut m, &cfg, &mut cache, None).unwrap();
        verify_module(&m).expect("IR must verify");

        let disp = m.defined_func(fid).unwrap();
        assert_eq!(disp.blocks.len(), 3, "dispatcher must have exactly 3 blocks");
        let calls = (0..disp.blocks.len())
            .flat_map(|bi| disp.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| disp.insts[iid.index()].op == Opcode::Call)
            .count();
        assert_eq!(calls, 0, "dispatcher must have zero non-tail calls");
    }
}
