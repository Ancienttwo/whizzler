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

use wz_ir::{BlockId, Function, Inst, Opcode, ParamAttrs, ParamKind, Signature, TypeId, ValueId};
use wz_target::CallingConv;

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
}
