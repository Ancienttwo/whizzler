//! Windows MSVC SEH (`__CxxFrameHandler3`) `catch_unwind` lowering with
//! enclosing-funclet (`CleanupPad` / `CatchPad`) parent-pad & operand-bundle threading.

use std::collections::VecDeque;

use rustc_codegen_ssa::mir::operand::OperandValue;
use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, CallData, CallTarget, CallingConv, DataId, DataReloc, DataRelocKind, DataSection,
    EhAux, FuncId, Function, GlobalRef, Inst, InstFlags, InstId, Linkage, Opcode, Signature,
    StackSlot, TypeId, ValueFlags, ValueId,
};

use crate::builder::WzBuilder;
use crate::cx::{HoistedConstKey, ModuleState};
use crate::repr::WzDebugLoc;

/// Returns the active enclosing MSVC SEH funclet token for a direct/indirect IR
/// call emitted in `target_bb` (e.g. intrinsic libcalls like `sin`/`pow`/`memcmp`
/// inside a `Drop::drop` `CleanupPad` or `CatchPad`). Returns `None` on non-MSVC
/// targets (including Windows GNU / `gnullvm`) in O(1) without scanning blocks.
#[inline]
pub(crate) fn active_call_funclet(
    uses_msvc_seh: bool,
    func: &Function,
    target_bb: BlockId,
) -> Option<ValueId> {
    if uses_msvc_seh {
        resolve_active_funclet(func, target_bb)
    } else {
        None
    }
}

/// Resolves the active enclosing Win64 SEH funclet pad token (`CleanupPad` or
/// `CatchPad`) for `target_bb` inside a (potentially partially constructed)
/// `wz_ir::Function`.
///
/// Returns `None` at root function scope, or `Some(pad_token)` when `target_bb`
/// executes inside an enclosing `CleanupPad` (e.g. a `Drop::drop` cleanup path)
/// or an enclosing `CatchPad` (e.g. a nested `catch_unwind`), propagating across
/// intermediate control-flow blocks and sequential `CatchRet` continuations.
pub(crate) fn resolve_active_funclet(func: &Function, target_bb: BlockId) -> Option<ValueId> {
    let num_blocks = func.blocks.len();
    if target_bb.is_invalid() || target_bb.index() >= num_blocks {
        return None;
    }

    // Fast path: `target_bb` itself starts with a `CleanupPad` or `CatchPad`.
    if let Some(fi_id) = func
        .block_insts(target_bb)
        .find(|&id| func.insts[id.index()].op != Opcode::Phi)
    {
        let fi = func.insts[fi_id.index()];
        if matches!(fi.op, Opcode::CleanupPad | Opcode::CatchPad) {
            return Some(fi.result);
        }
    }

    // Allocation-free scan: bail out immediately for functions with no SEH funclets.
    let has_any_pad = (0..num_blocks).any(|bi| {
        func.block_insts(BlockId::from_usize(bi))
            .find(|&id| func.insts[id.index()].op != Opcode::Phi)
            .is_some_and(|iid| {
                matches!(
                    func.insts[iid.index()].op,
                    Opcode::CleanupPad | Opcode::CatchPad
                )
            })
    });
    if !has_any_pad {
        return None;
    }

    let mut first_non_phi: Vec<Option<InstId>> = vec![None; num_blocks];
    for (bi, slot) in first_non_phi.iter_mut().enumerate() {
        let bb = BlockId::from_usize(bi);
        if let Some(iid) = func
            .block_insts(bb)
            .find(|&id| func.insts[id.index()].op != Opcode::Phi)
        {
            *slot = Some(iid);
        }
    }

    // Collect pad -> parent pad mapping (mirroring `wz_ir::verify` funclet rules).
    let mut pad_parent: FxHashMap<ValueId, Option<ValueId>> = FxHashMap::default();
    let mut catchswitch_parent: FxHashMap<ValueId, Option<ValueId>> = FxHashMap::default();
    let mut catch_pads: Vec<(ValueId, ValueId)> = Vec::new();

    for &fi_opt in &first_non_phi {
        let Some(fi_id) = fi_opt else { continue };
        let inst = func.insts[fi_id.index()];
        match inst.op {
            Opcode::CleanupPad => {
                let parent = if inst.flags.contains(InstFlags::HAS_PARENT_PAD) {
                    func.inst_raw_operands(&inst)
                        .first()
                        .copied()
                        .map(ValueId::new)
                } else {
                    None
                };
                pad_parent.insert(inst.result, parent);
            }
            Opcode::CatchSwitch => {
                if let Some(EhAux::CatchSwitch { parent_pad, .. }) =
                    func.aux_eh.get(inst.aux as usize)
                {
                    catchswitch_parent.insert(inst.result, *parent_pad);
                }
            }
            Opcode::CatchPad => {
                if let Some(&sw_raw) = func.inst_raw_operands(&inst).first() {
                    catch_pads.push((inst.result, ValueId::new(sw_raw)));
                }
            }
            _ => {}
        }
    }
    for (cp_val, sw_val) in catch_pads {
        let parent = catchswitch_parent.get(&sw_val).copied().flatten();
        pad_parent.insert(cp_val, parent);
    }

    // Color: None = unvisited, Some(None) = root scope, Some(Some(tok)) = inside funclet `tok`.
    let mut color: Vec<Option<Option<ValueId>>> = vec![None; num_blocks];
    let mut queue: VecDeque<BlockId> = VecDeque::new();

    // Seed every EH pad block first so root edges can never overwrite pad ownership
    // and detached/partially-wired cleanup funclets still propagate their token.
    for (bi, &fi_opt) in first_non_phi.iter().enumerate() {
        let Some(fi_id) = fi_opt else { continue };
        let inst = func.insts[fi_id.index()];
        match inst.op {
            Opcode::CleanupPad | Opcode::CatchPad => {
                color[bi] = Some(Some(inst.result));
                queue.push_back(BlockId::from_usize(bi));
            }
            Opcode::CatchSwitch => {
                let parent = catchswitch_parent.get(&inst.result).copied().flatten();
                color[bi] = Some(parent);
            }
            _ => {}
        }
    }
    if color[0].is_none() {
        color[0] = Some(None);
        queue.push_back(BlockId::new(0));
    }

    let propagate = |dst: BlockId,
                     c: Option<ValueId>,
                     color: &mut [Option<Option<ValueId>>],
                     queue: &mut VecDeque<BlockId>| {
        if dst.is_valid() && dst.index() < num_blocks && color[dst.index()].is_none() {
            color[dst.index()] = Some(c);
            queue.push_back(dst);
        }
    };

    while let Some(bb) = queue.pop_front() {
        let cur_color = color[bb.index()].expect("queued block has color");
        if bb == target_bb {
            return cur_color;
        }
        let last_id = func.blocks[bb.index()].last_inst;
        if last_id.is_invalid() {
            continue;
        }
        let last = func.insts[last_id.index()];
        let ops = func.inst_raw_operands(&last);
        match last.op {
            Opcode::Jump => {
                if let Some(&t) = ops.first() {
                    propagate(BlockId::new(t), cur_color, &mut color, &mut queue);
                }
            }
            Opcode::Branch => {
                if let Some(&t) = ops.get(1) {
                    propagate(BlockId::new(t), cur_color, &mut color, &mut queue);
                }
                if let Some(&e) = ops.get(2) {
                    propagate(BlockId::new(e), cur_color, &mut color, &mut queue);
                }
            }
            Opcode::Switch => {
                if let Some(&d) = ops.get(1) {
                    propagate(BlockId::new(d), cur_color, &mut color, &mut queue);
                }
                if let Some(sw) = func.aux_switches.get(last.aux as usize) {
                    for &(_, t) in &sw.cases {
                        propagate(t, cur_color, &mut color, &mut queue);
                    }
                }
            }
            Opcode::Invoke => {
                if let Some(&n) = ops.first() {
                    propagate(BlockId::new(n), cur_color, &mut color, &mut queue);
                }
            }
            Opcode::CatchRet => {
                if let (Some(&tok_raw), Some(&dst_raw)) = (ops.first(), ops.get(1)) {
                    let parent = pad_parent.get(&ValueId::new(tok_raw)).copied().flatten();
                    propagate(BlockId::new(dst_raw), parent, &mut color, &mut queue);
                }
            }
            _ => {}
        }
    }

    if let Some(c) = color[target_bb.index()] {
        return c;
    }

    // Fallback for a detached block that already contains a funclet-annotated call.
    for iid in func.block_insts(target_bb) {
        let inst = func.insts[iid.index()];
        if matches!(inst.op, Opcode::Call | Opcode::IndirectCall | Opcode::Invoke)
            && let Some(cd) = func.aux_calls.get(inst.aux as usize)
            && let Some(tok) = cd.funclet
        {
            return Some(tok);
        }
    }
    None
}

/// Returns (or emits once per CGU) the MSVC C++ RTTI `TypeDescriptor` `DataId`
/// for `"rust_panic\0"` referencing the external `??_7type_info@@6B@` vtable symbol.
fn get_or_create_msvc_rust_panic_type_desc_in(st: &mut ModuleState) -> DataId {
    let vtable_did = if let Some(&existing) = st.data_by_name.get("??_7type_info@@6B@") {
        existing
    } else {
        let did = st.module.add_data_object(
            "??_7type_info@@6B@",
            8,
            DataSection::Rodata,
            Vec::new(),
        );
        {
            let obj = &mut st.module.data_objects[did.index()];
            obj.linkage = Linkage::External;
            obj.writable = false;
        }
        st.extern_data.insert(did);
        st.data_by_name.insert("??_7type_info@@6B@".to_owned(), did);
        did
    };

    let td_name = "__wz_rust_panic_type_info";
    if let Some(&existing) = st.data_by_name.get(td_name) {
        return existing;
    }
    // MSVC `TypeDescriptor` layout:
    //   [0..8]   pVFTable = &??_7type_info@@6B@
    //   [8..16]  spare    = 0
    //   [16..27] name     = b"rust_panic\0"
    let mut bytes = vec![0u8; 27];
    bytes[16..27].copy_from_slice(b"rust_panic\0");
    let did = st.module.add_data_object(td_name, 8, DataSection::Data, bytes);
    {
        let obj = &mut st.module.data_objects[did.index()];
        obj.linkage = Linkage::Internal;
        obj.writable = true;
        obj.relocs.push(DataReloc {
            offset: 0,
            target: GlobalRef::Data(vtable_did),
            addend: 0,
            kind: DataRelocKind::AbsPtr,
        });
    }
    st.data_by_name.insert(td_name.to_owned(), did);
    did
}

#[inline]
fn record_dbg(
    st: &mut ModuleState,
    func_id: FuncId,
    inst: InstId,
    dbg_loc: Option<(WzDebugLoc, bool)>,
) {
    if let Some((loc, record_full)) = dbg_loc
        && loc.0 != 0
    {
        if record_full {
            st.debug.record_inst_loc(func_id, inst, loc);
        } else {
            st.debug.record_inst_loc_indexed(func_id, inst, loc);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_val_inst(
    st: &mut ModuleState,
    func_id: FuncId,
    bb: BlockId,
    dbg_loc: Option<(WzDebugLoc, bool)>,
    op: Opcode,
    ty: TypeId,
    words: &[u32],
    aux: u16,
) -> ValueId {
    let (inst_id, val_id) = {
        let f = st.module.defined_func_mut(func_id).expect("defined func");
        let inst_id = InstId::from_usize(f.insts.len());
        let val_id = f.alloc_value(inst_id.raw(), ty, ValueFlags::NONE);
        let (ops_start, ops_len) = f.push_operands(words);
        let actual = f.append_inst(
            bb,
            Inst {
                op,
                flags: InstFlags::NONE,
                result: val_id,
                ops_start,
                ops_len,
                aux,
            },
        );
        debug_assert_eq!(actual, inst_id);
        (actual, val_id)
    };
    record_dbg(st, func_id, inst_id, dbg_loc);
    val_id
}

#[allow(clippy::too_many_arguments)]
fn append_void_inst(
    st: &mut ModuleState,
    func_id: FuncId,
    bb: BlockId,
    dbg_loc: Option<(WzDebugLoc, bool)>,
    op: Opcode,
    words: &[u32],
    aux: u16,
) {
    let inst_id = {
        let f = st.module.defined_func_mut(func_id).expect("defined func");
        let (ops_start, ops_len) = f.push_operands(words);
        f.append_inst(
            bb,
            Inst {
                op,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start,
                ops_len,
                aux,
            },
        )
    };
    record_dbg(st, func_id, inst_id, dbg_loc);
}

/// Lowers Windows MSVC `__CxxFrameHandler3` `core::intrinsics::catch_unwind`
/// directly into `st` at `cur_bb`, returning `(merge_bb, result_i32)`.
///
/// When `cur_bb` executes inside an enclosing SEH funclet (`CleanupPad` or
/// `CatchPad`), both the `Invoke` of `try_fn` and the `EhAux::CatchSwitch`
/// receive the enclosing pad token so nested funclets satisfy MSVC SEH / `wz-ir`
/// funclet-coloring invariants. Top-level calls keep `parent_pad = None` and
/// `funclet = None`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_msvc_catch_unwind_in_state(
    st: &mut ModuleState,
    func_id: FuncId,
    cur_bb: BlockId,
    dbg_loc: Option<(WzDebugLoc, bool)>,
    try_fn: ValueId,
    data: ValueId,
    catch_fn: ValueId,
) -> (BlockId, ValueId) {
    let cur_bb = {
        let f = st.module.defined_func(func_id).expect("defined func");
        let last = f.blocks[cur_bb.index()].last_inst;
        if last.is_valid() && f.insts[last.index()].op.is_terminator() {
            st.append_block(func_id)
        } else {
            cur_bb
        }
    };
    let enclosing_pad = resolve_active_funclet(
        st.module.defined_func(func_id).expect("defined func"),
        cur_bb,
    );

    let try_sig = Signature::new(vec![TypeId::PTR], Vec::new(), CallingConv::Rust);
    let catch_sig = Signature::new(vec![TypeId::PTR, TypeId::PTR], Vec::new(), CallingConv::Rust);

    let td_did = get_or_create_msvc_rust_panic_type_desc_in(st);
    let (exn_slot, res_slot) = {
        let f = st.module.defined_func_mut(func_id).expect("defined func");
        let exn = f.create_slot(StackSlot::new(8, 8));
        if let Some(s) = f.slots.get_mut(exn.index()) {
            s.addr_taken = true;
        }
        let res = f.create_slot(StackSlot::new(4, 4));
        (exn, res)
    };

    let exn_slot_addr = st.materialize_slot_addr(func_id, exn_slot);
    let res_slot_addr = st.materialize_slot_addr(func_id, res_slot);
    let type_desc_ptr = st.materialize_hoisted_const(
        func_id,
        HoistedConstKey::GlobalAddr(GlobalRef::Data(td_did), 0),
    );
    let zero32 = st.materialize_hoisted_const(func_id, HoistedConstKey::Int(TypeId::I32, 0));
    let one32 = st.materialize_hoisted_const(func_id, HoistedConstKey::Int(TypeId::I32, 1));
    let adj_rust = st.materialize_hoisted_const(func_id, HoistedConstKey::Int(TypeId::I32, 8));
    let adj_all = st.materialize_hoisted_const(func_id, HoistedConstKey::Int(TypeId::I32, 64));
    let null_ptr = st.materialize_hoisted_const(func_id, HoistedConstKey::Zero(TypeId::PTR));

    let normal_bb = st.append_block(func_id);
    let catchswitch_bb = st.append_block(func_id);
    let catchpad_rust_bb = st.append_block(func_id);
    let catchpad_foreign_bb = st.append_block(func_id);
    let caught_bb = st.append_block(func_id);
    let merge_bb = st.append_block(func_id);

    // 1. `invoke try_fn(data) to normal_bb unwind catchswitch_bb` (carrying enclosing funclet).
    let invoke_aux = {
        let f = st.module.defined_func_mut(func_id).expect("defined func");
        let idx = f.aux_calls.len() as u16;
        f.aux_calls.push(CallData {
            target: CallTarget::Indirect(try_sig),
            fixed_arg_count: None,
            funclet: enclosing_pad,
        });
        idx
    };
    append_void_inst(
        st,
        func_id,
        cur_bb,
        dbg_loc,
        Opcode::Invoke,
        &[
            normal_bb.raw(),
            catchswitch_bb.raw(),
            try_fn.raw(),
            data.raw(),
        ],
        invoke_aux,
    );

    // 2. Normal return path -> result = 0.
    append_void_inst(
        st,
        func_id,
        normal_bb,
        dbg_loc,
        Opcode::Store,
        &[res_slot_addr.raw(), zero32.raw(), 4],
        0,
    );
    append_void_inst(st, func_id, normal_bb, dbg_loc, Opcode::Jump, &[merge_bb.raw()], 0);

    // 3. CatchSwitch dispatching Rust panics first, then foreign C++ exceptions,
    //    nested within `enclosing_pad` when active.
    let cs_aux = {
        let f = st.module.defined_func_mut(func_id).expect("defined func");
        let idx = f.aux_eh.len() as u16;
        f.aux_eh.push(EhAux::CatchSwitch {
            parent_pad: enclosing_pad,
            handlers: vec![catchpad_rust_bb, catchpad_foreign_bb],
            unwind_dest: None,
        });
        idx
    };
    let cs_tok = append_val_inst(
        st,
        func_id,
        catchswitch_bb,
        dbg_loc,
        Opcode::CatchSwitch,
        TypeId::TOKEN,
        &[],
        cs_aux,
    );

    // 4. Handler 1: Rust panic (`"rust_panic"`, adjectives = 8, catch obj in `exn_slot`).
    let cp1_tok = append_val_inst(
        st,
        func_id,
        catchpad_rust_bb,
        dbg_loc,
        Opcode::CatchPad,
        TypeId::TOKEN,
        &[
            cs_tok.raw(),
            type_desc_ptr.raw(),
            adj_rust.raw(),
            exn_slot_addr.raw(),
        ],
        0,
    );
    let payload = append_val_inst(
        st,
        func_id,
        catchpad_rust_bb,
        dbg_loc,
        Opcode::Load,
        TypeId::PTR,
        &[exn_slot_addr.raw(), 8],
        0,
    );
    let catch1_aux = {
        let f = st.module.defined_func_mut(func_id).expect("defined func");
        let idx = f.aux_calls.len() as u16;
        f.aux_calls.push(CallData {
            target: CallTarget::Indirect(catch_sig.clone()),
            fixed_arg_count: None,
            funclet: Some(cp1_tok),
        });
        idx
    };
    append_void_inst(
        st,
        func_id,
        catchpad_rust_bb,
        dbg_loc,
        Opcode::IndirectCall,
        &[catch_fn.raw(), data.raw(), payload.raw()],
        catch1_aux,
    );
    append_void_inst(
        st,
        func_id,
        catchpad_rust_bb,
        dbg_loc,
        Opcode::CatchRet,
        &[cp1_tok.raw(), caught_bb.raw()],
        0,
    );

    // 5. Handler 2: Foreign exception catch-all (`adjectives = 64`, null payload).
    let cp2_tok = append_val_inst(
        st,
        func_id,
        catchpad_foreign_bb,
        dbg_loc,
        Opcode::CatchPad,
        TypeId::TOKEN,
        &[cs_tok.raw(), null_ptr.raw(), adj_all.raw(), null_ptr.raw()],
        0,
    );
    let catch2_aux = {
        let f = st.module.defined_func_mut(func_id).expect("defined func");
        let idx = f.aux_calls.len() as u16;
        f.aux_calls.push(CallData {
            target: CallTarget::Indirect(catch_sig),
            fixed_arg_count: None,
            funclet: Some(cp2_tok),
        });
        idx
    };
    append_void_inst(
        st,
        func_id,
        catchpad_foreign_bb,
        dbg_loc,
        Opcode::IndirectCall,
        &[catch_fn.raw(), data.raw(), null_ptr.raw()],
        catch2_aux,
    );
    append_void_inst(
        st,
        func_id,
        catchpad_foreign_bb,
        dbg_loc,
        Opcode::CatchRet,
        &[cp2_tok.raw(), caught_bb.raw()],
        0,
    );

    // 6. Caught continuation -> result = 1.
    append_void_inst(
        st,
        func_id,
        caught_bb,
        dbg_loc,
        Opcode::Store,
        &[res_slot_addr.raw(), one32.raw(), 4],
        0,
    );
    append_void_inst(st, func_id, caught_bb, dbg_loc, Opcode::Jump, &[merge_bb.raw()], 0);

    // 7. Merge block -> load i32 result (0 = ok, 1 = caught).
    let res = append_val_inst(
        st,
        func_id,
        merge_bb,
        dbg_loc,
        Opcode::Load,
        TypeId::I32,
        &[res_slot_addr.raw(), 4],
        0,
    );
    (merge_bb, res)
}

/// Lowers `core::intrinsics::catch_unwind` on Windows MSVC SEH targets via [`WzBuilder`].
pub(crate) fn codegen_msvc_catch_unwind<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    try_fn: ValueId,
    data: ValueId,
    catch_fn: ValueId,
) -> OperandValue<crate::repr::WzValue> {
    let dbg_loc = if bx.cx.record_ir_dbg_anchors {
        bx.cur_dbg_loc
            .filter(|l| l.0 != 0)
            .map(|l| (l, !bx.cx.debug_line_tables_only()))
    } else {
        None
    };
    let (merge_bb, res) = {
        let mut st = bx.cx.state.borrow_mut();
        emit_msvc_catch_unwind_in_state(&mut st, bx.func, bx.block, dbg_loc, try_fn, data, catch_fn)
    };
    bx.block = merge_bb;
    OperandValue::Immediate(bx.ssa(res, TypeId::I32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::repr::{ParamAbi, RetAbi, WzFnSigDef, WzType};
    use wz_ir::{FunctionMeta, verify_module};
    use wz_target::TargetSpec;

    fn setup_seh_test_func(
        name: &str,
    ) -> (ModuleState, FuncId, FuncId, BlockId, (ValueId, ValueId, ValueId)) {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut st = ModuleState::new("seh_test".to_owned(), target);
        let pers_sig = Signature::new(vec![], vec![TypeId::I32], CallingConv::Win64);
        let pers_fid = st.module.declare_extern_func("__CxxFrameHandler3", pers_sig);
        let may_panic_sig = Signature::new(vec![], vec![], CallingConv::Rust);
        let may_panic_fid = st.module.declare_extern_func("may_panic", may_panic_sig);

        let fn_sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        let sig_id = st.intern_fn_sig(WzFnSigDef {
            ir_sig: fn_sig.clone(),
            logical_params: vec![
                (0, 1, WzType::Ir(TypeId::PTR)),
                (1, 1, WzType::Ir(TypeId::PTR)),
                (2, 1, WzType::Ir(TypeId::PTR)),
            ],
            param_abis: vec![
                ParamAbi::Direct {
                    ir_ty: TypeId::PTR,
                    zext: false,
                    sext: false,
                    nonnull: false,
                    noalias: false,
                    readonly: false,
                };
                3
            ],
            ret_abi: RetAbi::Direct {
                ir_ty: TypeId::I32,
                zext: false,
                sext: false,
            },
            logical_ret_ty: WzType::Ir(TypeId::I32),
            fixed_arg_count: None,
            synthetic_sret: false,
        });
        let mut meta = FunctionMeta::new(target.features);
        meta.personality = Some(pers_fid);
        let fid = st.module.define_function(name, fn_sig, Some(meta));
        st.func_by_name.insert(name.to_owned(), fid);
        st.func_sig_map.insert(fid, sig_id);
        let start_bb = st.append_block(fid);
        let (p0, p1, p2) = {
            let f = st.module.defined_func(fid).unwrap();
            (f.params[0], f.params[1], f.params[2])
        };
        (st, fid, may_panic_fid, start_bb, (p0, p1, p2))
    }

    #[test]
    fn top_level_catch_unwind_keeps_none_parent_pad_and_verifies() {
        let (mut st, fid, _may_panic, start_bb, (try_fn, data, catch_fn)) =
            setup_seh_test_func("top_level_try");

        let (merge_bb, res) =
            emit_msvc_catch_unwind_in_state(&mut st, fid, start_bb, None, try_fn, data, catch_fn);
        append_void_inst(&mut st, fid, merge_bb, None, Opcode::Return, &[res.raw()], 0);

        let wz = st.into_wz_module();
        verify_module(&wz.ir).expect("top-level catch_unwind IR must verify");

        let f = wz.ir.defined_func(fid).unwrap();
        let catch_switches: Vec<Option<ValueId>> = f
            .aux_eh
            .iter()
            .filter_map(|eh| match *eh {
                EhAux::CatchSwitch { parent_pad, .. } => Some(parent_pad),
                _ => None,
            })
            .collect();
        assert_eq!(catch_switches, vec![None]);
        let invoke_funclets: Vec<Option<ValueId>> = f
            .insts
            .iter()
            .filter(|i| i.op == Opcode::Invoke)
            .map(|i| f.aux_calls[i.aux as usize].funclet)
            .collect();
        assert_eq!(invoke_funclets, vec![None]);
    }

    #[test]
    fn enclosing_cleanup_pad_catch_unwind_threads_parent_pad_and_invoke_funclet() {
        let (mut st, fid, may_panic_fid, start_bb, (try_fn, data, catch_fn)) =
            setup_seh_test_func("catch_unwind_in_drop");

        let ok_bb = st.append_block(fid);
        let cleanup_pad_bb = st.append_block(fid);
        let drop_body_bb = st.append_block(fid);

        // Root `invoke may_panic() to ok_bb unwind cleanup_pad_bb`.
        let outer_invoke_aux = {
            let f = st.module.defined_func_mut(fid).unwrap();
            let idx = f.aux_calls.len() as u16;
            f.aux_calls.push(CallData {
                target: CallTarget::Direct(may_panic_fid),
                fixed_arg_count: None,
                funclet: None,
            });
            idx
        };
        append_void_inst(
            &mut st,
            fid,
            start_bb,
            None,
            Opcode::Invoke,
            &[ok_bb.raw(), cleanup_pad_bb.raw()],
            outer_invoke_aux,
        );
        let zero = st.materialize_hoisted_const(fid, HoistedConstKey::Int(TypeId::I32, 0));
        append_void_inst(&mut st, fid, ok_bb, None, Opcode::Return, &[zero.raw()], 0);

        // `cleanup_pad_bb`: `%tok = CleanupPad; Jump(drop_body_bb)` (exact rustc_codegen_ssa shape).
        let cleanup_tok = append_val_inst(
            &mut st,
            fid,
            cleanup_pad_bb,
            None,
            Opcode::CleanupPad,
            TypeId::TOKEN,
            &[],
            0,
        );
        append_void_inst(
            &mut st,
            fid,
            cleanup_pad_bb,
            None,
            Opcode::Jump,
            &[drop_body_bb.raw()],
            0,
        );

        // Two sequential `catch_unwind` calls inside the cleanup funclet body.
        let (merge1_bb, _res1) = emit_msvc_catch_unwind_in_state(
            &mut st,
            fid,
            drop_body_bb,
            None,
            try_fn,
            data,
            catch_fn,
        );
        let (merge2_bb, _res2) = emit_msvc_catch_unwind_in_state(
            &mut st,
            fid,
            merge1_bb,
            None,
            try_fn,
            data,
            catch_fn,
        );
        append_void_inst(
            &mut st,
            fid,
            merge2_bb,
            None,
            Opcode::CleanupRet,
            &[cleanup_tok.raw()],
            0,
        );

        let wz = st.into_wz_module();
        verify_module(&wz.ir).expect("enclosing CleanupPad catch_unwind IR must verify");

        let f = wz.ir.defined_func(fid).unwrap();
        let catch_switches: Vec<Option<ValueId>> = f
            .aux_eh
            .iter()
            .filter_map(|eh| match *eh {
                EhAux::CatchSwitch { parent_pad, .. } => Some(parent_pad),
                _ => None,
            })
            .collect();
        assert_eq!(catch_switches, vec![Some(cleanup_tok), Some(cleanup_tok)]);

        // First Invoke is outer (`None`); both inner `try_fn` Invokes carry `Some(cleanup_tok)`.
        let try_invoke_funclets: Vec<Option<ValueId>> = f
            .insts
            .iter()
            .filter(|i| {
                i.op == Opcode::Invoke
                    && matches!(f.aux_calls[i.aux as usize].target, CallTarget::Indirect(_))
            })
            .map(|i| f.aux_calls[i.aux as usize].funclet)
            .collect();
        assert_eq!(try_invoke_funclets, vec![Some(cleanup_tok), Some(cleanup_tok)]);
    }

    #[test]
    fn nested_catch_unwind_inside_outer_catch_pad_sets_parent_pad_to_outer_catch_tok() {
        let (mut st, fid, may_panic_fid, start_bb, (try_fn, data, catch_fn)) =
            setup_seh_test_func("nested_catch_unwind_in_catchpad");

        let ok_bb = st.append_block(fid);
        let outer_cs_bb = st.append_block(fid);
        let outer_cp_bb = st.append_block(fid);
        let outer_caught_bb = st.append_block(fid);

        let outer_invoke_aux = {
            let f = st.module.defined_func_mut(fid).unwrap();
            let idx = f.aux_calls.len() as u16;
            f.aux_calls.push(CallData {
                target: CallTarget::Direct(may_panic_fid),
                fixed_arg_count: None,
                funclet: None,
            });
            idx
        };
        append_void_inst(
            &mut st,
            fid,
            start_bb,
            None,
            Opcode::Invoke,
            &[ok_bb.raw(), outer_cs_bb.raw()],
            outer_invoke_aux,
        );
        let zero = st.materialize_hoisted_const(fid, HoistedConstKey::Int(TypeId::I32, 0));
        append_void_inst(&mut st, fid, ok_bb, None, Opcode::Return, &[zero.raw()], 0);

        let outer_cs_aux = {
            let f = st.module.defined_func_mut(fid).unwrap();
            let idx = f.aux_eh.len() as u16;
            f.aux_eh.push(EhAux::CatchSwitch {
                parent_pad: None,
                handlers: vec![outer_cp_bb],
                unwind_dest: None,
            });
            idx
        };
        let outer_cs = append_val_inst(
            &mut st,
            fid,
            outer_cs_bb,
            None,
            Opcode::CatchSwitch,
            TypeId::TOKEN,
            &[],
            outer_cs_aux,
        );
        let null_ptr = st.materialize_hoisted_const(fid, HoistedConstKey::Zero(TypeId::PTR));
        let adj_all = st.materialize_hoisted_const(fid, HoistedConstKey::Int(TypeId::I32, 64));
        let outer_cp_tok = append_val_inst(
            &mut st,
            fid,
            outer_cp_bb,
            None,
            Opcode::CatchPad,
            TypeId::TOKEN,
            &[outer_cs.raw(), null_ptr.raw(), adj_all.raw(), null_ptr.raw()],
            0,
        );

        // Emit inner `catch_unwind` directly inside `outer_cp_bb` and verify `active_call_funclet`.
        {
            let f = st.module.defined_func(fid).unwrap();
            assert_eq!(active_call_funclet(true, f, outer_cp_bb), Some(outer_cp_tok));
            assert_eq!(active_call_funclet(false, f, outer_cp_bb), None);
        }
        let (inner_merge_bb, _inner_res) = emit_msvc_catch_unwind_in_state(
            &mut st,
            fid,
            outer_cp_bb,
            None,
            try_fn,
            data,
            catch_fn,
        );
        append_void_inst(
            &mut st,
            fid,
            inner_merge_bb,
            None,
            Opcode::CatchRet,
            &[outer_cp_tok.raw(), outer_caught_bb.raw()],
            0,
        );
        let one = st.materialize_hoisted_const(fid, HoistedConstKey::Int(TypeId::I32, 1));
        append_void_inst(&mut st, fid, outer_caught_bb, None, Opcode::Return, &[one.raw()], 0);

        let wz = st.into_wz_module();
        verify_module(&wz.ir).expect("nested CatchPad catch_unwind IR must verify");

        let f = wz.ir.defined_func(fid).unwrap();
        let catch_switches: Vec<Option<ValueId>> = f
            .aux_eh
            .iter()
            .filter_map(|eh| match *eh {
                EhAux::CatchSwitch { parent_pad, .. } => Some(parent_pad),
                _ => None,
            })
            .collect();
        assert_eq!(catch_switches, vec![None, Some(outer_cp_tok)]);

        let inner_try_funclets: Vec<Option<ValueId>> = f
            .insts
            .iter()
            .filter(|i| {
                i.op == Opcode::Invoke
                    && matches!(f.aux_calls[i.aux as usize].target, CallTarget::Indirect(_))
            })
            .map(|i| f.aux_calls[i.aux as usize].funclet)
            .collect();
        assert_eq!(inner_try_funclets, vec![Some(outer_cp_tok)]);
    }

    #[test]
    fn active_call_funclet_populates_direct_and_indirect_calls_inside_cleanup_and_catch_pads() {
        let (mut st, fid, may_panic_fid, start_bb, (_try_fn, _data, catch_fn)) =
            setup_seh_test_func("intrinsic_calls_in_eh_pads");
        let memcmp_sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Win64,
        );
        let memcmp_fid = st.module.declare_extern_func("memcmp", memcmp_sig);
        let indirect_sig = Signature::new(vec![], vec![], CallingConv::Win64);

        let ok_bb = st.append_block(fid);
        let cleanup_pad_bb = st.append_block(fid);
        let cleanup_body_bb = st.append_block(fid);

        // Root scope returns None regardless of `is_like_msvc`.
        {
            let f = st.module.defined_func(fid).unwrap();
            assert_eq!(active_call_funclet(true, f, start_bb), None);
            assert_eq!(active_call_funclet(false, f, start_bb), None);
        }

        let outer_invoke_aux = {
            let f = st.module.defined_func_mut(fid).unwrap();
            let idx = f.aux_calls.len() as u16;
            f.aux_calls.push(CallData {
                target: CallTarget::Direct(may_panic_fid),
                fixed_arg_count: None,
                funclet: None,
            });
            idx
        };
        append_void_inst(
            &mut st,
            fid,
            start_bb,
            None,
            Opcode::Invoke,
            &[ok_bb.raw(), cleanup_pad_bb.raw()],
            outer_invoke_aux,
        );
        let zero = st.materialize_hoisted_const(fid, HoistedConstKey::Int(TypeId::I32, 0));
        append_void_inst(&mut st, fid, ok_bb, None, Opcode::Return, &[zero.raw()], 0);

        let cleanup_tok = append_val_inst(
            &mut st,
            fid,
            cleanup_pad_bb,
            None,
            Opcode::CleanupPad,
            TypeId::TOKEN,
            &[],
            0,
        );
        append_void_inst(
            &mut st,
            fid,
            cleanup_pad_bb,
            None,
            Opcode::Jump,
            &[cleanup_body_bb.raw()],
            0,
        );

        // Direct call (e.g. `memcmp` / `sin`) + indirect call inside cleanup continuation block.
        let null_ptr = st.materialize_hoisted_const(fid, HoistedConstKey::Zero(TypeId::PTR));
        let len_64 = st.materialize_hoisted_const(fid, HoistedConstKey::Int(TypeId::I64, 64));
        let (direct_aux, indirect_aux) = {
            let f = st.module.defined_func_mut(fid).unwrap();
            assert_eq!(active_call_funclet(false, f, cleanup_body_bb), None);
            for gnu_triple in [
                "x86_64-pc-windows-gnu",
                "x86_64-pc-windows-gnullvm",
                "aarch64-pc-windows-gnullvm",
            ] {
                let gnu_target = wz_target::TargetSpec::parse(gnu_triple).unwrap();
                assert!(!gnu_target.uses_msvc_seh(), "{gnu_triple}");
                assert!(gnu_target.uses_gcc_seh(), "{gnu_triple}");
                assert_eq!(
                    active_call_funclet(gnu_target.uses_msvc_seh(), f, cleanup_body_bb),
                    None,
                    "{gnu_triple} must not attach MSVC SEH funclet tokens"
                );
            }
            let msvc_target = wz_target::TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
            assert!(msvc_target.uses_msvc_seh());
            let tok = active_call_funclet(msvc_target.uses_msvc_seh(), f, cleanup_body_bb);
            assert_eq!(tok, Some(cleanup_tok));
            let d_aux = f.aux_calls.len() as u16;
            f.aux_calls.push(CallData {
                target: CallTarget::Direct(memcmp_fid),
                fixed_arg_count: None,
                funclet: tok,
            });
            let i_aux = f.aux_calls.len() as u16;
            f.aux_calls.push(CallData {
                target: CallTarget::Indirect(indirect_sig),
                fixed_arg_count: None,
                funclet: tok,
            });
            (d_aux, i_aux)
        };
        let _cmp = append_val_inst(
            &mut st,
            fid,
            cleanup_body_bb,
            None,
            Opcode::Call,
            TypeId::I32,
            &[null_ptr.raw(), null_ptr.raw(), len_64.raw()],
            direct_aux,
        );
        append_void_inst(
            &mut st,
            fid,
            cleanup_body_bb,
            None,
            Opcode::IndirectCall,
            &[catch_fn.raw()],
            indirect_aux,
        );
        append_void_inst(
            &mut st,
            fid,
            cleanup_body_bb,
            None,
            Opcode::CleanupRet,
            &[cleanup_tok.raw()],
            0,
        );

        let wz = st.into_wz_module();
        verify_module(&wz.ir).expect("direct & indirect calls inside CleanupPad must verify");
    }
}
