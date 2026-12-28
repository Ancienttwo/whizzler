//! Nested Win64 MSVC `__CxxFrameHandler3` funclet analysis, multi-domain EH state-machine
//! planning, and per-funclet `IPtoStateMap` / `UnwindHelp` helpers.
//!
//! Splits nested SEH support out of `seh.rs` so each source file stays compact and modular.
//!
//! ## Multi-Domain EH Model
//!
//! - **Domain `0` (Root Domain, `owner_cleanup == None`):** owns the parent function and every
//!   `CatchPad` transitively nested inside it (without crossing a `CleanupPad`), sharing
//!   `parent_frame`'s built-in `UnwindHelp` slot (`[rbp + parent_unwind_help_off]`).
//! - **Domains `1..` (Cleanup Sub-Domains, `owner_cleanup == Some(f_idx)`):** whenever a
//!   `CleanupPad` funclet `D` itself contains nested EH (`CleanupPad` or `CatchSwitch`), `D`
//!   receives an isolated 8-byte `UnwindHelp` stack slot in `parent_frame` (initialized to
//!   `-2i64` on entry to `D`, preventing collisions with the enclosing unwind's active
//!   `UnwindHelp`) and a synthetic wrapper `TryBlockMap[0]` (`try_low = 0, try_high = 0,
//!   catch_high = max_state, handler = D.sym, disp_frame = D.disp_frame`). Because `D`'s
//!   `IPtoStateMap` only uses states `>= 1`, `FindHandler` never matches `TryBlockMap[0]`,
//!   while `GetEstablisherFrame` and `FrameUnwindToEmptyState` recover `parent_rbp` and unwind
//!   every nested cleanup/catch inside `D` in exact LIFO order.
//!
//! Zero `unsafe` code.

use super::*;

pub(super) struct PendingHandler {
    pub(super) adjectives: u32,
    pub(super) type_desc: Option<ObjSymbolId>,
    pub(super) catch_obj_slot: Option<u32>,
    pub(super) catch_handler: ObjSymbolId,
    pub(super) funclet_idx: usize,
}

pub(super) struct PendingTryBlock {
    pub(super) try_low: i32,
    pub(super) try_high: i32,
    pub(super) catch_high: i32,
    pub(super) handlers: Vec<PendingHandler>,
}

/// One self-contained MSVC `__CxxFrameHandler3` state-machine domain.
pub(super) struct EhDomainPlan {
    /// `None` for root parent domain (`0`); `Some(f_idx)` for a Cleanup Sub-Domain.
    pub(super) owner_cleanup: Option<usize>,
    /// Dedicated 8-byte parent stack slot holding `UnwindHelp` for a Cleanup Sub-Domain
    /// (`None` for the root domain, which uses `parent_frame`'s built-in `UnwindHelp`).
    pub(super) unwind_help_slot: Option<u32>,
    pub(super) unwind_map: Vec<MsvcUnwindMapEntry>,
    pub(super) try_blocks: Vec<PendingTryBlock>,
    /// Maps each IR `Invoke` block owned by this domain to its MSVC EH state.
    pub(super) invoke_states: FxHashMap<BlockId, i32>,
}

/// Complete multi-domain MSVC `__CxxFrameHandler3` plan across root and all nested funclets.
pub(super) struct EhPlan {
    /// Index `0` is always the root parent domain; `1..` are Cleanup Sub-Domains.
    pub(super) domains: Vec<EhDomainPlan>,
    /// For each funclet `f_idx` requiring an attached `MsvcSehFuncInfo` (every `CatchPad` and
    /// every `CleanupPad` with `has_nested_eh`), stores `Some((domain_idx, base_state))`.
    /// Leaf `CleanupPad`s (`!has_nested_eh`) map to `None`.
    pub(super) funclet_domain: Vec<Option<(usize, i32)>>,
}

/// Collects all reachable funclets (root and arbitrarily nested `CleanupPad`/`CatchPad`)
/// in topological parent-before-child order `(depth, entry_bb.raw())`, keeping root-level
/// funclets first with deterministic `?dtor$N`/`?catch$N` indices.
#[allow(clippy::type_complexity)]
pub(super) fn collect_reachable_funclets(
    mi: &mut ModuleInfo<'_>,
    func: &Function,
    block_color: &[Option<Color>],
    pad_parent: &FxHashMap<ValueId, Color>,
    pad_entry_info: &FxHashMap<ValueId, (BlockId, bool, Option<CatchPadDesc>)>,
    catch_switches: &FxHashMap<BlockId, CatchSwitchInfo>,
) -> (
    Vec<FuncletInfo>,
    FxHashMap<BlockId, usize>,
    FxHashMap<ValueId, usize>,
    FxHashSet<BlockId>,
) {
    struct RawPad {
        depth: usize,
        entry_bb: BlockId,
        pad_val: ValueId,
        is_catch: bool,
        catch_desc: Option<CatchPadDesc>,
        parent_pad: Color,
    }

    let max_depth = pad_parent.len().saturating_add(1);
    let compute_depth = |pad: ValueId| -> usize {
        let mut depth = 1usize;
        let mut cur = pad_parent.get(&pad).copied().flatten();
        while let Some(p) = cur {
            depth += 1;
            if depth > max_depth {
                break;
            }
            cur = pad_parent.get(&p).copied().flatten();
        }
        depth
    };

    let mut raw_pads: Vec<RawPad> = Vec::new();
    for (bb_idx, &col) in block_color.iter().enumerate() {
        let bb = BlockId::from_usize(bb_idx);
        let Some(Some(pad_val)) = col else {
            continue;
        };
        let Some(&(entry_bb, is_catch, catch_desc)) = pad_entry_info.get(&pad_val) else {
            continue;
        };
        if entry_bb != bb {
            continue;
        }
        let parent_pad = pad_parent.get(&pad_val).copied().flatten();
        raw_pads.push(RawPad {
            depth: compute_depth(pad_val),
            entry_bb,
            pad_val,
            is_catch,
            catch_desc,
            parent_pad,
        });
    }

    // Topological order: shallower depth first (root funclets always precede nested funclets),
    // breaking ties deterministically by `entry_bb.raw()`.
    raw_pads.sort_unstable_by_key(|p| (p.depth, p.entry_bb.raw()));

    let mut funclets: Vec<FuncletInfo> = Vec::with_capacity(raw_pads.len());
    let mut funclet_by_entry: FxHashMap<BlockId, usize> = FxHashMap::default();
    let mut funclet_by_pad: FxHashMap<ValueId, usize> = FxHashMap::default();
    let safe_fn_name = func.name.replace('\0', "_");

    for rp in raw_pads {
        let idx = funclets.len();
        let sym = mi.alloc_sym();
        let name = if rp.is_catch {
            format!("?catch${idx}@0@{safe_fn_name}")
        } else {
            format!("?dtor${idx}@0@{safe_fn_name}")
        };
        let enclosing_funclet = rp.parent_pad.and_then(|p| funclet_by_pad.get(&p).copied());
        funclets.push(FuncletInfo {
            pad_val: rp.pad_val,
            entry_bb: rp.entry_bb,
            is_catch: rp.is_catch,
            catch_desc: rp.catch_desc,
            parent_pad: rp.parent_pad,
            enclosing_funclet,
            has_nested_eh: false,
            sym,
            name,
            cleanup_unwind_dest: None,
            catch_ret_targets: Vec::new(),
        });
        funclet_by_entry.insert(rp.entry_bb, idx);
        funclet_by_pad.insert(rp.pad_val, idx);
    }

    // Mark every funclet that encloses at least one reachable nested pad or `CatchSwitch`.
    let mut pads_with_children: FxHashSet<ValueId> = FxHashSet::default();
    for fi in &funclets {
        if let Some(p) = fi.parent_pad {
            pads_with_children.insert(p);
        }
    }
    for (&cs_bb, cs) in catch_switches {
        if block_color.get(cs_bb.index()).copied().flatten().is_some()
            && let Some(p) = cs.parent_pad
        {
            pads_with_children.insert(p);
        }
    }
    for fi in &mut funclets {
        if pads_with_children.contains(&fi.pad_val) {
            fi.has_nested_eh = true;
        }
    }

    // Record `CleanupRet` unwind destinations and `CatchRet` targets for every reachable funclet.
    let mut catch_ret_targets: FxHashSet<BlockId> = FxHashSet::default();
    for (bb_idx, &col) in block_color.iter().enumerate() {
        let Some(Some(pad_val)) = col else {
            continue;
        };
        let Some(&f_idx) = funclet_by_pad.get(&pad_val) else {
            continue;
        };
        let last_id = func.blocks[bb_idx].last_inst;
        if last_id.is_invalid() {
            continue;
        }
        let last = func.insts[last_id.index()];
        let ops = func.inst_raw_operands(&last);
        match last.op {
            Opcode::CleanupRet if last.flags.contains(InstFlags::HAS_UNWIND_DEST) => {
                if let Some(&u_raw) = ops.get(1) {
                    funclets[f_idx].cleanup_unwind_dest = Some(BlockId::new(u_raw));
                }
            }
            Opcode::CatchRet => {
                if let Some(&t_raw) = ops.get(1) {
                    let target = BlockId::new(t_raw);
                    if !funclets[f_idx].catch_ret_targets.contains(&target) {
                        funclets[f_idx].catch_ret_targets.push(target);
                    }
                    catch_ret_targets.insert(target);
                }
            }
            _ => {}
        }
    }

    (funclets, funclet_by_entry, funclet_by_pad, catch_ret_targets)
}

/// Collects direct EH tree nodes (`CatchSwitch`es and `CleanupPad`s with `parent_pad == scope_color`)
/// and returns `(children_by_unwind_parent, is_catch_switch_set)`.
fn collect_scope_eh_tree(
    func: &Function,
    analysis: &SehAnalysis,
    scope_color: Color,
) -> (FxHashMap<Option<BlockId>, Vec<BlockId>>, FxHashSet<BlockId>) {
    let mut eh_nodes: Vec<BlockId> = Vec::new();
    let mut node_set: FxHashSet<BlockId> = FxHashSet::default();
    let mut unwind_parent: FxHashMap<BlockId, Option<BlockId>> = FxHashMap::default();
    let mut is_catch_switch: FxHashSet<BlockId> = FxHashSet::default();

    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        if analysis.block_color[bb_idx].is_none() {
            continue;
        }
        if let Some(cs) = analysis.catch_switches.get(&bb)
            && cs.parent_pad == scope_color
        {
            eh_nodes.push(bb);
            node_set.insert(bb);
            unwind_parent.insert(bb, cs.unwind_dest);
            is_catch_switch.insert(bb);
        } else if let Some(&f_idx) = analysis.funclet_by_entry.get(&bb) {
            let fi = &analysis.funclets[f_idx];
            if !fi.is_catch && fi.parent_pad == scope_color {
                eh_nodes.push(bb);
                node_set.insert(bb);
                unwind_parent.insert(bb, fi.cleanup_unwind_dest);
            }
        }
    }

    let mut children: FxHashMap<Option<BlockId>, Vec<BlockId>> = FxHashMap::default();
    for &node in &eh_nodes {
        let raw_p = unwind_parent.get(&node).copied().flatten();
        let p = raw_p.filter(|u| node_set.contains(u));
        children.entry(p).or_default().push(node);
    }
    (children, is_catch_switch)
}

/// Builds the complete multi-domain MSVC `__CxxFrameHandler3` state plan across the root
/// parent function, all nested `CatchPad`s, and all Cleanup Sub-Domains.
pub(super) fn build_eh_plan(
    mi: &ModuleInfo<'_>,
    func: &Function,
    analysis: &SehAnalysis,
) -> Result<EhPlan, CodegenError> {
    let mut domains: Vec<EhDomainPlan> = Vec::new();
    let mut funclet_domain: Vec<Option<(usize, i32)>> = vec![None; analysis.funclets.len()];

    struct DomainBuildCtx<'a, 'm> {
        mi: &'a ModuleInfo<'m>,
        func: &'a Function,
        analysis: &'a SehAnalysis,
        domain_idx: usize,
        unwind_map: Vec<MsvcUnwindMapEntry>,
        try_blocks: Vec<PendingTryBlock>,
        block_state: FxHashMap<BlockId, i32>,
    }

    impl DomainBuildCtx<'_, '_> {
        fn assign_scope(
            &mut self,
            scope_color: Color,
            base_state: i32,
            funclet_domain: &mut [Option<(usize, i32)>],
        ) -> Result<(), CodegenError> {
            let (children, is_catch_switch) =
                collect_scope_eh_tree(self.func, self.analysis, scope_color);
            if let Some(roots) = children.get(&None) {
                for &root in roots {
                    self.assign_node(
                        root,
                        base_state,
                        &children,
                        &is_catch_switch,
                        funclet_domain,
                    )?;
                }
            }
            Ok(())
        }

        fn assign_node(
            &mut self,
            node: BlockId,
            parent_state: i32,
            children: &FxHashMap<Option<BlockId>, Vec<BlockId>>,
            is_catch_switch: &FxHashSet<BlockId>,
            funclet_domain: &mut [Option<(usize, i32)>],
        ) -> Result<(), CodegenError> {
            if is_catch_switch.contains(&node) {
                let try_low = self.unwind_map.len() as i32;
                self.unwind_map.push(MsvcUnwindMapEntry {
                    to_state: parent_state,
                    action: None,
                });
                self.block_state.insert(node, try_low);

                // 1. Recurse into try-body children first so inner-in-try `TryBlock`s precede outer.
                if let Some(kids) = children.get(&Some(node)) {
                    for &child in kids {
                        self.assign_node(
                            child,
                            try_low,
                            children,
                            is_catch_switch,
                            funclet_domain,
                        )?;
                    }
                }

                let try_high = self.unwind_map.len() as i32 - 1;
                let catch_base = self.unwind_map.len() as i32;
                // Catch base state unwinds to `parent_state` (skipping already-unwound try states).
                self.unwind_map.push(MsvcUnwindMapEntry {
                    to_state: parent_state,
                    action: None,
                });

                let cs = &self.analysis.catch_switches[&node];
                let mut handlers = Vec::with_capacity(cs.handlers.len());
                let mut handler_f_indices = Vec::with_capacity(cs.handlers.len());
                for &hbb in &cs.handlers {
                    let &f_idx = self.analysis.funclet_by_entry.get(&hbb).ok_or_else(|| {
                        CodegenError::new(format!(
                            "wz-x86_64: CatchSwitch handler {hbb} has no outlined CatchPad funclet"
                        ))
                    })?;
                    let fi = &self.analysis.funclets[f_idx];
                    let desc = fi.catch_desc.unwrap_or(CatchPadDesc {
                        type_desc: None,
                        adjectives: 0x40,
                        catch_obj_slot: None,
                    });
                    let type_desc = match desc.type_desc {
                        Some(did) => {
                            let (sym, _) = self.mi.data_sym(did)?;
                            Some(ObjSymbolId(sym.0))
                        }
                        None => None,
                    };
                    funclet_domain[f_idx] = Some((self.domain_idx, catch_base));
                    handler_f_indices.push(f_idx);
                    handlers.push(PendingHandler {
                        adjectives: desc.adjectives,
                        type_desc,
                        catch_obj_slot: desc.catch_obj_slot,
                        catch_handler: ObjSymbolId(fi.sym.0),
                        funclet_idx: f_idx,
                    });
                }

                // 2. Push this `TryBlock` BEFORE recursing into catch handlers so any inner-in-catch
                //    `TryBlock`s appear AFTER this entry (required by `__CxxFrameHandler3` reverse
                //    `CatchTryBlock` / `GetEstablisherFrame` scan and `GetRangeOfTrysToCheck`).
                let tb_idx = self.try_blocks.len();
                self.try_blocks.push(PendingTryBlock {
                    try_low,
                    try_high,
                    catch_high: catch_base,
                    handlers,
                });

                // 3. Assign states for any nested cleanups or nested try/catches inside each handler.
                for h_f_idx in handler_f_indices {
                    let h_pad = self.analysis.funclets[h_f_idx].pad_val;
                    self.assign_scope(Some(h_pad), catch_base, funclet_domain)?;
                }

                // 4. Extend `catch_high` across all states allocated inside the catch handlers.
                self.try_blocks[tb_idx].catch_high = self.unwind_map.len() as i32 - 1;
            } else {
                let state = self.unwind_map.len() as i32;
                let &f_idx = self.analysis.funclet_by_entry.get(&node).ok_or_else(|| {
                    CodegenError::new(format!(
                        "wz-x86_64: CleanupPad block {node} missing outlined funclet"
                    ))
                })?;
                let action_sym = ObjSymbolId(self.analysis.funclets[f_idx].sym.0);
                self.unwind_map.push(MsvcUnwindMapEntry {
                    to_state: parent_state,
                    action: Some(action_sym),
                });
                self.block_state.insert(node, state);

                if let Some(kids) = children.get(&Some(node)) {
                    for &child in kids {
                        self.assign_node(
                            child,
                            state,
                            children,
                            is_catch_switch,
                            funclet_domain,
                        )?;
                    }
                }
            }
            Ok(())
        }

        fn collect_invoke_states(
            &self,
            funclet_domain: &[Option<(usize, i32)>],
        ) -> FxHashMap<BlockId, i32> {
            let mut invoke_states: FxHashMap<BlockId, i32> = FxHashMap::default();
            for bb_idx in 0..self.func.blocks.len() {
                let Some(color) = self.analysis.block_color[bb_idx] else {
                    continue;
                };
                let default_state = match color {
                    None if self.domain_idx == 0 => -1,
                    None => continue,
                    Some(pad_val) => {
                        let Some(&f_idx) = self.analysis.funclet_by_pad.get(&pad_val) else {
                            continue;
                        };
                        match funclet_domain[f_idx] {
                            Some((d_idx, base)) if d_idx == self.domain_idx => base,
                            _ => continue,
                        }
                    }
                };
                let bb = BlockId::from_usize(bb_idx);
                let last_id = self.func.blocks[bb_idx].last_inst;
                if last_id.is_invalid() {
                    continue;
                }
                let last = self.func.insts[last_id.index()];
                if last.op == Opcode::Invoke {
                    let ops = self.func.inst_raw_operands(&last);
                    if let Some(&u_raw) = ops.get(1) {
                        let unwind_bb = BlockId::new(u_raw);
                        let state = self
                            .block_state
                            .get(&unwind_bb)
                            .copied()
                            .unwrap_or(default_state);
                        invoke_states.insert(bb, state);
                    }
                }
            }
            invoke_states
        }
    }

    // 1. Build Domain 0 (root parent function + transitively nested CatchPads).
    {
        let mut ctx = DomainBuildCtx {
            mi,
            func,
            analysis,
            domain_idx: 0,
            unwind_map: Vec::new(),
            try_blocks: Vec::new(),
            block_state: FxHashMap::default(),
        };
        ctx.assign_scope(None, -1, &mut funclet_domain)?;
        let invoke_states = ctx.collect_invoke_states(&funclet_domain);
        domains.push(EhDomainPlan {
            owner_cleanup: None,
            unwind_help_slot: None,
            unwind_map: ctx.unwind_map,
            try_blocks: ctx.try_blocks,
            invoke_states,
        });
    }

    // 2. Build one isolated Cleanup Sub-Domain for each `CleanupPad` that encloses nested EH.
    for (f_idx, fi) in analysis.funclets.iter().enumerate() {
        if fi.is_catch || !fi.has_nested_eh {
            continue;
        }
        let d_idx = domains.len();
        funclet_domain[f_idx] = Some((d_idx, 1));

        // State 0: sentinel never placed in `IPtoStateMap`; State 1: cleanup funclet base state.
        let unwind_map = vec![
            MsvcUnwindMapEntry {
                to_state: -1,
                action: None,
            },
            MsvcUnwindMapEntry {
                to_state: -1,
                action: None,
            },
        ];
        // Synthetic wrapper `TryBlockMap[0]` lets `GetEstablisherFrame` recover `parent_rbp`
        // via `[dtor_rsp + dtor_disp_frame]` and scopes `FrameUnwindToEmptyState` to `target = 0`.
        let try_blocks = vec![PendingTryBlock {
            try_low: 0,
            try_high: 0,
            catch_high: 1,
            handlers: vec![PendingHandler {
                adjectives: 0x40,
                type_desc: None,
                catch_obj_slot: None,
                catch_handler: ObjSymbolId(fi.sym.0),
                funclet_idx: f_idx,
            }],
        }];

        let mut ctx = DomainBuildCtx {
            mi,
            func,
            analysis,
            domain_idx: d_idx,
            unwind_map,
            try_blocks,
            block_state: FxHashMap::default(),
        };
        ctx.assign_scope(Some(fi.pad_val), 1, &mut funclet_domain)?;
        ctx.try_blocks[0].catch_high = ctx.unwind_map.len() as i32 - 1;
        let invoke_states = ctx.collect_invoke_states(&funclet_domain);
        domains.push(EhDomainPlan {
            owner_cleanup: Some(f_idx),
            unwind_help_slot: None,
            unwind_map: ctx.unwind_map,
            try_blocks: ctx.try_blocks,
            invoke_states,
        });
    }

    Ok(EhPlan {
        domains,
        funclet_domain,
    })
}

/// Allocates one isolated 8-byte parent stack slot (`UnwindHelp`) for each Cleanup Sub-Domain
/// and inserts `[rbp + slot_off] = -2i64` at the start of that cleanup funclet's entry block.
pub(super) fn insert_cleanup_subdomain_unwind_help_inits(
    func: &mut Function,
    analysis: &SehAnalysis,
    eh_plan: &mut EhPlan,
) {
    for domain in &mut eh_plan.domains {
        let Some(f_idx) = domain.owner_cleanup else {
            continue;
        };
        let slot = func.slots.len() as u32;
        func.slots.push(StackSlot::new(8, 8));
        domain.unwind_help_slot = Some(slot);

        let entry_bb = analysis.funclets[f_idx].entry_bb;
        let insert_pt = first_body_inst_of(func, entry_bb);

        let ptr_iid = InstId::from_usize(func.insts.len());
        let ptr_val = func.alloc_value(ptr_iid.raw(), TypeId::PTR, ValueFlags::NON_NULL);
        let (p_start, p_len) = func.push_operands(&[slot]);
        func.insert_inst_before(
            insert_pt,
            Inst {
                op: Opcode::AddrOfSlot,
                flags: InstFlags::NONE,
                result: ptr_val,
                ops_start: p_start,
                ops_len: p_len,
                aux: 0,
            },
        );

        let const_idx = func.aux_consts.len() as u32;
        // `-2i64` in two's complement (`UNWINDSTATE = -2, UNWINDTRYBLOCK = -1`).
        func.aux_consts
            .push(wz_ir::ConstData::Int(0xFFFF_FFFF_FFFF_FFFE_u128));
        let neg2_iid = InstId::from_usize(func.insts.len());
        let neg2_val = func.alloc_value(neg2_iid.raw(), TypeId::I64, ValueFlags::NONE);
        func.insert_inst_before(
            insert_pt,
            Inst {
                op: Opcode::ConstInt,
                flags: InstFlags::NONE,
                result: neg2_val,
                ops_start: const_idx,
                ops_len: 0,
                aux: 0,
            },
        );

        let (s_start, s_len) = func.push_operands(&[ptr_val.raw(), neg2_val.raw(), 8]);
        func.insert_inst_before(
            insert_pt,
            Inst {
                op: Opcode::Store,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: s_start,
                ops_len: s_len,
                aux: 0,
            },
        );
    }
}

/// Populates `vcode.seh_invoke_states` for a lowered funclet by matching lowered call/invoke
/// machine instructions back to their originating IR `Opcode::Invoke` blocks via `minst.ir_inst`.
pub(super) fn populate_funclet_invoke_states(
    func: &Function,
    vcode: &mut crate::vcode::VCode,
    invoke_states: &FxHashMap<BlockId, i32>,
) {
    if invoke_states.is_empty() {
        return;
    }
    for (idx, minst) in vcode.insts.iter().enumerate() {
        if !matches!(
            minst.kind,
            crate::vcode::MKind::CallDirect { .. }
                | crate::vcode::MKind::CallIndirect { .. }
                | crate::vcode::MKind::InvokeDirect { .. }
                | crate::vcode::MKind::InvokeIndirect { .. }
        ) {
            continue;
        }
        let Some(ir_raw) = minst.ir_inst else {
            continue;
        };
        let iid = InstId::new(ir_raw);
        if func
            .insts
            .get(iid.index())
            .is_none_or(|i| i.op != Opcode::Invoke)
        {
            continue;
        }
        let bb = func.inst_links[iid.index()].block;
        if let Some(&state) = invoke_states.get(&bb) {
            vcode
                .seh_invoke_states
                .push((wz_regalloc::Inst(idx as u32), state));
        }
    }
}

/// Finalizes one domain's `PendingTryBlock` descriptors into concrete PE/COFF
/// `MsvcTryBlockMapEntry` records once all funclet `disp_frame` offsets and parent slot offsets
/// are known.
pub(super) fn finalize_domain_try_blocks(
    pending: &[PendingTryBlock],
    parent_frame: &FrameLayout,
    funclet_disp_frames: &FxHashMap<usize, u32>,
) -> Result<Vec<MsvcTryBlockMapEntry>, CodegenError> {
    pending
        .iter()
        .map(|tb| {
            let handlers = tb
                .handlers
                .iter()
                .map(|h| {
                    let disp_frame = funclet_disp_frames.get(&h.funclet_idx).copied().unwrap_or(0);
                    let catch_obj_disp = match h.catch_obj_slot {
                        Some(slot) => parent_frame
                            .ir_slot_offsets
                            .get(slot as usize)
                            .copied()
                            .ok_or_else(|| {
                                CodegenError::new(format!(
                                    "wz-x86_64: CatchPad catch object slot {slot} out of bounds"
                                ))
                            })?,
                        None => 0,
                    };
                    Ok(MsvcHandlerType {
                        adjectives: h.adjectives,
                        type_desc: h.type_desc,
                        catch_obj_disp,
                        catch_handler: h.catch_handler,
                        disp_frame,
                    })
                })
                .collect::<Result<Vec<_>, CodegenError>>()?;
            Ok(MsvcTryBlockMapEntry {
                try_low: tb.try_low,
                try_high: tb.try_high,
                catch_high: tb.catch_high,
                handlers,
            })
        })
        .collect()
}

/// Builds a sorted, coalesced MSVC `IPtoStateMap` from resolved `(start_off, end_off, state)`
/// invoke call-site spans, defaulting all non-invoke PCs to `base_state` (`-1` for the parent
/// function, `catch_base` for a `CatchPad`, `1` for a Cleanup Sub-Domain).
pub(super) fn build_ip_to_state_map_with_base(
    invoke_spans: &[(u32, u32, i32)],
    base_state: i32,
) -> Vec<MsvcIpToStateEntry> {
    // Shift each invoke span's start by +1 byte so a non-invoke `call` immediately preceding
    // this invoke (whose return address equals `s`) is strictly excluded from `[s + 1, e)` under
    // `__CxxFrameHandler3::StateFromIp`. Every x86-64 `call` is >= 2 bytes and followed by a
    // 1-byte NOP before `e`, so both `call_end - 1` and `call_end` stay strictly inside `[s + 1, e)`.
    let mut spans: Vec<(u32, u32, i32)> = invoke_spans
        .iter()
        .copied()
        .filter_map(|(s, e, st)| {
            let shifted_start = s.saturating_add(1);
            (e > shifted_start && st >= 0 && st != base_state).then_some((shifted_start, e, st))
        })
        .collect();
    spans.sort_unstable_by_key(|&(s, e, _)| (s, e));

    let mut out = vec![MsvcIpToStateEntry {
        ip_offset: 0,
        state: base_state,
    }];

    for (start_off, end_off, state) in spans {
        if let Some(last) = out.last_mut() {
            if last.ip_offset == start_off {
                last.state = state;
                if out.len() >= 2 && out[out.len() - 2].state == state {
                    out.pop();
                }
            } else if last.state != state {
                out.push(MsvcIpToStateEntry {
                    ip_offset: start_off,
                    state,
                });
            }
        }
        out.push(MsvcIpToStateEntry {
            ip_offset: end_off,
            state: base_state,
        });
    }
    out
}

/// Collects all distinct `CatchRet` target blocks with color `scope_color` reachable by
/// unwinding into `unwind_bb`.
pub(super) fn collect_catchret_targets_for_unwind(
    unwind_bb: BlockId,
    scope_color: Color,
    analysis: &SehAnalysis,
) -> Vec<BlockId> {
    let mut out = Vec::new();
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut cur = Some(unwind_bb);
    while let Some(bb) = cur {
        if !visited.insert(bb) {
            break;
        }
        if let Some(cs) = analysis.catch_switches.get(&bb) {
            if cs.parent_pad != scope_color {
                break;
            }
            for &hbb in &cs.handlers {
                if let Some(&f_idx) = analysis.funclet_by_entry.get(&hbb) {
                    for &t in &analysis.funclets[f_idx].catch_ret_targets {
                        if analysis.block_color.get(t.index()).copied().flatten()
                            == Some(scope_color)
                            && !out.contains(&t)
                        {
                            out.push(t);
                        }
                    }
                }
            }
            cur = cs.unwind_dest;
        } else if let Some(&f_idx) = analysis.funclet_by_entry.get(&bb) {
            if analysis.funclets[f_idx].parent_pad != scope_color {
                break;
            }
            cur = analysis.funclets[f_idx].cleanup_unwind_dest;
        } else {
            break;
        }
    }
    out
}

/// Computes subgraph CFG successors for any single scope (`scope_color == None` for root parent,
/// or `Some(pad_val)` for any outlined funclet), routing `Invoke` to `[normal_bb, catchret_targets...]`
/// within that same scope.
pub(super) fn compute_scope_succs(
    func: &Function,
    analysis: &SehAnalysis,
    scope_color: Color,
) -> FxHashMap<BlockId, Vec<BlockId>> {
    let mut map: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
    for bb_idx in 0..func.blocks.len() {
        if analysis.block_color[bb_idx] != Some(scope_color) {
            continue;
        }
        let bb = BlockId::from_usize(bb_idx);
        if analysis.catch_switches.contains_key(&bb) {
            continue;
        }
        let last_id = func.blocks[bb_idx].last_inst;
        if last_id.is_invalid() {
            continue;
        }
        let last = func.insts[last_id.index()];
        let succs = match last.op {
            Opcode::CleanupRet | Opcode::CatchRet => Vec::new(),
            Opcode::Invoke => {
                let ops = func.inst_raw_operands(&last);
                let normal_bb = BlockId::new(ops[0]);
                let unwind_bb = BlockId::new(ops[1]);
                let mut v = vec![normal_bb];
                for t in collect_catchret_targets_for_unwind(unwind_bb, scope_color, analysis) {
                    if !v.contains(&t) {
                        v.push(t);
                    }
                }
                v
            }
            _ => ir_succs(func, bb)
                .unwrap_or_default()
                .into_iter()
                .filter(|t| analysis.block_color[t.index()] == Some(scope_color))
                .collect(),
        };
        map.insert(bb, succs);
    }
    map
}
