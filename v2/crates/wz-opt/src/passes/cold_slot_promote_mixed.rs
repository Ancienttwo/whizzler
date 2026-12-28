//! Mixed-width cold-call stack-slot promotion for [`HeapOptPass`](super::heap_opt::HeapOptPass)
//! and [`ColdSlotPromotePass`](super::heap_opt::ColdSlotPromotePass).
//!
//! Generalizes qword-only cold-call slot promotion to structs and enums containing
//! non-overlapping scalar fields of arbitrary widths (`I8`, `I16`, `I32`, `I64`, `PTR`,
//! `F32`, `F64`), such as `serde_json`'s `SeqAccess { de: PTR@0, first: I8@8 }`,
//! `MapAccess { de: PTR@0, first: I8@8 }`, and `Result<bool, Error> { tag: I8@0,
//! val: I8@1, err: PTR@8 }` after `HotFastPathSplitPass` outlines cold error blocks
//! taking `&mut slot` pointers.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, Function, InstFlags, InstId, Linkage, Module, Opcode, SlotId, StackSlot,
    TypeId, ValueId,
};

use super::heap_opt::{
    HeapOptSummary, append_binop, append_const_int, append_jump, append_load, append_slot_addr,
    append_store, call_arg_slice, check_buffer_only_drop_glue, check_callee_does_not_capture_param,
    check_cold_or_no_inline, check_vecdeque_grow, collect_live_insts, find_landingpad_inst,
    insert_binop_before, insert_const_int_before, insert_const_zero_before, insert_load_before,
    insert_slot_addr_before, insert_store_before, inst_uses_any,
};
use super::util::{const_int_of, for_each_inst_value_use, rename_phi_pred, unlink_inst_clean};

const MAX_MIXED_FIELDS: usize = 12;
const MAX_MIXED_SLOT_SIZE: u32 = 96;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FieldSpec {
    off: u64,
    ty: TypeId,
    bytes: u32,
}

#[inline]
fn scalar_field_bytes(ty: TypeId, ptr_bytes: u32) -> Option<u32> {
    match ty {
        TypeId::I8 => Some(1),
        TypeId::I16 => Some(2),
        TypeId::I32 | TypeId::F32 => Some(4),
        TypeId::I64 | TypeId::F64 => Some(8),
        TypeId::PTR => Some(ptr_bytes),
        _ => None,
    }
}

#[inline]
fn effective_field_align(slot_align: u32, off: u64, field_bytes: u32) -> u32 {
    let mut a = slot_align.max(1).min(field_bytes.max(1));
    while a > 1 && !off.is_multiple_of(u64::from(a)) {
        a /= 2;
    }
    a.max(1)
}

/// Attempts to promote stack slots (`2..=96` bytes) whose only escaping uses are
/// non-capturing cold/outlined/no-inline calls and whose direct accesses are
/// non-overlapping fixed-offset scalar `Load`/`Store` ops (including `I8`/`I16`/`I32`).
pub(crate) fn promote_mixed_cold_call_slots(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    defer_inlinable_vecdeque: bool,
) -> bool {
    let initial_slots = func.slots.len();
    if initial_slots == 0 || func.aux_calls.is_empty() {
        return false;
    }
    let ptr_bytes = module.target.pointer_bytes() as u32;

    let has_cold_bb = func.blocks.iter().any(|b| b.cold);
    let has_cold_or_drop_callee = has_cold_bb
        || func.aux_calls.iter().any(|cd| {
            matches!(
                cd.target,
                CallTarget::Direct(cid)
                    if check_buffer_only_drop_glue(module, summary, cid)
                        || check_cold_or_no_inline(module, summary, cid)
            )
        });
    if !has_cold_or_drop_callee {
        return false;
    }

    let is_eligible_slot = |s_idx: usize| -> bool {
        func.slots
            .get(s_idx)
            .is_some_and(|sl| !sl.scalable && sl.size >= 2 && sl.size <= MAX_MIXED_SLOT_SIZE)
    };
    let mut has_live_eligible_addr = false;
    let mut non_cold_mem_ops = 0u32;
    'prescan: for bi in 0..func.blocks.len() {
        let is_cold_bb = func.blocks[bi].cold;
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = &func.insts[iid.index()];
            match inst.op {
                Opcode::AddrOfSlot
                    if !has_live_eligible_addr
                        && inst.result.is_valid()
                        && func
                            .inst_raw_operands(inst)
                            .first()
                            .is_some_and(|&raw| is_eligible_slot(SlotId::new(raw).index())) =>
                {
                    has_live_eligible_addr = true;
                }
                Opcode::Load | Opcode::Store if !is_cold_bb && non_cold_mem_ops < 2 => {
                    non_cold_mem_ops += 1;
                }
                _ => {}
            }
            if has_live_eligible_addr && non_cold_mem_ops >= 2 {
                break 'prescan;
            }
        }
    }
    if !has_live_eligible_addr || non_cold_mem_ops < 2 {
        return false;
    }

    let num_vals = func.values.len();
    let mut val_slot: Vec<u32> = vec![u32::MAX; num_vals];
    let mut val_zero: Vec<bool> = vec![false; num_vals];
    let mut ptr_prop_insts: Vec<InstId> = Vec::new();
    let mut any_addr = false;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::AddrOfSlot
                    if inst.result.is_valid() && inst.result.index() < num_vals =>
                {
                    if let Some(&slot_raw) = func.inst_raw_operands(&inst).first() {
                        let s_idx = SlotId::new(slot_raw).index();
                        if s_idx < initial_slots && is_eligible_slot(s_idx) {
                            val_slot[inst.result.index()] = s_idx as u32;
                            val_zero[inst.result.index()] = true;
                            any_addr = true;
                        }
                    }
                }
                Opcode::PtrOffset | Opcode::Bitcast
                    if inst.result.is_valid() && inst.result.index() < num_vals =>
                {
                    ptr_prop_insts.push(iid);
                }
                _ => {}
            }
        }
    }
    if !any_addr {
        return false;
    }

    let mut progress = true;
    let mut rounds = 0u32;
    while progress && rounds < 8 {
        progress = false;
        rounds += 1;
        for &iid in &ptr_prop_insts {
            let inst = func.insts[iid.index()];
            let dst = inst.result.index();
            if val_slot[dst] != u32::MAX {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset if ops.len() >= 2 => {
                    let base = ValueId::new(ops[0]).index();
                    if base < num_vals && val_slot[base] != u32::MAX {
                        val_slot[dst] = val_slot[base];
                        val_zero[dst] = val_zero[base]
                            && const_int_of(func, ValueId::new(ops[1]))
                                .is_some_and(|(d, _)| d == 0);
                        progress = true;
                    }
                }
                Opcode::Bitcast if !ops.is_empty() => {
                    let src = ValueId::new(ops[0]).index();
                    if src < num_vals && val_slot[src] != u32::MAX {
                        val_slot[dst] = val_slot[src];
                        val_zero[dst] = val_zero[src];
                        progress = true;
                    }
                }
                _ => {}
            }
        }
    }

    // Single O(I) classification sweep disqualifying any slot that escapes to a hot/capturing
    // call, non-zero-offset call, escaping store, or unsupported instruction before entering
    // per-slot promotion.
    let mut disqualified = vec![false; initial_slots];
    let mut hot_accesses = vec![0u32; initial_slots];
    let mut cold_call_sites = vec![0u32; initial_slots];
    let mut all_cold_bb_or_callee = vec![true; initial_slots];
    let mut has_phi_or_select = vec![false; initial_slots];
    for bi in 0..func.blocks.len() {
        let is_cold_bb = func.blocks[bi].cold;
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Load if !ops.is_empty() => {
                    let p = ValueId::new(ops[0]).index();
                    if p < num_vals && val_slot[p] != u32::MAX {
                        let s_idx = val_slot[p] as usize;
                        if inst.flags.contains(InstFlags::VOLATILE) {
                            disqualified[s_idx] = true;
                        } else if !is_cold_bb {
                            hot_accesses[s_idx] = hot_accesses[s_idx].saturating_add(1);
                        }
                    }
                }
                Opcode::Store if ops.len() >= 2 => {
                    let val = ValueId::new(ops[1]).index();
                    if val < num_vals && val_slot[val] != u32::MAX {
                        disqualified[val_slot[val] as usize] = true;
                    }
                    let dst = ValueId::new(ops[0]).index();
                    if dst < num_vals && val_slot[dst] != u32::MAX {
                        let s_idx = val_slot[dst] as usize;
                        if inst.flags.contains(InstFlags::VOLATILE) {
                            disqualified[s_idx] = true;
                        } else if !is_cold_bb {
                            hot_accesses[s_idx] = hot_accesses[s_idx].saturating_add(1);
                        }
                    }
                }
                Opcode::Call | Opcode::Invoke => {
                    let args = call_arg_slice(func, &inst);
                    let direct_callee = func
                        .aux_calls
                        .get(inst.aux as usize)
                        .and_then(|cd| match cd.target {
                            CallTarget::Direct(cid) => Some(cid),
                            _ => None,
                        });
                    for &a in args {
                        let ai = ValueId::new(a).index();
                        if ai < num_vals && val_slot[ai] != u32::MAX {
                            let s_idx = val_slot[ai] as usize;
                            if disqualified[s_idx] {
                                continue;
                            }
                            if !val_zero[ai] {
                                disqualified[s_idx] = true;
                                continue;
                            }
                            let Some(cid) = direct_callee else {
                                disqualified[s_idx] = true;
                                continue;
                            };
                            let is_cold_site = is_cold_bb
                                || check_buffer_only_drop_glue(module, summary, cid)
                                || check_cold_or_no_inline(module, summary, cid);
                            if !is_cold_site {
                                disqualified[s_idx] = true;
                                continue;
                            }
                            cold_call_sites[s_idx] = cold_call_sites[s_idx].saturating_add(1);
                            let callee_is_cold =
                                module.defined_func(cid).is_some_and(|c| c.meta.cold);
                            if !(is_cold_bb || callee_is_cold) {
                                all_cold_bb_or_callee[s_idx] = false;
                            }
                        }
                    }
                }
                Opcode::Phi | Opcode::Select => {
                    for_each_inst_value_use(func, &inst, |u| {
                        let ui = u.index();
                        if ui < num_vals && val_slot[ui] != u32::MAX {
                            has_phi_or_select[val_slot[ui] as usize] = true;
                        }
                    });
                }
                Opcode::AddrOfSlot
                | Opcode::PtrOffset
                | Opcode::Bitcast
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
                | Opcode::Memset
                | Opcode::Memcpy => {}
                _ => {
                    for_each_inst_value_use(func, &inst, |u| {
                        let ui = u.index();
                        if ui < num_vals && val_slot[ui] != u32::MAX {
                            disqualified[val_slot[ui] as usize] = true;
                        }
                    });
                }
            }
        }
    }

    let mut candidate_slots: Vec<usize> = Vec::new();
    for s_idx in 0..initial_slots {
        if disqualified[s_idx] {
            continue;
        }
        if !has_phi_or_select[s_idx] {
            if cold_call_sites[s_idx] == 0 {
                continue;
            }
            let threshold_ok = if all_cold_bb_or_callee[s_idx] {
                hot_accesses[s_idx] >= 2
            } else {
                hot_accesses[s_idx] >= 4 && hot_accesses[s_idx] >= 2 * cold_call_sites[s_idx]
            };
            if !threshold_ok {
                continue;
            }
        }
        candidate_slots.push(s_idx);
    }
    if candidate_slots.is_empty() {
        return false;
    }

    let mut changed = false;
    let mut live_insts: Option<Vec<InstId>> = None;
    for s_idx in candidate_slots {
        let slot = SlotId::from_usize(s_idx);
        let live = live_insts.get_or_insert_with(|| collect_live_insts(func));
        if try_promote_mixed_cold_call_slot(
            func,
            module,
            summary,
            slot,
            ptr_bytes,
            defer_inlinable_vecdeque,
            live,
        ) {
            func.recompute_cfg();
            live_insts = None;
            changed = true;
        }
    }
    changed
}

fn try_promote_mixed_cold_call_slot(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    slot: SlotId,
    ptr_bytes: u32,
    defer_inlinable_vecdeque: bool,
    live_insts: &[InstId],
) -> bool {
    let sl = &func.slots[slot.index()];
    if sl.size < 2 || sl.size > MAX_MIXED_SLOT_SIZE {
        return false;
    }
    let slot_size = sl.size;
    let slot_align = sl.align.max(1);

    // 1. Collect all SSA pointers derived from `slot` with exact constant byte offsets.
    let mut ptr_offsets: FxHashMap<ValueId, u64> = FxHashMap::default();
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot
            && inst.result.is_valid()
            && func.inst_raw_operands(&inst).first().copied() == Some(slot.raw())
        {
            ptr_offsets.insert(inst.result, 0);
        }
    }
    if ptr_offsets.is_empty() {
        return false;
    }

    let mut progress = true;
    while progress {
        progress = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() || ptr_offsets.contains_key(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset if ops.len() >= 2 => {
                    if let Some(&base_off) = ptr_offsets.get(&ValueId::new(ops[0])) {
                        let Some((delta, _)) = const_int_of(func, ValueId::new(ops[1])) else {
                            return false;
                        };
                        if delta > u128::from(slot_size)
                            || base_off.saturating_add(delta as u64) > u64::from(slot_size)
                        {
                            return false;
                        }
                        ptr_offsets.insert(inst.result, base_off + delta as u64);
                        progress = true;
                    }
                }
                Opcode::Bitcast if !ops.is_empty() => {
                    if let Some(&base_off) = ptr_offsets.get(&ValueId::new(ops[0])) {
                        if func.value_type(inst.result) != Some(TypeId::PTR) {
                            return false;
                        }
                        ptr_offsets.insert(inst.result, base_off);
                        progress = true;
                    }
                }
                Opcode::Phi => {
                    let incomings = func.phi_incomings(&inst);
                    if !incomings.is_empty() {
                        let mut uniform_off: Option<u64> = None;
                        let mut all_same = true;
                        for &(_, v) in &incomings {
                            if v == inst.result {
                                continue;
                            }
                            if let Some(&off) = ptr_offsets.get(&v) {
                                if let Some(prev) = uniform_off {
                                    if prev != off {
                                        all_same = false;
                                        break;
                                    }
                                } else {
                                    uniform_off = Some(off);
                                }
                            } else {
                                all_same = false;
                                break;
                            }
                        }
                        if all_same
                            && let Some(off) = uniform_off
                        {
                            ptr_offsets.insert(inst.result, off);
                            progress = true;
                        }
                    }
                }
                Opcode::Select if ops.len() >= 3 => {
                    if let (Some(&t_off), Some(&f_off)) = (
                        ptr_offsets.get(&ValueId::new(ops[1])),
                        ptr_offsets.get(&ValueId::new(ops[2])),
                    ) && t_off == f_off
                    {
                        ptr_offsets.insert(inst.result, t_off);
                        progress = true;
                    }
                }
                _ => {}
            }
        }
    }

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if matches!(inst.op, Opcode::Phi | Opcode::Select)
            && inst_uses_any(func, &inst, |u| ptr_offsets.contains_key(&u))
            && (!inst.result.is_valid() || !ptr_offsets.contains_key(&inst.result))
        {
            return false;
        }
    }

    // 2. Classify every instruction that uses any `ptr_offsets` value.
    let mut fields: Vec<FieldSpec> = Vec::new();
    let mut direct_loads: Vec<(InstId, usize)> = Vec::new();
    let mut direct_stores: Vec<(InstId, usize)> = Vec::new();
    let mut zero_memsets: Vec<InstId> = Vec::new();
    let mut copy_ins: Vec<(InstId, ValueId, u32)> = Vec::new();
    let mut cold_calls: Vec<(InstId, bool)> = Vec::new();
    let mut all_calls_in_cold_blocks = true;
    let mut hot_accesses: usize = 0;

    let find_or_add_field = |fields: &mut Vec<FieldSpec>, off: u64, ty: TypeId| -> Option<usize> {
        let bytes = scalar_field_bytes(ty, ptr_bytes)?;
        if off.checked_add(u64::from(bytes))? > u64::from(slot_size) {
            return None;
        }
        for (idx, f) in fields.iter().enumerate() {
            if f.off == off {
                return (f.ty == ty).then_some(idx);
            }
            let f_end = f.off + u64::from(f.bytes);
            let n_end = off + u64::from(bytes);
            if off < f_end && f.off < n_end {
                return None;
            }
        }
        if fields.len() >= MAX_MIXED_FIELDS {
            return None;
        }
        let idx = fields.len();
        fields.push(FieldSpec { off, ty, bytes });
        Some(idx)
    };

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if matches!(
            inst.op,
            Opcode::AddrOfSlot | Opcode::PtrOffset | Opcode::Bitcast | Opcode::Phi | Opcode::Select
        ) && inst.result.is_valid()
            && ptr_offsets.contains_key(&inst.result)
        {
            continue;
        }
        if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
            continue;
        }
        if !inst_uses_any(func, &inst, |u| ptr_offsets.contains_key(&u)) {
            continue;
        }

        let bb = func.inst_links[iid.index()].block;
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Load if !ops.is_empty() && inst.result.is_valid() => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
                let Some(&off) = ptr_offsets.get(&ValueId::new(ops[0])) else {
                    return false;
                };
                let Some(ty) = func.value_type(inst.result) else {
                    return false;
                };
                let Some(k) = find_or_add_field(&mut fields, off, ty) else {
                    return false;
                };
                direct_loads.push((iid, k));
                if !func.blocks[bb.index()].cold {
                    hot_accesses += 1;
                }
            }
            Opcode::Store if ops.len() >= 2 => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if ptr_offsets.contains_key(&val) {
                    return false;
                }
                let Some(&off) = ptr_offsets.get(&dst) else {
                    return false;
                };
                let Some(ty) = func.value_type(val) else {
                    return false;
                };
                let Some(k) = find_or_add_field(&mut fields, off, ty) else {
                    return false;
                };
                direct_stores.push((iid, k));
                if !func.blocks[bb.index()].cold {
                    hot_accesses += 1;
                }
            }
            Opcode::Memset if ops.len() >= 3 => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
                if ptr_offsets.get(&ValueId::new(ops[0])) != Some(&0)
                    || const_int_of(func, ValueId::new(ops[1])).map(|(b, _)| b) != Some(0)
                    || const_int_of(func, ValueId::new(ops[2])).map(|(b, _)| b)
                        != Some(u128::from(slot_size))
                {
                    return false;
                }
                zero_memsets.push(iid);
            }
            Opcode::Memcpy if ops.len() >= 4 => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
                let dst = ValueId::new(ops[0]);
                let src = ValueId::new(ops[1]);
                if ptr_offsets.contains_key(&src)
                    || ptr_offsets.get(&dst) != Some(&0)
                    || const_int_of(func, ValueId::new(ops[2])).map(|(b, _)| b)
                        != Some(u128::from(slot_size))
                {
                    return false;
                }
                let copy_align = ops[3].clamp(1, 8);
                copy_ins.push((iid, src, copy_align));
            }
            Opcode::Call | Opcode::Invoke => {
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(cid) = cd.target else {
                    return false;
                };
                let args = call_arg_slice(func, &inst);
                let mut found_arg: Option<usize> = None;
                for (idx, &a) in args.iter().enumerate() {
                    if let Some(&off) = ptr_offsets.get(&ValueId::new(a)) {
                        if off != 0 || found_arg.is_some() {
                            return false;
                        }
                        found_arg = Some(idx);
                    }
                }
                let Some(arg_idx) = found_arg else {
                    return false;
                };
                let may_write = !check_buffer_only_drop_glue(module, summary, cid);
                let callee_is_cold = module.defined_func(cid).is_some_and(|c| c.meta.cold);
                let in_cold_bb = func.blocks[bb.index()].cold;
                let is_cold_site =
                    in_cold_bb || !may_write || check_cold_or_no_inline(module, summary, cid);
                if !is_cold_site {
                    return false;
                }
                if !(in_cold_bb || callee_is_cold) {
                    all_calls_in_cold_blocks = false;
                }
                if inst.op == Opcode::Invoke {
                    if ops.len() < 2 {
                        return false;
                    }
                    let normal_bb = BlockId::new(ops[0]);
                    let unwind_bb = BlockId::new(ops[1]);
                    if normal_bb == unwind_bb {
                        return false;
                    }
                    if may_write && find_landingpad_inst(func, unwind_bb).is_none() {
                        return false;
                    }
                }
                if !check_callee_does_not_capture_param(module, summary, cid, arg_idx) {
                    return false;
                }
                cold_calls.push((iid, may_write));
            }
            _ => return false,
        }
    }

    if cold_calls.is_empty() || fields.is_empty() {
        return false;
    }
    let threshold_ok = if all_calls_in_cold_blocks {
        hot_accesses >= 2
    } else {
        hot_accesses >= 4 && hot_accesses >= 2 * cold_calls.len()
    };
    if !threshold_ok {
        return false;
    }

    // If `Memset` or `Memcpy` initializes the whole slot, require every byte of the slot to
    // be covered by tracked fields (otherwise `cold_calls` could observe uninitialized bytes
    // in untracked offsets after we unlink the `Memset`/`Memcpy`).
    if !zero_memsets.is_empty() || !copy_ins.is_empty() {
        let covered_bytes: u64 = fields.iter().map(|f| u64::from(f.bytes)).sum();
        if covered_bytes != u64::from(slot_size) {
            return false;
        }
    }

    if defer_inlinable_vecdeque
        && matches!(func.meta.linkage, Linkage::Internal | Linkage::Private)
        && !func.meta.no_inline
        && slot_size == 32
        && cold_calls.iter().any(|&(iid, _)| {
            func.aux_calls
                .get(func.insts[iid.index()].aux as usize)
                .is_some_and(|cd| {
                    matches!(cd.target, CallTarget::Direct(cid) if check_vecdeque_grow(module, summary, cid))
                })
        })
    {
        return false;
    }

    // If any writing `Invoke` unwinds to a shared landing pad with non-matching predecessors,
    // bail out conservatively so we never reload stale bytes on an unrelated unwind edge.
    for &(call_iid, may_write) in &cold_calls {
        if may_write && func.insts[call_iid.index()].op == Opcode::Invoke {
            let unwind_bb = BlockId::new(func.inst_raw_operands(&func.insts[call_iid.index()])[1]);
            let s_bbs: FxHashSet<BlockId> = cold_calls
                .iter()
                .filter(|&&(ci, mw)| mw && func.insts[ci.index()].op == Opcode::Invoke)
                .map(|&(ci, _)| func.inst_links[ci.index()].block)
                .collect();
            for bi in 0..func.blocks.len() {
                let bb = BlockId::from_usize(bi);
                let last = func.blocks[bi].last_inst;
                if last.is_valid()
                    && func.terminator_succs(&func.insts[last.index()]).contains(&unwind_bb)
                    && !s_bbs.contains(&bb)
                {
                    return false;
                }
            }
        }
    }

    // 3. Allocate one non-escaping scalar shadow slot per tracked field and zero-init at `bb0`.
    let bb0_first = func.blocks[0].first_inst;
    if !bb0_first.is_valid() {
        return false;
    }
    let shadow: Vec<SlotId> = fields
        .iter()
        .map(|f| {
            func.create_slot(StackSlot {
                size: f.bytes,
                align: f.bytes.clamp(1, 8),
                addr_taken: false,
                name: None,
                scalable: false,
            })
        })
        .collect();

    for (k, f) in fields.iter().enumerate() {
        let sa = insert_slot_addr_before(func, bb0_first, shadow[k]);
        let z = insert_const_zero_before(func, bb0_first, f.ty);
        insert_store_before(func, bb0_first, sa, z, f.bytes.clamp(1, 8));
    }

    // 4. Redirect all direct loads/stores/memsets/memcpys to the shadow slots.
    for (iid, k) in direct_loads {
        let f = fields[k];
        let sa = insert_slot_addr_before(func, iid, shadow[k]);
        let (os, ol) = func.push_operands(&[sa.raw(), f.bytes.clamp(1, 8)]);
        func.insts[iid.index()].ops_start = os;
        func.insts[iid.index()].ops_len = ol;
    }

    for (iid, k) in direct_stores {
        let f = fields[k];
        let ops = func.inst_raw_operands(&func.insts[iid.index()]).to_vec();
        let val = ops[1];
        let sa = insert_slot_addr_before(func, iid, shadow[k]);
        let (os, ol) = func.push_operands(&[sa.raw(), val, f.bytes.clamp(1, 8)]);
        func.insts[iid.index()].ops_start = os;
        func.insts[iid.index()].ops_len = ol;
    }

    for iid in zero_memsets {
        for (k, f) in fields.iter().enumerate() {
            let sa = insert_slot_addr_before(func, iid, shadow[k]);
            let z = insert_const_zero_before(func, iid, f.ty);
            insert_store_before(func, iid, sa, z, f.bytes.clamp(1, 8));
        }
        unlink_inst_clean(func, iid);
    }

    for (iid, src, copy_align) in copy_ins {
        for (k, f) in fields.iter().enumerate() {
            let src_k = if f.off == 0 {
                src
            } else {
                let off_c = insert_const_int_before(func, iid, TypeId::I64, u128::from(f.off));
                insert_binop_before(func, iid, Opcode::PtrOffset, TypeId::PTR, src, off_c)
            };
            let src_align = effective_field_align(copy_align, f.off, f.bytes);
            let val = insert_load_before(func, iid, src_k, f.ty, src_align);
            let dst_k = insert_slot_addr_before(func, iid, shadow[k]);
            insert_store_before(func, iid, dst_k, val, f.bytes.clamp(1, 8));
        }
        unlink_inst_clean(func, iid);
    }

    // 5. Wrap each cold call/invoke with pre-call flush and (when `may_write`) post-call reload.
    let mut unwind_reloads: FxHashSet<BlockId> = FxHashSet::default();
    for (call_iid, may_write) in cold_calls {
        let base_s = insert_slot_addr_before(func, call_iid, slot);
        for (k, f) in fields.iter().enumerate() {
            let sa = insert_slot_addr_before(func, call_iid, shadow[k]);
            let val = insert_load_before(func, call_iid, sa, f.ty, f.bytes.clamp(1, 8));
            let dst_k = if f.off == 0 {
                base_s
            } else {
                let off_c = insert_const_int_before(func, call_iid, TypeId::I64, u128::from(f.off));
                insert_binop_before(func, call_iid, Opcode::PtrOffset, TypeId::PTR, base_s, off_c)
            };
            let dst_align = effective_field_align(slot_align, f.off, f.bytes);
            insert_store_before(func, call_iid, dst_k, val, dst_align);
        }

        if !may_write {
            continue;
        }

        let op = func.insts[call_iid.index()].op;
        if op == Opcode::Call {
            let next_iid = func.inst_links[call_iid.index()].next;
            if next_iid.is_valid() && func.insts[next_iid.index()].op != Opcode::Unreachable {
                let base_r = insert_slot_addr_before(func, next_iid, slot);
                for (k, f) in fields.iter().enumerate() {
                    let src_k = if f.off == 0 {
                        base_r
                    } else {
                        let off_c =
                            insert_const_int_before(func, next_iid, TypeId::I64, u128::from(f.off));
                        insert_binop_before(
                            func,
                            next_iid,
                            Opcode::PtrOffset,
                            TypeId::PTR,
                            base_r,
                            off_c,
                        )
                    };
                    let src_align = effective_field_align(slot_align, f.off, f.bytes);
                    let val = insert_load_before(func, next_iid, src_k, f.ty, src_align);
                    let sa = insert_slot_addr_before(func, next_iid, shadow[k]);
                    insert_store_before(func, next_iid, sa, val, f.bytes.clamp(1, 8));
                }
            }
        } else if op == Opcode::Invoke {
            let call_bb = func.inst_links[call_iid.index()].block;
            let mut ops = func.inst_raw_operands(&func.insts[call_iid.index()]).to_vec();
            if ops.len() < 2 {
                continue;
            }
            let normal_bb = BlockId::new(ops[0]);
            let unwind_bb = BlockId::new(ops[1]);

            let reload_bb = func.create_block();
            func.blocks[reload_bb.index()].cold = func.blocks[call_bb.index()].cold;
            func.blocks[reload_bb.index()].region = func.blocks[call_bb.index()].region;
            let base_r = append_slot_addr(func, reload_bb, slot);
            for (k, f) in fields.iter().enumerate() {
                let src_k = if f.off == 0 {
                    base_r
                } else {
                    let off_c = append_const_int(func, reload_bb, TypeId::I64, u128::from(f.off));
                    append_binop(func, reload_bb, Opcode::PtrOffset, TypeId::PTR, base_r, off_c)
                };
                let src_align = effective_field_align(slot_align, f.off, f.bytes);
                let val = append_load(func, reload_bb, src_k, f.ty, src_align);
                let sa = append_slot_addr(func, reload_bb, shadow[k]);
                append_store(func, reload_bb, sa, val, f.bytes.clamp(1, 8));
            }
            append_jump(func, reload_bb, normal_bb);

            ops[0] = reload_bb.raw();
            let (os, ol) = func.push_operands(&ops);
            func.insts[call_iid.index()].ops_start = os;
            func.insts[call_iid.index()].ops_len = ol;
            rename_phi_pred(func, normal_bb, call_bb, reload_bb);

            unwind_reloads.insert(unwind_bb);
        }
    }

    for unwind_bb in unwind_reloads {
        let Some(lp_iid) = find_landingpad_inst(func, unwind_bb) else {
            continue;
        };
        let after_lp = func.inst_links[lp_iid.index()].next;
        if !after_lp.is_valid() {
            continue;
        }
        let base_r = insert_slot_addr_before(func, after_lp, slot);
        for (k, f) in fields.iter().enumerate() {
            let src_k = if f.off == 0 {
                base_r
            } else {
                let off_c = insert_const_int_before(func, after_lp, TypeId::I64, u128::from(f.off));
                insert_binop_before(func, after_lp, Opcode::PtrOffset, TypeId::PTR, base_r, off_c)
            };
            let src_align = effective_field_align(slot_align, f.off, f.bytes);
            let val = insert_load_before(func, after_lp, src_k, f.ty, src_align);
            let sa = insert_slot_addr_before(func, after_lp, shadow[k]);
            insert_store_before(func, after_lp, sa, val, f.bytes.clamp(1, 8));
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{FunctionMeta, ICmpPred, ModuleBuilder, Signature, verify_module};
    use wz_target::{CallingConv, TargetSpec};

    #[test]
    fn promotes_seq_access_and_result_bool_slots_with_cold_error_calls() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let mut cold_meta = FunctionMeta::new(target.features);
        cold_meta.cold = true;
        cold_meta.no_inline = true;
        cold_meta.linkage = Linkage::Internal;
        let cold_err = mb.declare_function_with_meta(
            "has_next.__wz_cold_0",
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
            cold_meta,
        );
        {
            let mut fb = mb.build_function(cold_err);
            let sret = fb.param(0);
            let _seq = fb.param(1);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let one = fb.const_int(TypeId::I8, 1);
            fb.store(sret, one, 1);
            fb.ret(&[]);
        }

        let caller = mb.declare_function(
            "visit_seq_like",
            vec![TypeId::PTR, TypeId::I8],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let de = fb.param(0);
            let flag = fb.param(1);
            let seq_slot = fb.create_slot(16, 8);
            let res_slot = fb.create_slot(16, 8);
            let entry = fb.create_block();
            let err_bb = fb.create_block();
            let ok_bb = fb.create_block();
            let done_bb = fb.create_block();
            fb.set_block_cold(err_bb, true);

            fb.switch_to_block(entry);
            let sp = fb.addr_of_slot(seq_slot);
            let rp = fb.addr_of_slot(res_slot);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c1 = fb.const_int(TypeId::I64, 1);
            let sp_first = fb.ptr_offset(sp, c8);
            let rp_val = fb.ptr_offset(rp, c1);
            fb.store(sp, de, 8);
            fb.store(sp_first, flag, 1);
            let zero8 = fb.const_int(TypeId::I8, 0);
            let is_err = fb.icmp(ICmpPred::Eq, flag, zero8);
            fb.branch(is_err, err_bb, ok_bb);

            fb.switch_to_block(err_bb);
            fb.call(cold_err, &[rp, sp], TypeId::VOID, None, None);
            fb.jump(done_bb);

            fb.switch_to_block(ok_bb);
            let one8 = fb.const_int(TypeId::I8, 1);
            fb.store(rp, zero8, 1);
            fb.store(rp_val, one8, 1);
            fb.jump(done_bb);

            fb.switch_to_block(done_bb);
            let tag = fb.load(rp, TypeId::I8, 1);
            let val = fb.load(rp_val, TypeId::I8, 1);
            let first = fb.load(sp_first, TypeId::I8, 1);
            let s = fb.add(tag, val);
            let r = fb.add(s, first);
            fb.ret(&[r]);
        }

        let mut m = mb.finish();
        let summary = HeapOptSummary::compute(&m);
        let orig_slots = m.defined_func(caller).unwrap().slots.len();
        let mut func = m.defined_func(caller).unwrap().clone();
        let changed = promote_mixed_cold_call_slots(&mut func, &m, Some(&summary), false);
        assert!(changed, "mixed PTR+I8 SeqAccess and I8+I8 Result slots must promote");
        assert!(func.slots.len() > orig_slots, "shadow scalar slots must be created");
        *m.defined_func_mut(caller).unwrap() = func;
        verify_module(&m).expect("promoted IR must verify cleanly");
    }
}
