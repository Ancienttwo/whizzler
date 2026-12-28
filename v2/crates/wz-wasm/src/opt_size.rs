//! Compact `-Os` / `-Oz` optimizations for WebAssembly codegen:
//! - `br_table` density oracle (dense jump tables vs compact equality compare chains),
//! - `local.set $x; local.get $x` -> `local.tee $x` peephole fusion,
//! - dead local pruning + conservative loop-aware non-overlapping local coalescing
//!   (keeping indices in 1-byte LEB128 `< 128` and shrinking RLE local declarations),
//! - content-hashed immutable `.rodata` deduplication and `WASM_SEG_FLAG_STRINGS`
//!   tagging for mergeable NUL-terminated string segments.

use rustc_hash::FxHashMap;
use wz_ir::{DataObject, DataSection, Linkage};
use wz_target::OptLevel;

use crate::encode::{EhOp, ValType, WASM_SEG_FLAG_STRINGS, WASM_SEG_FLAG_TLS, WasmOp};

/// Maximum jump-table entries permitted for a `Switch` `br_table`.
const MAX_BR_TABLE_ENTRIES: u64 = 4096;

/// Decides whether a `Switch` with `case_count` cases spanning `span` keys
/// should be lowered as a Wasm `br_table` vs a compact equality compare chain.
///
/// - At `-Os`/`-Oz`: `span <= case_count + 4`
/// - At `-O0`..`-O3`: `span <= max(8, case_count * 2)`
#[inline]
pub fn should_use_br_table(case_count: usize, span: u64, opt_level: OptLevel) -> bool {
    if case_count < 2 || span == 0 || span > MAX_BR_TABLE_ENTRIES {
        return false;
    }
    let cases = case_count as u64;
    if opt_level.optimize_for_size() {
        span <= cases.saturating_add(4)
    } else {
        span <= cases.saturating_mul(2).max(8)
    }
}

/// Peephole pass fusing `local.set $x; local.get $x` -> `local.tee $x`,
/// `local.tee $x; drop` -> `local.set $x`, and removing `nop`s and pure-const-then-drop.
pub fn peephole_fuse_locals(ops: &mut Vec<WasmOp>) {
    let mut out = Vec::with_capacity(ops.len());
    let mut i = 0;
    while i < ops.len() {
        match &ops[i] {
            WasmOp::Nop => {
                i += 1;
            }
            WasmOp::LocalSet(x) => {
                if let Some(WasmOp::LocalGet(y)) = ops.get(i + 1)
                    && x == y
                {
                    out.push(WasmOp::LocalTee(*x));
                    i += 2;
                    continue;
                }
                out.push(ops[i].clone());
                i += 1;
            }
            WasmOp::LocalTee(x) => {
                if matches!(ops.get(i + 1), Some(WasmOp::Drop)) {
                    out.push(WasmOp::LocalSet(*x));
                    i += 2;
                    continue;
                }
                out.push(ops[i].clone());
                i += 1;
            }
            WasmOp::I32Const(_)
            | WasmOp::I64Const(_)
            | WasmOp::F32Const(_)
            | WasmOp::F64Const(_)
            | WasmOp::LocalGet(_) => {
                if matches!(ops.get(i + 1), Some(WasmOp::Drop)) {
                    i += 2;
                    continue;
                }
                out.push(ops[i].clone());
                i += 1;
            }
            _ => {
                out.push(ops[i].clone());
                i += 1;
            }
        }
    }
    *ops = out;
}

fn is_control_flow_op(op: &WasmOp) -> bool {
    matches!(
        op,
        WasmOp::BlockEmpty
            | WasmOp::BlockTyped(_)
            | WasmOp::LoopEmpty
            | WasmOp::IfEmpty
            | WasmOp::Else
            | WasmOp::End
            | WasmOp::Br(_)
            | WasmOp::BrIf(_)
            | WasmOp::BrTable { .. }
            | WasmOp::Return
            | WasmOp::ReturnCall { .. }
            | WasmOp::ReturnCallIndirect { .. }
            | WasmOp::Unreachable
            | WasmOp::Eh(_)
    )
}

/// Runs dead-local pruning, `local.tee` peephole fusion, and conservative
/// loop-aware non-overlapping same-type local coalescing on a compiled function.
///
/// At `-O0`, returns immediately without modifying locals or instructions so
/// compile speed is maximal and `-Oz` vs `-O0` size comparisons reflect real gains.
pub fn optimize_function_locals(
    param_count: u32,
    locals: &mut Vec<ValType>,
    ops: &mut Vec<WasmOp>,
    opt_level: OptLevel,
) {
    if opt_level == OptLevel::None {
        return;
    }

    // 1. Initial `local.set; local.get` -> `local.tee` peephole fusion.
    peephole_fuse_locals(ops);

    if locals.is_empty() {
        return;
    }

    // 2. Dead non-param local pruning: locals never read by `LocalGet`.
    let num_body_locals = locals.len();
    let mut is_read = vec![false; num_body_locals];
    for op in ops.iter() {
        if let WasmOp::LocalGet(idx) = *op
            && idx >= param_count
        {
            let li = (idx - param_count) as usize;
            if li < num_body_locals {
                is_read[li] = true;
            }
        }
    }

    let mut pruned_any = false;
    for op in ops.iter_mut() {
        match *op {
            WasmOp::LocalSet(idx) if idx >= param_count => {
                let li = (idx - param_count) as usize;
                if li < num_body_locals && !is_read[li] {
                    *op = WasmOp::Drop;
                    pruned_any = true;
                }
            }
            WasmOp::LocalTee(idx) if idx >= param_count => {
                let li = (idx - param_count) as usize;
                if li < num_body_locals && !is_read[li] {
                    *op = WasmOp::Nop;
                    pruned_any = true;
                }
            }
            _ => {}
        }
    }
    if pruned_any {
        peephole_fuse_locals(ops);
    }

    // 3. Compute conservative live intervals for remaining body locals.
    //    First match every `LoopEmpty` with its closing `End`.
    let mut loop_spans: Vec<(usize, usize)> = Vec::new();
    let mut cf_stack: Vec<(bool, usize)> = Vec::new();
    for (idx, op) in ops.iter().enumerate() {
        match op {
            WasmOp::LoopEmpty => cf_stack.push((true, idx)),
            WasmOp::BlockEmpty
            | WasmOp::BlockTyped(_)
            | WasmOp::IfEmpty
            | WasmOp::Eh(EhOp::TryTable { .. }) => cf_stack.push((false, idx)),
            WasmOp::End => {
                if let Some((is_loop, start)) = cf_stack.pop()
                    && is_loop
                {
                    loop_spans.push((start, idx));
                }
            }
            _ => {}
        }
    }

    let mut first_touch = vec![usize::MAX; num_body_locals];
    let mut last_touch = vec![0usize; num_body_locals];
    let mut first_is_def = vec![false; num_body_locals];

    for (pos, op) in ops.iter().enumerate() {
        let (idx, is_def) = match *op {
            WasmOp::LocalGet(idx) => (idx, false),
            WasmOp::LocalSet(idx) | WasmOp::LocalTee(idx) => (idx, true),
            _ => continue,
        };
        if idx < param_count {
            continue;
        }
        let li = (idx - param_count) as usize;
        if li >= num_body_locals {
            continue;
        }
        if first_touch[li] == usize::MAX {
            first_touch[li] = pos;
            first_is_def[li] = is_def;
        }
        last_touch[li] = pos;
    }

    // Prefix sum of control-flow instructions to test straight-line intervals in O(1).
    let mut cf_prefix = Vec::with_capacity(ops.len() + 1);
    cf_prefix.push(0u32);
    let mut acc = 0u32;
    for op in ops.iter() {
        if is_control_flow_op(op) {
            acc += 1;
        }
        cf_prefix.push(acc);
    }

    // Extend intervals that cross control flow to cover any overlapping loop span
    // so loop-carried locals can never be erroneously coalesced.
    for li in 0..num_body_locals {
        if first_touch[li] == usize::MAX {
            continue;
        }
        let lo = first_touch[li];
        let hi = last_touch[li];
        let is_straight_line_temp = first_is_def[li] && cf_prefix[hi + 1] == cf_prefix[lo];
        if !is_straight_line_temp {
            for &(ls, le) in &loop_spans {
                if lo <= le && hi >= ls {
                    first_touch[li] = first_touch[li].min(ls);
                    last_touch[li] = last_touch[li].max(le);
                }
            }
        }
    }

    // 4. Greedy interval coloring per ValType (groups same-type locals contiguously
    //    so Wasm's RLE local declaration header is also minimal!).
    let mut active: Vec<usize> = (0..num_body_locals)
        .filter(|&li| first_touch[li] != usize::MAX)
        .collect();
    active.sort_by_key(|&li| (first_touch[li], li));

    // Order types canonically (I32, I64, F32, F64, V128, ExnRef) so most-used i32 locals get
    // lowest 1-byte ULEB128 indices (< 128).
    let type_order = [
        ValType::I32,
        ValType::I64,
        ValType::F32,
        ValType::F64,
        ValType::V128,
        ValType::ExnRef,
    ];
    let mut per_type_color: Vec<(ValType, Vec<usize>)> =
        type_order.iter().map(|&vt| (vt, Vec::new())).collect();
    let mut local_to_type_slot: Vec<Option<(usize, usize)>> = vec![None; num_body_locals];

    for &li in &active {
        let vt = locals[li];
        let ti = type_order
            .iter()
            .position(|&t| t == vt)
            .expect("known ValType");
        let slots = &mut per_type_color[ti].1;
        let lo = first_touch[li];
        let hi = last_touch[li];
        let mut assigned = None;
        for (slot_idx, slot_end) in slots.iter_mut().enumerate() {
            if *slot_end < lo {
                *slot_end = hi;
                assigned = Some(slot_idx);
                break;
            }
        }
        let slot_idx = match assigned {
            Some(s) => s,
            None => {
                let s = slots.len();
                slots.push(hi);
                s
            }
        };
        local_to_type_slot[li] = Some((ti, slot_idx));
    }

    // Flatten colored slots into final compacted `locals` vector.
    let mut type_base = [0u32; 6];
    let mut new_locals = Vec::new();
    for (ti, (vt, slots)) in per_type_color.iter().enumerate() {
        type_base[ti] = param_count + new_locals.len() as u32;
        new_locals.resize(new_locals.len() + slots.len(), *vt);
    }

    let mut remap = vec![u32::MAX; num_body_locals];
    for (li, entry) in local_to_type_slot.iter().enumerate() {
        if let Some((ti, slot_idx)) = *entry {
            remap[li] = type_base[ti] + slot_idx as u32;
        }
    }

    for op in ops.iter_mut() {
        match op {
            WasmOp::LocalGet(idx) | WasmOp::LocalSet(idx) | WasmOp::LocalTee(idx)
                if *idx >= param_count =>
            {
                let li = (*idx - param_count) as usize;
                if li < num_body_locals && remap[li] != u32::MAX {
                    *idx = remap[li];
                }
            }
            _ => {}
        }
    }

    *locals = new_locals;
    // Run one final peephole pass after coalescing.
    peephole_fuse_locals(ops);
}

/// Returns `true` if `bytes` is a single NUL-terminated string (eligible for
/// `WASM_SEG_FLAG_STRINGS`, which marks mergeable string segments in Linking v2).
#[inline]
pub fn is_nul_terminated_string(bytes: &[u8]) -> bool {
    bytes.len() >= 2 && bytes.last() == Some(&0) && !bytes[..bytes.len() - 1].contains(&0)
}

/// Planned data segment layout after immutable `.rodata` content-hash deduplication.
#[derive(Clone, Debug)]
pub struct PlannedSegment {
    pub name: String,
    pub align_log2: u32,
    pub flags: u32,
    pub bytes: Vec<u8>,
    /// Index of the primary `DataObject` owning this segment's relocations (if any).
    pub source_data_idx: usize,
}

/// Result of planning and deduplicating module data objects into Wasm data segments.
#[derive(Clone, Debug)]
pub struct RodataPlan {
    pub segments: Vec<PlannedSegment>,
    /// For each `DataObject` index: `Some((seg_idx, offset_in_seg, size))` if defined,
    /// or `None` if the data symbol is external (`WASM_SYM_UNDEFINED`).
    pub data_to_seg: Vec<Option<(u32, u32, u32)>>,
}

/// Plans Wasm data segments for `data_objects`, skipping external/undefined declarations,
/// applying content-hashed immutable `.rodata` deduplication, and tagging NUL-terminated
/// strings with `WASM_SEG_FLAG_STRINGS`.
pub fn plan_data_segments(
    data_objects: &[DataObject],
    is_extern: &[bool],
    opt_level: OptLevel,
) -> RodataPlan {
    let mut segments: Vec<PlannedSegment> = Vec::with_capacity(data_objects.len());
    let mut data_to_seg: Vec<Option<(u32, u32, u32)>> = Vec::with_capacity(data_objects.len());
    let mut rodata_dedup: FxHashMap<(Vec<u8>, u32), u32> = FxHashMap::default();
    let enable_dedup = opt_level != OptLevel::None;

    for (idx, obj) in data_objects.iter().enumerate() {
        if is_extern.get(idx).copied().unwrap_or(false) {
            data_to_seg.push(None);
            continue;
        }
        let align = obj.align.max(1);
        let align_log2 = align.trailing_zeros();
        let is_imm_rodata =
            obj.section == DataSection::Rodata && !obj.writable && obj.relocs.is_empty();
        let is_string = is_imm_rodata && is_nul_terminated_string(&obj.bytes);
        let seg_flags = if obj.section == DataSection::Tls {
            WASM_SEG_FLAG_TLS
        } else if is_string {
            WASM_SEG_FLAG_STRINGS
        } else {
            0
        };

        let can_dedup = enable_dedup
            && is_imm_rodata
            && matches!(
                obj.linkage,
                Linkage::Internal | Linkage::Private | Linkage::LinkOnceOdr | Linkage::WeakOdr
            );

        if can_dedup {
            let key = (obj.bytes.clone(), seg_flags);
            if let Some(&existing_seg) = rodata_dedup.get(&key) {
                let seg = &mut segments[existing_seg as usize];
                if align_log2 > seg.align_log2 {
                    seg.align_log2 = align_log2;
                }
                data_to_seg.push(Some((existing_seg, 0, obj.bytes.len() as u32)));
                continue;
            }
            let seg_idx = segments.len() as u32;
            rodata_dedup.insert(key, seg_idx);
            let seg_name = if is_string {
                format!(".rodata.str1.1.{}", obj.name)
            } else {
                format!(".rodata.{}", obj.name)
            };
            segments.push(PlannedSegment {
                name: seg_name,
                align_log2,
                flags: seg_flags,
                bytes: obj.bytes.clone(),
                source_data_idx: idx,
            });
            data_to_seg.push(Some((seg_idx, 0, obj.bytes.len() as u32)));
            continue;
        }

        let seg_prefix = match obj.section {
            DataSection::Rodata => {
                if is_string {
                    ".rodata.str1.1"
                } else {
                    ".rodata"
                }
            }
            DataSection::Data => ".data",
            DataSection::Bss => ".bss",
            DataSection::Tls => ".tdata",
            DataSection::InitArray => ".init_array",
            DataSection::PgoCnt => ".wz_pgo_cnt",
            DataSection::PgoMeta => ".wz_pgo_meta",
        };
        let seg_idx = segments.len() as u32;
        segments.push(PlannedSegment {
            name: format!("{seg_prefix}.{}", obj.name),
            align_log2,
            flags: seg_flags,
            bytes: obj.bytes.clone(),
            source_data_idx: idx,
        });
        data_to_seg.push(Some((seg_idx, 0, obj.bytes.len() as u32)));
    }

    RodataPlan {
        segments,
        data_to_seg,
    }
}
