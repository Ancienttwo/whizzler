#[allow(unused_imports)]
use std::collections::{HashSet, VecDeque};
#[allow(unused_imports)]
use std::fs;
#[allow(unused_imports)]
use std::path::{Path, PathBuf};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex, OnceLock, RwLock};

#[allow(unused_imports)]
use rustc_hash::{FxHashMap, FxHashSet};
#[allow(unused_imports)]
use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, DataId, DataObject as IrDataObject,
    DataReloc as IrDataReloc, DataRelocKind as IrDataRelocKind, DataSection as IrDataSection,
    EhAux, EhClause, FuncEntry, FuncId, Function as IrFunction, FunctionMeta as IrFunctionMeta,
    GlobalRef, InstFlags, Linkage as IrLinkage, Module as IrModule, Opcode,
    Signature as IrSignature, Visibility as IrVisibility, encode_module, print_module,
    verify_module,
};
#[allow(unused_imports)]
use wz_obj::{
    DataObject as ObjDataObject, DebugFile, DebugFormat, DebugInfo as ObjDebugInfo, DebugVariable,
    DefinedFunction as ObjDefinedFunction, DwarfVersion, LineEntry, Linkage as ObjLinkage,
    ObjSymbolId, ObjectModule, ObjectOptions, RelocKind, Relocation as ObjRelocation, SectionKind,
    SymbolAlias as ObjSymbolAlias, SymbolDecl, SymbolKind, Visibility as ObjVisibility,
};
#[allow(unused_imports)]
use wz_opt::passes::mono_cache::{
    self, CachedCfiOp, CachedFunclet, CachedItaniumAction, CachedItaniumCallSite,
    CachedItaniumLsda, CachedMachineBody, CachedMsvcHandlerType, CachedMsvcIpToStateEntry,
    CachedMsvcSehFuncInfo, CachedMsvcTryBlockMapEntry, CachedMsvcUnwindMapEntry, CachedUnwind,
    CachedWin64UnwindCode, CachedWin64UnwindOp, ConcreteSymbolKind, DebugInfoMode,
    MonoCacheContext, RelocTarget, RelocTemplate, WFC6_NS_MONO_BODY, WireRelocKind,
};
#[allow(unused_imports)]
use wz_runtime::content_cache::{ContentCache, DEFAULT_RAM_LRU_BYTES, MAX_SNAPSHOT_BYTES};
#[allow(unused_imports)]
use wz_target::{Abi, Arch, ObjectFormat, OptLevel, Os, TargetSpec};

#[allow(unused_imports)]
use crate::module::{CoreDebugUnitInfo as DebugUnitInfo, CoreModule as WzModule, DebugInstLoc};
#[allow(unused_imports)]
use crate::lto::gc_unreachable_thin_clones;
#[allow(unused_imports)]
use super::*;

/// in monotonically non-decreasing `InstId` order, so this borrows `dbg.inst_locs`
/// directly and maps each function to a contiguous `(start, end)` range with zero
/// element cloning and no per-function `Vec`/`FxHashMap` allocations. If `inst_locs`
/// is interleaved across functions or unsorted (e.g. synthetic tests), it falls back
/// to a single module-wide stable sort.
pub(crate) struct ModuleInstLocIndex<'a> {
    entries: std::borrow::Cow<'a, [crate::module::DebugInstLoc]>,
    func_ranges: Vec<(u32, u32)>,
}

impl<'a> ModuleInstLocIndex<'a> {
    pub(crate) fn build(dbg: &'a DebugUnitInfo, num_funcs: usize) -> Self {
        let raw = dbg.inst_locs.as_slice();
        if raw.is_empty() {
            return Self {
                entries: std::borrow::Cow::Borrowed(raw),
                func_ranges: Vec::new(),
            };
        }

        let mut func_ranges = vec![(0u32, 0u32); num_funcs];
        let mut grouped_and_sorted = true;
        let mut cur_func = raw[0].func;
        let mut run_start = 0usize;
        let mut prev_inst = raw[0].inst.raw();

        for (idx, entry) in raw.iter().enumerate() {
            let fidx = entry.func.index();
            if fidx >= func_ranges.len() {
                func_ranges.resize(fidx + 1, (0, 0));
            }
            if entry.func == cur_func {
                if idx > run_start && entry.inst.raw() < prev_inst {
                    grouped_and_sorted = false;
                    break;
                }
                prev_inst = entry.inst.raw();
            } else {
                let prev_fidx = cur_func.index();
                if func_ranges[prev_fidx] != (0, 0) {
                    grouped_and_sorted = false;
                    break;
                }
                func_ranges[prev_fidx] = (run_start as u32, idx as u32);
                if func_ranges[fidx] != (0, 0) {
                    grouped_and_sorted = false;
                    break;
                }
                cur_func = entry.func;
                run_start = idx;
                prev_inst = entry.inst.raw();
            }
        }
        if grouped_and_sorted {
            let last_fidx = cur_func.index();
            if func_ranges[last_fidx] != (0, 0) {
                grouped_and_sorted = false;
            } else {
                func_ranges[last_fidx] = (run_start as u32, raw.len() as u32);
            }
        }

        if grouped_and_sorted {
            return Self {
                entries: std::borrow::Cow::Borrowed(raw),
                func_ranges,
            };
        }

        let mut sorted = raw.to_vec();
        sorted.sort_by_key(|e| (e.func.raw(), e.inst.raw()));
        let max_fidx = sorted.last().map_or(0, |e| e.func.index() + 1);
        func_ranges.clear();
        func_ranges.resize(num_funcs.max(max_fidx), (0, 0));
        let mut i = 0;
        while i < sorted.len() {
            let f = sorted[i].func;
            let start = i;
            while i < sorted.len() && sorted[i].func == f {
                i += 1;
            }
            func_ranges[f.index()] = (start as u32, i as u32);
        }
        Self {
            entries: std::borrow::Cow::Owned(sorted),
            func_ranges,
        }
    }

    #[inline]
    fn entries_for(&self, func: wz_ir::FuncId) -> &[crate::module::DebugInstLoc] {
        match self.func_ranges.get(func.index()) {
            Some(&(start, end)) if start < end => &self.entries[start as usize..end as usize],
            _ => &[],
        }
    }

    #[inline]
    fn lookup_loc(
        slice: &[crate::module::DebugInstLoc],
        ir_raw: u32,
    ) -> Option<crate::module::WzDebugLoc> {
        if let Some(e) = slice.get(ir_raw as usize)
            && e.inst.raw() == ir_raw
            && slice
                .get(ir_raw as usize + 1)
                .is_none_or(|next| next.inst.raw() != ir_raw)
        {
            return Some(e.loc);
        }
        let pos = slice.partition_point(|e| e.inst.raw() <= ir_raw);
        let idx = pos.checked_sub(1)?;
        let entry = slice[idx];
        (entry.inst.raw() == ir_raw).then_some(entry.loc)
    }
}

/// Builds deduplicated [`LineEntry`] records for a compiled function from its
/// backend-reported `(ir_inst_raw, byte_offset)` anchors.
pub(crate) fn build_line_entries_for_func(
    dbg: &DebugUnitInfo,
    inst_loc_index: &ModuleInstLocIndex<'_>,
    file_id_map: &FxHashMap<u32, u32>,
    func: wz_ir::FuncId,
    code_len: u32,
    inst_offsets: &[(u32, u32)],
) -> Vec<LineEntry> {
    if inst_offsets.is_empty() {
        return Vec::new();
    }
    let mut line_entries = Vec::with_capacity(inst_offsets.len());
    let offsets_sorted = inst_offsets.windows(2).all(|w| w[0].1 <= w[1].1);
    if let Some(entries) = dbg.inst_locs_for(func) {
        let mut last_loc_id: Option<crate::module::WzDebugLoc> = None;
        for &(ir_raw, code_offset) in inst_offsets {
            if code_offset > code_len {
                continue;
            }
            let Some(&loc_id) = entries.get(ir_raw as usize) else {
                continue;
            };
            if loc_id.0 == 0 {
                continue;
            }
            if offsets_sorted && last_loc_id == Some(loc_id) {
                continue;
            }
            if let Some(loc) = dbg.loc(loc_id) {
                let file_id = file_id_map.get(&loc.file_id).copied().unwrap_or(0);
                line_entries.push(LineEntry {
                    code_offset,
                    file_id,
                    line: loc.line.max(1),
                    column: loc.col,
                    is_stmt: true,
                });
                last_loc_id = Some(loc_id);
            }
        }
    } else {
        let slice = inst_loc_index.entries_for(func);
        if slice.is_empty() {
            return Vec::new();
        }
        let mut last_loc_id: Option<crate::module::WzDebugLoc> = None;
        for &(ir_raw, code_offset) in inst_offsets {
            if code_offset > code_len {
                continue;
            }
            if let Some(wz_loc) = ModuleInstLocIndex::lookup_loc(slice, ir_raw) {
                if offsets_sorted && last_loc_id == Some(wz_loc) {
                    continue;
                }
                if let Some(loc) = dbg.loc(wz_loc) {
                    let file_id = file_id_map.get(&loc.file_id).copied().unwrap_or(0);
                    line_entries.push(LineEntry {
                        code_offset,
                        file_id,
                        line: loc.line.max(1),
                        column: loc.col,
                        is_stmt: true,
                    });
                    last_loc_id = Some(wz_loc);
                }
            }
        }
    }
    if !offsets_sorted && !line_entries.is_sorted_by_key(|e| e.code_offset) {
        line_entries.sort_by_key(|e| e.code_offset);
    }
    let mut write = 0usize;
    for read in 0..line_entries.len() {
        if write > 0 {
            let (prev_offset, prev_file, prev_line, prev_col) = {
                let p = &line_entries[write - 1];
                (p.code_offset, p.file_id, p.line, p.column)
            };
            let cur = &line_entries[read];
            if prev_offset == cur.code_offset {
                line_entries.swap(write - 1, read);
                continue;
            }
            if prev_file == cur.file_id && prev_line == cur.line && prev_col == cur.column {
                continue;
            }
        }
        if write != read {
            line_entries.swap(write, read);
        }
        write += 1;
    }
    line_entries.truncate(write);
    line_entries
}

/// Builds a compilation-unit [`ObjDebugInfo`] descriptor shared by `Arm64Emitter` and `X86_64Emitter`.
pub(crate) fn build_obj_debug_info(dbg: &DebugUnitInfo, target: &TargetSpec) -> ObjDebugInfo {
    let files: Vec<DebugFile> = dbg
        .files
        .iter()
        .map(|f| DebugFile {
            path: f.path.replace('\0', "_"),
            directory: None,
            md5: None,
        })
        .collect();
    let main_file = files[0].path.clone();
    ObjDebugInfo {
        producer: "whizzler-v2".to_owned(),
        comp_dir: ".".to_owned(),
        main_file,
        files,
        dwarf_version: DwarfVersion::V4,
        emit_codeview: target.os == Os::Windows && target.abi == Abi::Msvc,
        types: Vec::new(),
    }
}

