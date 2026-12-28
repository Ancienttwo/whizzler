//! PE/COFF completeness helpers: custom section characteristics, `@feat.00`,
//! `.llvm_addrsig`, local-symbol stripping analysis, CodeView associative COMDAT
//! `.debug$S` emission, DWARF single-text-range optimization, and relocation mapping.

use std::collections::BTreeMap;

use object::pe as coff;
use object::SectionKind as ObjSectionKind;
use rustc_hash::{FxHashMap, FxHashSet};
use wz_target::{Abi, Arch, ObjectFormat, TargetSpec};

use super::coff_bigobj::CoffBackend;
use super::{
    CoffComdatPlan, ComdatEntry, ComdatGroupKey, func_needs_pdata, resolve_sym,
};
use crate::codeview::{CvRelocKind, build_codeview};
use crate::dwarf::{DwarfRelocTarget, DwarfSectionKind, build_dwarf};
use crate::eh_frame::{EhRelocTarget, build_itanium_lsda};
use crate::fold::PreparedModule;
use crate::leb128::write_uleb128;
use crate::model::{
    DataObject, DebugFormat, DebugInfo, DefinedFunction, ItaniumLsda, MsvcSehFuncInfo, ObjSymbolId,
    ObjectError, ObjectOptions, RelocKind, UnwindRecord,
};

/// Resolves `(use_codeview, use_dwarf)` for a PE/COFF module.
pub(super) fn resolve_coff_debug_modes(
    target: &TargetSpec,
    module: &PreparedModule<'_>,
    options: &ObjectOptions,
) -> (bool, bool) {
    let Some(debug_info) = module.debug_info else {
        return (false, false);
    };
    let use_codeview = match options.debug_format {
        DebugFormat::None => false,
        DebugFormat::CodeView => true,
        DebugFormat::Dwarf => false,
        DebugFormat::Auto => target.abi == Abi::Msvc || debug_info.emit_codeview,
    };
    let use_dwarf = match options.debug_format {
        DebugFormat::None => false,
        DebugFormat::Dwarf => true,
        DebugFormat::CodeView => false,
        DebugFormat::Auto => !use_codeview,
    };
    (use_codeview, use_dwarf)
}

/// Maps a COFF custom section name to accurate `(ObjSectionKind, IMAGE_SCN_* characteristics)`.
pub(super) fn coff_custom_section_spec(name: &str, is_bss: bool) -> (ObjSectionKind, u32) {
    if name == ".text" || name.starts_with(".text$") || name.starts_with(".text.") {
        (
            ObjSectionKind::Text,
            coff::IMAGE_SCN_CNT_CODE | coff::IMAGE_SCN_MEM_EXECUTE | coff::IMAGE_SCN_MEM_READ,
        )
    } else if name == ".rdata"
        || name.starts_with(".rdata$")
        || name.starts_with(".rdata.")
        || name == ".rodata"
        || name.starts_with(".rodata$")
        || name.starts_with(".rodata.")
        || name.starts_with(".CRT$")
        || name == ".pdata"
        || name.starts_with(".pdata$")
        || name == ".xdata"
        || name.starts_with(".xdata$")
        || name == ".wz_pgo_meta"
    {
        (
            ObjSectionKind::ReadOnlyData,
            coff::IMAGE_SCN_CNT_INITIALIZED_DATA | coff::IMAGE_SCN_MEM_READ,
        )
    } else if is_bss || name == ".bss" || name.starts_with(".bss$") || name.starts_with(".bss.") {
        (
            ObjSectionKind::UninitializedData,
            coff::IMAGE_SCN_CNT_UNINITIALIZED_DATA
                | coff::IMAGE_SCN_MEM_READ
                | coff::IMAGE_SCN_MEM_WRITE,
        )
    } else if name == ".tls" || name.starts_with(".tls$") || name.starts_with(".tls.") {
        (
            ObjSectionKind::Tls,
            coff::IMAGE_SCN_CNT_INITIALIZED_DATA
                | coff::IMAGE_SCN_MEM_READ
                | coff::IMAGE_SCN_MEM_WRITE,
        )
    } else if name == ".debug"
        || name.starts_with(".debug$")
        || name.starts_with(".debug_")
        || name.starts_with(".debug.")
    {
        (
            ObjSectionKind::Debug,
            coff::IMAGE_SCN_CNT_INITIALIZED_DATA
                | coff::IMAGE_SCN_MEM_DISCARDABLE
                | coff::IMAGE_SCN_MEM_READ,
        )
    } else if name == ".drectve" {
        (
            ObjSectionKind::Linker,
            coff::IMAGE_SCN_LNK_INFO | coff::IMAGE_SCN_LNK_REMOVE,
        )
    } else {
        (
            ObjSectionKind::Data,
            coff::IMAGE_SCN_CNT_INITIALIZED_DATA
                | coff::IMAGE_SCN_MEM_READ
                | coff::IMAGE_SCN_MEM_WRITE,
        )
    }
}

/// Collects custom section names that contain any non-zero byte or relocation so
/// shared `.bss*` custom sections never mix `UninitializedData` and initialized bytes.
pub(super) fn collect_non_bss_custom_sections(data: &[DataObject]) -> FxHashSet<&str> {
    let mut non_bss = FxHashSet::default();
    for obj in data {
        if let crate::model::SectionKind::Custom(ref name) = obj.section
            && (!obj.relocs.is_empty() || obj.bytes.iter().any(|&b| b != 0))
        {
            let eff_name = obj.section_override.as_deref().unwrap_or(name.as_str());
            non_bss.insert(eff_name);
        }
    }
    non_bss
}

/// Resolves `(ObjSectionKind, characteristics, emit_as_bss)` for a `DataObject` placed into a
/// `SectionKind::Custom(name)` section, falling back to initialized data if any object in that
/// section carries non-zero bytes or relocations.
pub(super) fn coff_custom_section_for_data(
    name: &str,
    data: &DataObject,
    non_bss_custom_secs: &FxHashSet<&str>,
) -> (ObjSectionKind, u32, bool) {
    let (kind, chars) = coff_custom_section_spec(name, data.zero_fill_len > 0);
    if kind == ObjSectionKind::UninitializedData {
        let eff_name = data.section_override.as_deref().unwrap_or(name);
        if !non_bss_custom_secs.contains(eff_name)
            && data.relocs.is_empty()
            && data.bytes.iter().all(|&b| b == 0)
        {
            (ObjSectionKind::UninitializedData, chars, true)
        } else {
            (
                ObjSectionKind::Data,
                coff::IMAGE_SCN_CNT_INITIALIZED_DATA
                    | coff::IMAGE_SCN_MEM_READ
                    | coff::IMAGE_SCN_MEM_WRITE,
                false,
            )
        }
    } else {
        (kind, chars, false)
    }
}

/// Collects every function `ObjSymbolId` that must still receive a COFF symbol table entry
/// even when `options.strip_local_symbols` is enabled (referenced by relocations, unwind/SEH,
/// aliases, retained/dllexport directives, COMDAT groups, or `.llvm_addrsig`).
pub(super) fn collect_referenced_local_funcs(
    module: &PreparedModule<'_>,
    plan: &CoffComdatPlan,
    arch: Arch,
    options: &ObjectOptions,
) -> FxHashSet<ObjSymbolId> {
    let mut keep: FxHashSet<ObjSymbolId> = FxHashSet::default();

    for (idx, func) in module.functions.iter().enumerate() {
        let id = func.symbol.id;
        let is_cp = plan.chained_parent_targets.contains(&id);
        if func.address_significant
            || plan.func_groups[idx].is_some()
            || is_cp
            || (options.unwind_info && func_needs_pdata(arch, func.unwind.as_ref(), is_cp))
        {
            keep.insert(id);
        }
        for reloc in &func.relocs {
            keep.insert(reloc.symbol);
        }
        if let Some(ref unwind) = func.unwind {
            match unwind {
                UnwindRecord::Win64Unwind {
                    handler,
                    seh_func_info,
                    chained_parent,
                    ..
                } => {
                    if let Some(h) = handler {
                        keep.insert(*h);
                    }
                    if let Some(p) = chained_parent {
                        keep.insert(*p);
                    }
                    if let Some(seh) = seh_func_info {
                        collect_seh_refs(seh, &mut keep);
                    }
                }
                UnwindRecord::WinArm64Unwind {
                    handler,
                    seh_func_info,
                    ..
                } => {
                    if let Some(h) = handler {
                        keep.insert(*h);
                    }
                    if let Some(seh) = seh_func_info {
                        collect_seh_refs(seh, &mut keep);
                    }
                }
                UnwindRecord::CoffGccSeh { handler, lsda, .. } => {
                    if let Some(h) = handler {
                        keep.insert(*h);
                    }
                    if let Some(l) = lsda {
                        for sym in l.type_table.iter().flatten() {
                            keep.insert(*sym);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    for alias in module.function_aliases.iter() {
        keep.insert(alias.target);
    }
    for data in module.data.iter() {
        for reloc in &data.relocs {
            keep.insert(reloc.symbol);
        }
    }
    if let Some(p) = module.personality {
        keep.insert(p);
    }
    for &id in module.retained_symbols.iter().chain(module.dllexport_symbols) {
        keep.insert(id);
    }
    keep
}

fn collect_seh_refs(seh: &crate::model::MsvcSehFuncInfo, out: &mut FxHashSet<ObjSymbolId>) {
    for entry in &seh.unwind_map {
        if let Some(act) = entry.action {
            out.insert(act);
        }
    }
    for tb in &seh.try_blocks {
        for h in &tb.handlers {
            if let Some(td) = h.type_desc {
                out.insert(td);
            }
            out.insert(h.catch_handler);
        }
    }
}

/// Emits the standard COFF `@feat.00` absolute static symbol (`IMAGE_SYM_ABSOLUTE`,
/// `IMAGE_SYM_CLASS_STATIC`, value `0`) if not already declared by `module`.
pub(super) fn emit_coff_feat00<B: CoffBackend>(module: &PreparedModule<'_>, obj: &mut B) {
    let has_feat00 = module
        .functions
        .iter()
        .any(|f| f.symbol.linker_name(ObjectFormat::Coff) == "@feat.00")
        || module
            .function_aliases
            .iter()
            .any(|a| a.symbol.linker_name(ObjectFormat::Coff) == "@feat.00")
        || module
            .data
            .iter()
            .any(|d| d.symbol.linker_name(ObjectFormat::Coff) == "@feat.00")
        || module
            .data_aliases
            .iter()
            .any(|a| a.symbol.linker_name(ObjectFormat::Coff) == "@feat.00")
        || module
            .extern_symbols
            .iter()
            .any(|e| e.linker_name(ObjectFormat::Coff) == "@feat.00");
    if !has_feat00 {
        obj.add_absolute_static_symbol(b"@feat.00".to_vec(), 0);
    }
}

/// Emits COFF `.llvm_addrsig` (`IMAGE_SCN_LNK_REMOVE`, alignment 1) listing ULEB128-encoded
/// raw COFF symbol table indices of every `address_significant` defined function/data symbol.
pub(super) fn emit_coff_addrsig<B: CoffBackend>(
    module: &PreparedModule<'_>,
    options: &ObjectOptions,
    obj: &mut B,
    sym_map: &FxHashMap<ObjSymbolId, B::SymId>,
    section_ids: &mut FxHashSet<B::SecId>,
) -> Result<(), ObjectError> {
    if !options.emit_addrsig {
        return Ok(());
    }
    let mut sig_indices: Vec<u32> = Vec::new();
    for func in module.functions.iter() {
        if func.address_significant
            && let Some(&sym_id) = sym_map.get(&func.symbol.id)
        {
            let idx = obj.coff_symbol_index(sym_id).ok_or_else(|| {
                ObjectError::EmitError(format!(
                    "missing COFF symbol index for address-significant function {:?}",
                    func.symbol.name
                ))
            })?;
            sig_indices.push(idx);
        }
    }
    for data in module.data.iter() {
        if data.address_significant
            && let Some(&sym_id) = sym_map.get(&data.symbol.id)
        {
            let idx = obj.coff_symbol_index(sym_id).ok_or_else(|| {
                ObjectError::EmitError(format!(
                    "missing COFF symbol index for address-significant data {:?}",
                    data.symbol.name
                ))
            })?;
            sig_indices.push(idx);
        }
    }
    if sig_indices.is_empty() {
        return Ok(());
    }

    sig_indices.sort_unstable();
    sig_indices.dedup();
    let mut bytes = Vec::with_capacity(sig_indices.len() * 2);
    for idx in sig_indices {
        write_uleb128(&mut bytes, u64::from(idx));
    }

    let sec_id = obj.add_section(b".llvm_addrsig".to_vec(), ObjSectionKind::Other);
    section_ids.insert(sec_id);
    obj.set_section_characteristics(sec_id, coff::IMAGE_SCN_LNK_REMOVE);
    obj.append_section_data(sec_id, &bytes, 1);
    Ok(())
}

/// Emits `.debug$T`, primary `.debug$S`, and associative per-COMDAT `.debug$S` sections
/// (attaching associative `.debug$S` sections to `comdat_groups` before COMDAT finalization).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_coff_codeview<B: CoffBackend>(
    arch: Arch,
    debug_info: &DebugInfo,
    module: &PreparedModule<'_>,
    func_comdat_keys: &FxHashMap<ObjSymbolId, ComdatGroupKey>,
    obj: &mut B,
    sym_map: &FxHashMap<ObjSymbolId, B::SymId>,
    comdat_groups: &mut BTreeMap<ComdatGroupKey, ComdatEntry<B::SecId, B::SymId>>,
    section_ids: &mut FxHashSet<B::SecId>,
) -> Result<(), ObjectError> {
    let mut group_order: Vec<ComdatGroupKey> = Vec::new();
    let mut key_to_idx: FxHashMap<ComdatGroupKey, usize> = FxHashMap::default();
    let mut fn_to_group_idx: FxHashMap<ObjSymbolId, usize> = FxHashMap::default();

    for key in comdat_groups.keys() {
        let idx = group_order.len();
        group_order.push(key.clone());
        key_to_idx.insert(key.clone(), idx);
    }
    for (&sym_id, key) in func_comdat_keys {
        if let Some(&idx) = key_to_idx.get(key) {
            fn_to_group_idx.insert(sym_id, idx);
        }
    }

    let cv = build_codeview(
        arch,
        debug_info,
        &module.functions,
        (!fn_to_group_idx.is_empty()).then_some(&fn_to_group_idx),
    )?;

    let debug_t = obj.add_section(b".debug$T".to_vec(), ObjSectionKind::Debug);
    section_ids.insert(debug_t);
    obj.append_section_data(debug_t, &cv.debug_t, 4);

    let debug_s = obj.add_section(b".debug$S".to_vec(), ObjSectionKind::Debug);
    section_ids.insert(debug_s);
    obj.append_section_data(debug_s, &cv.debug_s, 4);

    let (secrel_typ, section_typ) = match arch {
        Arch::X86_64 => (coff::IMAGE_REL_AMD64_SECREL, coff::IMAGE_REL_AMD64_SECTION),
        Arch::AArch64 => (coff::IMAGE_REL_ARM64_SECREL, coff::IMAGE_REL_ARM64_SECTION),
        Arch::Wasm32 => {
            return Err(ObjectError::EmitError(
                "COFF CodeView relocations are unsupported for wasm32".into(),
            ));
        }
    };

    for r in cv.debug_s_relocs {
        let target_sym = resolve_sym(sym_map, r.symbol)?;
        let (typ, addend) = match r.kind {
            CvRelocKind::SecRel => (secrel_typ, r.addend),
            CvRelocKind::Section => (section_typ, 0),
        };
        obj.add_relocation(debug_s, u64::from(r.offset), target_sym, typ, addend)?;
    }

    for comdat_ds in cv.comdat_debug_s {
        let sec = obj.add_section(b".debug$S".to_vec(), ObjSectionKind::Debug);
        section_ids.insert(sec);
        obj.section_symbol(sec);
        obj.append_section_data(sec, &comdat_ds.debug_s, 4);
        for r in comdat_ds.relocs {
            let target_sym = resolve_sym(sym_map, r.symbol)?;
            let (typ, addend) = match r.kind {
                CvRelocKind::SecRel => (secrel_typ, r.addend),
                CvRelocKind::Section => (section_typ, 0),
            };
            obj.add_relocation(sec, u64::from(r.offset), target_sym, typ, addend)?;
        }
        if let Some(group_key) = group_order.get(comdat_ds.group_index)
            && let Some(entry) = comdat_groups.get_mut(group_key)
        {
            entry.sections.push(sec);
        }
    }

    Ok(())
}

/// Computes `single_text_range = Some((first_fn_sym, total_bytes))` when all non-empty
/// functions reside contiguously in the single `.text` section (no cold split, no COMDATs,
/// no `section_override`).
pub(super) fn compute_coff_single_text_range<SecId: Copy + Eq>(
    functions: &[DefinedFunction],
    placements: &FxHashMap<ObjSymbolId, (SecId, u64, u64)>,
    func_comdat_keys: &FxHashMap<ObjSymbolId, ComdatGroupKey>,
    func_text_sections: &FxHashMap<ObjSymbolId, Vec<u8>>,
) -> Option<(ObjSymbolId, u32)> {
    if !func_comdat_keys.is_empty() {
        return None;
    }
    let mut shared_sec: Option<SecId> = None;
    let mut min_off = u64::MAX;
    let mut first_sym: Option<ObjSymbolId> = None;
    let mut max_end = 0u64;

    for func in functions {
        if func.section_override.is_some() {
            return None;
        }
        if func.bytes.is_empty() {
            continue;
        }
        let sec_name = func_text_sections.get(&func.symbol.id)?;
        if sec_name.as_slice() != b".text" {
            return None;
        }
        let &(sec_id, off, size) = placements.get(&func.symbol.id)?;
        match shared_sec {
            None => shared_sec = Some(sec_id),
            Some(s) if s != sec_id => return None,
            _ => {}
        }
        if off < min_off {
            min_off = off;
            first_sym = Some(func.symbol.id);
        }
        max_end = max_end.max(off.saturating_add(size));
    }

    let first = first_sym?;
    let total = u32::try_from(max_end.checked_sub(min_off)?).ok()?;
    Some((first, total))
}

/// Emits DWARF `.debug_*` sections on PE/COFF (Windows GNU / explicit `DebugFormat::Dwarf`),
/// using `single_text_range` whenever all functions reside in the single `.text` section.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_coff_dwarf<B: CoffBackend>(
    arch: Arch,
    debug_info: &DebugInfo,
    module: &PreparedModule<'_>,
    func_placements: &FxHashMap<ObjSymbolId, (B::SecId, u64, u64)>,
    func_comdat_keys: &FxHashMap<ObjSymbolId, ComdatGroupKey>,
    func_text_sections: &FxHashMap<ObjSymbolId, Vec<u8>>,
    obj: &mut B,
    sym_map: &FxHashMap<ObjSymbolId, B::SymId>,
    section_ids: &mut FxHashSet<B::SecId>,
) -> Result<(), ObjectError> {
    let single_text_range = compute_coff_single_text_range(
        &module.functions,
        func_placements,
        func_comdat_keys,
        func_text_sections,
    );
    let built_dwarf = build_dwarf(
        arch,
        ObjectFormat::Coff,
        debug_info,
        &module.functions,
        single_text_range,
    );
    let mut dwarf_sec_syms: FxHashMap<DwarfSectionKind, B::SymId> = FxHashMap::default();
    let mut dwarf_sec_ids: Vec<B::SecId> = Vec::with_capacity(built_dwarf.sections.len());

    for dsec in &built_dwarf.sections {
        let sec_id = obj.add_section(dsec.kind.elf_coff_name().to_vec(), ObjSectionKind::Debug);
        section_ids.insert(sec_id);
        obj.append_section_data(sec_id, &dsec.bytes, 1);
        let sec_sym = obj.section_symbol(sec_id);
        dwarf_sec_syms.insert(dsec.kind, sec_sym);
        dwarf_sec_ids.push(sec_id);
    }

    let (addr64_typ, secrel_typ) = match arch {
        Arch::X86_64 => (coff::IMAGE_REL_AMD64_ADDR64, coff::IMAGE_REL_AMD64_SECREL),
        Arch::AArch64 => (coff::IMAGE_REL_ARM64_ADDR64, coff::IMAGE_REL_ARM64_SECREL),
        Arch::Wasm32 => {
            return Err(ObjectError::EmitError(
                "COFF DWARF relocations are unsupported for wasm32".into(),
            ));
        }
    };

    for (dsec, sec_id) in built_dwarf.sections.into_iter().zip(dwarf_sec_ids) {
        for r in dsec.relocs {
            match r.target {
                DwarfRelocTarget::CodeAddress { symbol, addend } => {
                    let target_sym = resolve_sym(sym_map, symbol)?;
                    obj.add_relocation(sec_id, u64::from(r.offset), target_sym, addr64_typ, addend)?;
                }
                DwarfRelocTarget::DebugOffset { section, offset } => {
                    let target_sym = *dwarf_sec_syms.get(&section).ok_or_else(|| {
                        ObjectError::EmitError(format!(
                            "missing COFF DWARF section symbol for {section:?}"
                        ))
                    })?;
                    obj.add_relocation(
                        sec_id,
                        u64::from(r.offset),
                        target_sym,
                        secrel_typ,
                        i64::from(offset),
                    )?;
                }
            }
        }
    }

    Ok(())
}

/// Emits an MSVC `__CxxFrameHandler3` `FuncInfo` table and its sub-tables
/// (`UnwindMapEntry`, `TryBlockMapEntry`, `HandlerType`, `IPtoStateMapEntry`)
/// into `.xdata`, returning the `.xdata` offset of the 40-byte `FuncInfo` header.
pub(super) fn emit_msvc_seh_func_info<B: CoffBackend>(
    obj: &mut B,
    xdata_sec: B::SecId,
    xdata_sym: B::SymId,
    func_sym: B::SymId,
    addr32nb: u16,
    seh: &MsvcSehFuncInfo,
    sym_map: &FxHashMap<ObjSymbolId, B::SymId>,
) -> Result<u64, ObjectError> {
    // 1. Emit UnwindMapEntry array (8 bytes each).
    let unwind_map_off = if !seh.unwind_map.is_empty() {
        let mut first_off = None;
        for entry in &seh.unwind_map {
            let mut raw = [0u8; 8];
            raw[0..4].copy_from_slice(&entry.to_state.to_le_bytes());
            let off = obj.append_section_data(xdata_sec, &raw, 4);
            if first_off.is_none() {
                first_off = Some(off);
            }
            if let Some(action_id) = entry.action {
                let action_sym = resolve_sym(sym_map, action_id)?;
                obj.add_relocation(xdata_sec, off + 4, action_sym, addr32nb, 0)?;
            }
        }
        first_off
    } else {
        None
    };

    // 2. Emit HandlerType arrays for each TryBlock (20 bytes each).
    let mut handler_array_offs: Vec<Option<u64>> = Vec::with_capacity(seh.try_blocks.len());
    for tb in &seh.try_blocks {
        if tb.handlers.is_empty() {
            handler_array_offs.push(None);
            continue;
        }
        let mut first_off = None;
        for h in &tb.handlers {
            let mut raw = [0u8; 20];
            raw[0..4].copy_from_slice(&h.adjectives.to_le_bytes());
            // 4..8: dispType (reloc if type_desc is Some)
            raw[8..12].copy_from_slice(&h.catch_obj_disp.to_le_bytes());
            // 12..16: dispOfHandler (reloc to catch_handler)
            raw[16..20].copy_from_slice(&h.disp_frame.to_le_bytes());
            let off = obj.append_section_data(xdata_sec, &raw, 4);
            if first_off.is_none() {
                first_off = Some(off);
            }
            if let Some(td_id) = h.type_desc {
                let td_sym = resolve_sym(sym_map, td_id)?;
                obj.add_relocation(xdata_sec, off + 4, td_sym, addr32nb, 0)?;
            }
            let handler_sym = resolve_sym(sym_map, h.catch_handler)?;
            obj.add_relocation(xdata_sec, off + 12, handler_sym, addr32nb, 0)?;
        }
        handler_array_offs.push(first_off);
    }

    // 3. Emit TryBlockMapEntry array (20 bytes each).
    let try_block_map_off = if !seh.try_blocks.is_empty() {
        let mut first_off = None;
        for (tb, &h_off) in seh.try_blocks.iter().zip(handler_array_offs.iter()) {
            let mut raw = [0u8; 20];
            raw[0..4].copy_from_slice(&tb.try_low.to_le_bytes());
            raw[4..8].copy_from_slice(&tb.try_high.to_le_bytes());
            raw[8..12].copy_from_slice(&tb.catch_high.to_le_bytes());
            raw[12..16].copy_from_slice(&(tb.handlers.len() as i32).to_le_bytes());
            let off = obj.append_section_data(xdata_sec, &raw, 4);
            if first_off.is_none() {
                first_off = Some(off);
            }
            if let Some(array_off) = h_off {
                obj.add_relocation(xdata_sec, off + 16, xdata_sym, addr32nb, array_off as i64)?;
            }
        }
        first_off
    } else {
        None
    };

    // 4. Emit IPtoStateMapEntry array (8 bytes each).
    let ip_to_state_off = if !seh.ip_to_state.is_empty() {
        let mut first_off = None;
        for entry in &seh.ip_to_state {
            let mut raw = [0u8; 8];
            raw[4..8].copy_from_slice(&entry.state.to_le_bytes());
            let off = obj.append_section_data(xdata_sec, &raw, 4);
            if first_off.is_none() {
                first_off = Some(off);
            }
            obj.add_relocation(xdata_sec, off, func_sym, addr32nb, i64::from(entry.ip_offset))?;
        }
        first_off
    } else {
        None
    };

    // 5. Emit 40-byte FuncInfo header.
    let mut fi = [0u8; 40];
    fi[0..4].copy_from_slice(&seh.magic_number.to_le_bytes());
    fi[4..8].copy_from_slice(&seh.max_state.to_le_bytes());
    // 8..12: dispUnwindMap
    fi[12..16].copy_from_slice(&(seh.try_blocks.len() as u32).to_le_bytes());
    // 16..20: dispTryBlockMap
    fi[20..24].copy_from_slice(&(seh.ip_to_state.len() as u32).to_le_bytes());
    // 24..28: dispIPtoStateMap
    fi[28..32].copy_from_slice(&seh.disp_unwind_help.to_le_bytes());
    // 32..36: dispESTypeList = 0
    fi[36..40].copy_from_slice(&seh.eh_flags.to_le_bytes());

    let fi_off = obj.append_section_data(xdata_sec, &fi, 4);
    if let Some(um_off) = unwind_map_off {
        obj.add_relocation(xdata_sec, fi_off + 8, xdata_sym, addr32nb, um_off as i64)?;
    }
    if let Some(tb_off) = try_block_map_off {
        obj.add_relocation(xdata_sec, fi_off + 16, xdata_sym, addr32nb, tb_off as i64)?;
    }
    if let Some(ip_off) = ip_to_state_off {
        obj.add_relocation(xdata_sec, fi_off + 24, xdata_sym, addr32nb, ip_off as i64)?;
    }

    Ok(fi_off)
}

/// Serializes an Itanium DWARF LSDA inline into COFF `.xdata` immediately after
/// the 4-byte `ExceptionHandler` RVA for Windows GNU / `gnullvm` GCC SEH
/// (`__gcc_personality_seh0`), emitting `IMAGE_REL_AMD64_REL32` /
/// `IMAGE_REL_ARM64_REL32` relocations with implicit `+4` addend for non-null
/// `type_table` entries (`DW_EH_PE_pcrel | DW_EH_PE_sdata4`).
pub(super) fn emit_coff_gcc_seh_lsda<B: CoffBackend>(
    arch: Arch,
    obj: &mut B,
    xdata_sec: B::SecId,
    lsda: &ItaniumLsda,
    sym_map: &FxHashMap<ObjSymbolId, B::SymId>,
) -> Result<(), ObjectError> {
    let rel32_typ = match arch {
        Arch::X86_64 => coff::IMAGE_REL_AMD64_REL32,
        Arch::AArch64 => coff::IMAGE_REL_ARM64_REL32,
        Arch::Wasm32 => {
            return Err(ObjectError::EmitError(
                "COFF GCC SEH LSDA is unsupported for wasm32".into(),
            ));
        }
    };
    let built = build_itanium_lsda(lsda, ObjectFormat::Coff);
    // `ExceptionHandler` is 4-byte aligned and 4 bytes long, so aligning to 4 places
    // the LSDA immediately adjacent with zero gap and preserves 4-byte TType alignment.
    let lsda_base = obj.append_section_data(xdata_sec, &built.bytes, 4);
    for r in built.relocs {
        let EhRelocTarget::Symbol(sym_id) = r.target else {
            return Err(ObjectError::EmitError(
                "unexpected non-symbol relocation target in COFF GCC SEH LSDA".into(),
            ));
        };
        let target_sym = resolve_sym(sym_map, sym_id)?;
        let rel_off = lsda_base.checked_add(u64::from(r.offset)).ok_or_else(|| {
            ObjectError::EmitError("COFF GCC SEH LSDA relocation offset overflow".into())
        })?;
        // Both `StdCoffBackend` and `BigObjWriter` add the COFF `+4` REL32 bias when
        // `addend == 0`, writing `+4` into the 4-byte slot so `S + 4 - (P + 4) = S - P`.
        obj.add_relocation(xdata_sec, rel_off, target_sym, rel32_typ, r.addend)?;
    }
    Ok(())
}

/// Maps a format-neutral [`RelocKind`] to its PE/COFF relocation type and bias-adjusted addend.
pub(super) fn map_coff_reloc(
    owner: ObjSymbolId,
    arch: Arch,
    kind: RelocKind,
    addend: i64,
) -> Result<(u16, i64), ObjectError> {
    let sub_bias = |bias: i64| -> Result<i64, ObjectError> {
        addend.checked_sub(bias).ok_or_else(|| {
            ObjectError::InvalidRelocationAddend {
                symbol: owner,
                kind,
                addend,
                reason: format!("addend underflows when subtracting COFF PC-relative bias {bias}"),
            }
        })
    };

    // Note: `object::write::coff_adjust_addend` adds +4 for REL32, +5..+9 for REL32_1..5,
    // and 0 for ADDR64/ADDR32/ADDR32NB/SECREL/SECTION/ARM64 branch/page/TLS relocs.
    let pair = match (arch, kind) {
        (Arch::X86_64, RelocKind::Abs64 | RelocKind::CoffAddr64) => {
            (coff::IMAGE_REL_AMD64_ADDR64, addend)
        }
        (Arch::X86_64, RelocKind::Abs32) => (coff::IMAGE_REL_AMD64_ADDR32, addend),
        (Arch::X86_64, RelocKind::CoffAddr32Nb) => (coff::IMAGE_REL_AMD64_ADDR32NB, addend),
        (Arch::X86_64, RelocKind::CoffSecRel) => (coff::IMAGE_REL_AMD64_SECREL, addend),
        (Arch::X86_64, RelocKind::CoffSection) => (coff::IMAGE_REL_AMD64_SECTION, 0),
        (Arch::X86_64, RelocKind::PcRel32) => (coff::IMAGE_REL_AMD64_REL32, addend),
        (Arch::X86_64, RelocKind::CallRel32 | RelocKind::CoffRel32) => {
            (coff::IMAGE_REL_AMD64_REL32, sub_bias(4)?)
        }
        (Arch::X86_64, RelocKind::PcRel32Off1 | RelocKind::CoffRel32Off1) => {
            (coff::IMAGE_REL_AMD64_REL32_1, sub_bias(5)?)
        }
        (Arch::X86_64, RelocKind::PcRel32Off2 | RelocKind::CoffRel32Off2) => {
            (coff::IMAGE_REL_AMD64_REL32_2, sub_bias(6)?)
        }
        (Arch::X86_64, RelocKind::PcRel32Off3 | RelocKind::CoffRel32Off3) => {
            (coff::IMAGE_REL_AMD64_REL32_3, sub_bias(7)?)
        }
        (Arch::X86_64, RelocKind::PcRel32Off4 | RelocKind::CoffRel32Off4) => {
            (coff::IMAGE_REL_AMD64_REL32_4, sub_bias(8)?)
        }
        (Arch::X86_64, RelocKind::PcRel32Off5 | RelocKind::CoffRel32Off5) => {
            (coff::IMAGE_REL_AMD64_REL32_5, sub_bias(9)?)
        }

        (Arch::AArch64, RelocKind::Abs64 | RelocKind::CoffAddr64) => {
            (coff::IMAGE_REL_ARM64_ADDR64, addend)
        }
        (Arch::AArch64, RelocKind::Abs32) => (coff::IMAGE_REL_ARM64_ADDR32, addend),
        (Arch::AArch64, RelocKind::CoffAddr32Nb) => (coff::IMAGE_REL_ARM64_ADDR32NB, addend),
        (Arch::AArch64, RelocKind::CoffSecRel) => (coff::IMAGE_REL_ARM64_SECREL, addend),
        (Arch::AArch64, RelocKind::CoffSection) => (coff::IMAGE_REL_ARM64_SECTION, 0),
        (Arch::AArch64, RelocKind::PcRel32) => (coff::IMAGE_REL_ARM64_REL32, addend),
        (Arch::AArch64, RelocKind::CoffRel32) => (coff::IMAGE_REL_ARM64_REL32, sub_bias(4)?),
        (
            Arch::AArch64,
            RelocKind::Arm64Branch26 | RelocKind::Arm64Call26 | RelocKind::CoffArm64Branch26,
        ) => (coff::IMAGE_REL_ARM64_BRANCH26, 0),
        (Arch::AArch64, RelocKind::Arm64Page21 | RelocKind::CoffArm64PageBaseRel21) => {
            (coff::IMAGE_REL_ARM64_PAGEBASE_REL21, 0)
        }
        (Arch::AArch64, RelocKind::Arm64PageOff12 | RelocKind::CoffArm64PageOffset12A) => {
            (coff::IMAGE_REL_ARM64_PAGEOFFSET_12A, 0)
        }
        (
            Arch::AArch64,
            RelocKind::Arm64PageOff12LdSt1
            | RelocKind::Arm64PageOff12LdSt2
            | RelocKind::Arm64PageOff12LdSt4
            | RelocKind::Arm64PageOff12LdSt8
            | RelocKind::Arm64PageOff12LdSt16
            | RelocKind::CoffArm64PageOffset12L,
        ) => (coff::IMAGE_REL_ARM64_PAGEOFFSET_12L, 0),
        (Arch::AArch64, RelocKind::CoffArm64SecRelLow12A) => {
            (coff::IMAGE_REL_ARM64_SECREL_LOW12A, 0)
        }
        (Arch::AArch64, RelocKind::CoffArm64SecRelHigh12A) => {
            (coff::IMAGE_REL_ARM64_SECREL_HIGH12A, 0)
        }
        (Arch::AArch64, RelocKind::CoffArm64SecRelLow12L) => {
            (coff::IMAGE_REL_ARM64_SECREL_LOW12L, 0)
        }

        _ => {
            return Err(ObjectError::EmitError(format!(
                "unsupported COFF relocation {kind:?} on {arch}"
            )));
        }
    };
    Ok(pair)
}
