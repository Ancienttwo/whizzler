//! Extended PE32+ (Windows ARM64 `IMAGE_FILE_MACHINE_ARM64 = 0xAA64`) delta
//! patcher helpers supporting [`crate::aarch64_pe`]:
//! - GuardCF fail-closed detection (`IMAGE_DLLCHARACTERISTICS_GUARD_CF` + `LoadConfig.GuardFlags`)
//! - PE Import Directory (`IMAGE_DIRECTORY_ENTRY_IMPORT` / IAT / `__imp_*`) parsing
//! - 8-byte ARM64 `.pdata` (`BeginAddress`, `UnwindData`) packed & extended `.xdata` state
//! - `BASERELOC` reset & DIR64 base-relocation block rebuilding
//! - Complete COFF ARM64 relocation applicator (`BRANCH26`, `PAGEBASE_REL21`,
//!   `PAGEOFFSET_12A`/`12L`, `SECREL*`, `SECTION`, `ADDR64`, `ADDR32NB`, `REL32`)
//! - Identical-content `.rdata` redefinition reuse & fail-closed validation
//! - Root classification, zero-trampoline leaf in-place patching, & `require_unwind`

use std::fs;
use std::io::{Read, Seek, SeekFrom};

use object::pe;
use object::{
    Object as _, ObjectSection as _, ObjectSymbol as _, RelocationFlags, RelocationTarget,
    SectionIndex, SymbolIndex, SymbolKind,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::PatchError;
use crate::aarch64_elf_reloc::{ARM64_BRK0, encode_adrp_insn, fill_arm64_word};
use crate::aarch64_pe::Arm64PeInfo;
use crate::x86_64_pe::{
    IMAGE_REL_BASED_DIR64, PeBaseBinarySymbols, PePatchOptions, SymLookup, TargetBucket,
    classify_coff_section, read_le_u32, read_le_u64,
};
use crate::x86_64_pe_ext::{
    ComdatDedupPlan, DeltaRefSummary, PeFuncSpan, PeIatTable, PendingPeInPlace,
    encode_dir64_base_relocs,
};
use crate::x86_64_pe_ext2::{
    ParsedCoffObj, PeExportTable, PeSectionSpan, ReusedRdataPlan, parse_pe_exports_from_file_spans,
    validate_coff_section_align,
};

const IMAGE_ORDINAL_FLAG64: u64 = 1u64 << 63;
const IMAGE_REL_BASED_ABSOLUTE: u16 = 0;
const IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE: u16 = 0x0040;
const LOAD_CONFIG_GUARD_FLAGS_OFF: usize = 144;
const LOAD_CONFIG_MIN_GUARD_CF_SIZE: usize = 148;

// ---------------------------------------------------------------------------
// Control Flow Guard (`GuardCF`) Fail-Closed Detection
// ---------------------------------------------------------------------------

pub(crate) fn is_arm64_pe_guard_cf_active(
    pe: &Arm64PeInfo,
    exe_file: &mut fs::File,
    file_len: usize,
) -> Result<bool, PatchError> {
    if (pe.dll_characteristics & pe::IMAGE_DLLCHARACTERISTICS_GUARD_CF) == 0 {
        return Ok(false);
    }
    if pe.load_config_rva == 0 || pe.load_config_size == 0 {
        return Ok(false);
    }
    let Some(lc_off) = pe.rva_to_file_off(pe.load_config_rva) else {
        return Err(PatchError::format(
            "PE has IMAGE_DLLCHARACTERISTICS_GUARD_CF set but Load Config Directory RVA is unmapped",
        ));
    };
    if lc_off.checked_add(4).is_none_or(|end| end > file_len) {
        return Err(PatchError::format(
            "PE Load Config Directory header exceeds file bounds",
        ));
    }
    let mut size_buf = [0u8; 4];
    exe_file
        .seek(SeekFrom::Start(lc_off as u64))
        .and_then(|_| exe_file.read_exact(&mut size_buf))
        .map_err(|e| PatchError::io("read PE Load Config Directory size", e))?;
    let declared_size = u32::from_le_bytes(size_buf) as usize;
    let effective_size = declared_size.min(pe.load_config_size as usize);
    if effective_size < LOAD_CONFIG_MIN_GUARD_CF_SIZE {
        return Ok(false);
    }
    let flags_off = lc_off
        .checked_add(LOAD_CONFIG_GUARD_FLAGS_OFF)
        .ok_or_else(|| PatchError::format("PE Load Config GuardFlags offset overflow"))?;
    if flags_off.checked_add(4).is_none_or(|end| end > file_len) {
        return Err(PatchError::format(
            "PE Load Config GuardFlags exceeds file bounds",
        ));
    }
    let mut flags_buf = [0u8; 4];
    exe_file
        .seek(SeekFrom::Start(flags_off as u64))
        .and_then(|_| exe_file.read_exact(&mut flags_buf))
        .map_err(|e| PatchError::io("read PE Load Config GuardFlags", e))?;
    let guard_flags = u32::from_le_bytes(flags_buf);
    Ok((guard_flags & pe::IMAGE_GUARD_CF_INSTRUMENTED) != 0)
}

pub(crate) fn ensure_arm64_pe_guard_cf_safe(
    pe: &Arm64PeInfo,
    exe_file: &mut fs::File,
    file_len: usize,
    coffs: &[ParsedCoffObj<'_>],
    skipped_sections: &FxHashSet<(usize, SectionIndex)>,
    trampoline_specs: &[(String, PeFuncSpan, SymLookup)],
) -> Result<(), PatchError> {
    if !is_arm64_pe_guard_cf_active(pe, exe_file, file_len)? {
        return Ok(());
    }
    if !trampoline_specs.is_empty() {
        return Err(PatchError::format(
            "base ARM64 PE has Control Flow Guard (GuardCF) enabled (IMAGE_DLLCHARACTERISTICS_GUARD_CF | IMAGE_GUARD_CF_INSTRUMENTED); patching introduces trampoline targets in .wztxt outside the base GuardCF table",
        ));
    }
    for (obj_idx, cf) in coffs.iter().enumerate() {
        for sec in cf.sections() {
            if skipped_sections.contains(&(obj_idx, sec.index())) {
                continue;
            }
            let Ok(Some(bucket)) = classify_coff_section(&sec) else {
                continue;
            };
            if !matches!(bucket, TargetBucket::Text | TargetBucket::Data) {
                continue;
            }
            for (_off, rel) in sec.relocations() {
                if let RelocationFlags::Coff { typ } = rel.flags()
                    && matches!(typ, pe::IMAGE_REL_ARM64_ADDR64 | pe::IMAGE_REL_ARM64_ADDR32)
                {
                    return Err(PatchError::format(
                        "base ARM64 PE has Control Flow Guard (GuardCF) enabled; delta object introduces new indirect address-taken targets",
                    ));
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// PE32+ Import Directory (`IMAGE_DIRECTORY_ENTRY_IMPORT` / IAT) Parser
// ---------------------------------------------------------------------------

trait Arm64PeReader {
    fn read_slice(&mut self, file_off: usize, len: usize) -> Option<Vec<u8>>;
    fn read_cstr(&mut self, file_off: usize, max_len: usize) -> Option<String>;
}

struct SliceReader<'a> {
    buf: &'a [u8],
}

impl Arm64PeReader for SliceReader<'_> {
    fn read_slice(&mut self, file_off: usize, len: usize) -> Option<Vec<u8>> {
        let end = file_off.checked_add(len)?;
        self.buf.get(file_off..end).map(|s| s.to_vec())
    }

    fn read_cstr(&mut self, file_off: usize, max_len: usize) -> Option<String> {
        let slice = self.buf.get(file_off..)?;
        let capped = &slice[..slice.len().min(max_len)];
        let nul = capped.iter().position(|&b| b == 0)?;
        std::str::from_utf8(&capped[..nul]).ok().map(str::to_owned)
    }
}

struct FileReader<'a> {
    file: &'a mut fs::File,
    file_len: usize,
    sections: &'a [PeSectionSpan],
    cache: FxHashMap<usize, Vec<u8>>,
}

impl FileReader<'_> {
    fn load_section_for_off(&mut self, file_off: usize) -> Option<(usize, usize)> {
        let (idx, sec) = self.sections.iter().enumerate().find(|(_, s)| {
            let start = s.pointer_to_raw_data as usize;
            let end = start.saturating_add(s.size_of_raw_data as usize);
            (start..end).contains(&file_off) && end <= self.file_len
        })?;
        let start = sec.pointer_to_raw_data as usize;
        if let std::collections::hash_map::Entry::Vacant(e) = self.cache.entry(idx) {
            let mut data = vec![0u8; sec.size_of_raw_data as usize];
            if self
                .file
                .seek(SeekFrom::Start(start as u64))
                .and_then(|_| self.file.read_exact(&mut data))
                .is_err()
            {
                return None;
            }
            e.insert(data);
        }
        Some((idx, start))
    }
}

impl Arm64PeReader for FileReader<'_> {
    fn read_slice(&mut self, file_off: usize, len: usize) -> Option<Vec<u8>> {
        let (idx, start) = self.load_section_for_off(file_off)?;
        let rel = file_off - start;
        let end = rel.checked_add(len)?;
        self.cache.get(&idx)?.get(rel..end).map(|s| s.to_vec())
    }

    fn read_cstr(&mut self, file_off: usize, max_len: usize) -> Option<String> {
        let (idx, start) = self.load_section_for_off(file_off)?;
        let rel = file_off - start;
        let slice = self.cache.get(&idx)?.get(rel..)?;
        let capped = &slice[..slice.len().min(max_len)];
        let nul = capped.iter().position(|&b| b == 0)?;
        std::str::from_utf8(&capped[..nul]).ok().map(str::to_owned)
    }
}

fn parse_iat_with_reader(pe: &Arm64PeInfo, reader: &mut impl Arm64PeReader) -> PeIatTable {
    let mut table = PeIatTable::default();
    if pe.import_rva == 0 || pe.import_size < 20 {
        return table;
    }
    let Some(desc_file_off) = pe.rva_to_file_off(pe.import_rva) else {
        return table;
    };
    let max_descs = (pe.import_size as usize) / 20;
    let Some(desc_bytes) = reader.read_slice(desc_file_off, max_descs * 20) else {
        return table;
    };

    for i in 0..max_descs {
        let base = i * 20;
        let Ok(orig_first_thunk) = read_le_u32(&desc_bytes, base) else {
            break;
        };
        let Ok(name_rva) = read_le_u32(&desc_bytes, base + 12) else {
            break;
        };
        let Ok(first_thunk) = read_le_u32(&desc_bytes, base + 16) else {
            break;
        };
        if orig_first_thunk == 0 && name_rva == 0 && first_thunk == 0 {
            break;
        }
        if first_thunk == 0 {
            continue;
        }
        let lookup_rva = if orig_first_thunk != 0 {
            orig_first_thunk
        } else {
            first_thunk
        };

        const MAX_THUNKS_PER_DLL: u32 = 65_536;
        for t_idx in 0..MAX_THUNKS_PER_DLL {
            let Some(thunk_rva) = lookup_rva.checked_add(t_idx * 8) else {
                break;
            };
            let Some(thunk_off) = pe.rva_to_file_off(thunk_rva) else {
                break;
            };
            let Some(raw) = reader.read_slice(thunk_off, 8) else {
                break;
            };
            let Ok(thunk_val) = read_le_u64(&raw, 0) else {
                break;
            };
            if thunk_val == 0 {
                break;
            }
            if (thunk_val & IMAGE_ORDINAL_FLAG64) != 0 {
                continue;
            }
            let Ok(hint_name_rva) = u32::try_from(thunk_val & 0x7FFF_FFFF) else {
                continue;
            };
            let Some(name_rva_adj) = hint_name_rva.checked_add(2) else {
                continue;
            };
            let Some(name_off) = pe.rva_to_file_off(name_rva_adj) else {
                continue;
            };
            let Some(sym_name) = reader.read_cstr(name_off, 1024) else {
                continue;
            };
            if sym_name.is_empty() {
                continue;
            }
            let Some(iat_slot_rva) = first_thunk.checked_add(t_idx * 8) else {
                break;
            };
            table
                .imp_rvas
                .entry(format!("__imp_{sym_name}"))
                .or_insert(iat_slot_rva);
            table.bare_rvas.entry(sym_name).or_insert(iat_slot_rva);
        }
    }
    table
}

pub(crate) fn parse_arm64_pe_iat_from_bytes(pe: &Arm64PeInfo, buf: &[u8]) -> PeIatTable {
    let mut reader = SliceReader { buf };
    parse_iat_with_reader(pe, &mut reader)
}

pub(crate) fn parse_arm64_pe_iat_from_file(
    pe: &Arm64PeInfo,
    file: &mut fs::File,
    file_len: usize,
) -> PeIatTable {
    let mut reader = FileReader {
        file,
        file_len,
        sections: &pe.sections,
        cache: FxHashMap::default(),
    };
    parse_iat_with_reader(pe, &mut reader)
}

pub(crate) fn lookup_arm64_pe_base_sym_raw(
    symidx: Option<&PeBaseBinarySymbols>,
    exports_cache: &mut Option<PeExportTable>,
    pe: &Arm64PeInfo,
    exe_file: &mut fs::File,
    file_len: usize,
    name: &str,
    obj_stem: Option<&str>,
) -> Option<SymLookup> {
    if let Some(idx) = symidx
        && let Some(sym) = idx.lookup_raw_with_provenance(name, obj_stem)
    {
        return Some(sym);
    }
    if pe.export_rva == 0 || pe.export_size == 0 {
        return None;
    }
    let exports = exports_cache.get_or_insert_with(|| {
        parse_pe_exports_from_file_spans(
            pe.export_rva,
            pe.export_size,
            &pe.sections,
            exe_file,
            file_len,
        )
    });
    exports.lookup_as_sym(name)
}

pub(crate) fn lookup_arm64_pe_base_sym(
    symidx: Option<&PeBaseBinarySymbols>,
    exports_cache: &mut Option<PeExportTable>,
    pe: &Arm64PeInfo,
    exe_file: &mut fs::File,
    file_len: usize,
    name: &str,
    obj_stem: Option<&str>,
) -> Option<SymLookup> {
    lookup_arm64_pe_base_sym_raw(
        symidx,
        exports_cache,
        pe,
        exe_file,
        file_len,
        name,
        obj_stem,
    )
    .filter(|s| !s.ambiguous())
}

// ---------------------------------------------------------------------------
// Windows ARM64 8-Byte `.pdata` State & `BASERELOC` Reset Helpers
// ---------------------------------------------------------------------------

/// Base Windows ARM64 `.pdata` (`IMAGE_ARM64_RUNTIME_FUNCTION_ENTRY`: 8 bytes
/// each: `(BeginAddress, UnwindData)`) stripped of any prior `.wztxt` delta
/// entries for idempotent sequential re-patching.
#[derive(Debug, Default)]
pub(crate) struct Arm64BasePdataState {
    /// Surviving base `(begin_rva, unwind_data, estimated_end_rva)` sorted by `begin_rva`.
    pub(crate) base_entries: Vec<(u32, u32, u32)>,
    pub(crate) had_prior_delta: bool,
}

impl Arm64BasePdataState {
    pub(crate) fn base_byte_len(&self) -> u32 {
        (self.base_entries.len() * 8) as u32
    }

    pub(crate) fn overlaps_range(&self, start: u32, end: u32) -> bool {
        let idx = self.base_entries.partition_point(|&(b, _, _)| b < end);
        if idx > 0 {
            let &(b, _, e) = &self.base_entries[idx - 1];
            if b < end && e > start {
                return true;
            }
        }
        if idx < self.base_entries.len() {
            let &(b, _, e) = &self.base_entries[idx];
            if b < end && e > start {
                return true;
            }
        }
        false
    }
}

/// Read the active Windows ARM64 8-byte `.pdata` table and strip any entries
/// from an earlier delta patch whose `BeginAddress` falls within `.wztxt`.
pub(crate) fn read_arm64_base_pdata_state(
    pe: &Arm64PeInfo,
    wztxt: &PeSectionSpan,
    wzpda: &PeSectionSpan,
    exe_file: &mut fs::File,
    file_len: usize,
) -> Result<Arm64BasePdataState, PatchError> {
    if pe.exception_size == 0 || pe.exception_rva == 0 {
        return Ok(Arm64BasePdataState::default());
    }
    if !pe.exception_size.is_multiple_of(8) {
        return Err(PatchError::format(
            "base ARM64 PE EXCEPTION directory size is not a multiple of 8",
        ));
    }
    let src_off = if pe.exception_rva == wzpda.virtual_address {
        wzpda.pointer_to_raw_data as usize
    } else if let Some(off) = pe.rva_to_file_off(pe.exception_rva) {
        off
    } else {
        wzpda.pointer_to_raw_data as usize
    };
    let len = pe.exception_size as usize;
    if src_off.checked_add(len).is_none_or(|end| end > file_len) {
        return Err(PatchError::format(
            "ARM64 PE EXCEPTION directory exceeds file bounds",
        ));
    }
    let mut raw = vec![0u8; len];
    exe_file
        .seek(SeekFrom::Start(src_off as u64))
        .and_then(|_| exe_file.read_exact(&mut raw))
        .map_err(|e| PatchError::io("read ARM64 PE .pdata", e))?;

    let wztxt_start = wztxt.virtual_address;
    let wztxt_end = wztxt
        .virtual_address
        .saturating_add(wztxt.virtual_size.max(wztxt.size_of_raw_data));

    let mut raw_pairs: Vec<(u32, u32)> = Vec::with_capacity(len / 8);
    let mut had_prior_delta = false;
    for chunk in raw.as_chunks::<8>().0 {
        let begin = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let unwind = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        if (wztxt_start..wztxt_end).contains(&begin) {
            had_prior_delta = true;
        } else {
            raw_pairs.push((begin, unwind));
        }
    }
    raw_pairs.sort_unstable_by_key(|&(b, _)| b);

    let mut base_entries = Vec::with_capacity(raw_pairs.len());
    for (idx, &(begin, unwind)) in raw_pairs.iter().enumerate() {
        let func_bytes = if (unwind & 0x3) != 0 {
            // Packed unwind: bits [12:2] = FunctionLength in 4-byte instructions.
            ((unwind >> 2) & 0x7FF) * 4
        } else if let Some(xdata_off) = pe.rva_to_file_off(unwind)
            && xdata_off.checked_add(4).is_some_and(|e| e <= file_len)
        {
            let mut hdr_buf = [0u8; 4];
            if exe_file
                .seek(SeekFrom::Start(xdata_off as u64))
                .and_then(|_| exe_file.read_exact(&mut hdr_buf))
                .is_ok()
            {
                let xhdr = u32::from_le_bytes(hdr_buf);
                (xhdr & 0x3_FFFF) * 4
            } else {
                0
            }
        } else {
            0
        };
        let end = if func_bytes > 0 {
            begin.saturating_add(func_bytes)
        } else if let Some(&(next_begin, _)) = raw_pairs.get(idx + 1)
            && next_begin > begin
        {
            next_begin
        } else {
            begin.saturating_add(4)
        };
        base_entries.push((begin, unwind, end));
    }

    Ok(Arm64BasePdataState {
        base_entries,
        had_prior_delta,
    })
}

pub(crate) fn arm64_pdata_entry_targets_skipped_section(
    cf: &ParsedCoffObj<'_>,
    obj_idx: usize,
    pdata_sec: &object::Section<'_, '_>,
    entry_off: usize,
    skipped_sections: &FxHashSet<(usize, SectionIndex)>,
) -> bool {
    if skipped_sections.is_empty() {
        return false;
    }
    for (rel_off, rel) in pdata_sec.relocations() {
        let off = rel_off as usize;
        if !(entry_off..entry_off + 8).contains(&off) {
            continue;
        }
        if let RelocationTarget::Symbol(sym_idx) = rel.target()
            && let Ok(sym) = cf.symbol_by_index(sym_idx)
            && let Some(sec_idx) = sym.section_index()
            && skipped_sections.contains(&(obj_idx, sec_idx))
        {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone)]
struct BaseRelocBlock {
    page_rva: u32,
    raw_bytes: Vec<u8>,
    entries: Vec<u16>,
    verbatim: bool,
}

#[derive(Debug, Default)]
pub(crate) struct Arm64BaseRelocState {
    blocks: Vec<BaseRelocBlock>,
    base_rvas: FxHashSet<u32>,
    pub(crate) had_prior_delta: bool,
}

impl Arm64BaseRelocState {
    pub(crate) fn has_reloc_in_range(&self, start: u32, end: u32) -> bool {
        self.base_rvas
            .iter()
            .any(|&rva| (start..end).contains(&rva))
    }

    pub(crate) fn has_reloc_at(&self, rva: u32) -> bool {
        self.base_rvas.contains(&rva)
    }

    pub(crate) fn count_relocs_in_range(&self, start: u32, end: u32) -> usize {
        self.base_rvas
            .iter()
            .filter(|&&rva| (start..end).contains(&rva))
            .count()
    }

    pub(crate) fn rebuild_wzrel(
        &self,
        overwritten_text_ranges: &[(u32, u32)],
        new_dir64_rvas: &[u32],
    ) -> (Vec<u8>, bool) {
        let mut out = Vec::new();
        let mut kept_dir64: FxHashSet<u32> = FxHashSet::default();
        let mut modified = self.had_prior_delta;

        for blk in &self.blocks {
            let mut needs_filter = !blk.verbatim;
            if !needs_filter && !overwritten_text_ranges.is_empty() {
                for &e in &blk.entries {
                    let typ = e >> 12;
                    if typ == IMAGE_REL_BASED_ABSOLUTE {
                        continue;
                    }
                    let rva = blk.page_rva.wrapping_add((e & 0x0FFF) as u32);
                    if overwritten_text_ranges
                        .iter()
                        .any(|&(s, en)| (s..en).contains(&rva))
                    {
                        needs_filter = true;
                        break;
                    }
                }
            }
            if !needs_filter {
                out.extend_from_slice(&blk.raw_bytes);
                for &e in &blk.entries {
                    if (e >> 12) == IMAGE_REL_BASED_DIR64 {
                        kept_dir64.insert(blk.page_rva.wrapping_add((e & 0x0FFF) as u32));
                    }
                }
                continue;
            }
            modified = true;
            let mut filtered: Vec<u16> = Vec::new();
            for &e in &blk.entries {
                let typ = e >> 12;
                if typ == IMAGE_REL_BASED_ABSOLUTE {
                    continue;
                }
                let rva = blk.page_rva.wrapping_add((e & 0x0FFF) as u32);
                if overwritten_text_ranges
                    .iter()
                    .any(|&(s, en)| (s..en).contains(&rva))
                {
                    continue;
                }
                if typ == IMAGE_REL_BASED_DIR64 {
                    kept_dir64.insert(rva);
                }
                filtered.push(e);
            }
            if filtered.is_empty() {
                continue;
            }
            if !filtered.len().is_multiple_of(2) {
                filtered.push(0);
            }
            let block_size = (8 + filtered.len() * 2) as u32;
            out.extend_from_slice(&blk.page_rva.to_le_bytes());
            out.extend_from_slice(&block_size.to_le_bytes());
            for e in filtered {
                out.extend_from_slice(&e.to_le_bytes());
            }
        }

        let fresh_rvas: Vec<u32> = new_dir64_rvas
            .iter()
            .copied()
            .filter(|rva| !kept_dir64.contains(rva))
            .collect();
        if !fresh_rvas.is_empty() {
            modified = true;
            out.extend_from_slice(&encode_dir64_base_relocs(&fresh_rvas));
        }
        (out, modified)
    }
}

pub(crate) fn read_arm64_base_reloc_state(
    pe: &Arm64PeInfo,
    wztxt: &PeSectionSpan,
    wzdat: &PeSectionSpan,
    wzrel: &PeSectionSpan,
    exe_file: &mut fs::File,
    file_len: usize,
) -> Result<Arm64BaseRelocState, PatchError> {
    if pe.basereloc_size == 0 || pe.basereloc_rva == 0 {
        return Ok(Arm64BaseRelocState::default());
    }
    let src_off = if pe.basereloc_rva == wzrel.virtual_address {
        wzrel.pointer_to_raw_data as usize
    } else if let Some(off) = pe.rva_to_file_off(pe.basereloc_rva) {
        off
    } else {
        wzrel.pointer_to_raw_data as usize
    };
    let len = pe.basereloc_size as usize;
    if src_off.checked_add(len).is_none_or(|end| end > file_len) {
        return Err(PatchError::format(
            "PE BASERELOC directory exceeds file bounds",
        ));
    }
    let mut raw = vec![0u8; len];
    exe_file
        .seek(SeekFrom::Start(src_off as u64))
        .and_then(|_| exe_file.read_exact(&mut raw))
        .map_err(|e| PatchError::io("read PE .reloc", e))?;

    let wztxt_start = wztxt.virtual_address;
    let wztxt_end = wztxt
        .virtual_address
        .saturating_add(wztxt.virtual_size.max(wztxt.size_of_raw_data));
    let wzdat_start = wzdat.virtual_address;
    let wzdat_end = wzdat
        .virtual_address
        .saturating_add(wzdat.virtual_size.max(wzdat.size_of_raw_data));

    let in_wz_slack = |rva: u32| -> bool {
        (wztxt_start..wztxt_end).contains(&rva) || (wzdat_start..wzdat_end).contains(&rva)
    };

    let mut blocks = Vec::new();
    let mut base_rvas = FxHashSet::default();
    let mut had_prior_delta = false;
    let mut pos = 0usize;
    while pos + 8 <= raw.len() {
        let page_rva = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
        let block_size = u32::from_le_bytes(raw[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if block_size < 8 || !block_size.is_multiple_of(2) || pos + block_size > raw.len() {
            break;
        }
        let block_slice = &raw[pos..pos + block_size];
        let mut entries = Vec::with_capacity((block_size - 8) / 2);
        let mut any_stripped = false;
        let mut any_kept_non_abs = false;
        let mut had_non_abs = false;
        for chunk in block_slice[8..].as_chunks::<2>().0 {
            let entry = u16::from_le_bytes(*chunk);
            let typ = entry >> 12;
            if typ == IMAGE_REL_BASED_ABSOLUTE {
                entries.push(entry);
                continue;
            }
            had_non_abs = true;
            let rva = page_rva.wrapping_add((entry & 0x0FFF) as u32);
            if in_wz_slack(rva) {
                any_stripped = true;
                had_prior_delta = true;
            } else {
                any_kept_non_abs = true;
                base_rvas.insert(rva);
                entries.push(entry);
            }
        }
        if !any_stripped {
            blocks.push(BaseRelocBlock {
                page_rva,
                raw_bytes: block_slice.to_vec(),
                entries,
                verbatim: true,
            });
        } else if any_kept_non_abs || !had_non_abs {
            blocks.push(BaseRelocBlock {
                page_rva,
                raw_bytes: Vec::new(),
                entries,
                verbatim: false,
            });
        }
        pos += block_size;
    }

    Ok(Arm64BaseRelocState {
        blocks,
        base_rvas,
        had_prior_delta,
    })
}

// ---------------------------------------------------------------------------
// COFF ARM64 Relocation Applicator
// ---------------------------------------------------------------------------

/// Decode the unsigned-offset load/store access-width shift (`0..=4`) from an
/// AArch64 `LDR`/`STR` instruction word (`size:v:opc`).
fn arm64_ldst_shift(insn: u32) -> u32 {
    let size = (insn >> 30) & 3;
    let v = (insn >> 26) & 1;
    let opc = (insn >> 22) & 3;
    if size == 0 && v == 1 && (opc & 2) != 0 {
        4 // 128-bit SIMD Q register load/store
    } else {
        size
    }
}

/// Apply a single COFF ARM64 relocation (`IMAGE_REL_ARM64_*`) at `patch_off`
/// inside `target_slice` (located at RVA `patch_rva`), targeting `target_rva`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_coff_arm64_reloc(
    pe: &Arm64PeInfo,
    target_slice: &mut [u8],
    patch_off: usize,
    patch_rva: u32,
    r_type: u16,
    target_rva: u32,
    is_pdata: bool,
    dir64_rvas: &mut Vec<u32>,
) -> Result<(), String> {
    match r_type {
        pe::IMAGE_REL_ARM64_ABSOLUTE => Ok(()),
        pe::IMAGE_REL_ARM64_BRANCH26 => {
            if patch_off + 4 > target_slice.len() {
                return Err("ARM64 BRANCH26 relocation out of section bounds".into());
            }
            let insn = u32::from_le_bytes(target_slice[patch_off..patch_off + 4].try_into().unwrap());
            let raw26 = insn & 0x03FF_FFFF;
            let inline_disp = ((((raw26 as i32) << 6) >> 6) as i64) * 4;
            let delta = (target_rva as i64) - (patch_rva as i64) + inline_disp;
            if (delta & 3) != 0 {
                return Err(format!("ARM64 BRANCH26 misaligned displacement {delta}"));
            }
            if !(-(1i64 << 27)..(1i64 << 27)).contains(&delta) {
                return Err(format!(
                    "ARM64 BRANCH26 displacement {delta} exceeds ±128 MiB"
                ));
            }
            let imm26 = ((delta >> 2) as u32) & 0x03FF_FFFF;
            let patched = (insn & 0xFC00_0000) | imm26;
            target_slice[patch_off..patch_off + 4].copy_from_slice(&patched.to_le_bytes());
            Ok(())
        }
        pe::IMAGE_REL_ARM64_PAGEBASE_REL21 => {
            if patch_off + 4 > target_slice.len() {
                return Err("ARM64 PAGEBASE_REL21 relocation out of section bounds".into());
            }
            let insn = u32::from_le_bytes(target_slice[patch_off..patch_off + 4].try_into().unwrap());
            let raw21 = (((insn >> 5) & 0x7_FFFF) << 2) | ((insn >> 29) & 0x3);
            let inline_addend = (((raw21 as i32) << 11) >> 11) as i64;
            let eff_target = u64::try_from((target_rva as i64) + inline_addend)
                .map_err(|_| "ARM64 PAGEBASE_REL21 target RVA underflow".to_string())?;
            let encoded = encode_adrp_insn(insn & 0x1F, patch_rva as u64, eff_target)?;
            let patched = (insn & 0x9F00_001F) | (encoded & !0x9F00_001F);
            target_slice[patch_off..patch_off + 4].copy_from_slice(&patched.to_le_bytes());
            Ok(())
        }
        pe::IMAGE_REL_ARM64_REL21 => {
            if patch_off + 4 > target_slice.len() {
                return Err("ARM64 REL21 relocation out of section bounds".into());
            }
            let insn = u32::from_le_bytes(target_slice[patch_off..patch_off + 4].try_into().unwrap());
            let raw21 = (((insn >> 5) & 0x7_FFFF) << 2) | ((insn >> 29) & 0x3);
            let inline_addend = (((raw21 as i32) << 11) >> 11) as i64;
            let delta = (target_rva as i64) + inline_addend - (patch_rva as i64);
            if !(-(1i64 << 20)..(1i64 << 20)).contains(&delta) {
                return Err(format!("ARM64 REL21 displacement {delta} exceeds ±1 MiB"));
            }
            let imm21 = (delta as u32) & 0x001F_FFFF;
            let immlo = (imm21 & 3) << 29;
            let immhi = ((imm21 >> 2) & 0x7_FFFF) << 5;
            let patched = (insn & 0x9F00_001F) | immlo | immhi;
            target_slice[patch_off..patch_off + 4].copy_from_slice(&patched.to_le_bytes());
            Ok(())
        }
        pe::IMAGE_REL_ARM64_PAGEOFFSET_12A => {
            if patch_off + 4 > target_slice.len() {
                return Err("ARM64 PAGEOFFSET_12A relocation out of section bounds".into());
            }
            let insn = u32::from_le_bytes(target_slice[patch_off..patch_off + 4].try_into().unwrap());
            let inline_off = (insn >> 10) & 0xFFF;
            let eff = target_rva.wrapping_add(inline_off);
            let imm12 = eff & 0xFFF;
            let patched = (insn & 0xFFC0_03FF) | (imm12 << 10);
            target_slice[patch_off..patch_off + 4].copy_from_slice(&patched.to_le_bytes());
            Ok(())
        }
        pe::IMAGE_REL_ARM64_PAGEOFFSET_12L => {
            if patch_off + 4 > target_slice.len() {
                return Err("ARM64 PAGEOFFSET_12L relocation out of section bounds".into());
            }
            let insn = u32::from_le_bytes(target_slice[patch_off..patch_off + 4].try_into().unwrap());
            let shift = arm64_ldst_shift(insn);
            let inline_bytes = ((insn >> 10) & 0xFFF) << shift;
            let eff = target_rva.wrapping_add(inline_bytes);
            let align_mask = (1u32 << shift) - 1;
            if (eff & align_mask) != 0 {
                return Err(format!(
                    "ARM64 PAGEOFFSET_12L misaligned RVA {eff:#x} for shift {shift}"
                ));
            }
            let imm12 = (eff & 0xFFF) >> shift;
            let patched = (insn & 0xFFC0_03FF) | (imm12 << 10);
            target_slice[patch_off..patch_off + 4].copy_from_slice(&patched.to_le_bytes());
            Ok(())
        }
        pe::IMAGE_REL_ARM64_SECREL => {
            if patch_off + 4 > target_slice.len() {
                return Err("ARM64 SECREL relocation out of section bounds".into());
            }
            let Some(owner_sec) = pe.section_containing_rva(target_rva) else {
                return Err(format!(
                    "ARM64 SECREL target RVA {target_rva:#x} not inside any PE section"
                ));
            };
            let inline_addend =
                i32::from_le_bytes(target_slice[patch_off..patch_off + 4].try_into().unwrap())
                    as i64;
            let secrel = ((target_rva - owner_sec.virtual_address) as i64 + inline_addend) as u32;
            target_slice[patch_off..patch_off + 4].copy_from_slice(&secrel.to_le_bytes());
            Ok(())
        }
        pe::IMAGE_REL_ARM64_SECREL_LOW12A => {
            if patch_off + 4 > target_slice.len() {
                return Err("ARM64 SECREL_LOW12A relocation out of section bounds".into());
            }
            let Some(owner_sec) = pe.section_containing_rva(target_rva) else {
                return Err(format!(
                    "ARM64 SECREL_LOW12A target RVA {target_rva:#x} not inside any PE section"
                ));
            };
            let insn = u32::from_le_bytes(target_slice[patch_off..patch_off + 4].try_into().unwrap());
            let inline_off = (insn >> 10) & 0xFFF;
            let secrel = (target_rva - owner_sec.virtual_address).wrapping_add(inline_off);
            let imm12 = secrel & 0xFFF;
            let patched = (insn & 0xFFC0_03FF) | (imm12 << 10);
            target_slice[patch_off..patch_off + 4].copy_from_slice(&patched.to_le_bytes());
            Ok(())
        }
        pe::IMAGE_REL_ARM64_SECREL_HIGH12A => {
            if patch_off + 4 > target_slice.len() {
                return Err("ARM64 SECREL_HIGH12A relocation out of section bounds".into());
            }
            let Some(owner_sec) = pe.section_containing_rva(target_rva) else {
                return Err(format!(
                    "ARM64 SECREL_HIGH12A target RVA {target_rva:#x} not inside any PE section"
                ));
            };
            let insn = u32::from_le_bytes(target_slice[patch_off..patch_off + 4].try_into().unwrap());
            let inline_off = ((insn >> 10) & 0xFFF) << 12;
            let secrel = (target_rva - owner_sec.virtual_address).wrapping_add(inline_off);
            if (secrel >> 24) != 0 {
                return Err(format!(
                    "ARM64 SECREL_HIGH12A offset {secrel:#x} exceeds 24-bit range"
                ));
            }
            let imm12 = (secrel >> 12) & 0xFFF;
            let patched = (insn & 0xFFC0_03FF) | (imm12 << 10) | 0x0040_0000;
            target_slice[patch_off..patch_off + 4].copy_from_slice(&patched.to_le_bytes());
            Ok(())
        }
        pe::IMAGE_REL_ARM64_SECREL_LOW12L => {
            if patch_off + 4 > target_slice.len() {
                return Err("ARM64 SECREL_LOW12L relocation out of section bounds".into());
            }
            let Some(owner_sec) = pe.section_containing_rva(target_rva) else {
                return Err(format!(
                    "ARM64 SECREL_LOW12L target RVA {target_rva:#x} not inside any PE section"
                ));
            };
            let insn = u32::from_le_bytes(target_slice[patch_off..patch_off + 4].try_into().unwrap());
            let shift = arm64_ldst_shift(insn);
            let inline_bytes = ((insn >> 10) & 0xFFF) << shift;
            let secrel = (target_rva - owner_sec.virtual_address).wrapping_add(inline_bytes);
            let align_mask = (1u32 << shift) - 1;
            if (secrel & align_mask) != 0 {
                return Err(format!(
                    "ARM64 SECREL_LOW12L misaligned offset {secrel:#x} for shift {shift}"
                ));
            }
            let imm12 = (secrel & 0xFFF) >> shift;
            let patched = (insn & 0xFFC0_03FF) | (imm12 << 10);
            target_slice[patch_off..patch_off + 4].copy_from_slice(&patched.to_le_bytes());
            Ok(())
        }
        pe::IMAGE_REL_ARM64_SECTION => {
            if patch_off + 2 > target_slice.len() {
                return Err("ARM64 SECTION relocation out of section bounds".into());
            }
            let Some(sec_idx) = pe.section_index_containing_rva(target_rva) else {
                return Err(format!(
                    "ARM64 SECTION target RVA {target_rva:#x} not inside any PE section"
                ));
            };
            let inline_addend =
                u16::from_le_bytes(target_slice[patch_off..patch_off + 2].try_into().unwrap());
            let sec_num = u16::try_from(sec_idx + 1)
                .map_err(|_| "PE section index overflows u16".to_string())?;
            target_slice[patch_off..patch_off + 2]
                .copy_from_slice(&sec_num.wrapping_add(inline_addend).to_le_bytes());
            Ok(())
        }
        pe::IMAGE_REL_ARM64_ADDR64 => {
            if is_pdata {
                return Err("unexpected ADDR64 relocation in .pdata".into());
            }
            if patch_off + 8 > target_slice.len() {
                return Err("ARM64 ADDR64 relocation out of section bounds".into());
            }
            let inline_addend =
                u64::from_le_bytes(target_slice[patch_off..patch_off + 8].try_into().unwrap());
            let va = pe
                .image_base
                .wrapping_add(target_rva as u64)
                .wrapping_add(inline_addend);
            target_slice[patch_off..patch_off + 8].copy_from_slice(&va.to_le_bytes());
            dir64_rvas.push(patch_rva);
            Ok(())
        }
        pe::IMAGE_REL_ARM64_ADDR32 => {
            if is_pdata {
                return Err("unexpected ADDR32 relocation in .pdata".into());
            }
            if (pe.dll_characteristics & IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE) != 0 {
                return Err("ARM64 ADDR32 relocation unsupported in ASLR DYNAMIC_BASE PE32+".into());
            }
            if patch_off + 4 > target_slice.len() {
                return Err("ARM64 ADDR32 relocation out of section bounds".into());
            }
            let inline_addend =
                u32::from_le_bytes(target_slice[patch_off..patch_off + 4].try_into().unwrap())
                    as u64;
            let va = pe
                .image_base
                .checked_add(target_rva as u64)
                .and_then(|v| v.checked_add(inline_addend))
                .ok_or_else(|| "ARM64 ADDR32 virtual address overflow".to_string())?;
            let Ok(va32) = u32::try_from(va) else {
                return Err(format!("ARM64 ADDR32 target VA {va:#x} exceeds 32-bit range"));
            };
            target_slice[patch_off..patch_off + 4].copy_from_slice(&va32.to_le_bytes());
            Ok(())
        }
        pe::IMAGE_REL_ARM64_ADDR32NB => {
            if patch_off + 4 > target_slice.len() {
                return Err("ARM64 ADDR32NB relocation out of section bounds".into());
            }
            let inline_addend =
                i32::from_le_bytes(target_slice[patch_off..patch_off + 4].try_into().unwrap())
                    as i64;
            let val = (target_rva as i64 + inline_addend) as u32;
            target_slice[patch_off..patch_off + 4].copy_from_slice(&val.to_le_bytes());
            Ok(())
        }
        pe::IMAGE_REL_ARM64_REL32 => {
            if patch_off + 4 > target_slice.len() {
                return Err("ARM64 REL32 relocation out of section bounds".into());
            }
            let inline_addend =
                i32::from_le_bytes(target_slice[patch_off..patch_off + 4].try_into().unwrap())
                    as i64;
            let disp = (target_rva as i64) - ((patch_rva as i64) + 4) + inline_addend;
            let Ok(disp32) = i32::try_from(disp) else {
                return Err(format!("ARM64 REL32 displacement out of range: {disp}"));
            };
            target_slice[patch_off..patch_off + 4].copy_from_slice(&disp32.to_le_bytes());
            Ok(())
        }
        other => Err(format!("unsupported COFF ARM64 relocation type {other:#x}")),
    }
}

// ---------------------------------------------------------------------------
// Identical-Content `.rdata` Reuse & Up-Front COFF Validation
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_arm64_coff_sections_and_rdata_reuse(
    pe: &Arm64PeInfo,
    coffs: &[ParsedCoffObj<'_>],
    obj_stems: &[Option<String>],
    dedup: &ComdatDedupPlan,
    symidx: Option<&PeBaseBinarySymbols>,
    exports_cache: &mut Option<PeExportTable>,
    iat_cache: &mut Option<PeIatTable>,
    base_relocs: &Arm64BaseRelocState,
    exe_file: &mut fs::File,
    file_len: usize,
) -> Result<Result<ReusedRdataPlan, String>, PatchError> {
    let mut plan = ReusedRdataPlan::default();
    let dynamic_base = (pe.dll_characteristics & IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE) != 0;

    for (obj_idx, cf) in coffs.iter().enumerate() {
        let obj_stem = obj_stems.get(obj_idx).and_then(|s| s.as_deref());
        let mut rdata_secs: Vec<SectionIndex> = Vec::new();
        for sec in cf.sections() {
            if dedup.skipped_sections.contains(&(obj_idx, sec.index())) {
                continue;
            }
            let bucket = match classify_coff_section(&sec) {
                Ok(Some(b)) => b,
                Ok(None) => continue,
                Err(reason) => return Ok(Err(reason)),
            };
            if let Err(reason) = validate_coff_section_align(&sec, bucket, pe.section_alignment) {
                return Ok(Err(reason));
            }
            if bucket == TargetBucket::Pdata {
                let raw_len = sec.data().map_or(0, <[u8]>::len);
                let sec_len = (sec.size() as usize).max(raw_len);
                if !sec_len.is_multiple_of(8) {
                    return Ok(Err(format!(
                        "delta ARM64 .pdata section size ({sec_len}) is not a multiple of 8"
                    )));
                }
            } else if bucket == TargetBucket::Data {
                rdata_secs.push(sec.index());
            }
        }

        for sec_idx in rdata_secs {
            let Ok(sec) = cf.section_by_index(sec_idx) else {
                continue;
            };
            let raw_data = sec.data().unwrap_or(&[]);
            let sec_len = (sec.size() as usize).max(raw_data.len());
            if sec_len == 0 {
                continue;
            }
            let mut full_sec_bytes = vec![0u8; sec_len];
            let copy_len = raw_data.len().min(sec_len);
            full_sec_bytes[..copy_len].copy_from_slice(&raw_data[..copy_len]);

            struct DataSymDef {
                off: usize,
                sym_idx: SymbolIndex,
                name: String,
                is_global_or_weak: bool,
            }
            let mut defs: Vec<DataSymDef> = Vec::new();
            let mut sec_syms: Vec<SymbolIndex> = Vec::new();
            for sym in cf.symbols() {
                if sym.section_index() != Some(sec_idx) {
                    continue;
                }
                if sym.kind() == SymbolKind::Section {
                    sec_syms.push(sym.index());
                    continue;
                }
                if sym.kind() == SymbolKind::File
                    || dedup.skipped_symbols.contains(&(obj_idx, sym.index()))
                {
                    continue;
                }
                let Ok(name) = sym.name() else { continue };
                if name.is_empty() {
                    continue;
                }
                defs.push(DataSymDef {
                    off: sym.address() as usize,
                    sym_idx: sym.index(),
                    name: name.to_string(),
                    is_global_or_weak: sym.is_global() || sym.is_weak(),
                });
            }
            defs.sort_by_key(|d| d.off);

            let mut section_reused_base: Option<u32> = None;
            let mut all_defs_reused_at_sec_base = !defs.is_empty();

            for (i, def) in defs.iter().enumerate() {
                if !def.is_global_or_weak {
                    all_defs_reused_at_sec_base = false;
                    continue;
                }
                let base_sym = match lookup_arm64_pe_base_sym_raw(
                    symidx,
                    exports_cache,
                    pe,
                    exe_file,
                    file_len,
                    &def.name,
                    obj_stem,
                ) {
                    Some(s) if s.ambiguous() => {
                        return Ok(Err(format!(
                            "delta object redefines exported .rdata symbol `{}` (ambiguous in base PE)",
                            def.name
                        )));
                    }
                    other => other,
                };
                let Some(base_sym) = base_sym else {
                    all_defs_reused_at_sec_base = false;
                    continue;
                };

                let start = def.off;
                let end = defs[i + 1..]
                    .iter()
                    .find(|d| d.off > start)
                    .map_or(sec_len, |d| d.off);
                if end <= start || end > sec_len {
                    return Ok(Err(format!(
                        "delta object redefines exported .rdata symbol `{}` with invalid span",
                        def.name
                    )));
                }
                let span_len = end - start;
                let Some(base_file_off) = pe.rva_to_file_off(base_sym.rva) else {
                    return Ok(Err(format!(
                        "delta object redefines exported .rdata symbol `{}` at unmapped base RVA {:#x}",
                        def.name, base_sym.rva
                    )));
                };
                if base_file_off
                    .checked_add(span_len)
                    .is_none_or(|e| e > file_len)
                {
                    return Ok(Err(format!(
                        "delta object redefines exported .rdata symbol `{}` exceeding base file bounds",
                        def.name
                    )));
                }

                let mut candidate_bytes = full_sec_bytes[start..end].to_vec();
                let mut delta_dir64_rvas: FxHashSet<u32> = FxHashSet::default();
                let mut reloc_ok = true;
                for (rel_off, rel) in sec.relocations() {
                    let abs_off = rel_off as usize;
                    if !(start..end).contains(&abs_off) {
                        continue;
                    }
                    let patch_off = abs_off - start;
                    let patch_rva = base_sym.rva.wrapping_add(patch_off as u32);
                    let RelocationFlags::Coff { typ: r_type } = rel.flags() else {
                        reloc_ok = false;
                        break;
                    };
                    if r_type == pe::IMAGE_REL_ARM64_ABSOLUTE {
                        continue;
                    }
                    let RelocationTarget::Symbol(tgt_idx) = rel.target() else {
                        reloc_ok = false;
                        break;
                    };
                    let Ok(tgt_sym) = cf.symbol_by_index(tgt_idx) else {
                        reloc_ok = false;
                        break;
                    };
                    let target_rva = if tgt_sym.section_index() == Some(sec_idx) {
                        let t_off = tgt_sym.address() as usize;
                        if (start..end).contains(&t_off) {
                            base_sym.rva.wrapping_add((t_off - start) as u32)
                        } else {
                            reloc_ok = false;
                            break;
                        }
                    } else if tgt_sym.section_index().is_some() {
                        reloc_ok = false;
                        break;
                    } else {
                        let Ok(tname) = tgt_sym.name() else {
                            reloc_ok = false;
                            break;
                        };
                        if let Some(s) = lookup_arm64_pe_base_sym(
                            symidx,
                            exports_cache,
                            pe,
                            exe_file,
                            file_len,
                            tname,
                            obj_stem,
                        ) {
                            s.rva
                        } else {
                            let iat = iat_cache.get_or_insert_with(|| {
                                parse_arm64_pe_iat_from_file(pe, exe_file, file_len)
                            });
                            if let Some(irva) = iat.lookup_imp(tname) {
                                irva
                            } else {
                                reloc_ok = false;
                                break;
                            }
                        }
                    };
                    let mut tmp_dir64 = Vec::new();
                    if apply_coff_arm64_reloc(
                        pe,
                        &mut candidate_bytes,
                        patch_off,
                        patch_rva,
                        r_type,
                        target_rva,
                        false,
                        &mut tmp_dir64,
                    )
                    .is_err()
                    {
                        reloc_ok = false;
                        break;
                    }
                    delta_dir64_rvas.extend(tmp_dir64);
                }

                let span_end_rva = base_sym.rva.saturating_add(span_len as u32);
                let base_reloc_count =
                    base_relocs.count_relocs_in_range(base_sym.rva, span_end_rva);
                let relocs_match = if dynamic_base {
                    base_reloc_count == delta_dir64_rvas.len()
                        && delta_dir64_rvas
                            .iter()
                            .all(|&r| base_relocs.has_reloc_at(r))
                } else {
                    base_reloc_count == 0
                };

                if !reloc_ok || !relocs_match {
                    return Ok(Err(format!(
                        "delta object redefines exported .rdata symbol `{}` with incompatible relocations",
                        def.name
                    )));
                }

                let mut base_bytes = vec![0u8; span_len];
                exe_file
                    .seek(SeekFrom::Start(base_file_off as u64))
                    .and_then(|_| exe_file.read_exact(&mut base_bytes))
                    .map_err(|e| PatchError::io("read base .rdata symbol bytes", e))?;
                if base_bytes != candidate_bytes {
                    return Ok(Err(format!(
                        "delta object redefines exported .rdata symbol `{}` with differing content",
                        def.name
                    )));
                }

                plan.reused_syms.insert((obj_idx, def.sym_idx), base_sym.rva);
                plan.reused_globals.insert(def.name.clone(), base_sym.rva);
                if def.off == 0 && span_len == sec_len {
                    match section_reused_base {
                        None => section_reused_base = Some(base_sym.rva),
                        Some(prev) if prev != base_sym.rva => all_defs_reused_at_sec_base = false,
                        Some(_) => {}
                    }
                } else {
                    all_defs_reused_at_sec_base = false;
                }
            }

            if all_defs_reused_at_sec_base
                && let Some(sec_base_rva) = section_reused_base
            {
                plan.reused_secs.insert((obj_idx, sec_idx), sec_base_rva);
                for ssym in sec_syms {
                    plan.reused_syms.insert((obj_idx, ssym), sec_base_rva);
                }
            }
        }
    }

    Ok(Ok(plan))
}

// ---------------------------------------------------------------------------
// Root Classification, In-Place Leaf Patching & ARM64 `require_unwind`
// ---------------------------------------------------------------------------

enum InPlaceAttempt {
    NeedsPlacement,
    Unchanged,
    Patch(PendingPeInPlace),
}

#[allow(clippy::too_many_arguments)]
fn try_relocate_arm64_pe_func_in_place(
    pe: &Arm64PeInfo,
    text_sec: &PeSectionSpan,
    coffs: &[ParsedCoffObj<'_>],
    obj_stems: &[Option<String>],
    span: &PeFuncSpan,
    base_sym: SymLookup,
    symidx: Option<&PeBaseBinarySymbols>,
    exports_cache: &mut Option<PeExportTable>,
    iat_cache: &mut Option<PeIatTable>,
    reused_rdata: &ReusedRdataPlan,
    exe_file: &mut fs::File,
    file_len: usize,
    base_pdata: &Arm64BasePdataState,
    base_relocs: &Arm64BaseRelocState,
    ref_summary: &DeltaRefSummary,
    delta_global_names: &FxHashSet<String>,
) -> Result<InPlaceAttempt, PatchError> {
    if span.len == 0
        || span.len > base_sym.slot_size as usize
        || (base_sym.rva & 3) != 0
        || !span.len.is_multiple_of(4)
        || !(base_sym.slot_size as usize).is_multiple_of(4)
    {
        return Ok(InPlaceAttempt::NeedsPlacement);
    }
    if ref_summary
        .pdata_local_syms
        .contains(&(span.obj_idx, span.sym_idx))
        || ref_summary.pdata_sym_names.contains(&span.name)
        || ref_summary
            .data_ref_local_syms
            .contains(&(span.obj_idx, span.sym_idx))
        || ref_summary.data_ref_sym_names.contains(&span.name)
    {
        return Ok(InPlaceAttempt::NeedsPlacement);
    }
    let slot_end = base_sym.rva.saturating_add(base_sym.slot_size);
    if base_pdata.overlaps_range(base_sym.rva, slot_end)
        || base_relocs.has_reloc_in_range(base_sym.rva, slot_end)
    {
        return Ok(InPlaceAttempt::NeedsPlacement);
    }
    let Some(file_off) = text_sec.rva_to_file_off(base_sym.rva) else {
        return Ok(InPlaceAttempt::NeedsPlacement);
    };
    let rel_in_text = base_sym.rva.saturating_sub(text_sec.virtual_address);
    if file_off
        .checked_add(base_sym.slot_size as usize)
        .is_none_or(|end| end > file_len)
        || rel_in_text
            .checked_add(base_sym.slot_size)
            .is_none_or(|end| end > text_sec.size_of_raw_data)
    {
        return Ok(InPlaceAttempt::NeedsPlacement);
    }

    let cf = &coffs[span.obj_idx];
    let Ok(sec) = cf.section_by_index(span.sec_idx) else {
        return Ok(InPlaceAttempt::NeedsPlacement);
    };
    let raw_data = sec.data().unwrap_or(&[]);
    let mut relocated = if span.off_in_sec + span.len <= raw_data.len() {
        raw_data[span.off_in_sec..span.off_in_sec + span.len].to_vec()
    } else {
        let mut buf = vec![0u8; span.len];
        fill_arm64_word(&mut buf, ARM64_BRK0);
        if span.off_in_sec < raw_data.len() {
            let copy_len = raw_data.len() - span.off_in_sec;
            buf[..copy_len].copy_from_slice(&raw_data[span.off_in_sec..]);
        }
        buf
    };

    let mut dummy_dir64 = Vec::new();
    for (rel_off, rel) in sec.relocations() {
        let abs_off = rel_off as usize;
        if !(span.off_in_sec..span.off_in_sec + span.len).contains(&abs_off) {
            continue;
        }
        let patch_off = abs_off - span.off_in_sec;
        let patch_rva = base_sym.rva.wrapping_add(patch_off as u32);
        let r_type = match rel.flags() {
            RelocationFlags::Coff { typ } => typ,
            _ => return Ok(InPlaceAttempt::NeedsPlacement),
        };
        if r_type == pe::IMAGE_REL_ARM64_ABSOLUTE {
            continue;
        }
        if r_type == pe::IMAGE_REL_ARM64_ADDR64 {
            return Ok(InPlaceAttempt::NeedsPlacement);
        }
        let RelocationTarget::Symbol(target_sym_idx) = rel.target() else {
            return Ok(InPlaceAttempt::NeedsPlacement);
        };
        let Ok(target_sym) = cf.symbol_by_index(target_sym_idx) else {
            return Ok(InPlaceAttempt::NeedsPlacement);
        };

        let obj_stem = obj_stems.get(span.obj_idx).and_then(|s| s.as_deref());
        let target_rva = if let Some(&reused_rva) =
            reused_rdata.reused_syms.get(&(span.obj_idx, target_sym_idx))
        {
            reused_rva
        } else if let Some(t_sec) = target_sym.section_index()
            && let Some(&sec_base_rva) = reused_rdata.reused_secs.get(&(span.obj_idx, t_sec))
        {
            sec_base_rva.wrapping_add(target_sym.address() as u32)
        } else if target_sym.section_index() == Some(span.sec_idx) {
            let target_off = target_sym.address() as usize;
            if (span.off_in_sec..span.off_in_sec + span.len).contains(&target_off) {
                base_sym
                    .rva
                    .wrapping_add((target_off - span.off_in_sec) as u32)
            } else {
                return Ok(InPlaceAttempt::NeedsPlacement);
            }
        } else if target_sym.section_index().is_some() {
            return Ok(InPlaceAttempt::NeedsPlacement);
        } else {
            let Ok(name) = target_sym.name() else {
                return Ok(InPlaceAttempt::NeedsPlacement);
            };
            if delta_global_names.contains(name) && name != span.name {
                return Ok(InPlaceAttempt::NeedsPlacement);
            }
            if let Some(&reused_rva) = reused_rdata.reused_globals.get(name) {
                reused_rva
            } else if let Some(found) = lookup_arm64_pe_base_sym(
                symidx,
                exports_cache,
                pe,
                exe_file,
                file_len,
                name,
                obj_stem,
            ) {
                found.rva
            } else {
                let iat = iat_cache
                    .get_or_insert_with(|| parse_arm64_pe_iat_from_file(pe, exe_file, file_len));
                if let Some(iat_rva) = iat.lookup_imp(name) {
                    iat_rva
                } else {
                    return Ok(InPlaceAttempt::NeedsPlacement);
                }
            }
        };

        if apply_coff_arm64_reloc(
            pe,
            &mut relocated,
            patch_off,
            patch_rva,
            r_type,
            target_rva,
            false,
            &mut dummy_dir64,
        )
        .is_err()
        {
            return Ok(InPlaceAttempt::NeedsPlacement);
        }
    }

    let mut existing = vec![0u8; relocated.len()];
    exe_file
        .seek(SeekFrom::Start(file_off as u64))
        .and_then(|_| exe_file.read_exact(&mut existing))
        .map_err(|e| PatchError::io("read base .text slot", e))?;
    if existing == relocated {
        return Ok(InPlaceAttempt::Unchanged);
    }

    Ok(InPlaceAttempt::Patch(PendingPeInPlace {
        file_off: file_off as u64,
        base_rva: base_sym.rva,
        slot_size: base_sym.slot_size as usize,
        bytes: relocated,
    }))
}

pub(crate) struct ClassifiedArm64PeRoots {
    pub(crate) in_place_patches: Vec<PendingPeInPlace>,
    pub(crate) in_place_spans: Vec<PeFuncSpan>,
    pub(crate) handled_in_place_syms: FxHashSet<(usize, SymbolIndex)>,
    pub(crate) trampoline_specs: Vec<(String, PeFuncSpan, SymLookup)>,
    pub(crate) skipped_dead_roots: usize,
    pub(crate) unchanged_roots: usize,
}

pub(crate) enum Arm64PeRootClassification {
    Ready(ClassifiedArm64PeRoots),
    Fallback(String),
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn classify_arm64_pe_roots(
    pe: &Arm64PeInfo,
    text_sec: &PeSectionSpan,
    coffs: &[ParsedCoffObj<'_>],
    obj_stems: &[Option<String>],
    required_roots: &[&str],
    func_spans: &FxHashMap<String, Vec<PeFuncSpan>>,
    symidx: Option<&PeBaseBinarySymbols>,
    exports_cache: &mut Option<PeExportTable>,
    iat_cache: &mut Option<PeIatTable>,
    reused_rdata: &ReusedRdataPlan,
    exe_file: &mut fs::File,
    file_len: usize,
    base_pdata: &Arm64BasePdataState,
    base_relocs: &Arm64BaseRelocState,
    ref_summary: &DeltaRefSummary,
    options: PePatchOptions,
) -> Result<Arm64PeRootClassification, PatchError> {
    let mut delta_new_sym_names: FxHashSet<String> = FxHashSet::default();
    let mut global_code_names: Vec<String> = Vec::new();
    let mut local_code_names: Vec<String> = Vec::new();
    for (name, spans) in func_spans {
        let first_stem = spans
            .first()
            .and_then(|sp| obj_stems.get(sp.obj_idx))
            .and_then(|s| s.as_deref());
        if lookup_arm64_pe_base_sym(
            symidx,
            exports_cache,
            pe,
            exe_file,
            file_len,
            name,
            first_stem,
        )
        .is_none()
        {
            delta_new_sym_names.insert(name.clone());
        }
        let any_global = spans.iter().any(|sp| {
            coffs[sp.obj_idx]
                .symbol_by_index(sp.sym_idx)
                .is_ok_and(|s| s.is_global())
        });
        if any_global {
            global_code_names.push(name.clone());
        } else {
            local_code_names.push(name.clone());
        }
    }
    global_code_names.sort_unstable();
    local_code_names.sort_unstable();

    let min_slot_size: u32 = if options.wide_trampolines { 12 } else { 4 };
    let mut in_place_patches: Vec<PendingPeInPlace> = Vec::new();
    let mut in_place_spans: Vec<PeFuncSpan> = Vec::new();
    let mut handled_in_place_syms: FxHashSet<(usize, SymbolIndex)> = FxHashSet::default();
    let mut trampoline_specs: Vec<(String, PeFuncSpan, SymLookup)> = Vec::new();
    let mut seen_roots: FxHashSet<String> = FxHashSet::default();
    let mut skipped_dead_roots: usize = 0;
    let mut unchanged_roots: usize = 0;

    for &root_name in required_roots {
        if root_name.is_empty() || !seen_roots.insert(root_name.to_string()) {
            continue;
        }
        let Some(spans) = func_spans.get(root_name) else {
            return Ok(Arm64PeRootClassification::Fallback(format!(
                "required root `{root_name}` not defined in delta object"
            )));
        };
        if spans.len() > 1 {
            return Ok(Arm64PeRootClassification::Fallback(format!(
                "required root `{root_name}` is ambiguously defined across delta objects"
            )));
        }
        let span = &spans[0];
        let obj_stem = obj_stems.get(span.obj_idx).and_then(|s| s.as_deref());
        let base_sym = match lookup_arm64_pe_base_sym_raw(
            symidx,
            exports_cache,
            pe,
            exe_file,
            file_len,
            root_name,
            obj_stem,
        ) {
            Some(sym) if sym.ambiguous() => {
                return Ok(Arm64PeRootClassification::Fallback(format!(
                    "required root `{root_name}` is ambiguous across multiple RVAs in base PE symbol index"
                )));
            }
            Some(sym) => sym,
            None if options.allow_dead_stripped_roots => {
                skipped_dead_roots += 1;
                continue;
            }
            None => {
                return Ok(Arm64PeRootClassification::Fallback(format!(
                    "required root `{root_name}` not found in base PE symbol index"
                )));
            }
        };
        if !base_sym.in_text() {
            return Ok(Arm64PeRootClassification::Fallback(format!(
                "required root `{root_name}` is not in base .text"
            )));
        }
        if base_sym.aliased_text() {
            return Ok(Arm64PeRootClassification::Fallback(format!(
                "required root `{root_name}` shares .text RVA with another symbol"
            )));
        }
        if !options.wide_trampolines {
            match try_relocate_arm64_pe_func_in_place(
                pe,
                text_sec,
                coffs,
                obj_stems,
                span,
                base_sym,
                symidx,
                exports_cache,
                iat_cache,
                reused_rdata,
                exe_file,
                file_len,
                base_pdata,
                base_relocs,
                ref_summary,
                &delta_new_sym_names,
            )? {
                InPlaceAttempt::Unchanged => {
                    unchanged_roots += 1;
                    handled_in_place_syms.insert((span.obj_idx, span.sym_idx));
                    continue;
                }
                InPlaceAttempt::Patch(pending) => {
                    in_place_patches.push(pending);
                    in_place_spans.push(span.clone());
                    handled_in_place_syms.insert((span.obj_idx, span.sym_idx));
                    continue;
                }
                InPlaceAttempt::NeedsPlacement => {}
            }
        }
        if base_sym.slot_size < min_slot_size {
            return Ok(Arm64PeRootClassification::Fallback(format!(
                "required root `{root_name}` slot too small for {min_slot_size}-byte trampoline ({}B)",
                base_sym.slot_size
            )));
        }
        trampoline_specs.push((root_name.to_string(), span.clone(), base_sym));
    }

    let local_slice: &[String] = if required_roots.is_empty() {
        local_code_names.as_slice()
    } else {
        &[]
    };
    for name in global_code_names.iter().chain(local_slice.iter()) {
        if !seen_roots.insert(name.clone()) {
            continue;
        }
        let Some(spans) = func_spans.get(name) else {
            continue;
        };
        if spans.len() != 1 {
            continue;
        }
        let span = &spans[0];
        let obj_stem = obj_stems.get(span.obj_idx).and_then(|s| s.as_deref());
        let Some(base_sym) = lookup_arm64_pe_base_sym_raw(
            symidx,
            exports_cache,
            pe,
            exe_file,
            file_len,
            name,
            obj_stem,
        ) else {
            continue;
        };
        if base_sym.ambiguous() {
            return Ok(Arm64PeRootClassification::Fallback(format!(
                "root `{name}` is ambiguous across multiple RVAs in base PE symbol index"
            )));
        }
        if base_sym.in_text() {
            if base_sym.aliased_text() {
                return Ok(Arm64PeRootClassification::Fallback(format!(
                    "root `{name}` cannot be trampolined safely (aliased=true, slot={}B, need>={min_slot_size}B)",
                    base_sym.slot_size
                )));
            }
            if !options.wide_trampolines {
                match try_relocate_arm64_pe_func_in_place(
                    pe,
                    text_sec,
                    coffs,
                    obj_stems,
                    span,
                    base_sym,
                    symidx,
                    exports_cache,
                    iat_cache,
                    reused_rdata,
                    exe_file,
                    file_len,
                    base_pdata,
                    base_relocs,
                    ref_summary,
                    &delta_new_sym_names,
                )? {
                    InPlaceAttempt::Unchanged => {
                        unchanged_roots += 1;
                        handled_in_place_syms.insert((span.obj_idx, span.sym_idx));
                        continue;
                    }
                    InPlaceAttempt::Patch(pending) => {
                        in_place_patches.push(pending);
                        in_place_spans.push(span.clone());
                        handled_in_place_syms.insert((span.obj_idx, span.sym_idx));
                        continue;
                    }
                    InPlaceAttempt::NeedsPlacement => {}
                }
            }
            if base_sym.slot_size < min_slot_size {
                return Ok(Arm64PeRootClassification::Fallback(format!(
                    "root `{name}` cannot be trampolined safely (aliased=false, slot={}B, need>={min_slot_size}B)",
                    base_sym.slot_size
                )));
            }
            trampoline_specs.push((name.clone(), span.clone(), base_sym));
        }
    }

    Ok(Arm64PeRootClassification::Ready(ClassifiedArm64PeRoots {
        in_place_patches,
        in_place_spans,
        handled_in_place_syms,
        trampoline_specs,
        skipped_dead_roots,
        unchanged_roots,
    }))
}

/// Detect whether an AArch64 function body performs non-leaf operations (stack
/// adjustments, pre-indexed SP saves, frame setup, `PACIBSP`, or `BL`/`BLR` calls)
/// requiring a Windows ARM64 8-byte `.pdata` entry.
pub(crate) fn is_arm64_non_leaf_code(code: &[u8]) -> bool {
    for chunk in code.as_chunks::<4>().0 {
        let insn = u32::from_le_bytes(*chunk);
        // `BL imm26` (`1001_01...`)
        if (insn & 0xFC00_0000) == 0x9400_0000 {
            return true;
        }
        // `BLR Xn` (`1101_0110_0011_1111_0000_00 Rn 00000`)
        if (insn & 0xFFFF_FC1F) == 0xD63F_0000 {
            return true;
        }
        // `SUB SP, SP, #imm` (`1101_0001_0..._0000_0011_1111_1111`)
        if (insn & 0xFF80_03FF) == 0xD100_03FF {
            return true;
        }
        // `ADD X29, SP, #imm` / `MOV X29, SP`
        if (insn & 0xFF80_03FF) == 0x9100_03FD {
            return true;
        }
        // Pre-indexed `STP ..., [SP, #-imm]!` (GPR or FP/SIMD)
        if (insn & 0x7FC0_03E0) == 0x2980_03E0 || (insn & 0x3FC0_03E0) == 0x2D80_03E0 {
            return true;
        }
        // Pre-indexed `STR ..., [SP, #-imm]!`
        if (insn & 0x3FE0_0FE0) == 0x3800_0FE0 {
            return true;
        }
        // `PACIBSP`
        if insn == 0xD503_237F {
            return true;
        }
    }
    false
}

fn has_arm64_delta_pdata_coverage(
    coffs: &[ParsedCoffObj<'_>],
    skipped_sections: &FxHashSet<(usize, SectionIndex)>,
    span: &PeFuncSpan,
) -> bool {
    let cf = &coffs[span.obj_idx];
    for sec in cf.sections() {
        if skipped_sections.contains(&(span.obj_idx, sec.index())) {
            continue;
        }
        let Ok(Some(TargetBucket::Pdata)) = classify_coff_section(&sec) else {
            continue;
        };
        let raw_data = sec.data().unwrap_or(&[]);
        let sec_len = (sec.size() as usize).max(raw_data.len());
        let entry_count = sec_len / 8;
        for entry_idx in 0..entry_count {
            let entry_off = entry_idx * 8;
            let raw_unwind = raw_data
                .get(entry_off + 4..entry_off + 8)
                .map_or(0u32, |b| u32::from_le_bytes(b.try_into().unwrap()));
            let mut targets_func = false;
            let mut has_unwind_ref = (raw_unwind & 0x3) != 0; // packed unwind word
            for (rel_off, rel) in sec.relocations() {
                let off = rel_off as usize;
                if !(entry_off..entry_off + 8).contains(&off) {
                    continue;
                }
                let rel_in_entry = off - entry_off;
                if rel_in_entry == 0 {
                    if let RelocationTarget::Symbol(sym_idx) = rel.target()
                        && let Ok(sym) = cf.symbol_by_index(sym_idx)
                    {
                        if sym_idx == span.sym_idx {
                            targets_func = true;
                        } else if sym.section_index() == Some(span.sec_idx) {
                            let inline = raw_data
                                .get(off..off + 4)
                                .map_or(0u32, |b| u32::from_le_bytes(b.try_into().unwrap()));
                            let eff_off = (sym.address() as usize).wrapping_add(inline as usize);
                            if eff_off == span.off_in_sec {
                                targets_func = true;
                            }
                        } else if sym.name().is_ok_and(|n| n == span.name) {
                            targets_func = true;
                        }
                    }
                } else if rel_in_entry == 4 {
                    has_unwind_ref = true; // extended `.xdata` RVA relocation
                }
            }
            if targets_func && has_unwind_ref {
                return true;
            }
        }
    }
    false
}

/// When `PePatchOptions::require_unwind == true`, ensure every patched non-leaf
/// ARM64 function carries valid 8-byte `.pdata` (packed or `.xdata`) unwind metadata.
pub(crate) fn verify_arm64_pe_require_unwind(
    coffs: &[ParsedCoffObj<'_>],
    skipped_sections: &FxHashSet<(usize, SectionIndex)>,
    trampoline_specs: &[(String, PeFuncSpan, SymLookup)],
    in_place_spans: &[PeFuncSpan],
) -> Result<(), String> {
    let all_spans = trampoline_specs
        .iter()
        .map(|(_, sp, _)| sp)
        .chain(in_place_spans.iter());
    for span in all_spans {
        if has_arm64_delta_pdata_coverage(coffs, skipped_sections, span) {
            continue;
        }
        let cf = &coffs[span.obj_idx];
        let Ok(sec) = cf.section_by_index(span.sec_idx) else {
            continue;
        };
        let raw_data = sec.data().unwrap_or(&[]);
        let end = span.off_in_sec.saturating_add(span.len).min(raw_data.len());
        if span.off_in_sec >= end {
            continue;
        }
        if is_arm64_non_leaf_code(&raw_data[span.off_in_sec..end]) {
            return Err(format!(
                "ARM64 function `{}` is non-leaf and missing .pdata/.xdata unwind metadata (require_unwind=true)",
                span.name
            ));
        }
    }
    Ok(())
}
