//! Extended PE32+ (Windows x86-64) delta patcher helpers:
//! - Full PE header reading (`> 64 KiB` header support)
//! - PE Import Directory (`IMAGE_DIRECTORY_ENTRY_IMPORT` / IAT / `__imp_*`) parsing
//! - Multi-object COFF COMDAT & weak symbol deduplication (including associative `.pdata`/`.xdata`)
//! - Sequential re-patch `.wzpda` & `.wzrel` reset and base-relocation block rebuilding
//! - Leaf function in-place patching, unchanged skipping, and full COFF x86-64 relocations

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom};

use object::pe;
use object::{
    ComdatKind, Object as _, ObjectComdat as _, ObjectSection as _, ObjectSymbol as _,
    RelocationFlags, RelocationTarget, SectionFlags, SectionIndex, SymbolIndex, SymbolKind,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::PatchError;
use crate::x86_64_pe::{
    IMAGE_REL_BASED_DIR64, PeBaseBinarySymbols, PeInfo, PePatchOptions, PeSection, SymLookup,
    read_le_u32, read_le_u64,
};
use crate::x86_64_pe_ext2::{
    ParsedCoffObj, PeExportTable, ReusedRdataPlan, lookup_pe_base_sym, lookup_pe_base_sym_raw,
};

pub(crate) const IMAGE_DIRECTORY_ENTRY_IMPORT: usize = 1;
const IMAGE_ORDINAL_FLAG64: u64 = 1u64 << 63;
const IMAGE_REL_BASED_ABSOLUTE: u16 = 0;
const IMAGE_REL_AMD64_SECREL7: u16 = 0x000C;
const IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE: u16 = 0x0040;

// ---------------------------------------------------------------------------
// Full PE Header Reader (handles `SizeOfHeaders > 64 KiB`)
// ---------------------------------------------------------------------------

/// Read enough leading bytes of `exe_file` to cover the complete PE header,
/// optional header, data directories, and section table — never truncating at
/// 64 KiB when `SizeOfHeaders` or the section table exceeds 64 KiB.
pub(crate) fn read_pe_headers(
    exe_file: &mut fs::File,
    file_len: usize,
    display_path: &str,
) -> Result<Vec<u8>, PatchError> {
    let initial_len = file_len.min(64 * 1024);
    let mut hdr_buf = vec![0u8; initial_len];
    exe_file
        .seek(SeekFrom::Start(0))
        .and_then(|_| exe_file.read_exact(&mut hdr_buf))
        .map_err(|e| PatchError::io(format!("read PE headers {display_path}"), e))?;

    if hdr_buf.len() >= 0x40 && &hdr_buf[0..2] == b"MZ" {
        let pe_off = u32::from_le_bytes(hdr_buf[0x3c..0x40].try_into().unwrap()) as usize;
        let mut needed = initial_len;
        if let Some(opt_hdr_off) = pe_off.checked_add(24) {
            if opt_hdr_off + 64 <= hdr_buf.len() && &hdr_buf[pe_off..pe_off + 4] == b"PE\0\0" {
                let num_sections =
                    u16::from_le_bytes(hdr_buf[pe_off + 6..pe_off + 8].try_into().unwrap())
                        as usize;
                let size_of_opt =
                    u16::from_le_bytes(hdr_buf[pe_off + 20..pe_off + 22].try_into().unwrap())
                        as usize;
                let size_of_headers = u32::from_le_bytes(
                    hdr_buf[opt_hdr_off + 60..opt_hdr_off + 64]
                        .try_into()
                        .unwrap(),
                ) as usize;
                let sec_table_end = opt_hdr_off
                    .saturating_add(size_of_opt)
                    .saturating_add(num_sections.saturating_mul(40));
                needed = size_of_headers.max(sec_table_end).min(file_len);
            } else if pe_off < file_len && opt_hdr_off + 64 > hdr_buf.len() {
                needed = (opt_hdr_off + 256).min(file_len);
            }
        }
        if needed > hdr_buf.len() {
            let prev_len = hdr_buf.len();
            hdr_buf.resize(needed, 0);
            exe_file
                .seek(SeekFrom::Start(prev_len as u64))
                .and_then(|_| exe_file.read_exact(&mut hdr_buf[prev_len..]))
                .map_err(|e| PatchError::io(format!("read extended PE headers {display_path}"), e))?;
        }
    }
    Ok(hdr_buf)
}

// ---------------------------------------------------------------------------
// PE Import Directory (`IMAGE_DIRECTORY_ENTRY_IMPORT` / IAT) Parser
// ---------------------------------------------------------------------------

/// Resolved external DLL import slots parsed directly from a PE32+ binary's
/// `IMAGE_DIRECTORY_ENTRY_IMPORT` directory.
#[derive(Debug, Clone, Default)]
pub(crate) struct PeIatTable {
    /// `"__imp_<sym>" -> IAT slot RVA` (primary MSVC x64 indirect-import convention).
    pub(crate) imp_rvas: FxHashMap<String, u32>,
    /// `"<sym>" -> IAT slot RVA` (for `BaseBinarySymbols::contains_extern` / lookup).
    pub(crate) bare_rvas: FxHashMap<String, u32>,
}

impl PeIatTable {
    pub(crate) fn lookup_imp(&self, name: &str) -> Option<u32> {
        self.imp_rvas.get(name).copied()
    }

    pub(crate) fn lookup_any(&self, name: &str) -> Option<u32> {
        self.imp_rvas
            .get(name)
            .copied()
            .or_else(|| self.bare_rvas.get(name).copied())
    }

    pub(crate) fn contains_bytes(&self, name: &[u8]) -> bool {
        std::str::from_utf8(name).is_ok_and(|s| self.lookup_any(s).is_some())
    }
}

trait PeImageReader {
    fn read_slice(&mut self, file_off: usize, len: usize) -> Option<Vec<u8>>;
    fn read_cstr(&mut self, file_off: usize, max_len: usize) -> Option<String>;
}

struct SlicePeReader<'a> {
    buf: &'a [u8],
}

impl PeImageReader for SlicePeReader<'_> {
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

struct CachedFilePeReader<'a> {
    file: &'a mut fs::File,
    file_len: usize,
    sections: &'a [PeSection],
    cache: FxHashMap<usize, Vec<u8>>,
}

impl CachedFilePeReader<'_> {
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

impl PeImageReader for CachedFilePeReader<'_> {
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

fn parse_pe_iat_with_reader(pe: &PeInfo, reader: &mut impl PeImageReader) -> PeIatTable {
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

        // Bound thunk walk to prevent runaway loops on corrupt inputs.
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

/// Parse `IMAGE_DIRECTORY_ENTRY_IMPORT` directly from an in-memory PE32+ image.
pub(crate) fn parse_pe_iat_from_bytes(pe: &PeInfo, buf: &[u8]) -> PeIatTable {
    let mut reader = SlicePeReader { buf };
    parse_pe_iat_with_reader(pe, &mut reader)
}

/// Parse `IMAGE_DIRECTORY_ENTRY_IMPORT` lazily from an open PE32+ executable
/// file without reading the entire binary.
pub(crate) fn parse_pe_iat_from_file(
    pe: &PeInfo,
    file: &mut fs::File,
    file_len: usize,
) -> PeIatTable {
    let mut reader = CachedFilePeReader {
        file,
        file_len,
        sections: &pe.sections,
        cache: FxHashMap::default(),
    };
    parse_pe_iat_with_reader(pe, &mut reader)
}

// ---------------------------------------------------------------------------
// Multi-Object COMDAT & Weak Symbol Deduplication
// ---------------------------------------------------------------------------

/// Result of cross-object COFF COMDAT and weak symbol deduplication.
#[derive(Debug, Default)]
pub(crate) struct ComdatDedupPlan {
    /// `(obj_idx, sec_idx)` sections skipped because a higher-priority or earlier
    /// COMDAT / strong definition won. Includes associative `.pdata`/`.xdata`.
    pub(crate) skipped_sections: FxHashSet<(usize, SectionIndex)>,
    /// `(obj_idx, sym_idx)` weak symbols overridden by a stronger definition.
    pub(crate) skipped_symbols: FxHashSet<(usize, SymbolIndex)>,
}

fn is_comdat_section(sec: &object::Section<'_, '_>) -> bool {
    matches!(
        sec.flags(),
        SectionFlags::Coff { characteristics } if (characteristics & pe::IMAGE_SCN_LNK_COMDAT) != 0
    )
}

/// Deduplicate COMDAT groups (`IMAGE_SCN_LNK_COMDAT` / `cf.comdats()`) and
/// weak global definitions (`sym.is_weak()`) across multiple delta COFF objects,
/// keeping the first definition while preferring strong definitions over weak.
pub(crate) fn plan_comdat_and_weak_dedup(coffs: &[ParsedCoffObj<'_>]) -> ComdatDedupPlan {
    struct Candidate {
        obj_idx: usize,
        is_strong: bool,
        is_comdat: bool,
        sections: Vec<SectionIndex>,
        sym_idx: SymbolIndex,
    }

    let mut by_name: FxHashMap<String, Vec<Candidate>> = FxHashMap::default();
    let mut covered_secs: FxHashSet<(usize, SectionIndex)> = FxHashSet::default();

    // 1. Collect explicit COMDAT groups (primary section + associative `.pdata`/`.xdata`).
    for (obj_idx, cf) in coffs.iter().enumerate() {
        for comdat in cf.comdats() {
            let Ok(leader) = cf.symbol_by_index(comdat.symbol()) else {
                continue;
            };
            // Static (object-local) COMDATs are scoped to a single COFF file.
            if !leader.is_global() && !leader.is_weak() {
                continue;
            }
            let Ok(name) = comdat.name() else { continue };
            if name.is_empty() {
                continue;
            }
            let secs: Vec<SectionIndex> = comdat.sections().collect();
            for &s in &secs {
                covered_secs.insert((obj_idx, s));
            }
            let is_strong = !leader.is_weak() && comdat.kind() == ComdatKind::NoDuplicates;
            by_name.entry(name.to_string()).or_default().push(Candidate {
                obj_idx,
                is_strong,
                is_comdat: true,
                sections: secs,
                sym_idx: comdat.symbol(),
            });
        }
    }

    // 2. Collect remaining global/weak defined symbols (both raw `IMAGE_SCN_LNK_COMDAT`
    //    sections not reported by `cf.comdats()` and non-COMDAT strong/weak defs).
    for (obj_idx, cf) in coffs.iter().enumerate() {
        let mut sec_global_counts: FxHashMap<SectionIndex, usize> = FxHashMap::default();
        for sym in cf.symbols() {
            if let Some(sec_idx) = sym.section_index()
                && (sym.is_global() || sym.is_weak())
                && sym.kind() != SymbolKind::Section
                && sym.kind() != SymbolKind::File
            {
                *sec_global_counts.entry(sec_idx).or_insert(0) += 1;
            }
        }
        for sym in cf.symbols() {
            let Some(sec_idx) = sym.section_index() else {
                continue;
            };
            if covered_secs.contains(&(obj_idx, sec_idx)) {
                continue;
            }
            if (!sym.is_global() && !sym.is_weak())
                || sym.kind() == SymbolKind::Section
                || sym.kind() == SymbolKind::File
            {
                continue;
            }
            let Ok(name) = sym.name() else { continue };
            if name.is_empty() {
                continue;
            }
            let sec_is_comdat = cf
                .section_by_index(sec_idx)
                .is_ok_and(|s| is_comdat_section(&s));
            let sole_in_sec = sec_global_counts.get(&sec_idx).copied().unwrap_or(0) == 1;
            let secs = if sec_is_comdat || (sym.is_weak() && sole_in_sec) {
                vec![sec_idx]
            } else {
                Vec::new()
            };
            by_name.entry(name.to_string()).or_default().push(Candidate {
                obj_idx,
                is_strong: !sym.is_weak(),
                is_comdat: sec_is_comdat,
                sections: secs,
                sym_idx: sym.index(),
            });
        }
    }

    let mut plan = ComdatDedupPlan::default();
    for cands in by_name.into_values() {
        if cands.len() <= 1 {
            continue;
        }
        // Only deduplicate when at least one candidate is COMDAT or weak.
        if !cands.iter().any(|c| c.is_comdat || !c.is_strong) {
            continue;
        }
        // Winner: first strong candidate if any exist, otherwise first candidate.
        let winner_idx = cands
            .iter()
            .position(|c| c.is_strong)
            .unwrap_or(0);
        for (idx, cand) in cands.iter().enumerate() {
            if idx == winner_idx {
                continue;
            }
            plan.skipped_symbols.insert((cand.obj_idx, cand.sym_idx));
            for &sec_idx in &cand.sections {
                plan.skipped_sections.insert((cand.obj_idx, sec_idx));
            }
        }
    }
    plan
}

/// Returns `true` if a 12-byte `.pdata` entry at `entry_off` in `pdata_sec`
/// has a relocation targeting a symbol whose defining section was skipped by
/// COMDAT/weak deduplication (prevents duplicate overlapping `.pdata` records).
pub(crate) fn pdata_entry_targets_skipped_section(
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
        if !(entry_off..entry_off + 12).contains(&off) {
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

// ---------------------------------------------------------------------------
// Sequential Re-Patch `.wzpda` & `.wzrel` Reset Helpers
// ---------------------------------------------------------------------------

/// Base PE `.pdata` (`RUNTIME_FUNCTION`) state stripped of any prior delta
/// patch entries falling inside `.wztxt`.
#[derive(Debug, Default)]
pub(crate) struct BasePdataState {
    pub(crate) base_entries: Vec<(u32, u32, u32)>,
    pub(crate) had_prior_delta: bool,
}

impl BasePdataState {
    pub(crate) fn base_byte_len(&self) -> u32 {
        (self.base_entries.len() * 12) as u32
    }

    pub(crate) fn last_end(&self) -> u32 {
        self.base_entries.last().map_or(0, |&(_, end, _)| end)
    }

    pub(crate) fn overlaps_range(&self, start: u32, end: u32) -> bool {
        // `base_entries` is sorted by `begin`.
        let idx = self.base_entries.partition_point(|&(b, _, _)| b < end);
        if idx > 0 {
            let &(b, e, _) = &self.base_entries[idx - 1];
            if b < end && e > start {
                return true;
            }
        }
        if idx < self.base_entries.len() {
            let &(b, e, _) = &self.base_entries[idx];
            if b < end && e > start {
                return true;
            }
        }
        false
    }
}

/// Read the active PE `.pdata` table and strip any entries from an earlier
/// delta patch whose `BeginAddress` falls within `.wztxt`.
pub(crate) fn read_base_pdata_state(
    pe: &PeInfo,
    wztxt: &PeSection,
    wzpda: &PeSection,
    exe_file: &mut fs::File,
    file_len: usize,
) -> Result<BasePdataState, PatchError> {
    if pe.exception_size == 0 || pe.exception_rva == 0 {
        return Ok(BasePdataState::default());
    }
    if !pe.exception_size.is_multiple_of(12) {
        return Err(PatchError::format(
            "base PE EXCEPTION directory size is not a multiple of 12",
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
        return Err(PatchError::format("PE EXCEPTION directory exceeds file bounds"));
    }
    let mut raw = vec![0u8; len];
    exe_file
        .seek(SeekFrom::Start(src_off as u64))
        .and_then(|_| exe_file.read_exact(&mut raw))
        .map_err(|e| PatchError::io("read PE .pdata", e))?;

    let wztxt_start = wztxt.virtual_address;
    let wztxt_end = wztxt
        .virtual_address
        .saturating_add(wztxt.virtual_size.max(wztxt.size_of_raw_data));

    let mut base_entries = Vec::with_capacity(len / 12);
    let mut had_prior_delta = false;
    for chunk in raw.as_chunks::<12>().0 {
        let begin = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let end = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        let unwind = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
        if (wztxt_start..wztxt_end).contains(&begin) {
            had_prior_delta = true;
        } else {
            base_entries.push((begin, end, unwind));
        }
    }
    base_entries.sort_unstable_by_key(|&(b, _, _)| b);
    Ok(BasePdataState {
        base_entries,
        had_prior_delta,
    })
}

#[derive(Debug, Clone)]
struct BaseRelocBlock {
    page_rva: u32,
    raw_bytes: Vec<u8>,
    entries: Vec<u16>,
    /// True if all non-padding entries are untouched and `raw_bytes` can be emitted verbatim.
    verbatim: bool,
}

/// Parsed base PE `BASERELOC` table stripped of any prior delta patch blocks
/// targeting `.wztxt` or `.wzdat`.
#[derive(Debug, Default)]
pub(crate) struct BaseRelocState {
    blocks: Vec<BaseRelocBlock>,
    /// Non-padding RVAs present in the surviving base relocations (used for
    /// in-place safety checks and duplicate avoidance).
    base_rvas: FxHashSet<u32>,
    pub(crate) had_prior_delta: bool,
}

impl BaseRelocState {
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

    /// Rebuild `.wzrel` payload after stripping any prior `DIR64` relocations
    /// inside `overwritten_text_ranges` and appending deduplicated sorted
    /// `DIR64` blocks for `new_dir64_rvas`. Returns `(bytes, changed)`.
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

pub(crate) fn encode_dir64_base_relocs(rvas: &[u32]) -> Vec<u8> {
    if rvas.is_empty() {
        return Vec::new();
    }
    let mut sorted = rvas.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut pages: BTreeMap<u32, Vec<u16>> = BTreeMap::new();
    for rva in sorted {
        let page = rva & !0xFFF;
        let off = (rva & 0xFFF) as u16;
        pages
            .entry(page)
            .or_default()
            .push((IMAGE_REL_BASED_DIR64 << 12) | off);
    }
    let mut out = Vec::new();
    for (page_rva, mut entries) in pages {
        if !entries.len().is_multiple_of(2) {
            entries.push(0); // IMAGE_REL_BASED_ABSOLUTE padding to 4-byte boundary
        }
        let block_size = (8 + entries.len() * 2) as u32;
        out.extend_from_slice(&page_rva.to_le_bytes());
        out.extend_from_slice(&block_size.to_le_bytes());
        for e in entries {
            out.extend_from_slice(&e.to_le_bytes());
        }
    }
    out
}

/// Read the active `BASERELOC` table and filter out any prior delta patch
/// entries targeting `.wztxt` or `.wzdat`.
pub(crate) fn read_base_reloc_state(
    pe: &PeInfo,
    wztxt: &PeSection,
    wzdat: &PeSection,
    wzrel: &PeSection,
    exe_file: &mut fs::File,
    file_len: usize,
) -> Result<BaseRelocState, PatchError> {
    if pe.basereloc_size == 0 || pe.basereloc_rva == 0 {
        return Ok(BaseRelocState::default());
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
        return Err(PatchError::format("PE BASERELOC directory exceeds file bounds"));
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

    Ok(BaseRelocState {
        blocks,
        base_rvas,
        had_prior_delta,
    })
}

// ---------------------------------------------------------------------------
// COFF x86-64 Relocation Applicator + In-Place Leaf Function Patching
// ---------------------------------------------------------------------------

/// Apply a single COFF x86-64 relocation (`r_type`) at `patch_off` inside
/// `target_slice` (located at virtual RVA `patch_rva`), targeting `target_rva`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_coff_x86_64_reloc(
    pe: &PeInfo,
    target_slice: &mut [u8],
    patch_off: usize,
    patch_rva: u32,
    r_type: u16,
    target_rva: u32,
    is_pdata: bool,
    dir64_rvas: &mut Vec<u32>,
) -> Result<(), String> {
    match r_type {
        pe::IMAGE_REL_AMD64_ABSOLUTE => Ok(()),
        pe::IMAGE_REL_AMD64_REL32
        | pe::IMAGE_REL_AMD64_REL32_1
        | pe::IMAGE_REL_AMD64_REL32_2
        | pe::IMAGE_REL_AMD64_REL32_3
        | pe::IMAGE_REL_AMD64_REL32_4
        | pe::IMAGE_REL_AMD64_REL32_5 => {
            if patch_off + 4 > target_slice.len() {
                return Err("REL32 relocation out of section bounds".into());
            }
            let inline_addend =
                i32::from_le_bytes(target_slice[patch_off..patch_off + 4].try_into().unwrap())
                    as i64;
            let extra = (r_type - pe::IMAGE_REL_AMD64_REL32) as i64;
            let disp = (target_rva as i64) - ((patch_rva as i64) + 4 + extra) + inline_addend;
            let Ok(disp32) = i32::try_from(disp) else {
                return Err(format!("REL32 displacement out of range: {disp}"));
            };
            target_slice[patch_off..patch_off + 4].copy_from_slice(&disp32.to_le_bytes());
            Ok(())
        }
        pe::IMAGE_REL_AMD64_ADDR64 => {
            if is_pdata {
                return Err("unexpected ADDR64 relocation in .pdata".into());
            }
            if patch_off + 8 > target_slice.len() {
                return Err("ADDR64 relocation out of section bounds".into());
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
        pe::IMAGE_REL_AMD64_ADDR32 => {
            if is_pdata {
                return Err("unexpected ADDR32 relocation in .pdata".into());
            }
            if (pe.dll_characteristics & IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE) != 0 {
                return Err("ADDR32 relocation unsupported in ASLR DYNAMIC_BASE PE32+".into());
            }
            if patch_off + 4 > target_slice.len() {
                return Err("ADDR32 relocation out of section bounds".into());
            }
            let inline_addend =
                u32::from_le_bytes(target_slice[patch_off..patch_off + 4].try_into().unwrap())
                    as u64;
            let va = pe
                .image_base
                .checked_add(target_rva as u64)
                .and_then(|v| v.checked_add(inline_addend))
                .ok_or_else(|| "ADDR32 virtual address overflow".to_string())?;
            let Ok(va32) = u32::try_from(va) else {
                return Err(format!("ADDR32 target VA {va:#x} exceeds 32-bit range"));
            };
            target_slice[patch_off..patch_off + 4].copy_from_slice(&va32.to_le_bytes());
            Ok(())
        }
        pe::IMAGE_REL_AMD64_ADDR32NB => {
            if patch_off + 4 > target_slice.len() {
                return Err("ADDR32NB relocation out of section bounds".into());
            }
            let inline_addend =
                i32::from_le_bytes(target_slice[patch_off..patch_off + 4].try_into().unwrap())
                    as i64;
            let val = (target_rva as i64 + inline_addend) as u32;
            target_slice[patch_off..patch_off + 4].copy_from_slice(&val.to_le_bytes());
            Ok(())
        }
        pe::IMAGE_REL_AMD64_SECREL => {
            if patch_off + 4 > target_slice.len() {
                return Err("SECREL relocation out of section bounds".into());
            }
            let Some(owner_sec) = pe.section_containing_rva(target_rva) else {
                return Err(format!(
                    "SECREL target RVA {target_rva:#x} not inside any PE section"
                ));
            };
            let inline_addend =
                i32::from_le_bytes(target_slice[patch_off..patch_off + 4].try_into().unwrap())
                    as i64;
            let secrel = ((target_rva - owner_sec.virtual_address) as i64 + inline_addend) as u32;
            target_slice[patch_off..patch_off + 4].copy_from_slice(&secrel.to_le_bytes());
            Ok(())
        }
        pe::IMAGE_REL_AMD64_SECTION => {
            if patch_off + 2 > target_slice.len() {
                return Err("SECTION relocation out of section bounds".into());
            }
            let Some(sec_idx) = pe.section_index_containing_rva(target_rva) else {
                return Err(format!(
                    "SECTION target RVA {target_rva:#x} not inside any PE section"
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
        IMAGE_REL_AMD64_SECREL7 => {
            if patch_off >= target_slice.len() {
                return Err("SECREL7 relocation out of section bounds".into());
            }
            let Some(owner_sec) = pe.section_containing_rva(target_rva) else {
                return Err(format!(
                    "SECREL7 target RVA {target_rva:#x} not inside any PE section"
                ));
            };
            let inline = target_slice[patch_off] as u32;
            let val = (target_rva - owner_sec.virtual_address).wrapping_add(inline);
            if val > 0x7F {
                return Err(format!("SECREL7 offset {val:#x} exceeds 7-bit range"));
            }
            target_slice[patch_off] = val as u8;
            Ok(())
        }
        other => Err(format!("unsupported COFF x86-64 relocation type {other:#x}")),
    }
}

/// Span of a defined code symbol inside a COFF `.text*` section.
#[derive(Debug, Clone)]
pub(crate) struct PeFuncSpan {
    pub(crate) obj_idx: usize,
    pub(crate) sec_idx: SectionIndex,
    pub(crate) sym_idx: SymbolIndex,
    pub(crate) name: String,
    pub(crate) off_in_sec: usize,
    pub(crate) len: usize,
}

/// Pending direct in-place `.text` overwrite for a leaf function that fits
/// inside its base slot without unwind changes.
#[derive(Debug, Clone)]
pub(crate) struct PendingPeInPlace {
    pub(crate) file_off: u64,
    pub(crate) base_rva: u32,
    pub(crate) slot_size: usize,
    pub(crate) bytes: Vec<u8>,
}

/// Classification of symbols referenced by delta `.pdata` or `.rdata`/`.xdata`.
#[derive(Debug, Default)]
pub(crate) struct DeltaRefSummary {
    pub(crate) pdata_local_syms: FxHashSet<(usize, SymbolIndex)>,
    pub(crate) pdata_sym_names: FxHashSet<String>,
    pub(crate) data_ref_local_syms: FxHashSet<(usize, SymbolIndex)>,
    pub(crate) data_ref_sym_names: FxHashSet<String>,
}

fn is_standard_sec_name(name: &str, prefix: &str) -> bool {
    name == prefix
        || name
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with('$'))
}

/// Inspect all non-skipped `.pdata`, `.xdata`, and `.rdata`/`.rodata` sections
/// across `coffs` to identify code symbols that carry unwind metadata or are
/// referenced by delta read-only data (e.g., vtables).
pub(crate) fn collect_delta_ref_summary(
    coffs: &[ParsedCoffObj<'_>],
    skipped_sections: &FxHashSet<(usize, SectionIndex)>,
) -> DeltaRefSummary {
    let mut summary = DeltaRefSummary::default();
    for (obj_idx, cf) in coffs.iter().enumerate() {
        for sec in cf.sections() {
            if skipped_sections.contains(&(obj_idx, sec.index())) {
                continue;
            }
            let name = sec.name().unwrap_or("");
            let raw_len = sec.data().map_or(0, <[u8]>::len);
            let sec_len = (sec.size() as usize).max(raw_len);
            if sec_len == 0 {
                continue;
            }
            let is_pdata = is_standard_sec_name(name, ".pdata");
            let is_data = is_standard_sec_name(name, ".rdata")
                || is_standard_sec_name(name, ".rodata")
                || is_standard_sec_name(name, ".xdata");
            if !is_pdata && !is_data {
                continue;
            }
            for (_off, rel) in sec.relocations() {
                if let RelocationTarget::Symbol(sym_idx) = rel.target() {
                    if is_pdata {
                        summary.pdata_local_syms.insert((obj_idx, sym_idx));
                        if let Ok(sym) = cf.symbol_by_index(sym_idx)
                            && let Ok(sname) = sym.name()
                            && !sname.is_empty()
                        {
                            summary.pdata_sym_names.insert(sname.to_string());
                        }
                    } else {
                        summary.data_ref_local_syms.insert((obj_idx, sym_idx));
                        if let Ok(sym) = cf.symbol_by_index(sym_idx)
                            && let Ok(sname) = sym.name()
                            && !sname.is_empty()
                        {
                            summary.data_ref_sym_names.insert(sname.to_string());
                        }
                    }
                }
            }
        }
    }
    summary
}

/// Extract per-function byte spans for every defined code symbol (global and
/// local/static) in non-skipped `.text*` sections.
pub(crate) fn extract_coff_text_func_spans(
    coffs: &[ParsedCoffObj<'_>],
    skipped_sections: &FxHashSet<(usize, SectionIndex)>,
    skipped_symbols: &FxHashSet<(usize, SymbolIndex)>,
) -> FxHashMap<String, Vec<PeFuncSpan>> {
    let mut out: FxHashMap<String, Vec<PeFuncSpan>> = FxHashMap::default();
    for (obj_idx, cf) in coffs.iter().enumerate() {
        let mut by_sec: FxHashMap<SectionIndex, Vec<(usize, SymbolIndex, String)>> =
            FxHashMap::default();
        for sym in cf.symbols() {
            let Some(sec_idx) = sym.section_index() else {
                continue;
            };
            if skipped_sections.contains(&(obj_idx, sec_idx))
                || skipped_symbols.contains(&(obj_idx, sym.index()))
            {
                continue;
            }
            if sym.kind() == SymbolKind::Section || sym.kind() == SymbolKind::File {
                continue;
            }
            let Ok(sec) = cf.section_by_index(sec_idx) else {
                continue;
            };
            if !is_standard_sec_name(sec.name().unwrap_or(""), ".text") {
                continue;
            }
            let Ok(name) = sym.name() else { continue };
            if name.is_empty() || name.starts_with(".L") || name.starts_with('$') {
                continue;
            }
            by_sec
                .entry(sec_idx)
                .or_default()
                .push((sym.address() as usize, sym.index(), name.to_string()));
        }

        for (sec_idx, mut defs) in by_sec {
            let Ok(sec) = cf.section_by_index(sec_idx) else {
                continue;
            };
            let raw_len = sec.data().map_or(0, <[u8]>::len);
            let sec_len = (sec.size() as usize).max(raw_len);
            defs.sort_by_key(|&(off, _, _)| off);
            for (i, &(start, sym_idx, ref name)) in defs.iter().enumerate() {
                let next_start = defs[i + 1..]
                    .iter()
                    .find(|&&(o, _, _)| o > start)
                    .map_or(sec_len, |&(o, _, _)| o);
                if next_start <= start || next_start > sec_len {
                    continue;
                }
                out.entry(name.clone()).or_default().push(PeFuncSpan {
                    obj_idx,
                    sec_idx,
                    sym_idx,
                    name: name.clone(),
                    off_in_sec: start,
                    len: next_start - start,
                });
            }
        }
    }
    out
}

pub(crate) enum InPlaceAttempt {
    NeedsPlacement,
    Unchanged,
    Patch(PendingPeInPlace),
}

/// Attempt to relocate a single leaf function directly at `base_sym.rva` for
/// zero-trampoline in-place patching (or unchanged skipping).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_relocate_pe_func_in_place(
    pe: &PeInfo,
    text_sec: &PeSection,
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
    base_pdata: &BasePdataState,
    base_relocs: &BaseRelocState,
    ref_summary: &DeltaRefSummary,
    delta_global_names: &FxHashSet<String>,
) -> Result<InPlaceAttempt, PatchError> {
    if span.len == 0 || span.len > base_sym.slot_size as usize {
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
        let mut buf = vec![0xCCu8; span.len];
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
        if r_type == pe::IMAGE_REL_AMD64_ABSOLUTE {
            continue;
        }
        if r_type == pe::IMAGE_REL_AMD64_ADDR64 {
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
            // References another local section (e.g. delta `.rdata` or helper `.text`).
            return Ok(InPlaceAttempt::NeedsPlacement);
        } else {
            let Ok(name) = target_sym.name() else {
                return Ok(InPlaceAttempt::NeedsPlacement);
            };
            // If target is redefined in this delta batch, place into `.wztxt` to keep consistent.
            if delta_global_names.contains(name) && name != span.name {
                return Ok(InPlaceAttempt::NeedsPlacement);
            }
            if let Some(&reused_rva) = reused_rdata.reused_globals.get(name) {
                reused_rva
            } else if let Some(found) = lookup_pe_base_sym(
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
                    .get_or_insert_with(|| parse_pe_iat_from_file(pe, exe_file, file_len));
                if let Some(iat_rva) = iat.lookup_imp(name) {
                    iat_rva
                } else {
                    // Let Phase 4 report the exact unresolved symbol fallback cleanly.
                    return Ok(InPlaceAttempt::NeedsPlacement);
                }
            }
        };

        if apply_coff_x86_64_reloc(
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

/// Output of root classification across required and additional delta functions.
pub(crate) struct ClassifiedPeRoots {
    pub(crate) in_place_patches: Vec<PendingPeInPlace>,
    pub(crate) in_place_spans: Vec<PeFuncSpan>,
    pub(crate) handled_in_place_syms: FxHashSet<(usize, SymbolIndex)>,
    pub(crate) trampoline_specs: Vec<(String, PeFuncSpan, SymLookup)>,
    pub(crate) skipped_dead_roots: usize,
    pub(crate) unchanged_roots: usize,
}

/// Outcome of [`classify_pe_roots`].
pub(crate) enum PeRootClassification {
    Ready(ClassifiedPeRoots),
    Fallback(String),
}

/// Classify all required and additional delta code roots (both global and
/// local/static) into dead-stripped skips, in-place leaf patches / unchanged
/// skips, or `.wztxt` trampoline entries.
#[allow(clippy::too_many_arguments)]
pub(crate) fn classify_pe_roots(
    pe: &PeInfo,
    text_sec: &PeSection,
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
    base_pdata: &BasePdataState,
    base_relocs: &BaseRelocState,
    ref_summary: &DeltaRefSummary,
    options: PePatchOptions,
) -> Result<PeRootClassification, PatchError> {
    let mut delta_new_sym_names: FxHashSet<String> = FxHashSet::default();
    let mut global_code_names: Vec<String> = Vec::new();
    let mut local_code_names: Vec<String> = Vec::new();
    for (name, spans) in func_spans {
        let first_stem = spans
            .first()
            .and_then(|sp| obj_stems.get(sp.obj_idx))
            .and_then(|s| s.as_deref());
        if lookup_pe_base_sym(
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

    let min_slot_size: u32 = if options.wide_trampolines { 14 } else { 5 };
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
            return Ok(PeRootClassification::Fallback(format!(
                "required root `{root_name}` not defined in delta object"
            )));
        };
        if spans.len() > 1 {
            return Ok(PeRootClassification::Fallback(format!(
                "required root `{root_name}` is ambiguously defined across delta objects"
            )));
        }
        let span = &spans[0];
        let obj_stem = obj_stems.get(span.obj_idx).and_then(|s| s.as_deref());
        let base_sym = match lookup_pe_base_sym_raw(
            symidx,
            exports_cache,
            pe,
            exe_file,
            file_len,
            root_name,
            obj_stem,
        ) {
            Some(sym) if sym.ambiguous() => {
                return Ok(PeRootClassification::Fallback(format!(
                    "required root `{root_name}` is ambiguous across multiple RVAs in base PE symbol index"
                )));
            }
            Some(sym) => sym,
            None if options.allow_dead_stripped_roots => {
                skipped_dead_roots += 1;
                continue;
            }
            None => {
                return Ok(PeRootClassification::Fallback(format!(
                    "required root `{root_name}` not found in base PE symbol index"
                )));
            }
        };
        if !base_sym.in_text() {
            return Ok(PeRootClassification::Fallback(format!(
                "required root `{root_name}` is not in base .text"
            )));
        }
        if base_sym.aliased_text() {
            return Ok(PeRootClassification::Fallback(format!(
                "required root `{root_name}` shares .text RVA with another symbol"
            )));
        }
        if !options.wide_trampolines {
            match try_relocate_pe_func_in_place(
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
            return Ok(PeRootClassification::Fallback(format!(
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
        let Some(base_sym) = lookup_pe_base_sym_raw(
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
            return Ok(PeRootClassification::Fallback(format!(
                "root `{name}` is ambiguous across multiple RVAs in base PE symbol index"
            )));
        }
        if base_sym.in_text() {
            if base_sym.aliased_text() {
                return Ok(PeRootClassification::Fallback(format!(
                    "root `{name}` cannot be trampolined safely (aliased=true, slot={}B, need>={min_slot_size}B)",
                    base_sym.slot_size
                )));
            }
            if !options.wide_trampolines {
                match try_relocate_pe_func_in_place(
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
                return Ok(PeRootClassification::Fallback(format!(
                    "root `{name}` cannot be trampolined safely (aliased=false, slot={}B, need>={min_slot_size}B)",
                    base_sym.slot_size
                )));
            }
            trampoline_specs.push((name.clone(), span.clone(), base_sym));
        }
    }

    Ok(PeRootClassification::Ready(ClassifiedPeRoots {
        in_place_patches,
        in_place_spans,
        handled_in_place_syms,
        trampoline_specs,
        skipped_dead_roots,
        unchanged_roots,
    }))
}
