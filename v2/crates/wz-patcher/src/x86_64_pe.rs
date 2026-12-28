//! In-place PE32+ (Windows x86-64) executable binary patcher.
//!
//! Mirror of [`crate::arm64_macho`] (ARM64 Mach-O) for `x86_64-pc-windows-msvc`:
//! - Base preparation ([`prepare_patchable_pe_base`]) indexes symbols from the
//!   linker's `/MAP` output into a self-contained sorted-hash `.prepared.symidx`
//!   (`WZPESYM1`) and appends four slack sections at the end of the PE image
//!   without shifting any existing section RVA:
//!   - `.wztxt` (4 MiB, `RX`): patched function code
//!   - `.wzdat` (1 MiB, `RW`): patched read-only constants, vtables, and `.xdata`
//!   - `.wzrel` (`orig_reloc + 256 KiB`, `R|DISCARDABLE`): copy of original
//!     `.reloc` plus slack for new `IMAGE_REL_BASED_DIR64` base-relocation
//!     blocks so patched binaries remain 100% ASLR (`DYNAMIC_BASE`) compatible.
//!   - `.wzpda` (`orig_pdata + 256 KiB`, `R`): copy of original `.pdata`
//!     `RUNTIME_FUNCTION` table plus slack for patched `.wztxt` unwind entries
//!     so Win64 `panic=unwind` / `RtlLookupFunctionEntry` unwinds cleanly.
//! - Patching ([`patch_pe_amd64_with_roots`]) loads delta COFF `.obj` files,
//!   places their code/rdata/xdata into `.wztxt`/`.wzdat`, resolves x86-64 COFF
//!   relocations (`REL32`, `REL32_1..5`, `ADDR64`, `ADDR32NB`, `SECREL`),
//!   appends sorted `.pdata` entries into `.wzpda` (updating `EXCEPTION` dir),
//!   writes 5-byte `E9 rel32` jump trampolines at each modified root entry
//!   point in `.text`, and updates `BASERELOC` when new `ADDR64` relocations
//!   are present.
//!
//! Strictly fail-closed: Authenticode-signed executables, unresolved symbols,
//! aliased root addresses, slots smaller than 5 bytes, mutable `.data`/`.bss`,
//! redefined exported `.rdata` statics, custom sections, TLS definitions, slack
//! exhaustion, or unsupported relocations return [`PatchOutcome::Fallback`].

use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

use object::pe;
use object::read::coff::CoffFile;
use object::{
    Object as _, ObjectSection as _, ObjectSymbol as _, RelocationFlags, SectionKind, SymbolKind,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::PatchError;
use crate::arm64_macho::{PatchOutcome, PatchReport};
use crate::x86_64_pe_ext::{
    ClassifiedPeRoots, IMAGE_DIRECTORY_ENTRY_IMPORT, PeIatTable, PeRootClassification,
    apply_coff_x86_64_reloc, classify_pe_roots, collect_delta_ref_summary,
    extract_coff_text_func_spans, parse_pe_iat_from_file, pdata_entry_targets_skipped_section,
    plan_comdat_and_weak_dedup, read_base_pdata_state, read_base_reloc_state, read_pe_headers,
    validate_coff_sections_and_exports,
};

pub const PE_PATCH_TEXT_SIZE: usize = 4 * 1024 * 1024; // 4 MiB RX slack
pub const PE_PATCH_DATA_SIZE: usize = 1024 * 1024; // 1 MiB RW slack
pub const PE_PATCH_RELOC_SLACK: usize = 256 * 1024; // 256 KiB DIR64 base-reloc slack
pub const PE_PATCH_PDATA_SLACK: usize = 256 * 1024; // 256 KiB RUNTIME_FUNCTION (.pdata) slack

pub(crate) const WZTXT_NAME: [u8; 8] = *b".wztxt\0\0";
const WZDAT_NAME: [u8; 8] = *b".wzdat\0\0";
const WZREL_NAME: [u8; 8] = *b".wzrel\0\0";
const WZPDA_NAME: [u8; 8] = *b".wzpda\0\0";

const PE_SYMIDX_MAGIC: &[u8; 8] = b"WZPESYM1";
const PE_SYMIDX_HEADER_LEN: usize = 32;
const PE_SYMIDX_ENTRY_LEN: usize = 24;

const SYM_FLAG_IN_TEXT: u16 = 1 << 0;
const SYM_FLAG_ALIASED_TEXT: u16 = 1 << 1;
const SYM_FLAG_AMBIGUOUS: u16 = 1 << 2;

const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;
const IMAGE_SCN_CNT_INITIALIZED_DATA: u32 = 0x0000_0040;
const IMAGE_SCN_MEM_DISCARDABLE: u32 = 0x0200_0000;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

const IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE: u16 = 0x0040;
pub(crate) const IMAGE_REL_BASED_DIR64: u16 = 10;

// ---------------------------------------------------------------------------
// Little-endian & hashing helpers
// ---------------------------------------------------------------------------

#[inline]
fn read_le_u16(buf: &[u8], off: usize) -> Result<u16, String> {
    let b: [u8; 2] = buf
        .get(off..off + 2)
        .ok_or_else(|| format!("out-of-bounds u16 read at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u16::from_le_bytes(b))
}

#[inline]
pub(crate) fn read_le_u32(buf: &[u8], off: usize) -> Result<u32, String> {
    let b: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or_else(|| format!("out-of-bounds u32 read at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u32::from_le_bytes(b))
}

#[inline]
pub(crate) fn read_le_u64(buf: &[u8], off: usize) -> Result<u64, String> {
    let b: [u8; 8] = buf
        .get(off..off + 8)
        .ok_or_else(|| format!("out-of-bounds u64 read at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u64::from_le_bytes(b))
}

#[inline]
fn write_le_u16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn write_le_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn align_up_u32(v: u32, align: u32) -> u32 {
    if align <= 1 {
        return v;
    }
    let mask = align - 1;
    (v + mask) & !mask
}

#[inline]
fn align_up_usize(v: usize, align: usize) -> usize {
    if align <= 1 {
        return v;
    }
    let mask = align - 1;
    (v + mask) & !mask
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    wz_runtime::fnv1a64(bytes)
}

fn file_source_stamp(path: &Path) -> Option<String> {
    let meta = fs::metadata(path).ok()?;
    let mtime_nanos = meta
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos();
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Some(format!(
            "{}:{}:{}:{}",
            meta.dev(),
            meta.ino(),
            meta.len(),
            mtime_nanos
        ))
    }
    #[cfg(not(unix))]
    {
        Some(format!("{}:{}", meta.len(), mtime_nanos))
    }
}

fn write_atomic(dest: &Path, payload: &[u8]) -> std::io::Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

    if let Some(dir) = dest.parent()
        && !dir.as_os_str().is_empty()
    {
        let _ = fs::create_dir_all(dir);
    }
    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut staged = dest.as_os_str().to_os_string();
    staged.push(format!(".wzstage-{}-{seq}", std::process::id()));
    let staged_path = std::path::PathBuf::from(staged);
    if let Err(err) = fs::write(&staged_path, payload) {
        let _ = fs::remove_file(&staged_path);
        return Err(err);
    }
    match fs::rename(&staged_path, dest) {
        Ok(()) => Ok(()),
        Err(err) => {
            let _ = fs::remove_file(&staged_path);
            Err(err)
        }
    }
}

// ---------------------------------------------------------------------------
// PE32+ Header & Section Table Representation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct PeSection {
    pub(crate) name: [u8; 8],
    pub(crate) virtual_size: u32,
    pub(crate) virtual_address: u32,
    pub(crate) size_of_raw_data: u32,
    pub(crate) pointer_to_raw_data: u32,
    _characteristics: u32,
}

impl PeSection {
    fn name_str(&self) -> &str {
        let end = self.name.iter().position(|&b| b == 0).unwrap_or(8);
        std::str::from_utf8(&self.name[..end]).unwrap_or("")
    }

    pub(crate) fn rva_to_file_off(&self, rva: u32) -> Option<usize> {
        let span = self.virtual_size.max(self.size_of_raw_data);
        if rva >= self.virtual_address && rva < self.virtual_address.saturating_add(span) {
            let delta = rva - self.virtual_address;
            if delta < self.size_of_raw_data {
                return Some((self.pointer_to_raw_data + delta) as usize);
            }
        }
        None
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PeInfo {
    file_hdr_off: usize,
    opt_hdr_off: usize,
    sec_table_off: usize,
    data_dir_off: usize,
    num_data_dirs: usize,
    num_sections: u16,
    pub(crate) image_base: u64,
    section_alignment: u32,
    file_alignment: u32,
    size_of_headers: u32,
    pub(crate) dll_characteristics: u16,
    pub(crate) import_rva: u32,
    pub(crate) import_size: u32,
    security_size: u32,
    pub(crate) exception_rva: u32,
    pub(crate) exception_size: u32,
    pub(crate) basereloc_rva: u32,
    pub(crate) basereloc_size: u32,
    debug_rva: u32,
    debug_size: u32,
    pub(crate) sections: Vec<PeSection>,
}

impl PeInfo {
    pub(crate) fn parse(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 0x40 || &buf[0..2] != b"MZ" {
            return Err("not a PE executable (missing MZ signature)".into());
        }
        let pe_off = read_le_u32(buf, 0x3c)? as usize;
        if pe_off + 24 > buf.len() || &buf[pe_off..pe_off + 4] != b"PE\0\0" {
            return Err("invalid PE signature".into());
        }
        let file_hdr_off = pe_off + 4;
        let machine = read_le_u16(buf, file_hdr_off)?;
        if machine != pe::IMAGE_FILE_MACHINE_AMD64 {
            return Err(format!("not AMD64 PE (machine {machine:#x})"));
        }
        let num_sections = read_le_u16(buf, file_hdr_off + 2)?;
        let size_of_opt = read_le_u16(buf, file_hdr_off + 16)? as usize;
        let opt_hdr_off = file_hdr_off + 20;
        if size_of_opt < 112 || opt_hdr_off + size_of_opt > buf.len() {
            return Err("truncated PE optional header".into());
        }
        let magic = read_le_u16(buf, opt_hdr_off)?;
        if magic != pe::IMAGE_NT_OPTIONAL_HDR64_MAGIC {
            return Err(format!("not PE32+ (optional magic {magic:#x})"));
        }
        let image_base = read_le_u64(buf, opt_hdr_off + 24)?;
        let section_alignment = read_le_u32(buf, opt_hdr_off + 32)?;
        let file_alignment = read_le_u32(buf, opt_hdr_off + 36)?;
        if !section_alignment.is_power_of_two()
            || !file_alignment.is_power_of_two()
            || file_alignment == 0
        {
            return Err("invalid PE section/file alignment".into());
        }
        let size_of_headers = read_le_u32(buf, opt_hdr_off + 60)?;
        let dll_characteristics = read_le_u16(buf, opt_hdr_off + 70)?;
        let num_data_dirs = read_le_u32(buf, opt_hdr_off + 108)? as usize;
        let data_dir_off = opt_hdr_off + 112;
        if data_dir_off + num_data_dirs.saturating_mul(8) > opt_hdr_off + size_of_opt {
            return Err("PE data directories exceed optional header".into());
        }

        let dir_entry = |idx: usize| -> Result<(u32, u32), String> {
            if idx >= num_data_dirs {
                return Ok((0, 0));
            }
            let o = data_dir_off + idx * 8;
            Ok((read_le_u32(buf, o)?, read_le_u32(buf, o + 4)?))
        };
        let (import_rva, import_size) = dir_entry(IMAGE_DIRECTORY_ENTRY_IMPORT)?;
        let (exception_rva, exception_size) = dir_entry(pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION)?;
        let (_, security_size) = dir_entry(pe::IMAGE_DIRECTORY_ENTRY_SECURITY)?;
        let (basereloc_rva, basereloc_size) = dir_entry(pe::IMAGE_DIRECTORY_ENTRY_BASERELOC)?;
        let (debug_rva, debug_size) = dir_entry(pe::IMAGE_DIRECTORY_ENTRY_DEBUG)?;

        let sec_table_off = opt_hdr_off + size_of_opt;
        let table_end = sec_table_off + (num_sections as usize) * 40;
        if table_end > buf.len() {
            return Err("PE section table exceeds file size".into());
        }
        let mut sections = Vec::with_capacity(num_sections as usize);
        for i in 0..(num_sections as usize) {
            let o = sec_table_off + i * 40;
            let mut name = [0u8; 8];
            name.copy_from_slice(&buf[o..o + 8]);
            sections.push(PeSection {
                name,
                virtual_size: read_le_u32(buf, o + 8)?,
                virtual_address: read_le_u32(buf, o + 12)?,
                size_of_raw_data: read_le_u32(buf, o + 16)?,
                pointer_to_raw_data: read_le_u32(buf, o + 20)?,
                _characteristics: read_le_u32(buf, o + 36)?,
            });
        }
        Ok(Self {
            file_hdr_off,
            opt_hdr_off,
            sec_table_off,
            data_dir_off,
            num_data_dirs,
            num_sections,
            image_base,
            section_alignment,
            file_alignment,
            size_of_headers,
            dll_characteristics,
            import_rva,
            import_size,
            security_size,
            exception_rva,
            exception_size,
            basereloc_rva,
            basereloc_size,
            debug_rva,
            debug_size,
            sections,
        })
    }

    pub(crate) fn find_section(&self, name: &[u8; 8]) -> Option<&PeSection> {
        self.sections.iter().find(|s| &s.name == name)
    }

    fn text_section(&self) -> Option<&PeSection> {
        self.sections.iter().find(|s| s.name_str() == ".text")
    }

    pub(crate) fn rva_to_file_off(&self, rva: u32) -> Option<usize> {
        self.sections.iter().find_map(|s| s.rva_to_file_off(rva))
    }

    pub(crate) fn section_containing_rva(&self, rva: u32) -> Option<&PeSection> {
        self.sections.iter().find(|s| {
            let span = s.virtual_size.max(s.size_of_raw_data);
            rva >= s.virtual_address && rva < s.virtual_address.saturating_add(span)
        })
    }

    pub(crate) fn section_index_containing_rva(&self, rva: u32) -> Option<usize> {
        self.sections.iter().position(|s| {
            let span = s.virtual_size.max(s.size_of_raw_data);
            rva >= s.virtual_address && rva < s.virtual_address.saturating_add(span)
        })
    }
}

// ---------------------------------------------------------------------------
// MSVC / lld-link `/MAP` Parser + Compact `WZPESYM1` Binary Symbol Index
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct MapSymbol {
    name: String,
    rva: u32,
}

/// Parse an MSVC `link.exe` / `lld-link` `/MAP` file into `(preferred_base, symbols)`.
fn parse_msvc_map(text: &str, fallback_base: u64) -> Result<(u64, Vec<MapSymbol>), String> {
    let mut preferred_base = fallback_base;
    let mut symbols: Vec<MapSymbol> = Vec::new();
    let mut in_symbols = false;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("Preferred load address is") {
            if let Ok(base) = u64::from_str_radix(rest.trim(), 16) {
                preferred_base = base;
            }
            continue;
        }
        if (line.starts_with("Address") && line.contains("Publics by Value"))
            || line == "Static symbols"
        {
            in_symbols = true;
            continue;
        }
        if line.starts_with("entry point at") || line.starts_with("Start") {
            continue;
        }
        if !in_symbols {
            continue;
        }

        // Format: `0001:00000130       symbol_name      0000000140001130 f   obj`
        let mut parts = line.split_whitespace();
        let Some(sec_off) = parts.next() else {
            continue;
        };
        let Some((sec_hex, _off_hex)) = sec_off.split_once(':') else {
            continue;
        };
        if sec_hex.len() != 4 {
            continue;
        }
        let Ok(sec_num) = u16::from_str_radix(sec_hex, 16) else {
            continue;
        };
        if sec_num == 0 {
            continue;
        }
        let Some(name) = parts.next() else { continue };
        if name.is_empty() || name.starts_with('.') {
            continue;
        }
        let Some(addr_hex) = parts.next() else {
            continue;
        };
        let Ok(va) = u64::from_str_radix(addr_hex, 16) else {
            continue;
        };
        if va < preferred_base {
            continue;
        }
        let Ok(rva) = u32::try_from(va - preferred_base) else {
            continue;
        };
        symbols.push(MapSymbol {
            name: name.to_string(),
            rva,
        });
    }

    if symbols.is_empty() {
        return Err("no symbols parsed from /MAP file".into());
    }
    Ok((preferred_base, symbols))
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SymLookup {
    pub(crate) rva: u32,
    pub(crate) slot_size: u32,
    flags: u16,
}

impl SymLookup {
    pub(crate) fn in_text(self) -> bool {
        (self.flags & SYM_FLAG_IN_TEXT) != 0
    }

    pub(crate) fn aliased_text(self) -> bool {
        (self.flags & SYM_FLAG_ALIASED_TEXT) != 0
    }

    pub(crate) fn ambiguous(self) -> bool {
        (self.flags & SYM_FLAG_AMBIGUOUS) != 0
    }
}

/// Write a self-contained sorted-by-hash `WZPESYM1` symbol index from `symbols`.
fn write_pe_symbol_index(
    pe: &PeInfo,
    symbols: &[MapSymbol],
    symidx_path: &Path,
) -> Result<(), String> {
    let text = pe
        .text_section()
        .ok_or_else(|| "PE binary has no .text section".to_string())?;
    let text_start = text.virtual_address;
    let text_end = text_start.saturating_add(text.virtual_size.max(text.size_of_raw_data));

    // Collect all distinct (name, rva) pairs first so duplicate-named static symbols at
    // different `.text` RVAs still bound preceding `.text` slot sizes and mark aliases,
    // then exclude ambiguous multi-RVA names from the lookup index (fail closed).
    enum NameRva {
        Unique(u32),
        Ambiguous,
    }
    let mut distinct_pairs: HashSet<(&str, u32)> = HashSet::with_capacity(symbols.len());
    let mut by_name: HashMap<&str, NameRva> = HashMap::with_capacity(symbols.len());
    for s in symbols {
        if !distinct_pairs.insert((s.name.as_str(), s.rva)) {
            continue;
        }
        match by_name.get_mut(s.name.as_str()) {
            None => {
                by_name.insert(s.name.as_str(), NameRva::Unique(s.rva));
            }
            Some(slot) => {
                *slot = NameRva::Ambiguous;
            }
        }
    }

    let mut text_rva_counts: FxHashMap<u32, u32> = FxHashMap::default();
    let mut all_text_rvas: Vec<u32> = Vec::new();
    for &(_, rva) in &distinct_pairs {
        if rva >= text_start && rva < text_end {
            *text_rva_counts.entry(rva).or_insert(0) += 1;
            all_text_rvas.push(rva);
        }
    }
    all_text_rvas.sort_unstable();
    all_text_rvas.dedup();

    struct RawEntry {
        hash: u64,
        str_off: u32,
        str_len: u16,
        flags: u16,
        rva: u32,
        slot_size: u32,
    }

    let mut strtab: Vec<u8> = Vec::with_capacity(by_name.len() * 48);
    let mut entries: Vec<RawEntry> = Vec::with_capacity(by_name.len());

    for (name, slot) in by_name {
        let nb = name.as_bytes();
        let str_len = u16::try_from(nb.len())
            .map_err(|_| format!("PE symbol name exceeds u16::MAX bytes ({}B)", nb.len()))?;
        let str_off = u32::try_from(strtab.len())
            .map_err(|_| "PE symbol string table exceeds 4 GiB".to_string())?;
        strtab.extend_from_slice(nb);
        let (rva, flags, slot_size) = match slot {
            NameRva::Ambiguous => (0, SYM_FLAG_AMBIGUOUS, 0),
            NameRva::Unique(rva) => {
                let in_text = rva >= text_start && rva < text_end;
                let mut flags = 0u16;
                let slot_size = if in_text {
                    flags |= SYM_FLAG_IN_TEXT;
                    if text_rva_counts.get(&rva).copied().unwrap_or(0) > 1 {
                        flags |= SYM_FLAG_ALIASED_TEXT;
                    }
                    let next_rva = match all_text_rvas.binary_search(&rva) {
                        Ok(idx) if idx + 1 < all_text_rvas.len() => all_text_rvas[idx + 1],
                        _ => text_end,
                    };
                    next_rva.saturating_sub(rva)
                } else {
                    0
                };
                (rva, flags, slot_size)
            }
        };
        entries.push(RawEntry {
            hash: fnv1a_64(nb),
            str_off,
            str_len,
            flags,
            rva,
            slot_size,
        });
    }

    entries.sort_unstable_by_key(|e| e.hash);
    let count = u32::try_from(entries.len()).map_err(|_| "symbol table too large".to_string())?;
    let strtab_off = (PE_SYMIDX_HEADER_LEN + entries.len() * PE_SYMIDX_ENTRY_LEN) as u64;

    let mut out = Vec::with_capacity(strtab_off as usize + strtab.len());
    out.extend_from_slice(PE_SYMIDX_MAGIC);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&pe.image_base.to_le_bytes());
    out.extend_from_slice(&strtab_off.to_le_bytes());
    for e in &entries {
        out.extend_from_slice(&e.hash.to_le_bytes());
        out.extend_from_slice(&e.str_off.to_le_bytes());
        out.extend_from_slice(&e.str_len.to_le_bytes());
        out.extend_from_slice(&e.flags.to_le_bytes());
        out.extend_from_slice(&e.rva.to_le_bytes());
        out.extend_from_slice(&e.slot_size.to_le_bytes());
    }
    out.extend_from_slice(&strtab);
    write_atomic(symidx_path, &out).map_err(|e| format!("write {}: {e}", symidx_path.display()))
}

#[cfg(windows)]
fn read_exact_at(file: &fs::File, mut offset: u64, mut buf: &mut [u8]) -> bool {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) | Err(_) => return false,
            Ok(n) => {
                offset += n as u64;
                buf = &mut buf[n..];
            }
        }
    }
    true
}

#[cfg(unix)]
fn read_exact_at(file: &fs::File, mut offset: u64, mut buf: &mut [u8]) -> bool {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        match file.read_at(buf, offset) {
            Ok(0) | Err(_) => return false,
            Ok(n) => {
                offset += n as u64;
                buf = &mut buf[n..];
            }
        }
    }
    true
}

/// Self-contained O(K log N) symbol lookup table backed by positional reads on a `WZPESYM1` file.
pub struct PeBaseBinarySymbols {
    file: fs::File,
    file_len: u64,
    count: usize,
    strtab_off: u64,
}

impl PeBaseBinarySymbols {
    pub fn open(symidx_path: &Path) -> Option<Self> {
        let file = fs::File::open(symidx_path).ok()?;
        let file_len = file.metadata().ok()?.len();
        if file_len < PE_SYMIDX_HEADER_LEN as u64 {
            return None;
        }
        let mut hdr = [0u8; PE_SYMIDX_HEADER_LEN];
        if !read_exact_at(&file, 0, &mut hdr) || &hdr[0..8] != PE_SYMIDX_MAGIC {
            return None;
        }
        let version = u32::from_le_bytes(hdr[8..12].try_into().ok()?);
        let count = u32::from_le_bytes(hdr[12..16].try_into().ok()?) as usize;
        let strtab_off = u64::from_le_bytes(hdr[24..32].try_into().ok()?);
        let expected_strtab = (PE_SYMIDX_HEADER_LEN as u64)
            .checked_add((count as u64).checked_mul(PE_SYMIDX_ENTRY_LEN as u64)?)?;
        if version != 1 || strtab_off != expected_strtab || strtab_off > file_len {
            return None;
        }
        Some(Self {
            file,
            file_len,
            count,
            strtab_off,
        })
    }

    fn read_entry(&self, idx: usize) -> Option<[u8; PE_SYMIDX_ENTRY_LEN]> {
        let off = (PE_SYMIDX_HEADER_LEN as u64) + (idx as u64) * (PE_SYMIDX_ENTRY_LEN as u64);
        let mut rec = [0u8; PE_SYMIDX_ENTRY_LEN];
        read_exact_at(&self.file, off, &mut rec).then_some(rec)
    }

    pub(crate) fn lookup_raw_bytes(&self, sym_bytes: &[u8]) -> Option<SymLookup> {
        let target_h = fnv1a_64(sym_bytes);
        let mut lo = 0usize;
        let mut hi = self.count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let rec = self.read_entry(mid)?;
            let h = u64::from_le_bytes(rec[0..8].try_into().unwrap());
            if h < target_h {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let mut name_buf = Vec::new();
        let mut i = lo;
        while i < self.count {
            let rec = self.read_entry(i)?;
            let h = u64::from_le_bytes(rec[0..8].try_into().unwrap());
            if h != target_h {
                break;
            }
            let s_off = u32::from_le_bytes(rec[8..12].try_into().unwrap()) as u64;
            let s_len = u16::from_le_bytes(rec[12..14].try_into().unwrap()) as usize;
            if s_len == sym_bytes.len() {
                let abs_off = self.strtab_off.checked_add(s_off)?;
                if abs_off.checked_add(s_len as u64)? <= self.file_len {
                    name_buf.resize(s_len, 0);
                    if read_exact_at(&self.file, abs_off, &mut name_buf) && name_buf == sym_bytes {
                        let flags = u16::from_le_bytes(rec[14..16].try_into().unwrap());
                        let rva = u32::from_le_bytes(rec[16..20].try_into().unwrap());
                        let slot_size = u32::from_le_bytes(rec[20..24].try_into().unwrap());
                        return Some(SymLookup {
                            rva,
                            slot_size,
                            flags,
                        });
                    }
                }
            }
            i += 1;
        }
        None
    }

    pub(crate) fn lookup_bytes(&self, sym_bytes: &[u8]) -> Option<SymLookup> {
        self.lookup_raw_bytes(sym_bytes)
            .filter(|sym| !sym.ambiguous())
    }

    /// Return indices into `names` whose symbols exist in this PE executable.
    pub fn present_indices(&self, names: &[&[u8]]) -> FxHashSet<usize> {
        let mut present = FxHashSet::default();
        for (idx, &sym) in names.iter().enumerate() {
            if self.lookup_bytes(sym).is_some() {
                present.insert(idx);
            }
        }
        present
    }
}

// ---------------------------------------------------------------------------
// Base Binary Preparation (`.wztxt`, `.wzdat`, `.wzrel` + `.prepared.symidx`)
// ---------------------------------------------------------------------------

fn encode_section_header(
    name: [u8; 8],
    virtual_size: u32,
    virtual_address: u32,
    size_of_raw_data: u32,
    pointer_to_raw_data: u32,
    characteristics: u32,
) -> [u8; 40] {
    let mut hdr = [0u8; 40];
    hdr[0..8].copy_from_slice(&name);
    write_le_u32(&mut hdr, 8, virtual_size);
    write_le_u32(&mut hdr, 12, virtual_address);
    write_le_u32(&mut hdr, 16, size_of_raw_data);
    write_le_u32(&mut hdr, 20, pointer_to_raw_data);
    write_le_u32(&mut hdr, 36, characteristics);
    hdr
}

/// Prepare a patchable PE64 base binary (`dst_prepared`) along with its
/// `.prepared.symidx` symbol index and `.prepared.src` stamp from a freshly
/// linked executable (`src_exe`) and its linker `/MAP` file (`map_path`).
pub fn prepare_patchable_pe_base(
    src_exe: &Path,
    map_path: &Path,
    dst_prepared: &Path,
) -> Result<bool, PatchError> {
    let Some(stamp_before) = file_source_stamp(src_exe) else {
        return Ok(false);
    };
    let Ok(map_text) = fs::read_to_string(map_path) else {
        return Ok(false);
    };
    let mut buf =
        fs::read(src_exe).map_err(|e| PatchError::io(format!("read {}", src_exe.display()), e))?;
    let Ok(pe) = PeInfo::parse(&buf) else {
        return Ok(false);
    };
    if pe.security_size != 0 || pe.text_section().is_none() {
        return Ok(false);
    }

    let Ok((preferred_base, symbols)) = parse_msvc_map(&map_text, pe.image_base) else {
        return Ok(false);
    };
    if preferred_base != pe.image_base {
        return Ok(false);
    }

    // Extract original `.reloc` and `.pdata` bytes before mutating headers so
    // `.wzrel` and `.wzpda` hold contiguous copies followed by slack.
    let orig_reloc_bytes: Vec<u8> = if pe.basereloc_size > 0 && pe.basereloc_rva > 0 {
        let Some(off) = pe.rva_to_file_off(pe.basereloc_rva) else {
            return Ok(false);
        };
        let end = off.saturating_add(pe.basereloc_size as usize);
        if end > buf.len() {
            return Ok(false);
        }
        buf[off..end].to_vec()
    } else {
        Vec::new()
    };
    let orig_pdata_bytes: Vec<u8> = if pe.exception_size > 0 && pe.exception_rva > 0 {
        if !pe.exception_size.is_multiple_of(12) {
            return Ok(false);
        }
        let Some(off) = pe.rva_to_file_off(pe.exception_rva) else {
            return Ok(false);
        };
        let end = off.saturating_add(pe.exception_size as usize);
        if end > buf.len() {
            return Ok(false);
        }
        buf[off..end].to_vec()
    } else {
        Vec::new()
    };

    // Reserve room for 4 new 40-byte section headers (160 bytes) before the first section.
    let need_hdr_bytes = 4 * 40usize;
    let sec_table_end = pe.sec_table_off + (pe.num_sections as usize) * 40;
    let first_raw = pe
        .sections
        .iter()
        .filter(|s| s.pointer_to_raw_data > 0)
        .map(|s| s.pointer_to_raw_data as usize)
        .min()
        .unwrap_or(pe.size_of_headers as usize);
    let slack = first_raw.saturating_sub(sec_table_end);
    if slack < need_hdr_bytes {
        let shift = align_up_usize(need_hdr_bytes - slack, pe.file_alignment as usize);
        let shift_u32 = u32::try_from(shift).map_err(|_| PatchError::format("PE shift overflow"))?;
        let mut shifted = Vec::with_capacity(buf.len() + shift);
        shifted.extend_from_slice(&buf[..first_raw]);
        shifted.resize(first_raw + shift, 0);
        shifted.extend_from_slice(&buf[first_raw..]);
        buf = shifted;

        // Update SizeOfHeaders and every section's PointerToRawData.
        let new_hdr_sz = align_up_u32((sec_table_end + need_hdr_bytes) as u32, pe.file_alignment)
            .max(pe.size_of_headers + shift_u32);
        write_le_u32(&mut buf, pe.opt_hdr_off + 60, new_hdr_sz);
        for i in 0..(pe.num_sections as usize) {
            let off = pe.sec_table_off + i * 40;
            let raw = read_le_u32(&buf, off + 20).map_err(PatchError::format)?;
            if raw > 0 {
                write_le_u32(&mut buf, off + 20, raw + shift_u32);
            }
        }
        // Adjust IMAGE_DEBUG_DIRECTORY.PointerToRawData entries if present.
        if pe.debug_rva > 0
            && pe.debug_size >= 28
            && let Some(dbg_off) = pe.rva_to_file_off(pe.debug_rva)
        {
            let dbg_off = dbg_off + shift;
            let count = (pe.debug_size as usize) / 28;
            for i in 0..count {
                let entry_off = dbg_off + i * 28;
                if entry_off + 28 <= buf.len() {
                    let raw_ptr =
                        read_le_u32(&buf, entry_off + 24).map_err(PatchError::format)?;
                    if raw_ptr > 0 {
                        write_le_u32(&mut buf, entry_off + 24, raw_ptr + shift_u32);
                    }
                }
            }
        }
    }

    // Re-parse after any header shift.
    let pe = PeInfo::parse(&buf).map_err(PatchError::format)?;
    let max_rva_end = pe
        .sections
        .iter()
        .map(|s| {
            s.virtual_address
                .saturating_add(s.virtual_size.max(s.size_of_raw_data))
        })
        .max()
        .unwrap_or(pe.section_alignment);
    let wztxt_rva = align_up_u32(max_rva_end, pe.section_alignment);
    let wztxt_size = PE_PATCH_TEXT_SIZE as u32;
    let wzdat_rva = align_up_u32(wztxt_rva + wztxt_size, pe.section_alignment);
    let wzdat_size = PE_PATCH_DATA_SIZE as u32;
    let wzrel_rva = align_up_u32(wzdat_rva + wzdat_size, pe.section_alignment);
    let wzrel_size = align_up_u32(
        (orig_reloc_bytes.len() + PE_PATCH_RELOC_SLACK) as u32,
        pe.file_alignment,
    );
    let wzpda_rva = align_up_u32(wzrel_rva + wzrel_size, pe.section_alignment);
    let wzpda_size = align_up_u32(
        (orig_pdata_bytes.len() + PE_PATCH_PDATA_SLACK) as u32,
        pe.file_alignment,
    );

    let padded_len = align_up_usize(buf.len(), pe.file_alignment as usize);
    buf.resize(padded_len, 0);

    let wztxt_raw = u32::try_from(buf.len()).map_err(|_| PatchError::format("PE too large"))?;
    buf.resize(buf.len() + PE_PATCH_TEXT_SIZE, 0xCC); // int3 padding in executable slack

    let wzdat_raw = u32::try_from(buf.len()).map_err(|_| PatchError::format("PE too large"))?;
    buf.resize(buf.len() + PE_PATCH_DATA_SIZE, 0);

    let wzrel_raw = u32::try_from(buf.len()).map_err(|_| PatchError::format("PE too large"))?;
    buf.extend_from_slice(&orig_reloc_bytes);
    buf.resize(wzrel_raw as usize + wzrel_size as usize, 0);

    let wzpda_raw = u32::try_from(buf.len()).map_err(|_| PatchError::format("PE too large"))?;
    buf.extend_from_slice(&orig_pdata_bytes);
    buf.resize(wzpda_raw as usize + wzpda_size as usize, 0);

    let new_hdrs = [
        encode_section_header(
            WZTXT_NAME,
            wztxt_size,
            wztxt_rva,
            wztxt_size,
            wztxt_raw,
            IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
        ),
        encode_section_header(
            WZDAT_NAME,
            wzdat_size,
            wzdat_rva,
            wzdat_size,
            wzdat_raw,
            IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
        ),
        encode_section_header(
            WZREL_NAME,
            wzrel_size,
            wzrel_rva,
            wzrel_size,
            wzrel_raw,
            IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_DISCARDABLE,
        ),
        encode_section_header(
            WZPDA_NAME,
            wzpda_size,
            wzpda_rva,
            wzpda_size,
            wzpda_raw,
            IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ,
        ),
    ];

    let append_hdr_off = pe.sec_table_off + (pe.num_sections as usize) * 40;
    for (idx, hdr) in new_hdrs.iter().enumerate() {
        let o = append_hdr_off + idx * 40;
        buf[o..o + 40].copy_from_slice(hdr);
    }

    let new_num_sections = pe.num_sections + 4;
    let new_size_of_image = align_up_u32(wzpda_rva + wzpda_size, pe.section_alignment);
    write_le_u16(&mut buf, pe.file_hdr_off + 2, new_num_sections);
    write_le_u32(&mut buf, pe.opt_hdr_off + 56, new_size_of_image);
    write_le_u32(&mut buf, pe.opt_hdr_off + 64, 0); // CheckSum = 0 (valid for user-mode EXEs)

    let symidx_path = dst_prepared.with_extension("prepared.symidx");
    write_pe_symbol_index(&pe, &symbols, &symidx_path).map_err(PatchError::new)?;
    write_atomic(dst_prepared, &buf)
        .map_err(|e| PatchError::io(format!("write {}", dst_prepared.display()), e))?;

    // Guard against concurrent full link overwriting `src_exe` during background prep.
    if file_source_stamp(src_exe).as_deref() != Some(stamp_before.as_str()) {
        let _ = fs::remove_file(dst_prepared);
        let _ = fs::remove_file(&symidx_path);
        return Ok(false);
    }
    let stamp_path = dst_prepared.with_extension("prepared.src");
    let _ = write_atomic(&stamp_path, format!("{stamp_before}\n").as_bytes());
    Ok(true)
}

// ---------------------------------------------------------------------------
// Delta COFF `.obj` Placement, Relocation & Sparse In-Place PE Patching
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TargetBucket {
    Text,
    Data,
    Xdata,
    Pdata,
}

struct PlacedSection {
    obj_idx: usize,
    sec_idx: object::SectionIndex,
    bucket: TargetBucket,
    offset_in_bucket: usize,
    rva: u32,
    len: usize,
}

fn is_standard_section(name: &str, prefix: &str) -> bool {
    name == prefix || name.strip_prefix(prefix).is_some_and(|rest| rest.starts_with('$'))
}

pub(crate) fn classify_coff_section(
    sec: &object::read::coff::CoffSection<'_, '_>,
) -> Result<Option<TargetBucket>, String> {
    let name = sec.name().unwrap_or("");
    let raw_len = sec.data().map_or(0, <[u8]>::len);
    let sec_len = (sec.size() as usize).max(raw_len);
    // Skip metadata/linker-directive sections that do not carry executable or data bytes.
    if name.starts_with(".debug")
        || name.starts_with(".drectve")
        || name.starts_with(".llvm")
        || name.starts_with(".chks64")
        || name == ".sxdata"
    {
        return Ok(None);
    }
    if name.starts_with(".tls")
        || sec.kind() == SectionKind::Tls
        || sec.kind() == SectionKind::UninitializedTls
    {
        return Err(format!("delta object defines TLS section `{name}`"));
    }
    if is_standard_section(name, ".pdata") {
        return Ok((sec_len > 0).then_some(TargetBucket::Pdata));
    }
    if is_standard_section(name, ".xdata") {
        return Ok((sec_len > 0).then_some(TargetBucket::Xdata));
    }
    if is_standard_section(name, ".data")
        || is_standard_section(name, ".bss")
        || matches!(
            sec.kind(),
            SectionKind::Data | SectionKind::UninitializedData
        )
    {
        if sec_len > 0 {
            return Err(format!(
                "delta object defines mutable data/bss section `{name}`"
            ));
        }
        return Ok(None);
    }
    if is_standard_section(name, ".text") {
        return Ok(Some(TargetBucket::Text));
    }
    if is_standard_section(name, ".rdata") || is_standard_section(name, ".rodata") {
        return Ok(Some(TargetBucket::Data));
    }
    if sec_len > 0 {
        return Err(format!("delta object defines unsupported section `{name}`"));
    }
    Ok(None)
}

/// Options controlling PE32+ x86-64 trampoline patching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PePatchOptions {
    /// When `true`, emit 14-byte indirect absolute trampolines
    /// (`FF 25 00 00 00 00 <u64 target_va>`, with an `IMAGE_REL_BASED_DIR64`
    /// base relocation for ASLR safety) even when the displacement fits in
    /// signed 32 bits. Requires `slot_size >= 14`.
    pub wide_trampolines: bool,
    /// When `true` (default), required roots defined in delta `.text` that are
    /// absent from the base PE symbol index (stripped by MSVC `/OPT:REF`) are
    /// skipped rather than forcing a full-link fallback. Ambiguous
    /// duplicate-named static symbols still fail closed.
    pub allow_dead_stripped_roots: bool,
}

impl Default for PePatchOptions {
    fn default() -> Self {
        Self {
            wide_trampolines: false,
            allow_dead_stripped_roots: true,
        }
    }
}

/// Encoded x86-64 PE32+ entry trampoline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeTrampoline {
    /// Machine-code bytes (`5B` `E9 rel32` or `14B` `FF 25 00 00 00 00 <u64 target_va>`).
    pub bytes: Vec<u8>,
    /// RVA of the embedded 8-byte absolute VA slot (`from_rva + 6`) when a
    /// 14-byte wide trampoline is emitted; requires `IMAGE_REL_BASED_DIR64`
    /// when `IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE` is set.
    pub dir64_reloc_rva: Option<u32>,
}

/// Encode a PE32+ x86-64 entry trampoline from `from_rva` to `to_rva`:
/// - 5-byte `E9 rel32` when `!force_wide` and displacement fits in `i32` (`slot_size >= 5`).
/// - 14-byte `FF 25 00 00 00 00 <u64 (image_base + to_rva)>` when `force_wide` is set
///   or displacement exceeds ±2 GiB (`slot_size >= 14`), returning `dir64_reloc_rva = Some(from_rva + 6)`
///   for ASLR (`DYNAMIC_BASE`) safety.
pub fn encode_pe_x86_64_trampoline(
    image_base: u64,
    from_rva: u32,
    to_rva: u32,
    slot_size: u32,
    force_wide: bool,
) -> Result<PeTrampoline, String> {
    let disp = (to_rva as i64) - ((from_rva as i64) + 5);
    if !force_wide && let Ok(disp32) = i32::try_from(disp) {
        if slot_size < 5 {
            return Err(format!(
                "slot too small for 5-byte trampoline ({slot_size}B)"
            ));
        }
        let mut jmp = vec![0xE9u8, 0, 0, 0, 0];
        jmp[1..5].copy_from_slice(&disp32.to_le_bytes());
        return Ok(PeTrampoline {
            bytes: jmp,
            dir64_reloc_rva: None,
        });
    }
    if slot_size < 14 {
        return Err(format!(
            "slot too small for 14-byte wide trampoline ({slot_size}B)"
        ));
    }
    let target_va = image_base
        .checked_add(to_rva as u64)
        .ok_or_else(|| "PE wide trampoline target VA overflow".to_string())?;
    let slot_rva = from_rva
        .checked_add(6)
        .ok_or_else(|| "PE wide trampoline DIR64 relocation RVA overflow".to_string())?;
    let mut bytes = Vec::with_capacity(14);
    bytes.extend_from_slice(&[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
    bytes.extend_from_slice(&target_va.to_le_bytes());
    Ok(PeTrampoline {
        bytes,
        dir64_reloc_rva: Some(slot_rva),
    })
}

/// Patch a prepared PE64 executable (`exe_path`) in-place with one or more
/// COFF x86-64 delta `.obj` files (`obj_paths`), redirecting `required_roots`
/// via 5-byte `E9 rel32` (or 14-byte wide ASLR-relocated when displacement
/// exceeds ±2 GiB) trampolines into `.wztxt`.
pub fn patch_pe_amd64_with_roots(
    exe_path: &Path,
    obj_paths: &[&Path],
    required_roots: &[&str],
    symidx_path: &Path,
) -> Result<PatchOutcome, PatchError> {
    patch_pe_amd64_with_options(
        exe_path,
        obj_paths,
        required_roots,
        symidx_path,
        PePatchOptions::default(),
    )
}

/// Variant of [`patch_pe_amd64_with_roots`] with explicit [`PePatchOptions`]
/// (e.g., forced 14-byte wide indirect trampolines with DIR64 ASLR relocations).
pub fn patch_pe_amd64_with_options(
    exe_path: &Path,
    obj_paths: &[&Path],
    required_roots: &[&str],
    symidx_path: &Path,
    options: PePatchOptions,
) -> Result<PatchOutcome, PatchError> {
    if obj_paths.is_empty() {
        return Ok(PatchOutcome::Fallback("no delta objects provided".into()));
    }
    let Some(symidx) = PeBaseBinarySymbols::open(symidx_path) else {
        return Ok(PatchOutcome::Fallback(format!(
            "missing or invalid PE symbol index {}",
            symidx_path.display()
        )));
    };

    // Read complete PE headers (supporting `SizeOfHeaders > 64 KiB`).
    let mut exe_file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(exe_path)
        .map_err(|e| PatchError::io(format!("open {}", exe_path.display()), e))?;
    let file_len = exe_file
        .metadata()
        .map_err(|e| PatchError::io(format!("stat {}", exe_path.display()), e))?
        .len() as usize;
    let hdr_buf = read_pe_headers(&mut exe_file, file_len, &exe_path.display().to_string())?;

    let pe = match PeInfo::parse(&hdr_buf) {
        Ok(p) => p,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };
    if pe.security_size != 0 {
        return Ok(PatchOutcome::Fallback(
            "Authenticode-signed PE cannot be patched in place".into(),
        ));
    }
    let Some(text_sec) = pe.text_section().cloned() else {
        return Ok(PatchOutcome::Fallback("PE has no .text section".into()));
    };
    let (Some(wztxt), Some(wzdat), Some(wzrel), Some(wzpda)) = (
        pe.find_section(&WZTXT_NAME).cloned(),
        pe.find_section(&WZDAT_NAME).cloned(),
        pe.find_section(&WZREL_NAME).cloned(),
        pe.find_section(&WZPDA_NAME).cloned(),
    ) else {
        return Ok(PatchOutcome::Fallback(
            "PE is not prepared with .wztxt/.wzdat/.wzrel/.wzpda".into(),
        ));
    };

    // Read base `.pdata` & `.reloc` state (filtering out any prior delta patch entries so
    // sequential in-place re-patches reset `.wzpda` / `.wzrel` cleanly).
    let base_pdata = match read_base_pdata_state(&pe, &wztxt, &wzpda, &mut exe_file, file_len) {
        Ok(s) => s,
        Err(PatchError::Format(reason)) => return Ok(PatchOutcome::Fallback(reason)),
        Err(e) => return Err(e),
    };
    let base_relocs =
        match read_base_reloc_state(&pe, &wztxt, &wzdat, &wzrel, &mut exe_file, file_len) {
            Ok(s) => s,
            Err(PatchError::Format(reason)) => return Ok(PatchOutcome::Fallback(reason)),
            Err(e) => return Err(e),
        };

    // Read all delta COFF objects into memory.
    let mut obj_buffers: Vec<Vec<u8>> = Vec::with_capacity(obj_paths.len());
    for p in obj_paths {
        let bytes = fs::read(p)
            .map_err(|e| PatchError::io(format!("read delta object {}", p.display()), e))?;
        obj_buffers.push(bytes);
    }

    let mut coffs: Vec<CoffFile<'_>> = Vec::with_capacity(obj_buffers.len());
    for (idx, bytes) in obj_buffers.iter().enumerate() {
        let cf = match CoffFile::parse(bytes.as_slice()) {
            Ok(c) => c,
            Err(e) => {
                return Ok(PatchOutcome::Fallback(format!(
                    "invalid COFF obj #{idx}: {e}"
                )));
            }
        };
        if cf.architecture() != object::Architecture::X86_64 {
            return Ok(PatchOutcome::Fallback("COFF object is not x86_64".into()));
        }
        coffs.push(cf);
    }

    // Deduplicate COMDAT groups (`IMAGE_SCN_LNK_COMDAT`) and weak symbols across objects.
    let dedup = plan_comdat_and_weak_dedup(&coffs);
    if let Err(reason) = validate_coff_sections_and_exports(&coffs, &dedup, &symidx) {
        return Ok(PatchOutcome::Fallback(reason));
    }

    // Extract defined code spans (global AND static/local) and classify roots into:
    // dead-stripped skips, in-place leaf overwrites / unchanged skips, or `.wztxt` trampolines.
    let ref_summary = collect_delta_ref_summary(&coffs, &dedup.skipped_sections);
    let func_spans =
        extract_coff_text_func_spans(&coffs, &dedup.skipped_sections, &dedup.skipped_symbols);

    let mut iat_cache: Option<PeIatTable> = None;
    let ClassifiedPeRoots {
        in_place_patches,
        handled_in_place_syms,
        trampoline_specs,
        skipped_dead_roots,
        unchanged_roots,
    } = match classify_pe_roots(
        &pe,
        &text_sec,
        &coffs,
        required_roots,
        &func_spans,
        &symidx,
        &mut iat_cache,
        &mut exe_file,
        file_len,
        &base_pdata,
        &base_relocs,
        &ref_summary,
        options,
    )? {
        PeRootClassification::Ready(classified) => classified,
        PeRootClassification::Fallback(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };

    if trampoline_specs.is_empty() && in_place_patches.is_empty() {
        if skipped_dead_roots > 0 || unchanged_roots > 0 {
            return Ok(PatchOutcome::Patched(PatchReport {
                functions_unchanged: skipped_dead_roots + unchanged_roots,
                functions_patched_in_place: 0,
                functions_trampolined: 0,
                patch_segment_bytes: 0,
                code_signature_updated: false,
            }));
        }
        return Ok(PatchOutcome::Fallback(
            "no matching base .text roots to patch".into(),
        ));
    }

    // Phase 1-4: Place sections into `.wztxt`/`.wzdat`/`.pdata` and resolve relocations
    // only when at least one function requires `.wztxt` placement & trampolining.
    let mut text_buf: Vec<u8> = Vec::new();
    let mut data_buf: Vec<u8> = Vec::new();
    let mut pdata_buf: Vec<u8> = Vec::new();
    let mut pdata_chunk_kept: Vec<bool> = Vec::new();
    let mut new_dir64_rvas: Vec<u32> = Vec::new();
    let mut trampolines: Vec<(u64, Vec<u8>)> = Vec::with_capacity(trampoline_specs.len());
    let mut overwritten_text_ranges: Vec<(u32, u32)> = Vec::new();
    for p in &in_place_patches {
        overwritten_text_ranges.push((p.base_rva, p.base_rva.saturating_add(p.slot_size as u32)));
    }

    if !trampoline_specs.is_empty() {
        let mut secs_with_unhandled_code: FxHashSet<(usize, object::SectionIndex)> =
            FxHashSet::default();
        for spans in func_spans.values() {
            for sp in spans {
                if !handled_in_place_syms.contains(&(sp.obj_idx, sp.sym_idx)) {
                    secs_with_unhandled_code.insert((sp.obj_idx, sp.sec_idx));
                }
            }
        }
        let mut secs_with_any_in_place: FxHashSet<(usize, object::SectionIndex)> =
            FxHashSet::default();
        for spans in func_spans.values() {
            for sp in spans {
                if handled_in_place_syms.contains(&(sp.obj_idx, sp.sym_idx)) {
                    secs_with_any_in_place.insert((sp.obj_idx, sp.sec_idx));
                }
            }
        }

        let mut placed_sections: Vec<PlacedSection> = Vec::new();
        let mut section_rvas: FxHashMap<(usize, object::SectionIndex), (TargetBucket, usize, u32)> =
            FxHashMap::default();
        let base_pdata_len = base_pdata.base_byte_len();

        for (obj_idx, cf) in coffs.iter().enumerate() {
            for sec in cf.sections() {
                if dedup.skipped_sections.contains(&(obj_idx, sec.index())) {
                    continue;
                }
                let bucket = match classify_coff_section(&sec) {
                    Ok(Some(b)) => b,
                    Ok(None) => continue,
                    Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
                };
                if bucket == TargetBucket::Text
                    && secs_with_any_in_place.contains(&(obj_idx, sec.index()))
                    && !secs_with_unhandled_code.contains(&(obj_idx, sec.index()))
                {
                    continue;
                }
                let align = match bucket {
                    TargetBucket::Text => (sec.align() as usize).clamp(16, 4096),
                    TargetBucket::Data => (sec.align() as usize).clamp(1, 4096),
                    TargetBucket::Xdata => (sec.align() as usize).clamp(4, 4096),
                    TargetBucket::Pdata => 4,
                };
                let raw_data = sec.data().unwrap_or(&[]);
                let sec_len = (sec.size() as usize).max(raw_data.len());
                if sec_len == 0 {
                    continue;
                }
                let (offset_in_bucket, rva) = match bucket {
                    TargetBucket::Text => {
                        let off = align_up_usize(text_buf.len(), align);
                        if off + sec_len > wztxt.size_of_raw_data as usize {
                            return Ok(PatchOutcome::Fallback(
                                "delta code exceeds .wztxt slack".into(),
                            ));
                        }
                        text_buf.resize(off, 0xCC);
                        text_buf.extend_from_slice(raw_data);
                        if sec_len > raw_data.len() {
                            text_buf.resize(off + sec_len, 0xCC);
                        }
                        (off, wztxt.virtual_address + off as u32)
                    }
                    TargetBucket::Data | TargetBucket::Xdata => {
                        let off = align_up_usize(data_buf.len(), align);
                        if off + sec_len > wzdat.size_of_raw_data as usize {
                            return Ok(PatchOutcome::Fallback(
                                "delta data exceeds .wzdat slack".into(),
                            ));
                        }
                        data_buf.resize(off, 0);
                        data_buf.extend_from_slice(raw_data);
                        if sec_len > raw_data.len() {
                            data_buf.resize(off + sec_len, 0);
                        }
                        (off, wzdat.virtual_address + off as u32)
                    }
                    TargetBucket::Pdata => {
                        let off = pdata_buf.len();
                        pdata_buf.extend_from_slice(raw_data);
                        if sec_len > raw_data.len() {
                            pdata_buf.resize(off + sec_len, 0);
                        }
                        for chunk_idx in 0..(sec_len / 12) {
                            let skip = pdata_entry_targets_skipped_section(
                                cf,
                                obj_idx,
                                &sec,
                                chunk_idx * 12,
                                &dedup.skipped_sections,
                            );
                            pdata_chunk_kept.push(!skip);
                        }
                        (
                            off,
                            wzpda
                                .virtual_address
                                .wrapping_add(base_pdata_len)
                                .wrapping_add(off as u32),
                        )
                    }
                };
                placed_sections.push(PlacedSection {
                    obj_idx,
                    sec_idx: sec.index(),
                    bucket,
                    offset_in_bucket,
                    rva,
                    len: sec_len,
                });
                section_rvas.insert((obj_idx, sec.index()), (bucket, offset_in_bucket, rva));
            }
        }

        // Phase 2: Index defined symbols (per-object local + cross-object global).
        let mut local_sym_rvas: FxHashMap<(usize, object::SymbolIndex), u32> = FxHashMap::default();
        let mut global_def_rvas: FxHashMap<String, u32> = FxHashMap::default();

        for (obj_idx, cf) in coffs.iter().enumerate() {
            for sym in cf.symbols() {
                if dedup.skipped_symbols.contains(&(obj_idx, sym.index())) {
                    continue;
                }
                let Some(sec_idx) = sym.section_index() else {
                    continue;
                };
                let Some(&(_, _, sec_rva)) = section_rvas.get(&(obj_idx, sec_idx)) else {
                    continue;
                };
                let sym_rva = sec_rva.wrapping_add(sym.address() as u32);
                local_sym_rvas.insert((obj_idx, sym.index()), sym_rva);
                if let Ok(name) = sym.name()
                    && !name.is_empty()
                    && sym.kind() != SymbolKind::Section
                    && sym.kind() != SymbolKind::File
                    && (sym.is_global() || sym.is_weak())
                {
                    global_def_rvas.entry(name.to_string()).or_insert(sym_rva);
                }
            }
        }

        // Phase 4: Apply COFF x86-64 relocations inside `.wztxt`, `.wzdat`, and `.pdata`.
        for placed in &placed_sections {
            let cf = &coffs[placed.obj_idx];
            let Ok(sec) = cf.section_by_index(placed.sec_idx) else {
                continue;
            };
            let target_slice = match placed.bucket {
                TargetBucket::Text => {
                    &mut text_buf[placed.offset_in_bucket..placed.offset_in_bucket + placed.len]
                }
                TargetBucket::Data | TargetBucket::Xdata => {
                    &mut data_buf[placed.offset_in_bucket..placed.offset_in_bucket + placed.len]
                }
                TargetBucket::Pdata => {
                    &mut pdata_buf[placed.offset_in_bucket..placed.offset_in_bucket + placed.len]
                }
            };

            for (rel_off, rel) in sec.relocations() {
                let patch_off = rel_off as usize;
                if placed.bucket == TargetBucket::Pdata {
                    let global_chunk = (placed.offset_in_bucket + patch_off) / 12;
                    if !pdata_chunk_kept.get(global_chunk).copied().unwrap_or(false) {
                        continue;
                    }
                }
                let patch_rva = placed.rva.wrapping_add(rel_off as u32);

                let r_type = match rel.flags() {
                    RelocationFlags::Coff { typ } => typ,
                    other => {
                        return Ok(PatchOutcome::Fallback(format!(
                            "unexpected non-COFF relocation {other:?}"
                        )));
                    }
                };
                if r_type == pe::IMAGE_REL_AMD64_ABSOLUTE {
                    continue;
                }

                let target_sym_idx = match rel.target() {
                    object::RelocationTarget::Symbol(idx) => idx,
                    other => {
                        return Ok(PatchOutcome::Fallback(format!(
                            "unsupported relocation target {other:?}"
                        )));
                    }
                };
                let target_rva = if let Some(&local_rva) =
                    local_sym_rvas.get(&(placed.obj_idx, target_sym_idx))
                {
                    local_rva
                } else {
                    let Ok(sym) = cf.symbol_by_index(target_sym_idx) else {
                        return Ok(PatchOutcome::Fallback(
                            "relocation references invalid symbol index".into(),
                        ));
                    };
                    let Ok(name) = sym.name() else {
                        return Ok(PatchOutcome::Fallback(
                            "relocation references unnamed symbol".into(),
                        ));
                    };
                    if let Some(&rva) = global_def_rvas.get(name) {
                        rva
                    } else if let Some(base_sym) = symidx.lookup_bytes(name.as_bytes()) {
                        base_sym.rva
                    } else {
                        let iat = iat_cache.get_or_insert_with(|| {
                            parse_pe_iat_from_file(&pe, &mut exe_file, file_len)
                        });
                        if let Some(iat_rva) = iat.lookup_imp(name) {
                            iat_rva
                        } else {
                            return Ok(PatchOutcome::Fallback(format!(
                                "unresolved symbol `{name}`"
                            )));
                        }
                    }
                };

                if let Err(reason) = apply_coff_x86_64_reloc(
                    &pe,
                    target_slice,
                    patch_off,
                    patch_rva,
                    r_type,
                    target_rva,
                    placed.bucket == TargetBucket::Pdata,
                    &mut new_dir64_rvas,
                ) {
                    return Ok(PatchOutcome::Fallback(reason));
                }
            }
        }

        // Phase 5: Compute entry trampolines (5B `E9 rel32` or 14B wide DIR64).
        for (name, span, base_sym) in &trampoline_specs {
            let Some(&new_rva) = local_sym_rvas.get(&(span.obj_idx, span.sym_idx)) else {
                return Ok(PatchOutcome::Fallback(format!(
                    "trampoline root `{name}` was not placed in .wztxt"
                )));
            };
            let Some(file_off) = text_sec.rva_to_file_off(base_sym.rva) else {
                return Ok(PatchOutcome::Fallback(format!(
                    "root `{name}` RVA {:#x} outside .text raw data",
                    base_sym.rva
                )));
            };
            let tramp = match encode_pe_x86_64_trampoline(
                pe.image_base,
                base_sym.rva,
                new_rva,
                base_sym.slot_size,
                options.wide_trampolines,
            ) {
                Ok(t) => t,
                Err(reason) => {
                    return Ok(PatchOutcome::Fallback(format!("root `{name}` {reason}")));
                }
            };
            let rel_in_text = base_sym.rva - text_sec.virtual_address;
            if file_off
                .checked_add(tramp.bytes.len())
                .is_none_or(|end| end > file_len)
                || rel_in_text
                    .checked_add(tramp.bytes.len() as u32)
                    .is_none_or(|end| end > text_sec.size_of_raw_data)
            {
                return Ok(PatchOutcome::Fallback(format!(
                    "root `{name}` trampoline out of .text / file bounds"
                )));
            }
            overwritten_text_ranges.push((
                base_sym.rva,
                base_sym.rva.saturating_add(tramp.bytes.len() as u32),
            ));
            if let Some(dir64_rva) = tramp.dir64_reloc_rva {
                new_dir64_rvas.push(dir64_rva);
            }
            trampolines.push((file_off as u64, tramp.bytes));
        }
    }

    // Phase 5b: Rebuild `.wzrel` cleanly (stripping prior delta blocks & deduplicating).
    let dynamic_base = (pe.dll_characteristics & IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE) != 0;
    let has_overwritten_reloc = overwritten_text_ranges
        .iter()
        .any(|&(s, e)| base_relocs.has_reloc_in_range(s, e));
    let rebuilt_wzrel =
        if dynamic_base && (!new_dir64_rvas.is_empty() || base_relocs.had_prior_delta || has_overwritten_reloc) {
        let (bytes, changed) =
            base_relocs.rebuild_wzrel(&overwritten_text_ranges, &new_dir64_rvas);
        if changed {
            if bytes.len() > wzrel.size_of_raw_data as usize {
                return Ok(PatchOutcome::Fallback(
                    "DIR64 base relocations exceed .wzrel slack".into(),
                ));
            }
            if pe::IMAGE_DIRECTORY_ENTRY_BASERELOC >= pe.num_data_dirs {
                return Ok(PatchOutcome::Fallback(
                    "PE has no BASERELOC data directory slot".into(),
                ));
            }
            Some(bytes)
        } else {
            None
        }
    } else {
        None
    };

    // Phase 6: Validate, sort, and rebuild `.wzpda` (base entries + new delta entries).
    let kept_delta_pdata: Vec<(u32, u32, u32)> = pdata_buf
        .as_chunks::<12>()
        .0
        .iter()
        .enumerate()
        .filter(|&(idx, _)| pdata_chunk_kept.get(idx).copied().unwrap_or(true))
        .map(|(_, c)| {
            (
                u32::from_le_bytes(c[0..4].try_into().unwrap()),
                u32::from_le_bytes(c[4..8].try_into().unwrap()),
                u32::from_le_bytes(c[8..12].try_into().unwrap()),
            )
        })
        .collect();
    let rebuilt_wzpda = if !kept_delta_pdata.is_empty() || base_pdata.had_prior_delta {
        if pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION >= pe.num_data_dirs {
            return Ok(PatchOutcome::Fallback(
                "PE has no EXCEPTION data directory slot".into(),
            ));
        }
        let mut entries = kept_delta_pdata;
        entries.sort_unstable_by_key(|&(begin, _, _)| begin);
        let wztxt_start = wztxt.virtual_address;
        let wztxt_end = wztxt
            .virtual_address
            .saturating_add(wztxt.size_of_raw_data);
        let mut prev_end = base_pdata.last_end();
        for &(begin, end, _unwind) in &entries {
            if begin >= end || begin < wztxt_start || end > wztxt_end || begin < prev_end {
                return Ok(PatchOutcome::Fallback(format!(
                    "invalid or unsorted .pdata RUNTIME_FUNCTION [{begin:#x}..{end:#x}) after {prev_end:#x}"
                )));
            }
            prev_end = end;
        }
        let total_len = (base_pdata.base_entries.len() + entries.len()) * 12;
        if total_len > wzpda.size_of_raw_data as usize {
            return Ok(PatchOutcome::Fallback(
                "delta .pdata entries exceed .wzpda slack".into(),
            ));
        }
        let mut out = Vec::with_capacity(total_len);
        for &(begin, end, unwind) in base_pdata.base_entries.iter().chain(entries.iter()) {
            out.extend_from_slice(&begin.to_le_bytes());
            out.extend_from_slice(&end.to_le_bytes());
            out.extend_from_slice(&unwind.to_le_bytes());
        }
        Some(out)
    } else {
        None
    };

    // Phase 7: Sparse in-place writes to `exe_path`.
    if !text_buf.is_empty() {
        exe_file
            .seek(SeekFrom::Start(wztxt.pointer_to_raw_data as u64))
            .and_then(|_| exe_file.write_all(&text_buf))
            .map_err(|e| PatchError::io("write .wztxt", e))?;
    }
    if !data_buf.is_empty() {
        exe_file
            .seek(SeekFrom::Start(wzdat.pointer_to_raw_data as u64))
            .and_then(|_| exe_file.write_all(&data_buf))
            .map_err(|e| PatchError::io("write .wzdat", e))?;
    }
    if let Some(reloc_bytes) = rebuilt_wzrel {
        exe_file
            .seek(SeekFrom::Start(wzrel.pointer_to_raw_data as u64))
            .and_then(|_| exe_file.write_all(&reloc_bytes))
            .map_err(|e| PatchError::io("write .wzrel", e))?;
        if pe.basereloc_rva == wzrel.virtual_address
            && (reloc_bytes.len() as u32) < pe.basereloc_size
        {
            let tail = vec![0u8; (pe.basereloc_size as usize) - reloc_bytes.len()];
            exe_file
                .write_all(&tail)
                .map_err(|e| PatchError::io("zero stale .wzrel tail", e))?;
        }
        let dir_off = (pe.data_dir_off + pe::IMAGE_DIRECTORY_ENTRY_BASERELOC * 8) as u64;
        let mut dir_bytes = [0u8; 8];
        let dir_rva = if reloc_bytes.is_empty() {
            0
        } else {
            wzrel.virtual_address
        };
        write_le_u32(&mut dir_bytes, 0, dir_rva);
        write_le_u32(&mut dir_bytes, 4, reloc_bytes.len() as u32);
        exe_file
            .seek(SeekFrom::Start(dir_off))
            .and_then(|_| exe_file.write_all(&dir_bytes))
            .map_err(|e| PatchError::io("update BASERELOC dir", e))?;
    }
    if let Some(pdata_bytes) = rebuilt_wzpda {
        exe_file
            .seek(SeekFrom::Start(wzpda.pointer_to_raw_data as u64))
            .and_then(|_| exe_file.write_all(&pdata_bytes))
            .map_err(|e| PatchError::io("write .wzpda", e))?;
        if pe.exception_rva == wzpda.virtual_address
            && (pdata_bytes.len() as u32) < pe.exception_size
        {
            let tail = vec![0u8; (pe.exception_size as usize) - pdata_bytes.len()];
            exe_file
                .write_all(&tail)
                .map_err(|e| PatchError::io("zero stale .wzpda tail", e))?;
        }
        let dir_off = (pe.data_dir_off + pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8) as u64;
        let mut dir_bytes = [0u8; 8];
        let dir_rva = if pdata_bytes.is_empty() {
            0
        } else {
            wzpda.virtual_address
        };
        write_le_u32(&mut dir_bytes, 0, dir_rva);
        write_le_u32(&mut dir_bytes, 4, pdata_bytes.len() as u32);
        exe_file
            .seek(SeekFrom::Start(dir_off))
            .and_then(|_| exe_file.write_all(&dir_bytes))
            .map_err(|e| PatchError::io("update EXCEPTION dir", e))?;
    }
    for patch in &in_place_patches {
        exe_file
            .seek(SeekFrom::Start(patch.file_off))
            .and_then(|_| exe_file.write_all(&patch.bytes))
            .map_err(|e| PatchError::io(format!("write in-place at {:#x}", patch.file_off), e))?;
        if patch.bytes.len() < patch.slot_size {
            let pad = vec![0xCCu8; patch.slot_size - patch.bytes.len()];
            exe_file
                .write_all(&pad)
                .map_err(|e| PatchError::io("pad in-place slot", e))?;
        }
    }
    for (file_off, jmp) in &trampolines {
        exe_file
            .seek(SeekFrom::Start(*file_off))
            .and_then(|_| exe_file.write_all(jmp))
            .map_err(|e| PatchError::io(format!("write trampoline at {file_off:#x}"), e))?;
    }
    exe_file
        .flush()
        .map_err(|e| PatchError::io(format!("flush {}", exe_path.display()), e))?;

    Ok(PatchOutcome::Patched(PatchReport {
        functions_unchanged: skipped_dead_roots + unchanged_roots,
        functions_patched_in_place: in_place_patches.len(),
        functions_trampolined: trampolines.len(),
        patch_segment_bytes: (text_buf.len() + data_buf.len()) as u64,
        code_signature_updated: false,
    }))
}

#[cfg(test)]
pub(crate) fn make_synthetic_pe64(text_bytes: &[u8]) -> Vec<u8> {
    let mut buf = vec![0u8; 0x400]; // Headers padded to 0x400 (plenty of slack)
    buf[0..2].copy_from_slice(b"MZ");
    write_le_u32(&mut buf, 0x3c, 0x80); // e_lfanew = 0x80
    buf[0x80..0x84].copy_from_slice(b"PE\0\0");
    let fh = 0x84;
    write_le_u16(&mut buf, fh, pe::IMAGE_FILE_MACHINE_AMD64);
    write_le_u16(&mut buf, fh + 2, 2); // 2 sections: .text, .reloc
    write_le_u16(&mut buf, fh + 16, 240); // SizeOfOptionalHeader (112 + 16*8)
    let oh = fh + 20;
    write_le_u16(&mut buf, oh, pe::IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    buf[oh + 24..oh + 32].copy_from_slice(&0x0000_0001_4000_0000u64.to_le_bytes());
    write_le_u32(&mut buf, oh + 32, 0x1000); // SectionAlignment
    write_le_u32(&mut buf, oh + 36, 0x200); // FileAlignment
    write_le_u32(&mut buf, oh + 56, 0x3000); // SizeOfImage
    write_le_u32(&mut buf, oh + 60, 0x400); // SizeOfHeaders
    write_le_u16(&mut buf, oh + 70, IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE);
    write_le_u32(&mut buf, oh + 108, 16); // NumberOfRvaAndSizes
    // BASERELOC data directory (index 5): RVA 0x2000, Size 12 (one empty/abs block)
    let reloc_dir = oh + 112 + pe::IMAGE_DIRECTORY_ENTRY_BASERELOC * 8;
    write_le_u32(&mut buf, reloc_dir, 0x2000);
    write_le_u32(&mut buf, reloc_dir + 4, 12);

    let st = oh + 240;
    let text_hdr = encode_section_header(
        *b".text\0\0\0",
        text_bytes.len() as u32,
        0x1000,
        0x200,
        0x400,
        IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
    );
    let reloc_hdr = encode_section_header(
        *b".reloc\0\0",
        12,
        0x2000,
        0x200,
        0x600,
        IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_DISCARDABLE,
    );
    buf[st..st + 40].copy_from_slice(&text_hdr);
    buf[st + 40..st + 80].copy_from_slice(&reloc_hdr);

    // .text raw data at 0x400..0x600
    buf.resize(0x800, 0);
    buf[0x400..0x400 + text_bytes.len()].copy_from_slice(text_bytes);
    // .reloc raw data at 0x600: one valid 12-byte base relocation block
    write_le_u32(&mut buf, 0x600, 0x1000);
    write_le_u32(&mut buf, 0x604, 12);
    write_le_u16(&mut buf, 0x608, 0);
    write_le_u16(&mut buf, 0x60a, 0);
    buf
}

#[cfg(test)]
#[path = "x86_64_pe_tests.rs"]
mod tests;
