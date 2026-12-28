//! In-place PE32+ (Windows ARM64 `IMAGE_FILE_MACHINE_ARM64 = 0xAA64`)
//! executable binary patcher.
//!
//! Mirror of [`crate::x86_64_pe`] for `aarch64-pc-windows-msvc`:
//! - Base preparation ([`prepare_patchable_pe_arm64_base`]) indexes symbols
//!   from the linker's `/MAP` output (with object-file provenance) and PE
//!   Export Address Table into a sorted-hash `.prepared.symidx` (`WZPESYM1`)
//!   and appends four slack sections without shifting any existing section RVA:
//!   - `.wztxt` (4 MiB, `RX`, filled with `BRK #0 = 0xD420_0000`)
//!   - `.wzdat` (1 MiB, `RW`, zero-filled: `.rdata`, `.xdata`, indirect pointer slots)
//!   - `.wzrel` (`orig_reloc + 256 KiB`, `R|DISCARDABLE`: ASLR `DIR64` base relocs)
//!   - `.wzpda` (`orig_pdata + 256 KiB`, `R`: sorted 8-byte ARM64 `.pdata` entries)
//! - Patching ([`patch_pe_arm64`] / [`patch_pe_arm64_with_options`]) loads
//!   standard COFF and COFF BigObj (`CoffBigFile`) ARM64 `.obj` files, supports
//!   zero-trampoline leaf in-place patching (padded with `NOP = 0xD503_201F`),
//!   4-byte near `B imm26` trampolines (`|delta| < 128 MiB`), 12-byte
//!   `ADRP X16, slot; LDR X16, [X16, #:lo12:slot]; BR X16` (or 16-byte
//!   `LDR X16, #8; BR X16; .quad target_va`) wide trampolines with ASLR
//!   `IMAGE_REL_BASED_DIR64` base relocations, full `IMAGE_REL_ARM64_*`
//!   relocation resolution, sorted 8-byte `.pdata` (packed & `.xdata`) merging,
//!   GuardCF fail-closed protection, and idempotent sequential re-patching.

use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

use object::pe;
use object::{Object as _, ObjectSection as _, ObjectSymbol as _, RelocationFlags, SymbolKind};
use rustc_hash::{FxHashMap, FxHashSet};
use wz_target::Arch;

use crate::PatchError;
use crate::aarch64_elf_reloc::{
    ARM64_BRK0, ARM64_NOP, encode_aarch64_indirect_slot_trampoline, encode_aarch64_near_trampoline,
    encode_aarch64_wide_literal_trampoline, fill_arm64_word, resize_with_arm64_word,
};
use crate::aarch64_pe_ext::{
    Arm64PeRootClassification, ClassifiedArm64PeRoots, apply_coff_arm64_reloc,
    arm64_pdata_entry_targets_skipped_section, classify_arm64_pe_roots,
    ensure_arm64_pe_guard_cf_safe, lookup_arm64_pe_base_sym, parse_arm64_pe_iat_from_bytes,
    parse_arm64_pe_iat_from_file, read_arm64_base_pdata_state, read_arm64_base_reloc_state,
    validate_arm64_coff_sections_and_rdata_reuse, verify_arm64_pe_require_unwind,
};
use crate::arm64_macho::{PatchOutcome, PatchReport, file_source_stamp};
pub use crate::x86_64_pe::{
    PE_PATCH_DATA_SIZE, PE_PATCH_PDATA_SLACK, PE_PATCH_RELOC_SLACK, PE_PATCH_TEXT_SIZE,
    PeBaseBinarySymbols, PePatchOptions, PeTrampoline,
};
use crate::x86_64_pe::{
    TargetBucket, WZTXT_NAME, classify_coff_section, read_le_u16, read_le_u32, read_le_u64,
    write_atomic,
};
use crate::x86_64_pe_ext::{
    IMAGE_DIRECTORY_ENTRY_IMPORT, PeIatTable, collect_delta_ref_summary,
    extract_coff_text_func_spans, plan_comdat_and_weak_dedup, read_pe_headers,
};
use crate::x86_64_pe_ext2::{
    MapSymbol, ParsedCoffObj, PeExportTable, PeSectionSpan, normalize_obj_path_stem,
    parse_msvc_map, parse_pe_exports_from_bytes_spans, parse_pe_exports_from_file_spans,
    validate_coff_section_align, write_pe_symbol_index_parts,
};

const WZDAT_NAME: [u8; 8] = *b".wzdat\0\0";
const WZREL_NAME: [u8; 8] = *b".wzrel\0\0";
const WZPDA_NAME: [u8; 8] = *b".wzpda\0\0";

const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;
const IMAGE_SCN_CNT_INITIALIZED_DATA: u32 = 0x0000_0040;
const IMAGE_SCN_MEM_DISCARDABLE: u32 = 0x0200_0000;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

const IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE: u16 = 0x0040;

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

// ---------------------------------------------------------------------------
// PE32+ Header Representation (ARM64 & Multi-Arch Symbol Reader)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct Arm64PeInfo {
    file_hdr_off: usize,
    opt_hdr_off: usize,
    sec_table_off: usize,
    data_dir_off: usize,
    num_data_dirs: usize,
    num_sections: u16,
    pub(crate) file_characteristics: u16,
    pub(crate) image_base: u64,
    pub(crate) section_alignment: u32,
    file_alignment: u32,
    size_of_headers: u32,
    pub(crate) dll_characteristics: u16,
    pub(crate) export_rva: u32,
    pub(crate) export_size: u32,
    pub(crate) import_rva: u32,
    pub(crate) import_size: u32,
    security_size: u32,
    pub(crate) exception_rva: u32,
    pub(crate) exception_size: u32,
    pub(crate) basereloc_rva: u32,
    pub(crate) basereloc_size: u32,
    debug_rva: u32,
    debug_size: u32,
    pub(crate) load_config_rva: u32,
    pub(crate) load_config_size: u32,
    pub(crate) sections: Vec<PeSectionSpan>,
}

impl Arm64PeInfo {
    pub(crate) fn parse_any_machine(buf: &[u8]) -> Result<(Arch, Self), String> {
        if buf.len() < 0x40 || &buf[0..2] != b"MZ" {
            return Err("not a PE executable (missing MZ signature)".into());
        }
        let pe_off = read_le_u32(buf, 0x3c)? as usize;
        if pe_off + 24 > buf.len() || &buf[pe_off..pe_off + 4] != b"PE\0\0" {
            return Err("invalid PE signature".into());
        }
        let file_hdr_off = pe_off + 4;
        let machine = read_le_u16(buf, file_hdr_off)?;
        let arch = match machine {
            pe::IMAGE_FILE_MACHINE_AMD64 => Arch::X86_64,
            pe::IMAGE_FILE_MACHINE_ARM64 => Arch::AArch64,
            other => {
                return Err(format!(
                    "unsupported PE machine {other:#x} (expected AMD64 0x8664 or ARM64 0xAA64)"
                ));
            }
        };
        let num_sections = read_le_u16(buf, file_hdr_off + 2)?;
        let size_of_opt = read_le_u16(buf, file_hdr_off + 16)? as usize;
        let file_characteristics = read_le_u16(buf, file_hdr_off + 18)?;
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
        let (export_rva, export_size) = dir_entry(pe::IMAGE_DIRECTORY_ENTRY_EXPORT)?;
        let (import_rva, import_size) = dir_entry(IMAGE_DIRECTORY_ENTRY_IMPORT)?;
        let (exception_rva, exception_size) = dir_entry(pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION)?;
        let (_, security_size) = dir_entry(pe::IMAGE_DIRECTORY_ENTRY_SECURITY)?;
        let (basereloc_rva, basereloc_size) = dir_entry(pe::IMAGE_DIRECTORY_ENTRY_BASERELOC)?;
        let (debug_rva, debug_size) = dir_entry(pe::IMAGE_DIRECTORY_ENTRY_DEBUG)?;
        let (load_config_rva, load_config_size) = dir_entry(pe::IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG)?;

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
            sections.push(PeSectionSpan {
                name,
                virtual_size: read_le_u32(buf, o + 8)?,
                virtual_address: read_le_u32(buf, o + 12)?,
                size_of_raw_data: read_le_u32(buf, o + 16)?,
                pointer_to_raw_data: read_le_u32(buf, o + 20)?,
            });
        }
        Ok((
            arch,
            Self {
                file_hdr_off,
                opt_hdr_off,
                sec_table_off,
                data_dir_off,
                num_data_dirs,
                num_sections,
                file_characteristics,
                image_base,
                section_alignment,
                file_alignment,
                size_of_headers,
                dll_characteristics,
                export_rva,
                export_size,
                import_rva,
                import_size,
                security_size,
                exception_rva,
                exception_size,
                basereloc_rva,
                basereloc_size,
                debug_rva,
                debug_size,
                load_config_rva,
                load_config_size,
                sections,
            },
        ))
    }

    pub(crate) fn parse(buf: &[u8]) -> Result<Self, String> {
        let (arch, info) = Self::parse_any_machine(buf)?;
        if arch != Arch::AArch64 {
            return Err("not ARM64 PE (expected IMAGE_FILE_MACHINE_ARM64 0xAA64)".into());
        }
        Ok(info)
    }

    pub(crate) fn is_dll(&self) -> bool {
        (self.file_characteristics & pe::IMAGE_FILE_DLL) != 0
    }

    pub(crate) fn find_section(&self, name: &[u8; 8]) -> Option<&PeSectionSpan> {
        self.sections.iter().find(|s| &s.name == name)
    }

    pub(crate) fn text_section(&self) -> Option<&PeSectionSpan> {
        self.sections.iter().find(|s| s.name_str() == ".text")
    }

    pub(crate) fn rva_to_file_off(&self, rva: u32) -> Option<usize> {
        self.sections.iter().find_map(|s| s.rva_to_file_off(rva))
    }

    pub(crate) fn section_containing_rva(&self, rva: u32) -> Option<&PeSectionSpan> {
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

/// Multi-arch PE32+ metadata returned to [`crate::symbols`] for both AMD64
/// (`0x8664`) and ARM64 (`0xAA64`) PE executables and DLLs.
pub(crate) struct ParsedPeForSymbols {
    pub(crate) arch: Arch,
    pub(crate) image_base: u64,
    pub(crate) is_dll: bool,
    pub(crate) has_slack_segment: bool,
    pub(crate) slack_capacity: usize,
    pub(crate) exports: PeExportTable,
    pub(crate) iat_imports: PeIatTable,
}

pub(crate) fn parse_pe_any_for_symbols(buf: &[u8]) -> Result<ParsedPeForSymbols, PatchError> {
    let (arch, pe) = Arm64PeInfo::parse_any_machine(buf).map_err(PatchError::format)?;
    let wztxt = pe.find_section(&WZTXT_NAME);
    let has_slack_segment = wztxt.is_some();
    let slack_capacity = wztxt.map_or(0, |s| s.size_of_raw_data as usize);
    let exports =
        parse_pe_exports_from_bytes_spans(pe.export_rva, pe.export_size, &pe.sections, buf);
    let iat_imports = parse_arm64_pe_iat_from_bytes(&pe, buf);
    Ok(ParsedPeForSymbols {
        arch,
        image_base: pe.image_base,
        is_dll: pe.is_dll(),
        has_slack_segment,
        slack_capacity,
        exports,
        iat_imports,
    })
}

// ---------------------------------------------------------------------------
// Base Binary Preparation (`.wztxt`, `.wzdat`, `.wzrel`, `.wzpda` + `WZPESYM1`)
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

/// Prepare a patchable Windows ARM64 PE32+ (`0xAA64`) base binary (`dst_prepared`)
/// along with its `.prepared.symidx` (`WZPESYM1`) symbol index and `.prepared.src`
/// source stamp from a freshly linked executable/DLL (`src_exe`) and its `/MAP`
/// file (`map_path`).
pub fn prepare_patchable_pe_arm64_base(
    src_exe: &Path,
    map_path: &Path,
    dst_prepared: &Path,
) -> Result<bool, PatchError> {
    let Some(stamp_before) = file_source_stamp(src_exe) else {
        return Ok(false);
    };
    let mut buf =
        fs::read(src_exe).map_err(|e| PatchError::io(format!("read {}", src_exe.display()), e))?;
    let Ok(pe) = Arm64PeInfo::parse(&buf) else {
        return Ok(false);
    };
    if pe.security_size != 0 || pe.text_section().is_none() {
        return Ok(false);
    }

    let exports =
        parse_pe_exports_from_bytes_spans(pe.export_rva, pe.export_size, &pe.sections, &buf);
    let mut symbols: Vec<MapSymbol> = if let Ok(map_text) = fs::read_to_string(map_path) {
        let Ok((preferred_base, parsed)) = parse_msvc_map(&map_text, pe.image_base) else {
            return Ok(false);
        };
        if preferred_base != pe.image_base {
            return Ok(false);
        }
        parsed
    } else if !exports.is_empty() {
        Vec::new()
    } else {
        return Ok(false);
    };
    if !exports.is_empty() {
        let existing_names: FxHashSet<String> = symbols.iter().map(|s| s.name.clone()).collect();
        for (name, esym) in &exports.by_name {
            if !existing_names.contains(name) {
                symbols.push(MapSymbol {
                    name: name.clone(),
                    rva: esym.rva,
                    provenance: None,
                });
            }
        }
    }
    if symbols.is_empty() {
        return Ok(false);
    }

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
        if !pe.exception_size.is_multiple_of(8) {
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
        if pe.debug_rva > 0
            && pe.debug_size >= 28
            && let Some(dbg_off) = pe.rva_to_file_off(pe.debug_rva)
        {
            let dbg_off = dbg_off + shift;
            let count = (pe.debug_size as usize) / 28;
            for i in 0..count {
                let entry_off = dbg_off + i * 28;
                if entry_off + 28 <= buf.len() {
                    let raw_ptr = read_le_u32(&buf, entry_off + 24).map_err(PatchError::format)?;
                    if raw_ptr > 0 {
                        write_le_u32(&mut buf, entry_off + 24, raw_ptr + shift_u32);
                    }
                }
            }
        }
    }

    let pe = Arm64PeInfo::parse(&buf).map_err(PatchError::format)?;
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
    let wztxt_end_len = buf.len() + PE_PATCH_TEXT_SIZE;
    resize_with_arm64_word(&mut buf, wztxt_end_len, ARM64_BRK0);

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
    write_le_u32(&mut buf, pe.opt_hdr_off + 64, 0); // CheckSum = 0

    let text = pe
        .text_section()
        .ok_or_else(|| PatchError::format("PE binary has no .text section"))?;
    let text_start = text.virtual_address;
    let text_end = text_start.saturating_add(text.virtual_size.max(text.size_of_raw_data));

    let symidx_path = dst_prepared.with_extension("prepared.symidx");
    write_pe_symbol_index_parts(pe.image_base, text_start, text_end, &symbols, &symidx_path)
        .map_err(PatchError::new)?;
    write_atomic(dst_prepared, &buf)
        .map_err(|e| PatchError::io(format!("write {}", dst_prepared.display()), e))?;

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
// ARM64 PE Entry Trampolines & Delta Patching
// ---------------------------------------------------------------------------

/// Encode a standalone PE32+ ARM64 entry trampoline from `from_rva` to `to_rva`:
/// - Near (`!force_wide`, `|delta| < 128 MiB`, 4-byte aligned, `slot_size >= 4`):
///   4-byte `B imm26`, `dir64_reloc_rva = None`.
/// - Wide (`force_wide` or `|delta| >= 128 MiB`, `slot_size >= 16`):
///   16-byte `LDR X16, #8; BR X16; .quad (image_base + to_rva)`, returning
///   `dir64_reloc_rva = Some(from_rva + 8)` for ASLR `IMAGE_REL_BASED_DIR64`.
pub fn encode_pe_arm64_trampoline(
    image_base: u64,
    from_rva: u32,
    to_rva: u32,
    slot_size: u32,
    force_wide: bool,
) -> Result<PeTrampoline, String> {
    if (from_rva & 3) != 0 || (to_rva & 3) != 0 {
        return Err(format!(
            "unaligned ARM64 PE trampoline endpoints ({from_rva:#x} -> {to_rva:#x})"
        ));
    }
    if !force_wide && let Ok(near) = encode_aarch64_near_trampoline(from_rva as u64, to_rva as u64)
    {
        if slot_size < 4 {
            return Err(format!(
                "slot too small for 4-byte ARM64 trampoline ({slot_size}B)"
            ));
        }
        return Ok(PeTrampoline {
            bytes: near.to_vec(),
            dir64_reloc_rva: None,
        });
    }
    if slot_size < 16 {
        return Err(format!(
            "slot too small for 16-byte ARM64 wide trampoline ({slot_size}B)"
        ));
    }
    let target_va = image_base
        .checked_add(to_rva as u64)
        .ok_or_else(|| "ARM64 PE wide trampoline target VA overflow".to_string())?;
    let slot_rva = from_rva
        .checked_add(8)
        .ok_or_else(|| "ARM64 PE wide trampoline DIR64 relocation RVA overflow".to_string())?;
    Ok(PeTrampoline {
        bytes: encode_aarch64_wide_literal_trampoline(target_va).to_vec(),
        dir64_reloc_rva: Some(slot_rva),
    })
}

fn encode_pe_arm64_trampoline_with_wzdat(
    image_base: u64,
    from_rva: u32,
    to_rva: u32,
    slot_size: u32,
    force_wide: bool,
    wzdat: &PeSectionSpan,
    data_buf: &mut Vec<u8>,
) -> Result<PeTrampoline, String> {
    if !force_wide
        && slot_size >= 4
        && let Ok(near) = encode_aarch64_near_trampoline(from_rva as u64, to_rva as u64)
    {
        return Ok(PeTrampoline {
            bytes: near.to_vec(),
            dir64_reloc_rva: None,
        });
    }
    if (from_rva & 3) != 0 || (to_rva & 3) != 0 {
        return Err(format!(
            "unaligned ARM64 PE trampoline endpoints ({from_rva:#x} -> {to_rva:#x})"
        ));
    }
    // Preferred wide trampoline: 12-byte `ADRP X16, slot; LDR X16, [X16, #:lo12:slot]; BR X16`
    // targeting an 8-byte aligned pointer slot in `.wzdat` (ASLR-safe via DIR64 at `slot_rva`).
    if slot_size >= 12 {
        let slot_off = align_up_usize(data_buf.len(), 8);
        if slot_off
            .checked_add(8)
            .is_some_and(|end| end <= wzdat.size_of_raw_data as usize)
        {
            let slot_rva = wzdat.virtual_address.wrapping_add(slot_off as u32);
            if let Ok(stub) =
                encode_aarch64_indirect_slot_trampoline(from_rva as u64, slot_rva as u64)
            {
                let target_va = image_base
                    .checked_add(to_rva as u64)
                    .ok_or_else(|| "ARM64 PE wide trampoline target VA overflow".to_string())?;
                data_buf.resize(slot_off, 0);
                data_buf.extend_from_slice(&target_va.to_le_bytes());
                return Ok(PeTrampoline {
                    bytes: stub.to_vec(),
                    dir64_reloc_rva: Some(slot_rva),
                });
            }
        }
    }
    encode_pe_arm64_trampoline(image_base, from_rva, to_rva, slot_size, true)
}

struct PlacedSection {
    obj_idx: usize,
    sec_idx: object::SectionIndex,
    bucket: TargetBucket,
    offset_in_bucket: usize,
    rva: u32,
    len: usize,
}

/// Patch a prepared Windows ARM64 PE32+ (`0xAA64`) executable/DLL (`exe_path`)
/// in-place with one or more COFF ARM64 (or BigObj) delta `.obj` files.
pub fn patch_pe_arm64(
    exe_path: &Path,
    obj_paths: &[&Path],
    required_roots: &[&str],
    symidx_path: &Path,
) -> Result<PatchOutcome, PatchError> {
    patch_pe_arm64_with_options(
        exe_path,
        obj_paths,
        required_roots,
        symidx_path,
        PePatchOptions::default(),
    )
}

/// Variant of [`patch_pe_arm64`] with explicit [`PePatchOptions`].
pub fn patch_pe_arm64_with_options(
    exe_path: &Path,
    obj_paths: &[&Path],
    required_roots: &[&str],
    symidx_path: &Path,
    options: PePatchOptions,
) -> Result<PatchOutcome, PatchError> {
    if obj_paths.is_empty() {
        return Ok(PatchOutcome::Fallback("no delta objects provided".into()));
    }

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

    let pe = match Arm64PeInfo::parse(&hdr_buf) {
        Ok(p) => p,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };
    let symidx = PeBaseBinarySymbols::open(symidx_path);
    let mut exports_cache: Option<PeExportTable> = None;
    if symidx.is_none() {
        let exports = parse_pe_exports_from_file_spans(
            pe.export_rva,
            pe.export_size,
            &pe.sections,
            &mut exe_file,
            file_len,
        );
        if pe.is_dll() && !exports.is_empty() {
            exports_cache = Some(exports);
        } else {
            return Ok(PatchOutcome::Fallback(format!(
                "missing or invalid PE symbol index {}",
                symidx_path.display()
            )));
        }
    }
    if pe.security_size != 0 {
        return Ok(PatchOutcome::Fallback(
            "Authenticode-signed PE cannot be patched in place".into(),
        ));
    }
    let Some(text_sec) = pe.text_section().copied() else {
        return Ok(PatchOutcome::Fallback("PE has no .text section".into()));
    };
    let (Some(wztxt), Some(wzdat), Some(wzrel), Some(wzpda)) = (
        pe.find_section(&WZTXT_NAME).copied(),
        pe.find_section(&WZDAT_NAME).copied(),
        pe.find_section(&WZREL_NAME).copied(),
        pe.find_section(&WZPDA_NAME).copied(),
    ) else {
        return Ok(PatchOutcome::Fallback(
            "PE is not prepared with .wztxt/.wzdat/.wzrel/.wzpda".into(),
        ));
    };

    let base_pdata =
        match read_arm64_base_pdata_state(&pe, &wztxt, &wzpda, &mut exe_file, file_len) {
            Ok(s) => s,
            Err(PatchError::Format(reason)) => return Ok(PatchOutcome::Fallback(reason)),
            Err(e) => return Err(e),
        };
    let base_relocs = match read_arm64_base_reloc_state(
        &pe,
        &wztxt,
        &wzdat,
        &wzrel,
        &mut exe_file,
        file_len,
    ) {
        Ok(s) => s,
        Err(PatchError::Format(reason)) => return Ok(PatchOutcome::Fallback(reason)),
        Err(e) => return Err(e),
    };

    let mut obj_buffers: Vec<Vec<u8>> = Vec::with_capacity(obj_paths.len());
    let mut obj_stems: Vec<Option<String>> = Vec::with_capacity(obj_paths.len());
    for p in obj_paths {
        let bytes = fs::read(p)
            .map_err(|e| PatchError::io(format!("read delta object {}", p.display()), e))?;
        obj_buffers.push(bytes);
        obj_stems.push(normalize_obj_path_stem(p));
    }

    let mut coffs: Vec<ParsedCoffObj<'_>> = Vec::with_capacity(obj_buffers.len());
    for (idx, bytes) in obj_buffers.iter().enumerate() {
        let cf = match ParsedCoffObj::parse(bytes.as_slice()) {
            Ok(c) => c,
            Err(e) => {
                return Ok(PatchOutcome::Fallback(format!(
                    "invalid COFF obj #{idx}: {e}"
                )));
            }
        };
        if cf.architecture() != object::Architecture::Aarch64 {
            return Ok(PatchOutcome::Fallback("COFF object is not aarch64".into()));
        }
        coffs.push(cf);
    }

    let dedup = plan_comdat_and_weak_dedup(&coffs);
    let mut iat_cache: Option<PeIatTable> = None;
    let reused_rdata = match validate_arm64_coff_sections_and_rdata_reuse(
        &pe,
        &coffs,
        &obj_stems,
        &dedup,
        symidx.as_ref(),
        &mut exports_cache,
        &mut iat_cache,
        &base_relocs,
        &mut exe_file,
        file_len,
    )? {
        Ok(plan) => plan,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };

    let ref_summary = collect_delta_ref_summary(&coffs, &dedup.skipped_sections);
    let func_spans =
        extract_coff_text_func_spans(&coffs, &dedup.skipped_sections, &dedup.skipped_symbols);

    let ClassifiedArm64PeRoots {
        in_place_patches,
        in_place_spans,
        handled_in_place_syms,
        trampoline_specs,
        skipped_dead_roots,
        unchanged_roots,
    } = match classify_arm64_pe_roots(
        &pe,
        &text_sec,
        &coffs,
        &obj_stems,
        required_roots,
        &func_spans,
        symidx.as_ref(),
        &mut exports_cache,
        &mut iat_cache,
        &reused_rdata,
        &mut exe_file,
        file_len,
        &base_pdata,
        &base_relocs,
        &ref_summary,
        options,
    )? {
        Arm64PeRootClassification::Ready(classified) => classified,
        Arm64PeRootClassification::Fallback(reason) => return Ok(PatchOutcome::Fallback(reason)),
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

    ensure_arm64_pe_guard_cf_safe(
        &pe,
        &mut exe_file,
        file_len,
        &coffs,
        &dedup.skipped_sections,
        &trampoline_specs,
    )?;

    if options.require_unwind
        && let Err(reason) = verify_arm64_pe_require_unwind(
            &coffs,
            &dedup.skipped_sections,
            &trampoline_specs,
            &in_place_spans,
        )
    {
        return Ok(PatchOutcome::Fallback(reason));
    }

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
        let mut secs_with_any_in_place: FxHashSet<(usize, object::SectionIndex)> =
            FxHashSet::default();
        for spans in func_spans.values() {
            for sp in spans {
                if handled_in_place_syms.contains(&(sp.obj_idx, sp.sym_idx)) {
                    secs_with_any_in_place.insert((sp.obj_idx, sp.sec_idx));
                } else {
                    secs_with_unhandled_code.insert((sp.obj_idx, sp.sec_idx));
                }
            }
        }

        let mut placed_sections: Vec<PlacedSection> = Vec::new();
        let mut section_rvas: FxHashMap<(usize, object::SectionIndex), (TargetBucket, usize, u32)> =
            FxHashMap::default();
        let base_pdata_len = base_pdata.base_byte_len();

        for (obj_idx, cf) in coffs.iter().enumerate() {
            for sec in cf.sections() {
                if dedup.skipped_sections.contains(&(obj_idx, sec.index()))
                    || reused_rdata.reused_secs.contains_key(&(obj_idx, sec.index()))
                {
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
                let align = match validate_coff_section_align(&sec, bucket, pe.section_alignment) {
                    Ok(a) => a,
                    Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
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
                        resize_with_arm64_word(&mut text_buf, off, ARM64_BRK0);
                        text_buf.extend_from_slice(raw_data);
                        if sec_len > raw_data.len() {
                            resize_with_arm64_word(&mut text_buf, off + sec_len, ARM64_BRK0);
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
                        for chunk_idx in 0..(sec_len / 8) {
                            let skip = arm64_pdata_entry_targets_skipped_section(
                                cf,
                                obj_idx,
                                &sec,
                                chunk_idx * 8,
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

        let mut local_sym_rvas: FxHashMap<(usize, object::SymbolIndex), u32> =
            reused_rdata.reused_syms.clone();
        let mut global_def_rvas: FxHashMap<String, u32> = reused_rdata.reused_globals.clone();

        for (obj_idx, cf) in coffs.iter().enumerate() {
            for sym in cf.symbols() {
                if dedup.skipped_symbols.contains(&(obj_idx, sym.index()))
                    || reused_rdata.reused_syms.contains_key(&(obj_idx, sym.index()))
                {
                    continue;
                }
                let Some(sec_idx) = sym.section_index() else {
                    continue;
                };
                if let Some(&sec_base_rva) = reused_rdata.reused_secs.get(&(obj_idx, sec_idx)) {
                    let sym_rva = sec_base_rva.wrapping_add(sym.address() as u32);
                    local_sym_rvas.insert((obj_idx, sym.index()), sym_rva);
                    continue;
                }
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
                    let global_chunk = (placed.offset_in_bucket + patch_off) / 8;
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
                if r_type == pe::IMAGE_REL_ARM64_ABSOLUTE {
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
                    let obj_stem = obj_stems.get(placed.obj_idx).and_then(|s| s.as_deref());
                    if let Some(&rva) = global_def_rvas.get(name) {
                        rva
                    } else if let Some(base_sym) = lookup_arm64_pe_base_sym(
                        symidx.as_ref(),
                        &mut exports_cache,
                        &pe,
                        &mut exe_file,
                        file_len,
                        name,
                        obj_stem,
                    ) {
                        base_sym.rva
                    } else {
                        let iat = iat_cache.get_or_insert_with(|| {
                            parse_arm64_pe_iat_from_file(&pe, &mut exe_file, file_len)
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

                if let Err(reason) = apply_coff_arm64_reloc(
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
            let tramp = match encode_pe_arm64_trampoline_with_wzdat(
                pe.image_base,
                base_sym.rva,
                new_rva,
                base_sym.slot_size,
                options.wide_trampolines,
                &wzdat,
                &mut data_buf,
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

    let dynamic_base = (pe.dll_characteristics & IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE) != 0;
    let has_overwritten_reloc = overwritten_text_ranges
        .iter()
        .any(|&(s, e)| base_relocs.has_reloc_in_range(s, e));
    let rebuilt_wzrel = if dynamic_base
        && (!new_dir64_rvas.is_empty() || base_relocs.had_prior_delta || has_overwritten_reloc)
    {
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

    // Validate, merge, and sort 8-byte Windows ARM64 `.pdata` entries by `BeginAddress`.
    let kept_delta_pdata: Vec<(u32, u32)> = pdata_buf
        .as_chunks::<8>()
        .0
        .iter()
        .enumerate()
        .filter(|&(idx, _)| pdata_chunk_kept.get(idx).copied().unwrap_or(true))
        .map(|(_, c)| {
            (
                u32::from_le_bytes(c[0..4].try_into().unwrap()),
                u32::from_le_bytes(c[4..8].try_into().unwrap()),
            )
        })
        .collect();
    let rebuilt_wzpda = if !kept_delta_pdata.is_empty() || base_pdata.had_prior_delta {
        if pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION >= pe.num_data_dirs {
            return Ok(PatchOutcome::Fallback(
                "PE has no EXCEPTION data directory slot".into(),
            ));
        }
        let wztxt_start = wztxt.virtual_address;
        let wztxt_end = wztxt.virtual_address.saturating_add(wztxt.size_of_raw_data);
        let wzdat_start = wzdat.virtual_address;
        let wzdat_end = wzdat.virtual_address.saturating_add(wzdat.size_of_raw_data);
        for &(begin, unwind) in &kept_delta_pdata {
            if (begin & 3) != 0 || !(wztxt_start..wztxt_end).contains(&begin) {
                return Ok(PatchOutcome::Fallback(format!(
                    "invalid ARM64 .pdata BeginAddress {begin:#x} outside .wztxt"
                )));
            }
            if (unwind & 0x3) == 0 && !(wzdat_start..wzdat_end).contains(&unwind) {
                return Ok(PatchOutcome::Fallback(format!(
                    "invalid ARM64 .pdata extended .xdata RVA {unwind:#x} outside .wzdat"
                )));
            }
        }
        let mut merged: Vec<(u32, u32)> =
            Vec::with_capacity(base_pdata.base_entries.len() + kept_delta_pdata.len());
        for &(begin, unwind, _) in &base_pdata.base_entries {
            merged.push((begin, unwind));
        }
        merged.extend_from_slice(&kept_delta_pdata);
        merged.sort_unstable_by_key(|&(begin, _)| begin);
        for w in merged.windows(2) {
            if w[0].0 == w[1].0 {
                return Ok(PatchOutcome::Fallback(format!(
                    "duplicate ARM64 .pdata entry for BeginAddress {:#x}",
                    w[0].0
                )));
            }
        }
        let total_len = merged.len() * 8;
        if total_len > wzpda.size_of_raw_data as usize {
            return Ok(PatchOutcome::Fallback(
                "delta ARM64 .pdata entries exceed .wzpda slack".into(),
            ));
        }
        let mut out = Vec::with_capacity(total_len);
        for (begin, unwind) in merged {
            out.extend_from_slice(&begin.to_le_bytes());
            out.extend_from_slice(&unwind.to_le_bytes());
        }
        Some(out)
    } else {
        None
    };

    // Commit sparse in-place writes to `exe_path`.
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
            let mut pad = vec![0u8; patch.slot_size - patch.bytes.len()];
            fill_arm64_word(&mut pad, ARM64_NOP);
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
