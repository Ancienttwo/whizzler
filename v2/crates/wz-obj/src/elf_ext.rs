//! Extended ELF64 backend helpers: `.note.gnu.property` encoding, custom section
//! metadata classification, DWARF single-`.text`-range detection, and
//! `strip_local_symbols` liveness filtering.

use object::elf;
use rustc_hash::FxHashMap;
use wz_target::Arch;

use super::{ComdatGroup, ElfSection, ElfSymbol};
use crate::fold::PreparedModule;
use crate::model::{DefinedFunction, ObjSymbolId, ObjectOptions, UnwindRecord};

/// Encodes an ELF64 `NT_GNU_PROPERTY_TYPE_0` `.note.gnu.property` payload from an
/// ordered slice of `(pr_type, pr_data)` property entries.
///
/// Each property record is padded to 8-byte alignment per the ELF64 Linux Extensions
/// to gABI specification. Future CET (`GNU_PROPERTY_X86_FEATURE_1_AND`) or AArch64
/// BTI/PAC (`GNU_PROPERTY_AARCH64_FEATURE_1_AND`) opt-in flags drop directly into
/// `properties` without changing this encoder.
pub(super) fn build_gnu_property_note(properties: &[(u32, &[u8])]) -> Vec<u8> {
    let mut desc = Vec::new();
    for &(pr_type, pr_data) in properties {
        desc.extend_from_slice(&pr_type.to_le_bytes());
        desc.extend_from_slice(&(pr_data.len() as u32).to_le_bytes());
        desc.extend_from_slice(pr_data);
        let rem = desc.len() & 7;
        if rem != 0 {
            desc.resize(desc.len() + (8 - rem), 0);
        }
    }

    let name = b"GNU\0";
    let mut out = Vec::with_capacity(12 + name.len() + desc.len());
    out.extend_from_slice(&(name.len() as u32).to_le_bytes());
    out.extend_from_slice(&(desc.len() as u32).to_le_bytes());
    out.extend_from_slice(&elf::NT_GNU_PROPERTY_TYPE_0.to_le_bytes());
    out.extend_from_slice(name);
    // Header (12 bytes) + "GNU\0" (4 bytes) = 16 bytes, already 8-byte aligned.
    out.extend_from_slice(&desc);
    out
}

/// Builds the default, universally safe ELF64 `.note.gnu.property` payload for `arch`.
///
/// - On `Arch::X86_64`, emits `GNU_PROPERTY_X86_ISA_1_USED` = `GNU_PROPERTY_X86_ISA_1_BASELINE`
///   (`1`) without claiming `IBT`/`SHSTK` enforcement (which requires `endbr64` codegen).
/// - On `Arch::AArch64`, emits `GNU_PROPERTY_AARCH64_FEATURE_1_AND` = `0` without claiming
///   `BTI`/`PAC` enforcement (which requires `bti`/`paciasp` codegen).
pub(super) fn default_gnu_property_note(arch: Arch) -> Option<Vec<u8>> {
    match arch {
        Arch::X86_64 => {
            let val = elf::GNU_PROPERTY_X86_ISA_1_BASELINE.to_le_bytes();
            Some(build_gnu_property_note(&[(
                elf::GNU_PROPERTY_X86_ISA_1_USED,
                &val,
            )]))
        }
        Arch::AArch64 => {
            let val = 0u32.to_le_bytes();
            Some(build_gnu_property_note(&[(
                elf::GNU_PROPERTY_AARCH64_FEATURE_1_AND,
                &val,
            )]))
        }
        Arch::Wasm32 => None,
    }
}

/// Maps an ELF64 `SectionKind::Custom(name)` section name (plus whether the object
/// is zero-filled BSS) to accurate `(sh_type, sh_flags, sh_entsize)` metadata.
pub(super) fn elf_custom_section_meta(name: &str, is_bss: bool) -> (u32, u64, u64) {
    let alloc = u64::from(elf::SHF_ALLOC);
    let write = u64::from(elf::SHF_WRITE);
    let exec = u64::from(elf::SHF_EXECINSTR);
    let tls = u64::from(elf::SHF_TLS);

    if name == ".text" || name.starts_with(".text.") {
        (elf::SHT_PROGBITS, alloc | exec, 0)
    } else if name == ".rodata"
        || name.starts_with(".rodata.")
        || name == ".rdata"
        || name.starts_with(".rdata.")
        || name == ".wz_pgo_meta"
    {
        (elf::SHT_PROGBITS, alloc, 0)
    } else if name == ".data.rel.ro" || name.starts_with(".data.rel.ro.") {
        (elf::SHT_PROGBITS, alloc | write, 0)
    } else if name == ".tbss" || name.starts_with(".tbss.") {
        (elf::SHT_NOBITS, alloc | write | tls, 0)
    } else if name == ".tdata" || name.starts_with(".tdata.") {
        (elf::SHT_PROGBITS, alloc | write | tls, 0)
    } else if name == ".bss" || name.starts_with(".bss.") || is_bss {
        (elf::SHT_NOBITS, alloc | write, 0)
    } else if name == ".init_array" || name.starts_with(".init_array.") {
        (elf::SHT_INIT_ARRAY, alloc | write, 8)
    } else if name == ".fini_array" || name.starts_with(".fini_array.") {
        (elf::SHT_FINI_ARRAY, alloc | write, 8)
    } else if name == ".note.GNU-stack" {
        (elf::SHT_PROGBITS, 0, 0)
    } else if name == ".note" || name.starts_with(".note.") {
        (elf::SHT_NOTE, alloc, 0)
    } else if name.starts_with(".debug_") || name == ".comment" || name == ".wzir" {
        (elf::SHT_PROGBITS, 0, 0)
    } else {
        (elf::SHT_PROGBITS, alloc | write, 0)
    }
}

/// Returns `Some((first_func_sym, total_bytes))` when all defined functions live in a
/// single contiguous `.text` section (no COMDAT groups, no `section_override`, no cold
/// `.text.unlikely.*` split, and no per-symbol `.text.<sym>` split), allowing DWARF to
/// emit `DW_AT_low_pc` + `DW_AT_high_pc` instead of `.debug_ranges` / `.debug_rnglists`.
pub(super) fn compute_single_text_range(
    functions: &[DefinedFunction],
    placements: &FxHashMap<ObjSymbolId, (usize, u64, u64)>,
    sections: &[ElfSection],
) -> Option<(ObjSymbolId, u32)> {
    let mut shared_sec: Option<usize> = None;
    let mut min_off = u64::MAX;
    let mut first_sym: Option<ObjSymbolId> = None;
    let mut max_end = 0u64;

    for func in functions {
        if func.comdat.is_some() || func.section_override.is_some() {
            return None;
        }
        if func.bytes.is_empty() {
            continue;
        }
        let &(sec_idx, off, size) = placements.get(&func.symbol.id)?;
        if sections[sec_idx].name != b".text" {
            return None;
        }
        match shared_sec {
            None => shared_sec = Some(sec_idx),
            Some(s) if s != sec_idx => return None,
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

/// Computes a per-symbol omission mask for `options.strip_local_symbols` when debug info
/// is disabled.
///
/// Omits `Linkage::Local` defined function symbols (`STB_LOCAL | STT_FUNC`) that are not
/// referenced by any emitted relocation, symbol alias, unwind record (`.eh_frame` FDE /
/// personality / LSDA), `retained_symbols`, `.llvm_addrsig`, or COMDAT group signature.
/// Section symbols (`STT_SECTION`), data/TLS symbols, and all non-local symbols are
/// always retained.
pub(super) fn compute_omitted_local_symbols(
    module: &PreparedModule<'_>,
    options: &ObjectOptions,
    sections: &[ElfSection],
    symbols: &[ElfSymbol],
    sym_id_to_idx: &FxHashMap<ObjSymbolId, usize>,
    comdat_list: &[ComdatGroup],
) -> Vec<bool> {
    let mut pinned = vec![false; symbols.len()];

    // 1. Any symbol referenced by any emitted relocation (text, data, .eh_frame, LSDA, DW.ref.*).
    for sec in sections {
        for reloc in &sec.relocs {
            pinned[reloc.sym_idx] = true;
        }
    }

    // 2. Symbol aliases (both alias targets and alias declarations).
    for alias in module.function_aliases.iter() {
        if let Some(&idx) = sym_id_to_idx.get(&alias.target) {
            pinned[idx] = true;
        }
        if let Some(&idx) = sym_id_to_idx.get(&alias.symbol.id) {
            pinned[idx] = true;
        }
    }
    for alias in module.data_aliases.iter() {
        if let Some(&idx) = sym_id_to_idx.get(&alias.target) {
            pinned[idx] = true;
        }
        if let Some(&idx) = sym_id_to_idx.get(&alias.symbol.id) {
            pinned[idx] = true;
        }
    }

    // 3. Unwind records (.eh_frame FDE owners, personality routines, LSDA type-table entries).
    if options.unwind_info {
        if let Some(pers) = module.personality
            && let Some(&idx) = sym_id_to_idx.get(&pers)
        {
            pinned[idx] = true;
        }
        for func in module.functions.iter() {
            if let Some(UnwindRecord::DwarfCfi {
                lsda, personality, ..
            }) = func.unwind.as_ref()
            {
                if let Some(&idx) = sym_id_to_idx.get(&func.symbol.id) {
                    pinned[idx] = true;
                }
                if let Some(pers) = personality
                    && let Some(&idx) = sym_id_to_idx.get(pers)
                {
                    pinned[idx] = true;
                }
                if let Some(lsda_data) = lsda {
                    for sym_id in lsda_data.type_table.iter().flatten() {
                        if let Some(&idx) = sym_id_to_idx.get(sym_id) {
                            pinned[idx] = true;
                        }
                    }
                }
            }
        }
    }

    // 4. Explicitly retained (`#[used]`) symbols.
    for sym_id in module.retained_symbols {
        if let Some(&idx) = sym_id_to_idx.get(sym_id) {
            pinned[idx] = true;
        }
    }

    // 5. `.llvm_addrsig` entries.
    if options.emit_addrsig {
        for (idx, sym) in symbols.iter().enumerate() {
            if sym.address_significant {
                pinned[idx] = true;
            }
        }
    }

    // 6. COMDAT group signature symbols.
    for group in comdat_list {
        pinned[group.signature_sym_idx] = true;
    }

    let local_func_info = (elf::STB_LOCAL << 4) | elf::STT_FUNC;
    symbols
        .iter()
        .enumerate()
        .map(|(idx, sym)| {
            sym.is_local
                && !sym.is_section_sym
                && sym.st_info == local_func_info
                && !pinned[idx]
        })
        .collect()
}
