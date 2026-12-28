//! Clean-room PE/COFF BigObj (`ANON_OBJECT_HEADER_BIGOBJ`) serializer and shared
//! [`CoffBackend`] abstraction over standard `object::write::Object` and [`BigObjWriter`].
//!
//! Standard PE/COFF limits object files to `0xFEFF` (65,279) sections because
//! `IMAGE_FILE_HEADER::NumberOfSections` and `IMAGE_SYMBOL::SectionNumber` are 16-bit.
//! BigObj lifts this cap to 32-bit (`2^31 - 1` sections) using the Microsoft PE/COFF
//! `ANON_OBJECT_HEADER_BIGOBJ` (56-byte header) and `IMAGE_SYMBOL_EX` (20-byte symbol
//! and auxiliary records, including `HighNumber` for associative COMDATs past section 65,535).

use std::fmt::Debug;
use std::hash::Hash;

use object::pe as coff;
use object::write::{
    Comdat, Object, Relocation as ObjReloc, SectionId, StandardSection, Symbol, SymbolId,
    SymbolSection,
};
use object::{
    ComdatKind, RelocationFlags, SectionFlags, SectionKind as ObjSectionKind, SymbolFlags,
    SymbolKind as ObjSymbolKind, SymbolScope,
};
use rustc_hash::{FxHashMap, FxHashSet};
use wz_target::{Arch, ObjectFormat};

use crate::model::{Linkage, ObjectError, SymbolDecl, SymbolKind};

/// Size of `ANON_OBJECT_HEADER_BIGOBJ` in bytes.
const BIGOBJ_HEADER_SIZE: usize = 56;
/// Size of `IMAGE_SECTION_HEADER` in bytes.
const COFF_SECTION_HEADER_SIZE: usize = 40;
/// Size of `IMAGE_RELOCATION` in bytes.
const COFF_RELOC_SIZE: usize = 10;
/// Size of `IMAGE_SYMBOL_EX` and each BigObj auxiliary symbol record in bytes.
const BIGOBJ_SYMBOL_SIZE: usize = coff::IMAGE_SIZEOF_SYMBOL_EX;
/// Threshold at which COFF sets `IMAGE_SCN_LNK_NRELOC_OVFL` and emits a sentinel relocation.
const COFF_NRELOC_OVFL_THRESHOLD: usize = 0xffff;

/// Internal backend abstraction shared between standard PE/COFF (`object::write::Object`)
/// and PE/COFF BigObj ([`BigObjWriter`]).
pub(super) trait CoffBackend {
    type SecId: Copy + Eq + Hash + Debug;
    type SymId: Copy + Eq + Hash + Debug;

    fn add_section(&mut self, name: Vec<u8>, kind: ObjSectionKind) -> Self::SecId;
    fn standard_section(&mut self, section: StandardSection) -> Self::SecId;
    fn ensure_custom_data_flags(&mut self, sec: Self::SecId);
    fn set_section_characteristics(&mut self, sec: Self::SecId, characteristics: u32);
    fn section_symbol(&mut self, sec: Self::SecId) -> Self::SymId;
    fn append_section_data(&mut self, sec: Self::SecId, data: &[u8], align: u64) -> u64;
    fn add_symbol(&mut self, decl: &SymbolDecl, is_extern: bool, in_comdat: bool) -> Self::SymId;
    fn add_absolute_static_symbol(&mut self, name: Vec<u8>, value: u32) -> Self::SymId;
    fn add_external_anchor(
        &mut self,
        name: Vec<u8>,
        kind: SymbolKind,
        sec: Self::SecId,
        offset: u64,
        size: u64,
    ) -> Self::SymId;
    fn add_common_symbol(&mut self, name: Vec<u8>, size: u64, align: u64) -> Self::SymId;
    fn add_symbol_data(
        &mut self,
        sym: Self::SymId,
        sec: Self::SecId,
        data: &[u8],
        align: u64,
    ) -> u64;
    fn add_symbol_bss(
        &mut self,
        sym: Self::SymId,
        sec: Self::SecId,
        size: u64,
        align: u64,
    ) -> u64;
    fn set_symbol_data(&mut self, sym: Self::SymId, sec: Self::SecId, offset: u64, size: u64);
    fn symbol_section_and_offset(&self, sym: Self::SymId) -> Option<(Self::SecId, u64, u64)>;
    fn section_data_mut(&mut self, sec: Self::SecId) -> &mut [u8];
    fn coff_symbol_index(&self, sym: Self::SymId) -> Option<u32>;
    fn add_relocation(
        &mut self,
        sec: Self::SecId,
        offset: u64,
        sym: Self::SymId,
        typ: u16,
        addend: i64,
    ) -> Result<(), ObjectError>;
    fn add_comdat(&mut self, kind: ComdatKind, leader: Self::SymId, sections: Vec<Self::SecId>);
}

/// Wrapper over `object::write::Object` tracking exact COFF symbol table slot indices
/// (including auxiliary section/weak records) in O(1) per symbol for `.llvm_addrsig`.
pub(super) struct StdCoffBackend {
    obj: Object<'static>,
    next_sym_slot: u32,
    sym_slots: FxHashMap<SymbolId, u32>,
    section_has_sym: FxHashSet<SectionId>,
}

impl StdCoffBackend {
    pub(super) fn new(obj: Object<'static>) -> Self {
        Self {
            obj,
            next_sym_slot: 0,
            sym_slots: FxHashMap::default(),
            section_has_sym: FxHashSet::default(),
        }
    }

    pub(super) fn into_inner(self) -> Object<'static> {
        self.obj
    }

    fn record_slot(&mut self, sym_id: SymbolId, weak: bool, is_section: bool) {
        let slot = if weak {
            let s = self.next_sym_slot + 1;
            self.next_sym_slot += 3;
            s
        } else if is_section {
            let s = self.next_sym_slot;
            self.next_sym_slot += 2;
            s
        } else {
            let s = self.next_sym_slot;
            self.next_sym_slot += 1;
            s
        };
        self.sym_slots.insert(sym_id, slot);
    }
}

impl CoffBackend for StdCoffBackend {
    type SecId = SectionId;
    type SymId = SymbolId;

    fn add_section(&mut self, name: Vec<u8>, kind: ObjSectionKind) -> SectionId {
        self.obj.add_section(Vec::new(), name, kind)
    }

    fn standard_section(&mut self, section: StandardSection) -> SectionId {
        self.obj.section_id(section)
    }

    fn ensure_custom_data_flags(&mut self, sec: SectionId) {
        if self.obj.section_flags(self.obj.section(sec)) == SectionFlags::None {
            self.obj.section_mut(sec).flags = SectionFlags::Coff {
                characteristics: coff::IMAGE_SCN_CNT_INITIALIZED_DATA
                    | coff::IMAGE_SCN_MEM_READ
                    | coff::IMAGE_SCN_MEM_WRITE,
            };
        }
    }

    fn set_section_characteristics(&mut self, sec: SectionId, characteristics: u32) {
        self.obj.section_mut(sec).flags = SectionFlags::Coff { characteristics };
    }

    fn section_symbol(&mut self, sec: SectionId) -> SymbolId {
        let sym_id = self.obj.section_symbol(sec);
        if self.section_has_sym.insert(sec) {
            self.record_slot(sym_id, false, true);
        }
        sym_id
    }

    fn append_section_data(&mut self, sec: SectionId, data: &[u8], align: u64) -> u64 {
        self.obj.append_section_data(sec, data, align)
    }

    fn add_symbol(&mut self, decl: &SymbolDecl, is_extern: bool, in_comdat: bool) -> SymbolId {
        let kind = match decl.kind {
            SymbolKind::Function => ObjSymbolKind::Text,
            SymbolKind::Data => ObjSymbolKind::Data,
            SymbolKind::Tls => ObjSymbolKind::Tls,
        };
        let scope = if is_extern || decl.linkage != Linkage::Local {
            SymbolScope::Dynamic
        } else {
            SymbolScope::Compilation
        };
        let weak = if in_comdat {
            false
        } else {
            matches!(decl.linkage, Linkage::Weak | Linkage::ExternalWeak) || decl.weak_import
        };
        let sym_id = self.obj.add_symbol(Symbol {
            name: decl.linker_name(ObjectFormat::Coff).into_bytes(),
            value: 0,
            size: 0,
            kind,
            scope,
            weak,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        self.record_slot(sym_id, weak, false);
        sym_id
    }

    fn add_absolute_static_symbol(&mut self, name: Vec<u8>, value: u32) -> SymbolId {
        let sym_id = self.obj.add_symbol(Symbol {
            name,
            value: u64::from(value),
            size: 0,
            kind: ObjSymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Absolute,
            flags: SymbolFlags::None,
        });
        self.record_slot(sym_id, false, false);
        sym_id
    }

    fn add_external_anchor(
        &mut self,
        name: Vec<u8>,
        kind: SymbolKind,
        sec: SectionId,
        offset: u64,
        size: u64,
    ) -> SymbolId {
        let obj_kind = match kind {
            SymbolKind::Function => ObjSymbolKind::Text,
            SymbolKind::Data => ObjSymbolKind::Data,
            SymbolKind::Tls => ObjSymbolKind::Tls,
        };
        let sym_id = self.obj.add_symbol(Symbol {
            name,
            value: 0,
            size: 0,
            kind: obj_kind,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        self.obj.set_symbol_data(sym_id, sec, offset, size);
        self.record_slot(sym_id, false, false);
        sym_id
    }

    fn add_common_symbol(&mut self, name: Vec<u8>, size: u64, align: u64) -> SymbolId {
        let sym_id = self.obj.add_common_symbol(
            Symbol {
                name,
                value: 0,
                size: 0,
                kind: ObjSymbolKind::Data,
                scope: SymbolScope::Dynamic,
                weak: false,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            },
            size,
            align,
        );
        self.record_slot(sym_id, false, false);
        sym_id
    }

    fn add_symbol_data(
        &mut self,
        sym: SymbolId,
        sec: SectionId,
        data: &[u8],
        align: u64,
    ) -> u64 {
        self.obj.add_symbol_data(sym, sec, data, align)
    }

    fn add_symbol_bss(&mut self, sym: SymbolId, sec: SectionId, size: u64, align: u64) -> u64 {
        self.obj.add_symbol_bss(sym, sec, size, align)
    }

    fn set_symbol_data(&mut self, sym: SymbolId, sec: SectionId, offset: u64, size: u64) {
        self.obj.set_symbol_data(sym, sec, offset, size);
    }

    fn symbol_section_and_offset(&self, sym: SymbolId) -> Option<(SectionId, u64, u64)> {
        let s = self.obj.symbol(sym);
        match s.section {
            SymbolSection::Section(sec_id) => Some((sec_id, s.value, s.size)),
            _ => None,
        }
    }

    fn section_data_mut(&mut self, sec: SectionId) -> &mut [u8] {
        self.obj.section_mut(sec).data_mut()
    }

    fn coff_symbol_index(&self, sym: SymbolId) -> Option<u32> {
        self.sym_slots.get(&sym).copied()
    }

    fn add_relocation(
        &mut self,
        sec: SectionId,
        offset: u64,
        sym: SymbolId,
        typ: u16,
        addend: i64,
    ) -> Result<(), ObjectError> {
        self.obj
            .add_relocation(
                sec,
                ObjReloc {
                    offset,
                    symbol: sym,
                    addend,
                    flags: RelocationFlags::Coff { typ },
                },
            )
            .map_err(|e| ObjectError::EmitError(e.to_string()))
    }

    fn add_comdat(&mut self, kind: ComdatKind, leader: SymbolId, sections: Vec<SectionId>) {
        self.obj.add_comdat(Comdat {
            kind,
            symbol: leader,
            sections,
        });
    }
}

/// Section handle for [`BigObjWriter`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub(super) struct BigSecId(pub(super) usize);

/// Symbol handle for [`BigObjWriter`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub(super) struct BigSymId(pub(super) usize);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum BigSymKind {
    Text,
    Data,
    Tls,
    Section,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum BigSymSection {
    Undefined,
    Absolute,
    Common,
    Section(BigSecId),
}

struct BigSection {
    name: Vec<u8>,
    characteristics: u32,
    is_bss: bool,
    size: u64,
    align: u64,
    data: Vec<u8>,
    relocations: Vec<BigReloc>,
    symbol: Option<BigSymId>,
}

struct BigSymbol {
    name: Vec<u8>,
    value: u64,
    size: u64,
    kind: BigSymKind,
    scope: SymbolScope,
    weak: bool,
    section: BigSymSection,
}

struct BigReloc {
    offset: u32,
    symbol: BigSymId,
    typ: u16,
}

struct BigComdat {
    kind: ComdatKind,
    leader: BigSymId,
    sections: Vec<BigSecId>,
}

/// Clean-room binary serializer for PE/COFF BigObj (`ANON_OBJECT_HEADER_BIGOBJ`) objects.
pub(super) struct BigObjWriter {
    arch: Arch,
    sections: Vec<BigSection>,
    standard_sections: FxHashMap<StandardSection, BigSecId>,
    symbols: Vec<BigSymbol>,
    sym_slots: Vec<u32>,
    next_sym_slot: u32,
    comdats: Vec<BigComdat>,
}

impl BigObjWriter {
    pub(super) fn new(arch: Arch) -> Result<Self, ObjectError> {
        match arch {
            Arch::X86_64 | Arch::AArch64 => Ok(Self {
                arch,
                sections: Vec::new(),
                standard_sections: FxHashMap::default(),
                symbols: Vec::new(),
                sym_slots: Vec::new(),
                next_sym_slot: 0,
                comdats: Vec::new(),
            }),
            Arch::Wasm32 => Err(ObjectError::EmitError(
                "PE/COFF BigObj emission is unsupported for wasm32".into(),
            )),
        }
    }

    fn push_symbol(&mut self, sym: BigSymbol) -> BigSymId {
        let is_section = sym.kind == BigSymKind::Section
            && matches!(sym.section, BigSymSection::Section(_));
        let slot = if sym.weak {
            let s = self.next_sym_slot.saturating_add(1);
            self.next_sym_slot = self.next_sym_slot.saturating_add(3);
            s
        } else if is_section {
            let s = self.next_sym_slot;
            self.next_sym_slot = self.next_sym_slot.saturating_add(2);
            s
        } else {
            let s = self.next_sym_slot;
            self.next_sym_slot = self.next_sym_slot.saturating_add(1);
            s
        };
        let id = BigSymId(self.symbols.len());
        self.symbols.push(sym);
        self.sym_slots.push(slot);
        id
    }

    fn compute_weak_fallback_suffix(&self) -> Vec<u8> {
        let mut h = blake3::Hasher::new();
        h.update(b"wz-obj-bigobj-weak-suffix-v1\0");
        h.update(&[match self.arch {
            Arch::X86_64 => 1,
            Arch::AArch64 => 2,
            Arch::Wasm32 => 3,
        }]);
        h.update(&(self.sections.len() as u64).to_le_bytes());
        for sec in &self.sections {
            h.update(&(sec.name.len() as u64).to_le_bytes());
            h.update(&sec.name);
            h.update(&sec.size.to_le_bytes());
            h.update(&(sec.data.len() as u64).to_le_bytes());
            h.update(&sec.data);
        }
        h.update(&(self.symbols.len() as u64).to_le_bytes());
        for sym in &self.symbols {
            h.update(&(sym.name.len() as u64).to_le_bytes());
            h.update(&sym.name);
            h.update(&sym.value.to_le_bytes());
            h.update(&sym.size.to_le_bytes());
            h.update(&[u8::from(sym.weak)]);
        }
        let digest = h.finalize();
        let mut lo = [0u8; 8];
        lo.copy_from_slice(&digest.as_bytes()[..8]);
        let hash64 = u64::from_le_bytes(lo);
        format!("wz{hash64:016x}").into_bytes()
    }

    /// Serializes all recorded sections, symbols, COMDAT groups, relocations, and strings
    /// into a deterministic `ANON_OBJECT_HEADER_BIGOBJ` COFF object file.
    pub(super) fn write(&self) -> Result<Vec<u8>, ObjectError> {
        let machine = match self.arch {
            Arch::X86_64 => coff::IMAGE_FILE_MACHINE_AMD64,
            Arch::AArch64 => coff::IMAGE_FILE_MACHINE_ARM64,
            Arch::Wasm32 => {
                return Err(ObjectError::EmitError(
                    "PE/COFF BigObj emission is unsupported for wasm32".into(),
                ));
            }
        };

        if self.sections.len() > coff::IMAGE_SYM_SECTION_MAX_EX as usize {
            return Err(ObjectError::EmitError(format!(
                "COFF BigObj section count {} exceeds 32-bit signed limit {}",
                self.sections.len(),
                coff::IMAGE_SYM_SECTION_MAX_EX
            )));
        }

        #[derive(Clone, Copy, Default)]
        struct SecWriteMeta {
            name: [u8; 8],
            raw_data_offset: u32,
            reloc_offset: u32,
            selection: u8,
            associative_section: u32,
        }

        let mut strtab = BigStringTable::default();
        let mut sec_meta = vec![SecWriteMeta::default(); self.sections.len()];
        let mut comdat_sec_set: FxHashSet<usize> = FxHashSet::default();

        for (idx, sec) in self.sections.iter().enumerate() {
            sec_meta[idx].name = encode_section_name(&sec.name, &mut strtab)?;
        }

        // Resolve COMDAT selection kinds and 1-based 32-bit associative section indices.
        for comdat in &self.comdats {
            let leader_sym = &self.symbols[comdat.leader.0];
            let BigSymSection::Section(comdat_sec) = leader_sym.section else {
                return Err(ObjectError::EmitError(format!(
                    "BigObj COMDAT leader symbol `{}` is not defined in a section",
                    String::from_utf8_lossy(&leader_sym.name)
                )));
            };
            sec_meta[comdat_sec.0].selection = comdat_kind_to_coff(comdat.kind)?;
            for &sec_id in &comdat.sections {
                if self.sections[sec_id.0].symbol.is_none() {
                    return Err(ObjectError::EmitError(format!(
                        "BigObj COMDAT section `{}` is missing a section symbol",
                        String::from_utf8_lossy(&self.sections[sec_id.0].name)
                    )));
                }
                comdat_sec_set.insert(sec_id.0);
                if sec_id != comdat_sec {
                    sec_meta[sec_id.0].selection = coff::IMAGE_COMDAT_SELECT_ASSOCIATIVE;
                    sec_meta[sec_id.0].associative_section = (comdat_sec.0 as u32) + 1;
                }
            }
        }

        // Prepare weak default symbols (matching `object::write::Object` COFF convention).
        let weak_count = self.symbols.iter().filter(|s| s.weak).count();
        let mut weak_default_names: FxHashMap<usize, Vec<u8>> = FxHashMap::default();
        if weak_count > 0 {
            weak_default_names.reserve(weak_count);
            let is_defined_external = |s: &&BigSymbol| {
                !s.weak
                    && matches!(s.scope, SymbolScope::Linkage | SymbolScope::Dynamic)
                    && matches!(s.section, BigSymSection::Section(_))
            };
            let mut unique_suffix: &[u8] = &[];
            for sym in self.symbols.iter().filter(is_defined_external) {
                if let BigSymSection::Section(sec_id) = sym.section
                    && !comdat_sec_set.contains(&sec_id.0)
                {
                    unique_suffix = &sym.name;
                    break;
                }
            }
            if unique_suffix.is_empty()
                && let Some(sym) = self.symbols.iter().find(is_defined_external)
            {
                unique_suffix = &sym.name;
            }
            let fallback_suffix = if unique_suffix.is_empty() {
                Some(self.compute_weak_fallback_suffix())
            } else {
                None
            };
            let effective_suffix = fallback_suffix.as_deref().unwrap_or(unique_suffix);
            for (idx, sym) in self.symbols.iter().enumerate() {
                if sym.weak {
                    let mut def_name = Vec::with_capacity(
                        6 + sym.name.len()
                            + usize::from(!effective_suffix.is_empty())
                            + effective_suffix.len(),
                    );
                    def_name.extend_from_slice(b".weak.");
                    def_name.extend_from_slice(&sym.name);
                    if !effective_suffix.is_empty() {
                        def_name.push(b'.');
                        def_name.extend_from_slice(effective_suffix);
                    }
                    weak_default_names.insert(idx, def_name);
                }
            }
        }

        // Assign 32-bit symbol table slot indices and intern all symbol names in `strtab`.
        #[derive(Clone, Copy, Default)]
        struct SymWriteMeta {
            name: [u8; 8],
            index: u32,
            aux_count: u8,
        }

        let mut sym_meta = vec![SymWriteMeta::default(); self.symbols.len()];
        let mut weak_default_meta: FxHashMap<usize, (u32, [u8; 8])> = FxHashMap::default();
        let mut next_sym_slot: u32 = 0;

        let alloc_slots = |next: &mut u32, count: u32| -> Result<u32, ObjectError> {
            let start = *next;
            *next = next
                .checked_add(count)
                .ok_or_else(|| ObjectError::EmitError("COFF BigObj symbol table index overflow".into()))?;
            Ok(start)
        };

        for (idx, sym) in self.symbols.iter().enumerate() {
            if sym.weak {
                let def_name = weak_default_names
                    .get(&idx)
                    .expect("weak default name populated");
                let encoded = encode_symbol_name(def_name, &mut strtab)?;
                let slot = alloc_slots(&mut next_sym_slot, 1)?;
                weak_default_meta.insert(idx, (slot, encoded));
            }
            let slot = alloc_slots(&mut next_sym_slot, 1)?;
            let aux_count = if sym.weak
                || (sym.kind == BigSymKind::Section
                    && matches!(sym.section, BigSymSection::Section(_)))
            {
                alloc_slots(&mut next_sym_slot, 1)?;
                1u8
            } else {
                0u8
            };
            sym_meta[idx] = SymWriteMeta {
                name: encode_symbol_name(&sym.name, &mut strtab)?,
                index: slot,
                aux_count,
            };
            debug_assert_eq!(slot, self.sym_slots[idx]);
        }
        let total_symbol_slots = next_sym_slot;

        // Phase 1: compute exact file layout with checked arithmetic.
        let mut pos: usize = BIGOBJ_HEADER_SIZE
            .checked_add(
                self.sections
                    .len()
                    .checked_mul(COFF_SECTION_HEADER_SIZE)
                    .ok_or_else(|| ObjectError::EmitError("COFF BigObj section table size overflow".into()))?,
            )
            .ok_or_else(|| ObjectError::EmitError("COFF BigObj header layout overflow".into()))?;

        for (idx, sec) in self.sections.iter().enumerate() {
            if !sec.is_bss && !sec.data.is_empty() {
                pos = align_up_4(pos)?;
                sec_meta[idx].raw_data_offset = u32::try_from(pos).map_err(|_| {
                    ObjectError::EmitError("COFF BigObj section raw data offset exceeds u32::MAX".into())
                })?;
                pos = pos
                    .checked_add(sec.data.len())
                    .ok_or_else(|| ObjectError::EmitError("COFF BigObj section data size overflow".into()))?;
            }
            if !sec.relocations.is_empty() {
                sec_meta[idx].reloc_offset = u32::try_from(pos).map_err(|_| {
                    ObjectError::EmitError("COFF BigObj relocation offset exceeds u32::MAX".into())
                })?;
                let has_ovfl = sec.relocations.len() >= COFF_NRELOC_OVFL_THRESHOLD;
                let reloc_entries = sec
                    .relocations
                    .len()
                    .checked_add(usize::from(has_ovfl))
                    .ok_or_else(|| ObjectError::EmitError("COFF BigObj relocation count overflow".into()))?;
                if has_ovfl && u32::try_from(reloc_entries).is_err() {
                    return Err(ObjectError::EmitError(
                        "COFF BigObj extended relocation count exceeds u32::MAX".into(),
                    ));
                }
                let reloc_bytes = reloc_entries
                    .checked_mul(COFF_RELOC_SIZE)
                    .ok_or_else(|| ObjectError::EmitError("COFF BigObj relocation table size overflow".into()))?;
                pos = pos
                    .checked_add(reloc_bytes)
                    .ok_or_else(|| ObjectError::EmitError("COFF BigObj relocation layout overflow".into()))?;
            }
        }

        let symtab_offset = u32::try_from(pos).map_err(|_| {
            ObjectError::EmitError("COFF BigObj symbol table offset exceeds u32::MAX".into())
        })?;
        let symtab_bytes = (total_symbol_slots as usize)
            .checked_mul(BIGOBJ_SYMBOL_SIZE)
            .ok_or_else(|| ObjectError::EmitError("COFF BigObj symbol table byte size overflow".into()))?;
        pos = pos
            .checked_add(symtab_bytes)
            .ok_or_else(|| ObjectError::EmitError("COFF BigObj symbol table layout overflow".into()))?;

        let strtab_size = strtab.total_len_u32()?;
        let total_file_len = pos
            .checked_add(strtab_size as usize)
            .ok_or_else(|| ObjectError::EmitError("COFF BigObj total file size overflow".into()))?;

        // Phase 2: serialize into a single pre-sized buffer.
        let mut out = Vec::with_capacity(total_file_len);

        // 1. ANON_OBJECT_HEADER_BIGOBJ (56 bytes).
        out.extend_from_slice(&coff::IMAGE_FILE_MACHINE_UNKNOWN.to_le_bytes()); // Sig1 = 0x0000
        out.extend_from_slice(&0xffffu16.to_le_bytes()); // Sig2 = 0xFFFF
        out.extend_from_slice(&2u16.to_le_bytes()); // Version = 2
        out.extend_from_slice(&machine.to_le_bytes()); // Machine
        out.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp = 0 (deterministic)
        out.extend_from_slice(&coff::ANON_OBJECT_HEADER_BIGOBJ_CLASS_ID.0); // ClassID (16 bytes)
        out.extend_from_slice(&0u32.to_le_bytes()); // SizeOfData
        out.extend_from_slice(&0u32.to_le_bytes()); // Flags
        out.extend_from_slice(&0u32.to_le_bytes()); // MetaDataSize
        out.extend_from_slice(&0u32.to_le_bytes()); // MetaDataOffset
        out.extend_from_slice(&(self.sections.len() as u32).to_le_bytes()); // NumberOfSections
        out.extend_from_slice(&symtab_offset.to_le_bytes()); // PointerToSymbolTable
        out.extend_from_slice(&total_symbol_slots.to_le_bytes()); // NumberOfSymbols
        debug_assert_eq!(out.len(), BIGOBJ_HEADER_SIZE);

        // 2. Section headers (40 bytes each).
        for (idx, sec) in self.sections.iter().enumerate() {
            let meta = sec_meta[idx];
            if sec.characteristics == 0 {
                return Err(ObjectError::EmitError(format!(
                    "BigObj section `{}` has unset COFF characteristics",
                    String::from_utf8_lossy(&sec.name)
                )));
            }
            let size_of_raw_data = u32::try_from(sec.size).map_err(|_| {
                ObjectError::EmitError(format!(
                    "BigObj section `{}` size {} exceeds u32::MAX",
                    String::from_utf8_lossy(&sec.name),
                    sec.size
                ))
            })?;
            let has_ovfl = sec.relocations.len() >= COFF_NRELOC_OVFL_THRESHOLD;
            let mut characteristics = sec.characteristics | coff_align_flag(sec.align)?;
            if meta.selection != 0 {
                characteristics |= coff::IMAGE_SCN_LNK_COMDAT;
            }
            if has_ovfl {
                characteristics |= coff::IMAGE_SCN_LNK_NRELOC_OVFL;
            }
            let num_relocs: u16 = if has_ovfl {
                0xffff
            } else {
                sec.relocations.len() as u16
            };

            out.extend_from_slice(&meta.name);
            out.extend_from_slice(&0u32.to_le_bytes()); // VirtualSize
            out.extend_from_slice(&0u32.to_le_bytes()); // VirtualAddress
            out.extend_from_slice(&size_of_raw_data.to_le_bytes());
            out.extend_from_slice(&meta.raw_data_offset.to_le_bytes());
            out.extend_from_slice(&meta.reloc_offset.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes()); // PointerToLinenumbers
            out.extend_from_slice(&num_relocs.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // NumberOfLinenumbers
            out.extend_from_slice(&characteristics.to_le_bytes());
        }

        // 3. Section payloads (4-byte aligned) and relocation tables (10 bytes each).
        for (idx, sec) in self.sections.iter().enumerate() {
            if !sec.is_bss && !sec.data.is_empty() {
                let pad = (4 - (out.len() & 3)) & 3;
                out.resize(out.len() + pad, 0);
                debug_assert_eq!(out.len(), sec_meta[idx].raw_data_offset as usize);
                out.extend_from_slice(&sec.data);
            }
            if !sec.relocations.is_empty() {
                debug_assert_eq!(out.len(), sec_meta[idx].reloc_offset as usize);
                if sec.relocations.len() >= COFF_NRELOC_OVFL_THRESHOLD {
                    let total_relocs = (sec.relocations.len() + 1) as u32;
                    out.extend_from_slice(&total_relocs.to_le_bytes());
                    out.extend_from_slice(&0u32.to_le_bytes());
                    out.extend_from_slice(&0u16.to_le_bytes());
                }
                for reloc in &sec.relocations {
                    let target_slot = sym_meta[reloc.symbol.0].index;
                    out.extend_from_slice(&reloc.offset.to_le_bytes());
                    out.extend_from_slice(&target_slot.to_le_bytes());
                    out.extend_from_slice(&reloc.typ.to_le_bytes());
                }
            }
        }

        // 4. Symbol table (`IMAGE_SYMBOL_EX` + 20-byte auxiliary records).
        debug_assert_eq!(out.len(), symtab_offset as usize);
        for (idx, sym) in self.symbols.iter().enumerate() {
            let meta = sym_meta[idx];

            if sym.weak {
                let &(_, def_name) = weak_default_meta
                    .get(&idx)
                    .expect("weak default meta populated");
                let def_sec_num: i32 = match sym.section {
                    BigSymSection::Section(sec_id) => (sec_id.0 as i32) + 1,
                    BigSymSection::Undefined | BigSymSection::Absolute => coff::IMAGE_SYM_ABSOLUTE,
                    BigSymSection::Common => {
                        return Err(ObjectError::EmitError(
                            "COFF BigObj weak external cannot have Common section".into(),
                        ));
                    }
                };
                write_image_symbol_ex(
                    &mut out,
                    def_name,
                    sym.value as u32,
                    def_sec_num,
                    coff::IMAGE_SYM_TYPE_NULL,
                    coff::IMAGE_SYM_CLASS_EXTERNAL,
                    0,
                );
            }

            let section_number: i32 = if sym.weak {
                coff::IMAGE_SYM_UNDEFINED
            } else {
                match sym.section {
                    BigSymSection::Undefined | BigSymSection::Common => coff::IMAGE_SYM_UNDEFINED,
                    BigSymSection::Absolute => coff::IMAGE_SYM_ABSOLUTE,
                    BigSymSection::Section(sec_id) => (sec_id.0 as i32) + 1,
                }
            };
            let typ: u16 = if sym.kind == BigSymKind::Text {
                coff::IMAGE_SYM_DTYPE_FUNCTION << coff::IMAGE_SYM_DTYPE_SHIFT
            } else {
                coff::IMAGE_SYM_TYPE_NULL
            };
            let storage_class: u8 = if sym.weak {
                coff::IMAGE_SYM_CLASS_WEAK_EXTERNAL
            } else {
                match sym.kind {
                    BigSymKind::Section => coff::IMAGE_SYM_CLASS_STATIC,
                    BigSymKind::Text | BigSymKind::Data | BigSymKind::Tls => match sym.section {
                        BigSymSection::Undefined | BigSymSection::Common => {
                            coff::IMAGE_SYM_CLASS_EXTERNAL
                        }
                        BigSymSection::Absolute | BigSymSection::Section(_) => match sym.scope {
                            SymbolScope::Compilation => coff::IMAGE_SYM_CLASS_STATIC,
                            SymbolScope::Linkage | SymbolScope::Dynamic => {
                                coff::IMAGE_SYM_CLASS_EXTERNAL
                            }
                            SymbolScope::Unknown => {
                                return Err(ObjectError::EmitError(format!(
                                    "BigObj symbol `{}` has unknown scope",
                                    String::from_utf8_lossy(&sym.name)
                                )));
                            }
                        },
                    },
                }
            };
            let value: u32 = if sym.weak {
                0
            } else if sym.section == BigSymSection::Common {
                sym.size as u32
            } else {
                sym.value as u32
            };

            write_image_symbol_ex(
                &mut out,
                meta.name,
                value,
                section_number,
                typ,
                storage_class,
                meta.aux_count,
            );

            if sym.weak {
                let &(def_slot, _) = weak_default_meta
                    .get(&idx)
                    .expect("weak default meta populated");
                out.extend_from_slice(&def_slot.to_le_bytes());
                out.extend_from_slice(&coff::IMAGE_WEAK_EXTERN_SEARCH_ALIAS.to_le_bytes());
                out.extend_from_slice(&[0u8; BIGOBJ_SYMBOL_SIZE - 8]);
            } else if sym.kind == BigSymKind::Section
                && let BigSymSection::Section(sec_id) = sym.section
            {
                let sec = &self.sections[sec_id.0];
                let sm = sec_meta[sec_id.0];
                let num_relocs: u16 = if sec.relocations.len() >= COFF_NRELOC_OVFL_THRESHOLD {
                    0xffff
                } else {
                    sec.relocations.len() as u16
                };
                let checksum = if sec.is_bss { 0 } else { jamcrc32(&sec.data) };
                let assoc_lo = (sm.associative_section & 0xffff) as u16;
                let assoc_hi = (sm.associative_section >> 16) as u16;

                out.extend_from_slice(&(sec.size as u32).to_le_bytes()); // 0..4: Length
                out.extend_from_slice(&num_relocs.to_le_bytes()); // 4..6: NumberOfRelocations
                out.extend_from_slice(&0u16.to_le_bytes()); // 6..8: NumberOfLinenumbers
                out.extend_from_slice(&checksum.to_le_bytes()); // 8..12: CheckSum
                out.extend_from_slice(&assoc_lo.to_le_bytes()); // 12..14: Number (low 16)
                out.push(sm.selection); // 14: Selection
                out.push(0); // 15: Reserved
                out.extend_from_slice(&assoc_hi.to_le_bytes()); // 16..18: HighNumber (high 16)
                out.extend_from_slice(&[0u8; 2]); // 18..20: BigObj 20-byte aux padding
            }
        }

        // 5. String table (4-byte total size including length field + NUL-terminated strings).
        out.extend_from_slice(&strtab_size.to_le_bytes());
        out.extend_from_slice(&strtab.data);
        debug_assert_eq!(out.len(), total_file_len);

        Ok(out)
    }
}

impl CoffBackend for BigObjWriter {
    type SecId = BigSecId;
    type SymId = BigSymId;

    fn add_section(&mut self, name: Vec<u8>, kind: ObjSectionKind) -> BigSecId {
        let id = BigSecId(self.sections.len());
        let (characteristics, is_bss) = default_bigobj_section_flags(kind);
        self.sections.push(BigSection {
            name,
            characteristics,
            is_bss,
            size: 0,
            align: 1,
            data: Vec::new(),
            relocations: Vec::new(),
            symbol: None,
        });
        id
    }

    fn standard_section(&mut self, section: StandardSection) -> BigSecId {
        if let Some(&id) = self.standard_sections.get(&section) {
            return id;
        }
        let (name, kind): (&'static [u8], ObjSectionKind) = match section {
            StandardSection::Text => (b".text", ObjSectionKind::Text),
            StandardSection::Data => (b".data", ObjSectionKind::Data),
            StandardSection::ReadOnlyData
            | StandardSection::ReadOnlyDataWithRel
            | StandardSection::ReadOnlyString => (b".rdata", ObjSectionKind::ReadOnlyData),
            StandardSection::UninitializedData => (b".bss", ObjSectionKind::UninitializedData),
            StandardSection::Tls => (b".tls$", ObjSectionKind::Tls),
            _ => (b".data", ObjSectionKind::Data),
        };
        let id = self.add_section(name.to_vec(), kind);
        self.standard_sections.insert(section, id);
        id
    }

    fn ensure_custom_data_flags(&mut self, sec: BigSecId) {
        let s = &mut self.sections[sec.0];
        if s.characteristics == 0 {
            s.characteristics = coff::IMAGE_SCN_CNT_INITIALIZED_DATA
                | coff::IMAGE_SCN_MEM_READ
                | coff::IMAGE_SCN_MEM_WRITE;
        }
    }

    fn set_section_characteristics(&mut self, sec: BigSecId, characteristics: u32) {
        self.sections[sec.0].characteristics = characteristics;
    }

    fn section_symbol(&mut self, sec: BigSecId) -> BigSymId {
        if let Some(sym) = self.sections[sec.0].symbol {
            return sym;
        }
        let name = self.sections[sec.0].name.clone();
        let sym = self.push_symbol(BigSymbol {
            name,
            value: 0,
            size: 0,
            kind: BigSymKind::Section,
            scope: SymbolScope::Compilation,
            weak: false,
            section: BigSymSection::Section(sec),
        });
        self.sections[sec.0].symbol = Some(sym);
        sym
    }

    fn append_section_data(&mut self, sec: BigSecId, data: &[u8], align: u64) -> u64 {
        let s = &mut self.sections[sec.0];
        debug_assert!(!s.is_bss);
        debug_assert!(align.is_power_of_two());
        if s.align < align {
            s.align = align;
        }
        let align_usize = align as usize;
        let mut offset = s.data.len();
        if offset & (align_usize - 1) != 0 {
            offset += align_usize - (offset & (align_usize - 1));
            s.data.resize(offset, 0);
        }
        s.data.extend_from_slice(data);
        s.size = s.data.len() as u64;
        offset as u64
    }

    fn add_symbol(&mut self, decl: &SymbolDecl, is_extern: bool, in_comdat: bool) -> BigSymId {
        let kind = match decl.kind {
            SymbolKind::Function => BigSymKind::Text,
            SymbolKind::Data => BigSymKind::Data,
            SymbolKind::Tls => BigSymKind::Tls,
        };
        let scope = if is_extern || decl.linkage != Linkage::Local {
            SymbolScope::Dynamic
        } else {
            SymbolScope::Compilation
        };
        let weak = if in_comdat {
            false
        } else {
            matches!(decl.linkage, Linkage::Weak | Linkage::ExternalWeak) || decl.weak_import
        };
        self.push_symbol(BigSymbol {
            name: decl.linker_name(ObjectFormat::Coff).into_bytes(),
            value: 0,
            size: 0,
            kind,
            scope,
            weak,
            section: BigSymSection::Undefined,
        })
    }

    fn add_absolute_static_symbol(&mut self, name: Vec<u8>, value: u32) -> BigSymId {
        self.push_symbol(BigSymbol {
            name,
            value: u64::from(value),
            size: 0,
            kind: BigSymKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: BigSymSection::Absolute,
        })
    }

    fn add_external_anchor(
        &mut self,
        name: Vec<u8>,
        kind: SymbolKind,
        sec: BigSecId,
        offset: u64,
        size: u64,
    ) -> BigSymId {
        let sym_kind = match kind {
            SymbolKind::Function => BigSymKind::Text,
            SymbolKind::Data => BigSymKind::Data,
            SymbolKind::Tls => BigSymKind::Tls,
        };
        self.push_symbol(BigSymbol {
            name,
            value: offset,
            size,
            kind: sym_kind,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: BigSymSection::Section(sec),
        })
    }

    fn add_common_symbol(&mut self, name: Vec<u8>, size: u64, _align: u64) -> BigSymId {
        self.push_symbol(BigSymbol {
            name,
            value: 0,
            size,
            kind: BigSymKind::Data,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: BigSymSection::Common,
        })
    }

    fn add_symbol_data(
        &mut self,
        sym: BigSymId,
        sec: BigSecId,
        data: &[u8],
        align: u64,
    ) -> u64 {
        let offset = self.append_section_data(sec, data, align);
        self.set_symbol_data(sym, sec, offset, data.len() as u64);
        offset
    }

    fn add_symbol_bss(&mut self, sym: BigSymId, sec: BigSecId, size: u64, align: u64) -> u64 {
        let s = &mut self.sections[sec.0];
        debug_assert!(s.is_bss);
        debug_assert!(align.is_power_of_two());
        if s.align < align {
            s.align = align;
        }
        let mut offset = s.size;
        if offset & (align - 1) != 0 {
            offset += align - (offset & (align - 1));
            s.size = offset;
        }
        s.size += size;
        self.set_symbol_data(sym, sec, offset, size);
        offset
    }

    fn set_symbol_data(&mut self, sym: BigSymId, sec: BigSecId, offset: u64, size: u64) {
        let s = &mut self.symbols[sym.0];
        s.value = offset;
        s.size = size;
        s.section = BigSymSection::Section(sec);
    }

    fn symbol_section_and_offset(&self, sym: BigSymId) -> Option<(BigSecId, u64, u64)> {
        let s = &self.symbols[sym.0];
        match s.section {
            BigSymSection::Section(sec_id) => Some((sec_id, s.value, s.size)),
            _ => None,
        }
    }

    fn section_data_mut(&mut self, sec: BigSecId) -> &mut [u8] {
        &mut self.sections[sec.0].data
    }

    fn coff_symbol_index(&self, sym: BigSymId) -> Option<u32> {
        self.sym_slots.get(sym.0).copied()
    }

    fn add_relocation(
        &mut self,
        sec: BigSecId,
        offset: u64,
        sym: BigSymId,
        typ: u16,
        addend: i64,
    ) -> Result<(), ObjectError> {
        let rel_off = u32::try_from(offset).map_err(|_| {
            ObjectError::EmitError(format!("BigObj relocation offset {offset} exceeds u32::MAX"))
        })?;
        let adjusted = addend
            .checked_add(coff_reloc_bias(self.arch, typ))
            .ok_or_else(|| ObjectError::EmitError("BigObj relocation addend overflow".into()))?;
        let section = &mut self.sections[sec.0];
        if adjusted != 0 {
            let byte_off = rel_off as usize;
            if self.arch == Arch::AArch64
                && let Some(arm64_res) =
                    crate::coff_arm64_unwind::try_encode_coff_arm64_reloc_addend_raw(
                        &mut section.data,
                        byte_off,
                        typ,
                        adjusted,
                    )
            {
                arm64_res?;
            } else {
                let bits = coff_reloc_size_bits(self.arch, typ)?;
                let data_len = section.data.len();
                match bits {
                    32 => {
                        let end = byte_off.checked_add(4).ok_or_else(|| {
                            ObjectError::EmitError("BigObj relocation 32-bit end overflow".into())
                        })?;
                        let slot = section.data.get_mut(byte_off..end).ok_or_else(|| {
                            ObjectError::EmitError(format!(
                                "BigObj 32-bit relocation addend at offset {byte_off} out of bounds (len {data_len})"
                            ))
                        })?;
                        let existing = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
                        slot.copy_from_slice(&existing.wrapping_add(adjusted as u32).to_le_bytes());
                    }
                    64 => {
                        let end = byte_off.checked_add(8).ok_or_else(|| {
                            ObjectError::EmitError("BigObj relocation 64-bit end overflow".into())
                        })?;
                        let slot = section.data.get_mut(byte_off..end).ok_or_else(|| {
                            ObjectError::EmitError(format!(
                                "BigObj 64-bit relocation addend at offset {byte_off} out of bounds (len {data_len})"
                            ))
                        })?;
                        let existing = u64::from_le_bytes([
                            slot[0], slot[1], slot[2], slot[3], slot[4], slot[5], slot[6], slot[7],
                        ]);
                        slot.copy_from_slice(&existing.wrapping_add(adjusted as u64).to_le_bytes());
                    }
                    _ => {
                        return Err(ObjectError::EmitError(format!(
                            "BigObj unsupported implicit addend width {bits} for relocation type 0x{typ:x}"
                        )));
                    }
                }
            }
        }
        section.relocations.push(BigReloc {
            offset: rel_off,
            symbol: sym,
            typ,
        });
        Ok(())
    }

    fn add_comdat(&mut self, kind: ComdatKind, leader: BigSymId, sections: Vec<BigSecId>) {
        self.comdats.push(BigComdat {
            kind,
            leader,
            sections,
        });
    }
}

#[derive(Default)]
struct BigStringTable {
    data: Vec<u8>,
    map: FxHashMap<Vec<u8>, u32>,
}

impl BigStringTable {
    fn add(&mut self, s: &[u8]) -> Result<u32, ObjectError> {
        if let Some(&off) = self.map.get(s) {
            return Ok(off);
        }
        let raw_off = 4usize
            .checked_add(self.data.len())
            .ok_or_else(|| ObjectError::EmitError("COFF BigObj string table offset overflow".into()))?;
        let off = u32::try_from(raw_off).map_err(|_| {
            ObjectError::EmitError("COFF BigObj string table offset exceeds u32::MAX".into())
        })?;
        let new_total = raw_off
            .checked_add(s.len())
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| ObjectError::EmitError("COFF BigObj string table size overflow".into()))?;
        if u32::try_from(new_total).is_err() {
            return Err(ObjectError::EmitError(
                "COFF BigObj string table size exceeds u32::MAX".into(),
            ));
        }
        self.data.extend_from_slice(s);
        self.data.push(0);
        self.map.insert(s.to_vec(), off);
        Ok(off)
    }

    fn total_len_u32(&self) -> Result<u32, ObjectError> {
        let total = 4usize
            .checked_add(self.data.len())
            .ok_or_else(|| ObjectError::EmitError("COFF BigObj string table size overflow".into()))?;
        u32::try_from(total).map_err(|_| {
            ObjectError::EmitError("COFF BigObj string table size exceeds u32::MAX".into())
        })
    }
}

fn default_bigobj_section_flags(kind: ObjSectionKind) -> (u32, bool) {
    match kind {
        ObjSectionKind::Text => (
            coff::IMAGE_SCN_CNT_CODE | coff::IMAGE_SCN_MEM_EXECUTE | coff::IMAGE_SCN_MEM_READ,
            false,
        ),
        ObjSectionKind::Data | ObjSectionKind::Tls => (
            coff::IMAGE_SCN_CNT_INITIALIZED_DATA
                | coff::IMAGE_SCN_MEM_READ
                | coff::IMAGE_SCN_MEM_WRITE,
            false,
        ),
        ObjSectionKind::UninitializedData => (
            coff::IMAGE_SCN_CNT_UNINITIALIZED_DATA
                | coff::IMAGE_SCN_MEM_READ
                | coff::IMAGE_SCN_MEM_WRITE,
            true,
        ),
        ObjSectionKind::ReadOnlyData
        | ObjSectionKind::ReadOnlyDataWithRel
        | ObjSectionKind::ReadOnlyString => (
            coff::IMAGE_SCN_CNT_INITIALIZED_DATA | coff::IMAGE_SCN_MEM_READ,
            false,
        ),
        ObjSectionKind::Debug
        | ObjSectionKind::DebugString
        | ObjSectionKind::Other
        | ObjSectionKind::OtherString => (
            coff::IMAGE_SCN_CNT_INITIALIZED_DATA
                | coff::IMAGE_SCN_MEM_READ
                | coff::IMAGE_SCN_MEM_DISCARDABLE,
            false,
        ),
        ObjSectionKind::Linker => (coff::IMAGE_SCN_LNK_INFO | coff::IMAGE_SCN_LNK_REMOVE, false),
        _ => (0, false),
    }
}

fn comdat_kind_to_coff(kind: ComdatKind) -> Result<u8, ObjectError> {
    match kind {
        ComdatKind::NoDuplicates => Ok(coff::IMAGE_COMDAT_SELECT_NODUPLICATES),
        ComdatKind::Any => Ok(coff::IMAGE_COMDAT_SELECT_ANY),
        ComdatKind::SameSize => Ok(coff::IMAGE_COMDAT_SELECT_SAME_SIZE),
        ComdatKind::ExactMatch => Ok(coff::IMAGE_COMDAT_SELECT_EXACT_MATCH),
        ComdatKind::Largest => Ok(coff::IMAGE_COMDAT_SELECT_LARGEST),
        ComdatKind::Newest => Ok(coff::IMAGE_COMDAT_SELECT_NEWEST),
        _ => Err(ObjectError::EmitError(format!(
            "unsupported COFF BigObj COMDAT kind {kind:?}"
        ))),
    }
}

fn coff_align_flag(align: u64) -> Result<u32, ObjectError> {
    match align {
        1 => Ok(coff::IMAGE_SCN_ALIGN_1BYTES),
        2 => Ok(coff::IMAGE_SCN_ALIGN_2BYTES),
        4 => Ok(coff::IMAGE_SCN_ALIGN_4BYTES),
        8 => Ok(coff::IMAGE_SCN_ALIGN_8BYTES),
        16 => Ok(coff::IMAGE_SCN_ALIGN_16BYTES),
        32 => Ok(coff::IMAGE_SCN_ALIGN_32BYTES),
        64 => Ok(coff::IMAGE_SCN_ALIGN_64BYTES),
        128 => Ok(coff::IMAGE_SCN_ALIGN_128BYTES),
        256 => Ok(coff::IMAGE_SCN_ALIGN_256BYTES),
        512 => Ok(coff::IMAGE_SCN_ALIGN_512BYTES),
        1024 => Ok(coff::IMAGE_SCN_ALIGN_1024BYTES),
        2048 => Ok(coff::IMAGE_SCN_ALIGN_2048BYTES),
        4096 => Ok(coff::IMAGE_SCN_ALIGN_4096BYTES),
        8192 => Ok(coff::IMAGE_SCN_ALIGN_8192BYTES),
        _ => Err(ObjectError::EmitError(format!(
            "unsupported COFF BigObj section alignment {align}"
        ))),
    }
}

fn coff_reloc_bias(arch: Arch, typ: u16) -> i64 {
    match arch {
        Arch::X86_64 => match typ {
            coff::IMAGE_REL_AMD64_REL32 => 4,
            coff::IMAGE_REL_AMD64_REL32_1 => 5,
            coff::IMAGE_REL_AMD64_REL32_2 => 6,
            coff::IMAGE_REL_AMD64_REL32_3 => 7,
            coff::IMAGE_REL_AMD64_REL32_4 => 8,
            coff::IMAGE_REL_AMD64_REL32_5 => 9,
            _ => 0,
        },
        Arch::AArch64 => {
            if typ == coff::IMAGE_REL_ARM64_REL32 {
                4
            } else {
                0
            }
        }
        Arch::Wasm32 => 0,
    }
}

fn coff_reloc_size_bits(arch: Arch, typ: u16) -> Result<u8, ObjectError> {
    let bits = match arch {
        Arch::X86_64 => match typ {
            coff::IMAGE_REL_AMD64_SECTION => Some(16),
            coff::IMAGE_REL_AMD64_ADDR32
            | coff::IMAGE_REL_AMD64_ADDR32NB
            | coff::IMAGE_REL_AMD64_REL32
            | coff::IMAGE_REL_AMD64_REL32_1
            | coff::IMAGE_REL_AMD64_REL32_2
            | coff::IMAGE_REL_AMD64_REL32_3
            | coff::IMAGE_REL_AMD64_REL32_4
            | coff::IMAGE_REL_AMD64_REL32_5
            | coff::IMAGE_REL_AMD64_SECREL
            | coff::IMAGE_REL_AMD64_TOKEN => Some(32),
            coff::IMAGE_REL_AMD64_ADDR64 => Some(64),
            _ => None,
        },
        Arch::AArch64 => match typ {
            coff::IMAGE_REL_ARM64_SECTION => Some(16),
            coff::IMAGE_REL_ARM64_ADDR32
            | coff::IMAGE_REL_ARM64_ADDR32NB
            | coff::IMAGE_REL_ARM64_SECREL
            | coff::IMAGE_REL_ARM64_TOKEN
            | coff::IMAGE_REL_ARM64_REL32 => Some(32),
            coff::IMAGE_REL_ARM64_ADDR64 => Some(64),
            _ => None,
        },
        Arch::Wasm32 => None,
    };
    bits.ok_or_else(|| {
        ObjectError::EmitError(format!(
            "unsupported COFF BigObj implicit addend for relocation type 0x{typ:x} on {arch}"
        ))
    })
}

fn encode_section_name(name: &[u8], strtab: &mut BigStringTable) -> Result<[u8; 8], ObjectError> {
    if name.len() <= 8 && !name.starts_with(b"/") {
        let mut out = [0u8; 8];
        out[..name.len()].copy_from_slice(name);
        return Ok(out);
    }
    let off = strtab.add(name)?;
    Ok(encode_section_name_offset(off))
}

fn encode_section_name_offset(mut off: u32) -> [u8; 8] {
    let mut out = [0u8; 8];
    if off <= 9_999_999 {
        out[0] = b'/';
        let mut digits = [0u8; 7];
        let mut len = 0usize;
        if off == 0 {
            digits[6] = b'0';
            len = 1;
        } else {
            while off != 0 {
                digits[6 - len] = b'0' + (off % 10) as u8;
                off /= 10;
                len += 1;
            }
        }
        out[1..1 + len].copy_from_slice(&digits[7 - len..]);
    } else {
        out[0] = b'/';
        out[1] = b'/';
        for i in 0..6 {
            let digit = (off % 64) as u8;
            off /= 64;
            out[7 - i] = match digit {
                0..=25 => b'A' + digit,
                26..=51 => b'a' + (digit - 26),
                52..=61 => b'0' + (digit - 52),
                62 => b'+',
                63 => b'/',
                _ => unreachable!(),
            };
        }
    }
    out
}

fn encode_symbol_name(name: &[u8], strtab: &mut BigStringTable) -> Result<[u8; 8], ObjectError> {
    if name.len() <= 8 {
        let mut out = [0u8; 8];
        out[..name.len()].copy_from_slice(name);
        return Ok(out);
    }
    let off = strtab.add(name)?;
    let mut out = [0u8; 8];
    out[4..8].copy_from_slice(&off.to_le_bytes());
    Ok(out)
}

fn write_image_symbol_ex(
    out: &mut Vec<u8>,
    name: [u8; 8],
    value: u32,
    section_number: i32,
    typ: u16,
    storage_class: u8,
    number_of_aux_symbols: u8,
) {
    out.extend_from_slice(&name); // 0..8
    out.extend_from_slice(&value.to_le_bytes()); // 8..12
    out.extend_from_slice(&section_number.to_le_bytes()); // 12..16
    out.extend_from_slice(&typ.to_le_bytes()); // 16..18
    out.push(storage_class); // 18
    out.push(number_of_aux_symbols); // 19
}

fn align_up_4(val: usize) -> Result<usize, ObjectError> {
    val.checked_add(3)
        .map(|v| v & !3)
        .ok_or_else(|| ObjectError::EmitError("COFF BigObj 4-byte alignment overflow".into()))
}

/// Compile-time IEEE 802.3 CRC-32 lookup table (reflected polynomial `0xEDB8_8320`).
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (c & 1) != 0 {
                c = (c >> 1) ^ 0xedb8_8320;
            } else {
                c >>= 1;
            }
            bit += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

/// Computes the PE/COFF COMDAT JamCRC32 checksum (matching LLVM `JamCRC(0)` and `object`).
fn jamcrc32(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &b in data {
        crc = CRC32_TABLE[((crc as u8) ^ b) as usize] ^ (crc >> 8);
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::*;
    use object::{File, Object as _, ObjectSection as _, ObjectSymbol as _};

    #[test]
    fn jamcrc32_matches_coff_vectors() {
        assert_eq!(jamcrc32(b""), 0);
        assert_eq!(jamcrc32(b"\x01"), 0x7707_3096);
        assert_eq!(jamcrc32(b"\x00\x00\x00\x00"), 0);
        assert_eq!(jamcrc32(b"hello"), jamcrc32(b"hello"));
        assert_ne!(jamcrc32(b"hello"), jamcrc32(b"world"));
    }

    #[test]
    fn encode_section_name_offset_supports_decimal_and_base64() {
        assert_eq!(encode_section_name_offset(4), *b"/4\0\0\0\0\0\0");
        assert_eq!(encode_section_name_offset(9_999_999), *b"/9999999");
        assert_eq!(encode_section_name_offset(0xffff_ffff), *b"//D/////");
    }

    #[test]
    fn bigobj_writer_roundtrips_forced_small_object_with_weak_common_and_comdat() {
        let mut w = BigObjWriter::new(Arch::X86_64).unwrap();
        let text = w.add_section(b".text$long_subsection_name".to_vec(), ObjSectionKind::Text);
        w.section_symbol(text);
        let fn_decl = SymbolDecl {
            id: crate::model::ObjSymbolId(1),
            name: "very_long_exported_bigobj_function".to_owned(),
            linkage: Linkage::Global,
            visibility: crate::model::Visibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        };
        let fn_sym = w.add_symbol(&fn_decl, false, true);
        w.add_symbol_data(fn_sym, text, &[0xe8, 0, 0, 0, 0, 0xc3], 16);

        let ext_weak = SymbolDecl {
            id: crate::model::ObjSymbolId(2),
            name: "maybe_missing_weak_sym".to_owned(),
            linkage: Linkage::ExternalWeak,
            visibility: crate::model::Visibility::Default,
            kind: SymbolKind::Function,
            weak_import: true,
            verbatim_name: false,
        };
        let weak_sym = w.add_symbol(&ext_weak, true, false);
        let common_sym = w.add_common_symbol(b"big_common_buf".to_vec(), 64, 8);
        w.add_relocation(text, 1, weak_sym, coff::IMAGE_REL_AMD64_REL32, -4)
            .unwrap();
        w.add_comdat(ComdatKind::NoDuplicates, fn_sym, vec![text]);

        let bytes = w.write().unwrap();
        assert_eq!(&bytes[0..4], &[0x00, 0x00, 0xff, 0xff]);
        assert_eq!(&bytes[12..28], &coff::ANON_OBJECT_HEADER_BIGOBJ_CLASS_ID.0);

        let parsed = File::parse(bytes.as_slice()).expect("parse BigObj");
        assert!(matches!(parsed, File::CoffBig(_)));
        assert_eq!(parsed.sections().count(), 1);
        let sec = parsed.section_by_name(".text$long_subsection_name").unwrap();
        assert_eq!(sec.relocations().count(), 1);
        let sym = parsed
            .symbols()
            .find(|s| s.name().ok() == Some("very_long_exported_bigobj_function"))
            .unwrap();
        assert!(sym.is_definition());
        let weak = parsed
            .symbols()
            .find(|s| s.name().ok() == Some("maybe_missing_weak_sym"))
            .unwrap();
        assert!(weak.is_weak());
        let comm = parsed
            .symbols()
            .find(|s| s.name().ok() == Some("big_common_buf"))
            .unwrap();
        assert!(comm.is_common());
        assert_eq!(comm.size(), 64);
        let _ = common_sym;
    }

    #[test]
    fn bigobj_tls_flags_unique_weak_defaults_and_wrapping_implicit_addends() {
        // 1. ObjSectionKind::Tls gets INITIALIZED_DATA | READ | WRITE (never UNINITIALIZED_DATA).
        let mut w1 = BigObjWriter::new(Arch::X86_64).unwrap();
        let tls = w1.add_section(b".tls$".to_vec(), ObjSectionKind::Tls);
        let local_fn = SymbolDecl {
            id: crate::model::ObjSymbolId(1),
            name: "local_only_a".to_owned(),
            linkage: Linkage::Local,
            visibility: crate::model::Visibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        };
        let text = w1.add_section(b".text".to_vec(), ObjSectionKind::Text);
        let lsym = w1.add_symbol(&local_fn, false, false);
        w1.add_symbol_data(lsym, text, &[0x04, 0, 0, 0, 0x10, 0, 0, 0, 0, 0, 0, 0], 4);
        let tls_decl = SymbolDecl {
            id: crate::model::ObjSymbolId(2),
            name: "tls_var".to_owned(),
            linkage: Linkage::Local,
            visibility: crate::model::Visibility::Default,
            kind: SymbolKind::Tls,
            weak_import: false,
            verbatim_name: false,
        };
        let tsym = w1.add_symbol(&tls_decl, false, false);
        w1.add_symbol_data(tsym, tls, &[0xaa, 0xbb, 0xcc, 0xdd], 4);
        let ext_weak = SymbolDecl {
            id: crate::model::ObjSymbolId(3),
            name: "weak_hook".to_owned(),
            linkage: Linkage::ExternalWeak,
            visibility: crate::model::Visibility::Default,
            kind: SymbolKind::Function,
            weak_import: true,
            verbatim_name: false,
        };
        let wsym = w1.add_symbol(&ext_weak, true, false);
        w1.add_absolute_static_symbol(b"@feat.00".to_vec(), 0);
        // Existing bytes at 0..4 are 4u32; adding ADDR32 +8 must produce 12u32 (not clobber to 8!).
        w1.add_relocation(text, 0, wsym, coff::IMAGE_REL_AMD64_ADDR32, 8)
            .unwrap();
        // Existing bytes at 4..12 are 16u64; adding ADDR64 +24 must produce 40u64.
        w1.add_relocation(text, 4, wsym, coff::IMAGE_REL_AMD64_ADDR64, 24)
            .unwrap();

        let bytes1 = w1.write().unwrap();
        let parsed1 = File::parse(bytes1.as_slice()).expect("parse BigObj 1");
        let tls_sec = parsed1.section_by_name(".tls$").expect("missing .tls$");
        let object::SectionFlags::Coff { characteristics } = tls_sec.flags() else {
            panic!("expected COFF section flags");
        };
        assert_ne!(characteristics & coff::IMAGE_SCN_CNT_INITIALIZED_DATA, 0);
        assert_eq!(characteristics & coff::IMAGE_SCN_CNT_UNINITIALIZED_DATA, 0);
        assert_ne!(characteristics & coff::IMAGE_SCN_MEM_READ, 0);
        assert_ne!(characteristics & coff::IMAGE_SCN_MEM_WRITE, 0);

        let text_data = parsed1.section_by_name(".text").unwrap().data().unwrap();
        assert_eq!(u32::from_le_bytes(text_data[0..4].try_into().unwrap()), 12);
        assert_eq!(u64::from_le_bytes(text_data[4..12].try_into().unwrap()), 40);

        // Verify @feat.00 is present as absolute static symbol with value 0.
        let feat = parsed1
            .symbols()
            .find(|s| s.name().ok() == Some("@feat.00"))
            .expect("missing @feat.00");
        assert_eq!(feat.address(), 0);

        // 2. Second distinct module with NO defined external symbols must derive a distinct
        //    `.weak.weak_hook.wz<16hex>` default name so two objects never collide at link time.
        let mut w2 = BigObjWriter::new(Arch::X86_64).unwrap();
        let text2 = w2.add_section(b".text".to_vec(), ObjSectionKind::Text);
        let local_fn2 = SymbolDecl {
            name: "local_only_b".to_owned(),
            ..local_fn
        };
        let lsym2 = w2.add_symbol(&local_fn2, false, false);
        w2.add_symbol_data(lsym2, text2, &[0xc3], 1);
        let _wsym2 = w2.add_symbol(&ext_weak, true, false);
        let bytes2 = w2.write().unwrap();
        let parsed2 = File::parse(bytes2.as_slice()).expect("parse BigObj 2");

        let weak_def1 = parsed1
            .symbols()
            .filter_map(|s| s.name().ok().map(str::to_owned))
            .find(|n| n.starts_with(".weak.weak_hook."))
            .expect("missing hashed weak default in BigObj 1");
        let weak_def2 = parsed2
            .symbols()
            .filter_map(|s| s.name().ok().map(str::to_owned))
            .find(|n| n.starts_with(".weak.weak_hook."))
            .expect("missing hashed weak default in BigObj 2");
        assert_ne!(
            weak_def1, weak_def2,
            "two distinct weak-only BigObj modules must not share the same .weak default name"
        );
    }
}
