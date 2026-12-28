//! Extended Linux ELF64 x86-64 delta patcher helpers:
//! - `WZELFSY1` sorted-hash symbol index builder and O(K log N) sidecar / `.wz.symidx` reader
//! - PIE (`ET_DYN`) `PT_DYNAMIC` `DT_RELA` / `DT_RELASZ` / `DT_RELACOUNT` updates with
//!   `R_X86_64_RELATIVE` entries (preserving glibc `ld.so`'s contiguous leading `RELATIVE` invariant)
//! - Base ELF `PT_TLS` / `STT_TLS` / `.rela.dyn` TLS metadata parser and x86-64 TLS relocation
//!   resolver (`TPOFF32`, `GOTTPOFF`, `TLSGD`, `TLSLD`, `DTPOFF32`)

use std::fs;
use std::path::{Path, PathBuf};

use object::elf;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::arm64_macho::fnv1a_64;
use crate::x86_64_elf::{
    ELF_SYM_FLAG_ALIASED_TEXT, ELF_SYM_FLAG_IN_TEXT, ELF_SYMIDX_ENTRY_LEN, ELF_SYMIDX_HEADER_LEN,
    ELF_SYMIDX_MAGIC, ELF64_RELA_SIZE, ELF64_SYM_SIZE, Elf64Info, ElfPhdr, ElfShdr, ElfTextSlot,
    WZ_SYMIDX_SECTION, align_up_u64, cstr_at, read_le_u16, read_le_u32, read_le_u64, write_le_u64,
};

const PT_DYNAMIC: u32 = 2;
const PT_TLS: u32 = 7;
const DT_NULL: u64 = 0;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_RELAENT: u64 = 9;
const DT_RELACOUNT: u64 = 0x6fff_fff9;
const R_X86_64_RELATIVE: u32 = 8;
const R_X86_64_DTPMOD64: u32 = 16;
const R_X86_64_DTPOFF64: u32 = 17;
const R_X86_64_TPOFF64: u32 = 18;

pub(crate) type ElfGotPltMaps = (FxHashMap<String, u64>, FxHashMap<String, u64>);

/// Parse GOT slots (`.rela.dyn` / `.rela.plt`) and verified PLT stubs
/// (`.plt` / `.plt.sec`) from an ELF64 executable/PIE.
pub(crate) fn parse_elf_got_and_plt(
    buf: &[u8],
    e_machine: u16,
    shdrs: &[ElfShdr],
) -> Result<ElfGotPltMaps, String> {
    let mut got_addrs: FxHashMap<String, u64> = FxHashMap::default();
    let mut plt_addrs: FxHashMap<String, u64> = FxHashMap::default();
    let mut jump_slots: Vec<(String, u64)> = Vec::new();

    for sh in shdrs {
        if sh.sh_type != elf::SHT_RELA {
            continue;
        }
        let sym_shndx = sh.sh_link as usize;
        if sym_shndx >= shdrs.len() {
            continue;
        }
        let sym_sh = &shdrs[sym_shndx];
        if sym_sh.sh_type != elf::SHT_DYNSYM && sym_sh.sh_type != elf::SHT_SYMTAB {
            continue;
        }
        let str_shndx = sym_sh.sh_link as usize;
        if str_shndx >= shdrs.len() {
            continue;
        }
        let str_sh = &shdrs[str_shndx];
        let str_off = str_sh.sh_offset as usize;
        let str_sz = str_sh.sh_size as usize;
        let sym_off = sym_sh.sh_offset as usize;
        let sym_sz = sym_sh.sh_size as usize;
        let sym_entsize = if sym_sh.sh_entsize == 0 {
            ELF64_SYM_SIZE
        } else {
            sym_sh.sh_entsize as usize
        };
        let rela_off = sh.sh_offset as usize;
        let rela_sz = sh.sh_size as usize;
        let rela_entsize = if sh.sh_entsize == 0 {
            ELF64_RELA_SIZE
        } else {
            sh.sh_entsize as usize
        };
        if str_off.saturating_add(str_sz) > buf.len()
            || sym_off.saturating_add(sym_sz) > buf.len()
            || rela_off.saturating_add(rela_sz) > buf.len()
            || sym_entsize < ELF64_SYM_SIZE
            || rela_entsize < ELF64_RELA_SIZE
        {
            continue;
        }
        let str_slice = &buf[str_off..str_off + str_sz];
        let sym_count = sym_sz / sym_entsize;
        let rela_count = rela_sz / rela_entsize;
        for i in 0..rela_count {
            let ro = rela_off + i * rela_entsize;
            let r_offset = read_le_u64(buf, ro)?;
            let r_info = read_le_u64(buf, ro + 8)?;
            let r_type = (r_info & 0xFFFF_FFFF) as u32;
            let r_sym = (r_info >> 32) as usize;
            if r_sym == 0 || r_sym >= sym_count {
                continue;
            }
            let so = sym_off + r_sym * sym_entsize;
            let st_name = read_le_u32(buf, so)? as usize;
            if st_name >= str_slice.len() {
                continue;
            }
            let name = cstr_at(str_slice, st_name);
            if name.is_empty() {
                continue;
            }
            if e_machine == elf::EM_X86_64 {
                if r_type == elf::R_X86_64_GLOB_DAT || r_type == elf::R_X86_64_JUMP_SLOT {
                    got_addrs.entry(name.to_string()).or_insert(r_offset);
                }
                if r_type == elf::R_X86_64_JUMP_SLOT {
                    jump_slots.push((name.to_string(), r_offset));
                }
            } else if e_machine == elf::EM_AARCH64
                && (r_type == elf::R_AARCH64_GLOB_DAT || r_type == elf::R_AARCH64_JUMP_SLOT)
            {
                got_addrs.entry(name.to_string()).or_insert(r_offset);
            }
        }
    }

    if e_machine == elf::EM_X86_64 && !jump_slots.is_empty() {
        let got_to_name: FxHashMap<u64, &str> = jump_slots
            .iter()
            .map(|(name, got)| (*got, name.as_str()))
            .collect();
        for plt_name in [".plt.sec", ".plt"] {
            if let Some(plt_sh) = shdrs.iter().find(|s| s.name == plt_name) {
                let off = plt_sh.sh_offset as usize;
                let sz = plt_sh.sh_size as usize;
                if off.saturating_add(sz) > buf.len() {
                    continue;
                }
                let slice = &buf[off..off + sz];
                let mut cur = 0usize;
                while cur + 6 <= slice.len() {
                    let stub_vaddr = plt_sh.sh_addr + cur as u64;
                    let jmp_pos = if cur + 10 <= slice.len()
                        && slice[cur..cur + 4] == [0xF3, 0x0F, 0x1E, 0xFA]
                        && slice[cur + 4] == 0xFF
                        && slice[cur + 5] == 0x25
                    {
                        Some(cur + 4)
                    } else if slice[cur] == 0xFF && slice[cur + 1] == 0x25 {
                        Some(cur)
                    } else {
                        None
                    };
                    if let Some(jp) = jmp_pos {
                        let disp =
                            i32::from_le_bytes(slice[jp + 2..jp + 6].try_into().unwrap()) as i64;
                        let next_rip = plt_sh.sh_addr + (jp + 6) as u64;
                        if let Ok(target_got) = u64::try_from((next_rip as i128) + (disp as i128))
                            && let Some(&sym_name) = got_to_name.get(&target_got)
                        {
                            plt_addrs.entry(sym_name.to_string()).or_insert(stub_vaddr);
                        }
                    }
                    cur += 16;
                }
            }
        }
    }

    Ok((got_addrs, plt_addrs))
}

// ---------------------------------------------------------------------------
// `WZELFSY1` Compact Sorted-Hash Symbol Index Builder & O(K log N) Reader
// ---------------------------------------------------------------------------

/// Build a `WZELFSY1` sorted-by-hash binary symbol index from parsed `Elf64Info`.
pub(crate) fn build_elf_symbol_index(info: &Elf64Info) -> Result<Vec<u8>, String> {
    struct RawEntry {
        hash: u64,
        str_off: u32,
        str_len: u16,
        flags: u16,
        vaddr: u64,
        st_size: u32,
        slot_size: u32,
    }

    let mut strtab: Vec<u8> = Vec::with_capacity(info.sym_addrs.len() * 32);
    let mut entries: Vec<RawEntry> = Vec::with_capacity(info.sym_addrs.len());

    let mut sorted_names: Vec<&String> = info.sym_addrs.keys().collect();
    sorted_names.sort_unstable();

    for name in sorted_names {
        let &(vaddr, st_size) = &info.sym_addrs[name];
        let nb = name.as_bytes();
        let Ok(str_len) = u16::try_from(nb.len()) else {
            continue;
        };
        let Ok(str_off) = u32::try_from(strtab.len()) else {
            break;
        };
        strtab.extend_from_slice(nb);
        let mut flags = 0u16;
        let slot_size = if let Some(slot) = info.text_slots.get(name) {
            flags |= ELF_SYM_FLAG_IN_TEXT;
            if slot.aliased {
                flags |= ELF_SYM_FLAG_ALIASED_TEXT;
            }
            slot.slot_size.min(u32::MAX as usize) as u32
        } else {
            0
        };
        entries.push(RawEntry {
            hash: fnv1a_64(nb),
            str_off,
            str_len,
            flags,
            vaddr,
            st_size: st_size.min(u32::MAX as u64) as u32,
            slot_size,
        });
    }

    entries.sort_unstable_by_key(|e| e.hash);
    let count = u32::try_from(entries.len())
        .map_err(|_| "ELF symbol index exceeds u32 count".to_string())?;
    let strtab_off = (ELF_SYMIDX_HEADER_LEN + entries.len() * ELF_SYMIDX_ENTRY_LEN) as u64;
    let text_vaddr = info.text_section().sh_addr;

    let mut out = Vec::with_capacity(strtab_off as usize + strtab.len());
    out.extend_from_slice(ELF_SYMIDX_MAGIC);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&text_vaddr.to_le_bytes());
    out.extend_from_slice(&strtab_off.to_le_bytes());
    for e in &entries {
        out.extend_from_slice(&e.hash.to_le_bytes());
        out.extend_from_slice(&e.str_off.to_le_bytes());
        out.extend_from_slice(&e.str_len.to_le_bytes());
        out.extend_from_slice(&e.flags.to_le_bytes());
        out.extend_from_slice(&e.vaddr.to_le_bytes());
        out.extend_from_slice(&e.st_size.to_le_bytes());
        out.extend_from_slice(&e.slot_size.to_le_bytes());
    }
    out.extend_from_slice(&strtab);
    Ok(out)
}

/// Decoded record from a `WZELFSY1` symbol index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ElfSymIdxEntry {
    pub(crate) vaddr: u64,
    pub(crate) st_size: u32,
    pub(crate) slot_size: u32,
    pub(crate) flags: u16,
}

impl ElfSymIdxEntry {
    pub(crate) fn in_text(self) -> bool {
        (self.flags & ELF_SYM_FLAG_IN_TEXT) != 0
    }

    pub(crate) fn aliased_text(self) -> bool {
        (self.flags & ELF_SYM_FLAG_ALIASED_TEXT) != 0
    }
}

/// O(log N) binary-search reader for `WZELFSY1` sidecar files or embedded
/// `.wz.symidx` sections.
#[derive(Debug, Clone)]
pub(crate) struct ElfSymIdx {
    bytes: Vec<u8>,
    count: usize,
    strtab_off: usize,
}

impl ElfSymIdx {
    pub(crate) fn parse(bytes: Vec<u8>, expected_text_vaddr: Option<u64>) -> Option<Self> {
        if bytes.len() < ELF_SYMIDX_HEADER_LEN || &bytes[0..8] != ELF_SYMIDX_MAGIC {
            return None;
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
        let count = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
        let text_vaddr = u64::from_le_bytes(bytes[16..24].try_into().ok()?);
        let strtab_off_u64 = u64::from_le_bytes(bytes[24..32].try_into().ok()?);
        if version != 1 {
            return None;
        }
        if expected_text_vaddr.is_some_and(|expected| expected != text_vaddr) {
            return None;
        }
        let expected_strtab = (ELF_SYMIDX_HEADER_LEN as u64)
            .checked_add((count as u64).checked_mul(ELF_SYMIDX_ENTRY_LEN as u64)?)?;
        if strtab_off_u64 != expected_strtab || (strtab_off_u64 as usize) > bytes.len() {
            return None;
        }
        Some(Self {
            bytes,
            count,
            strtab_off: strtab_off_u64 as usize,
        })
    }

    pub(crate) fn open(path: &Path, expected_text_vaddr: Option<u64>) -> Option<Self> {
        let bytes = fs::read(path).ok()?;
        Self::parse(bytes, expected_text_vaddr)
    }

    fn entry_hash(&self, idx: usize) -> u64 {
        let off = ELF_SYMIDX_HEADER_LEN + idx * ELF_SYMIDX_ENTRY_LEN;
        u64::from_le_bytes(self.bytes[off..off + 8].try_into().unwrap())
    }

    pub(crate) fn lookup(&self, name: &[u8]) -> Option<ElfSymIdxEntry> {
        if self.count == 0 || name.is_empty() {
            return None;
        }
        let target_h = fnv1a_64(name);
        let mut lo = 0usize;
        let mut hi = self.count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.entry_hash(mid) < target_h {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let mut i = lo;
        while i < self.count && self.entry_hash(i) == target_h {
            let off = ELF_SYMIDX_HEADER_LEN + i * ELF_SYMIDX_ENTRY_LEN;
            let s_off = u32::from_le_bytes(self.bytes[off + 8..off + 12].try_into().unwrap())
                as usize;
            let s_len = u16::from_le_bytes(self.bytes[off + 12..off + 14].try_into().unwrap())
                as usize;
            if s_len == name.len()
                && let Some(abs_off) = self.strtab_off.checked_add(s_off)
                && let Some(abs_end) = abs_off.checked_add(s_len)
                && abs_end <= self.bytes.len()
                && &self.bytes[abs_off..abs_end] == name
            {
                let flags = u16::from_le_bytes(self.bytes[off + 14..off + 16].try_into().unwrap());
                let vaddr = u64::from_le_bytes(self.bytes[off + 16..off + 24].try_into().unwrap());
                let st_size =
                    u32::from_le_bytes(self.bytes[off + 24..off + 28].try_into().unwrap());
                let slot_size =
                    u32::from_le_bytes(self.bytes[off + 28..off + 32].try_into().unwrap());
                return Some(ElfSymIdxEntry {
                    vaddr,
                    st_size,
                    slot_size,
                    flags,
                });
            }
            i += 1;
        }
        None
    }

    /// Locate a validated `WZELFSY1` index from an explicit sidecar path,
    /// sibling `.prepared.symidx` / `<binary>.symidx` sidecar, or embedded
    /// `.wz.symidx` section inside `binary`.
    pub(crate) fn load_for_binary(
        binary_path: Option<&Path>,
        binary: &[u8],
        shdrs: &[ElfShdr],
        text_vaddr: u64,
        explicit_symidx: Option<&Path>,
    ) -> Option<Self> {
        let embedded_slice = shdrs.iter().find(|s| s.name == WZ_SYMIDX_SECTION).and_then(|s| {
            let off = s.sh_offset as usize;
            let sz = s.sh_size as usize;
            let end = off.checked_add(sz)?;
            binary.get(off..end)
        });
        let embedded_hdr = embedded_slice.and_then(|s| s.get(0..ELF_SYMIDX_HEADER_LEN));

        let try_sidecar = |path: &Path| -> Option<Self> {
            let idx = Self::open(path, Some(text_vaddr))?;
            // If an embedded `.wz.symidx` section also exists, guard against stale sidecars.
            if let Some(ehdr) = embedded_hdr
                && idx.bytes.get(0..ELF_SYMIDX_HEADER_LEN) != Some(ehdr)
            {
                return None;
            }
            Some(idx)
        };

        if let Some(p) = explicit_symidx
            && let Some(idx) = try_sidecar(p)
        {
            return Some(idx);
        }
        if let Some(bp) = binary_path {
            let prep_symidx = bp.with_extension("prepared.symidx");
            if let Some(idx) = try_sidecar(&prep_symidx) {
                return Some(idx);
            }
            let alt_symidx = PathBuf::from(format!("{}.symidx", bp.display()));
            if let Some(idx) = try_sidecar(&alt_symidx) {
                return Some(idx);
            }
        }
        embedded_slice.and_then(|s| Self::parse(s.to_vec(), Some(text_vaddr)))
    }
}

/// Parse an ELF64 binary using an O(K log N) `WZELFSY1` sidecar or embedded
/// `.wz.symidx` section when available, avoiding a full `.symtab` scan.
/// Seamlessly falls back to [`Elf64Info::parse`] when no valid `WZELFSY1` index
/// exists.
pub(crate) fn parse_elf64_with_symidx(
    buf: &[u8],
    require_x86_64: bool,
    binary_path: Option<&Path>,
    explicit_symidx: Option<&Path>,
    needed_names: Option<&FxHashSet<String>>,
) -> Result<(Elf64Info, Option<ElfSymIdx>), String> {
    let mut info = Elf64Info::parse_headers_and_plt_got(buf, require_x86_64)?;
    let text = info.text_section().clone();
    if let Some(symidx) = ElfSymIdx::load_for_binary(
        binary_path,
        buf,
        &info.shdrs,
        text.sh_addr,
        explicit_symidx,
    ) {
        if let Some(needed) = needed_names {
            let text_vaddr = text.sh_addr;
            let text_end = text.sh_addr.saturating_add(text.sh_size);
            let text_fileoff = text.sh_offset as usize;
            for name in needed {
                if let Some(entry) = symidx.lookup(name.as_bytes()) {
                    info.sym_addrs
                        .insert(name.clone(), (entry.vaddr, entry.st_size as u64));
                    if entry.in_text() && (text_vaddr..text_end).contains(&entry.vaddr) {
                        let fileoff = text_fileoff + (entry.vaddr - text_vaddr) as usize;
                        info.text_slots.insert(
                            name.clone(),
                            ElfTextSlot {
                                vaddr: entry.vaddr,
                                fileoff,
                                st_size: entry.st_size as u64,
                                slot_size: entry.slot_size as usize,
                                aliased: entry.aliased_text(),
                            },
                        );
                    }
                }
            }
        }
        return Ok((info, Some(symidx)));
    }
    let full = Elf64Info::parse(buf, require_x86_64)?;
    Ok((full, None))
}

// ---------------------------------------------------------------------------
// PIE (`ET_DYN`) `PT_DYNAMIC` `DT_RELA` / `R_X86_64_RELATIVE` Updater
// ---------------------------------------------------------------------------

fn vaddr_to_fileoff(phdrs: &[ElfPhdr], vaddr: u64, size: u64) -> Option<usize> {
    for p in phdrs {
        if p.p_type != elf::PT_LOAD {
            continue;
        }
        let seg_end = p.p_vaddr.checked_add(p.p_filesz)?;
        let req_end = vaddr.checked_add(size)?;
        if vaddr >= p.p_vaddr && req_end <= seg_end {
            let fileoff = p.p_offset.checked_add(vaddr - p.p_vaddr)?;
            return usize::try_from(fileoff).ok();
        }
    }
    None
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PieDynamicRela {
    pub(crate) dt_rela_val_off: usize,
    pub(crate) dt_relasz_val_off: usize,
    pub(crate) dt_relacount_val_off: Option<usize>,
    pub(crate) existing_rela_vaddr: u64,
    pub(crate) existing_rela_sz: u64,
}

/// Inspect a PIE (`ET_DYN`) binary's `PT_DYNAMIC` table to locate updatable
/// `DT_RELA`, `DT_RELASZ`, and optional `DT_RELACOUNT` entries.
pub(crate) fn inspect_pie_dynamic_rela(
    buf: &[u8],
    phdrs: &[ElfPhdr],
) -> Result<Option<PieDynamicRela>, String> {
    let Some(dyn_phdr) = phdrs.iter().find(|p| p.p_type == PT_DYNAMIC) else {
        return Ok(None);
    };
    let dyn_off = usize::try_from(dyn_phdr.p_offset)
        .map_err(|_| "PT_DYNAMIC offset overflows usize".to_string())?;
    let dyn_sz = usize::try_from(dyn_phdr.p_filesz)
        .map_err(|_| "PT_DYNAMIC filesz overflows usize".to_string())?;
    if dyn_off.checked_add(dyn_sz).is_none_or(|end| end > buf.len()) {
        return Err("PT_DYNAMIC exceeds ELF binary bounds".into());
    }

    let mut dt_rela_val_off: Option<usize> = None;
    let mut existing_rela_vaddr: u64 = 0;
    let mut dt_relasz_val_off: Option<usize> = None;
    let mut existing_rela_sz: u64 = 0;
    let mut dt_relacount_val_off: Option<usize> = None;

    let mut pos = 0usize;
    while pos + 16 <= dyn_sz {
        let entry_off = dyn_off + pos;
        let d_tag = read_le_u64(buf, entry_off)?;
        let d_val = read_le_u64(buf, entry_off + 8)?;
        if d_tag == DT_NULL {
            break;
        }
        match d_tag {
            DT_RELA => {
                dt_rela_val_off = Some(entry_off + 8);
                existing_rela_vaddr = d_val;
            }
            DT_RELASZ => {
                dt_relasz_val_off = Some(entry_off + 8);
                existing_rela_sz = d_val;
            }
            DT_RELAENT => {
                if d_val != ELF64_RELA_SIZE as u64 {
                    return Err(format!("unsupported DT_RELAENT size {d_val}"));
                }
            }
            DT_RELACOUNT => {
                dt_relacount_val_off = Some(entry_off + 8);
            }
            _ => {}
        }
        pos += 16;
    }

    let (Some(rela_off), Some(relasz_off)) = (dt_rela_val_off, dt_relasz_val_off) else {
        return Ok(None);
    };
    if !existing_rela_sz.is_multiple_of(ELF64_RELA_SIZE as u64) {
        return Err(format!(
            "PT_DYNAMIC DT_RELASZ ({existing_rela_sz}) is not a multiple of 24"
        ));
    }
    Ok(Some(PieDynamicRela {
        dt_rela_val_off: rela_off,
        dt_relasz_val_off: relasz_off,
        dt_relacount_val_off,
        existing_rela_vaddr,
        existing_rela_sz,
    }))
}

/// Return the byte size of an existing `PT_DYNAMIC` `DT_RELA` table on PIE
/// binaries (`0` if absent), used during `prepare_patchable_elf_base_with_sizes`
/// to ensure `.wz.data` has capacity to host a relocated `.rela.dyn` copy + slack.
pub(crate) fn existing_dt_rela_size(buf: &[u8], phdrs: &[ElfPhdr]) -> u64 {
    inspect_pie_dynamic_rela(buf, phdrs)
        .ok()
        .flatten()
        .map_or(0, |d| d.existing_rela_sz)
}

/// Prepared `.rela.dyn` payload and `PT_DYNAMIC` patch offsets for PIE `R_X86_64_64` relocations.
pub(crate) struct PieRelaPatchPlan {
    pub(crate) rela_bytes: Vec<u8>,
    pub(crate) dt_rela_val_off: usize,
    pub(crate) dt_relasz_val_off: usize,
    pub(crate) dt_relacount_val_off: Option<usize>,
    pub(crate) total_relacount: u64,
}

/// Returns `true` if a prior patch already relocated `DT_RELA` into `.wz.data`.
pub(crate) fn dt_rela_lives_in_wz_data(binary: &[u8], exe: &Elf64Info) -> bool {
    let Some(wz_data) = exe.wz_data_section() else {
        return false;
    };
    let Ok(Some(dyn_rela)) = inspect_pie_dynamic_rela(binary, &exe.phdrs) else {
        return false;
    };
    let start = wz_data.sh_addr;
    let end = start.saturating_add(wz_data.sh_size);
    (start..end).contains(&dyn_rela.existing_rela_vaddr)
}

/// Build an updated `.rela.dyn` table merging surviving base relocations with
/// `new_relatives` (`(r_offset, r_addend)`), placing ALL `R_X86_64_RELATIVE`
/// entries contiguously at the front to satisfy glibc `ld.so`'s `DT_RELACOUNT`
/// invariant.
pub(crate) fn build_pie_rela_patch(
    binary: &[u8],
    exe: &Elf64Info,
    new_relatives: &[(u64, u64)],
) -> Result<PieRelaPatchPlan, String> {
    let dyn_rela = inspect_pie_dynamic_rela(binary, &exe.phdrs)?.ok_or_else(|| {
        "PIE binary lacks updatable PT_DYNAMIC DT_RELA for R_X86_64_64 relocation".to_string()
    })?;

    let wz_patch_range = exe
        .wz_patch_section()
        .map(|s| (s.sh_addr, s.sh_addr.saturating_add(s.sh_size)));
    let wz_data_range = exe
        .wz_data_section()
        .map(|s| (s.sh_addr, s.sh_addr.saturating_add(s.sh_size)));
    let in_wz_slack = |vaddr: u64| -> bool {
        wz_patch_range.is_some_and(|(s, e)| (s..e).contains(&vaddr))
            || wz_data_range.is_some_and(|(s, e)| (s..e).contains(&vaddr))
    };

    let mut base_relatives: Vec<[u8; ELF64_RELA_SIZE]> = Vec::new();
    let mut base_others: Vec<[u8; ELF64_RELA_SIZE]> = Vec::new();

    if dyn_rela.existing_rela_sz > 0 {
        let rela_fileoff =
            vaddr_to_fileoff(&exe.phdrs, dyn_rela.existing_rela_vaddr, dyn_rela.existing_rela_sz)
                .ok_or_else(|| {
                    "PIE DT_RELA virtual address not covered by any PT_LOAD".to_string()
                })?;
        let rela_sz = dyn_rela.existing_rela_sz as usize;
        if rela_fileoff
            .checked_add(rela_sz)
            .is_none_or(|end| end > binary.len())
        {
            return Err("PIE DT_RELA table exceeds binary file bounds".into());
        }
        let existing_slice = &binary[rela_fileoff..rela_fileoff + rela_sz];
        for chunk in existing_slice.as_chunks::<ELF64_RELA_SIZE>().0 {
            let r_offset = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
            let r_info = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
            let r_type = (r_info & 0xFFFF_FFFF) as u32;
            if r_type == R_X86_64_RELATIVE {
                if in_wz_slack(r_offset) {
                    continue; // Strip stale delta RELATIVE entry from any prior patch.
                }
                base_relatives.push(*chunk);
            } else {
                base_others.push(*chunk);
            }
        }
    }

    let total_relacount = (base_relatives.len() + new_relatives.len()) as u64;
    let total_entries = base_relatives.len() + new_relatives.len() + base_others.len();
    let mut rela_bytes = Vec::with_capacity(total_entries * ELF64_RELA_SIZE);
    for rec in &base_relatives {
        rela_bytes.extend_from_slice(rec);
    }
    for &(r_offset, r_addend) in new_relatives {
        let mut rec = [0u8; ELF64_RELA_SIZE];
        write_le_u64(&mut rec, 0, r_offset);
        write_le_u64(&mut rec, 8, R_X86_64_RELATIVE as u64);
        write_le_u64(&mut rec, 16, r_addend);
        rela_bytes.extend_from_slice(&rec);
    }
    for rec in &base_others {
        rela_bytes.extend_from_slice(rec);
    }

    Ok(PieRelaPatchPlan {
        rela_bytes,
        dt_rela_val_off: dyn_rela.dt_rela_val_off,
        dt_relasz_val_off: dyn_rela.dt_relasz_val_off,
        dt_relacount_val_off: dyn_rela.dt_relacount_val_off,
        total_relacount,
    })
}

/// Apply the `PT_DYNAMIC` `DT_RELA` / `DT_RELASZ` / `DT_RELACOUNT` updates to `binary`.
pub(crate) fn commit_pie_rela_dynamic_entries(
    binary: &mut [u8],
    plan: &PieRelaPatchPlan,
    new_rela_vaddr: u64,
) {
    write_le_u64(binary, plan.dt_rela_val_off, new_rela_vaddr);
    write_le_u64(binary, plan.dt_relasz_val_off, plan.rela_bytes.len() as u64);
    if let Some(count_off) = plan.dt_relacount_val_off {
        write_le_u64(binary, count_off, plan.total_relacount);
    }
}

// ---------------------------------------------------------------------------
// Linux ELF64 x86-64 TLS Metadata & Relocation Resolution
// ---------------------------------------------------------------------------

/// Returns `true` if `r_type` is a supported x86-64 ELF TLS relocation.
pub(crate) fn is_elf_tls_reloc(r_type: u32) -> bool {
    matches!(
        r_type,
        elf::R_X86_64_TLSGD
            | elf::R_X86_64_TLSLD
            | elf::R_X86_64_DTPOFF32
            | elf::R_X86_64_GOTTPOFF
            | elf::R_X86_64_TPOFF32
    )
}

/// Parsed base ELF `PT_TLS`, `STT_TLS`, and dynamic TLS GOT metadata.
#[derive(Debug, Default)]
pub(crate) struct ElfTlsInfo {
    /// Variant II static TLS block size rounded up to `PT_TLS.p_align` (`align_up(memsz, align)`).
    pub(crate) tls_tcb_offset: Option<u64>,
    /// Defined base `STT_TLS` symbol name -> byte offset within `PT_TLS`.
    pub(crate) tls_sym_offsets: FxHashMap<String, u64>,
    /// Existing base `.rela.dyn` `R_X86_64_TPOFF64` GOT slot by symbol name.
    pub(crate) gottpoff_slots: FxHashMap<String, u64>,
    /// Existing base `.rela.dyn` unnamed (`r_sym == 0`) `R_X86_64_TPOFF64` GOT slot by `r_addend`.
    pub(crate) gottpoff_by_tpoff: FxHashMap<i64, u64>,
    /// Existing base `.rela.dyn` `R_X86_64_DTPMOD64` (+ `DTPOFF64`) GOT slot for `TLSGD`.
    pub(crate) tls_gd_slots: FxHashMap<String, u64>,
    /// Existing base `.rela.dyn` unnamed `R_X86_64_DTPMOD64` GOT slot for `TLSLD`.
    pub(crate) tls_ld_slot: Option<u64>,
}

/// Parse `PT_TLS`, `STT_TLS` symbols, and base TLS GOT relocations from an ELF64 binary.
pub(crate) fn parse_elf_tls_info(buf: &[u8], exe: &Elf64Info) -> Result<ElfTlsInfo, String> {
    let mut info = ElfTlsInfo::default();

    if let Some(pt_tls) = exe.phdrs.iter().find(|p| p.p_type == PT_TLS) {
        let align = pt_tls.p_align.max(1);
        if !align.is_power_of_two() {
            return Err(format!("invalid non-power-of-two PT_TLS p_align {align}"));
        }
        info.tls_tcb_offset = Some(align_up_u64(pt_tls.p_memsz, align));
    }

    for sym_sh_type in [elf::SHT_SYMTAB, elf::SHT_DYNSYM] {
        for sh in &exe.shdrs {
            if sh.sh_type != sym_sh_type {
                continue;
            }
            let str_idx = sh.sh_link as usize;
            if str_idx >= exe.shdrs.len() {
                continue;
            }
            let str_sh = &exe.shdrs[str_idx];
            let str_off = str_sh.sh_offset as usize;
            let str_sz = str_sh.sh_size as usize;
            let sym_off = sh.sh_offset as usize;
            let sym_sz = sh.sh_size as usize;
            let entsize = if sh.sh_entsize == 0 {
                ELF64_SYM_SIZE
            } else {
                sh.sh_entsize as usize
            };
            if str_off.saturating_add(str_sz) > buf.len()
                || sym_off.saturating_add(sym_sz) > buf.len()
                || entsize < ELF64_SYM_SIZE
            {
                continue;
            }
            let str_slice = &buf[str_off..str_off + str_sz];
            let count = sym_sz / entsize;
            for i in 0..count {
                let o = sym_off + i * entsize;
                let st_name = read_le_u32(buf, o)? as usize;
                let st_info = buf[o + 4];
                let st_shndx = read_le_u16(buf, o + 6)?;
                let st_value = read_le_u64(buf, o + 8)?;
                let st_type = st_info & 0x0F;
                if st_shndx == elf::SHN_UNDEF || st_type != elf::STT_TLS || st_name >= str_slice.len()
                {
                    continue;
                }
                let name = cstr_at(str_slice, st_name);
                if !name.is_empty() {
                    info.tls_sym_offsets.entry(name.to_string()).or_insert(st_value);
                }
            }
        }
    }

    let mut dtpmod_by_sym: FxHashMap<String, u64> = FxHashMap::default();
    let mut dtpoff_by_sym: FxHashMap<String, u64> = FxHashMap::default();
    for sh in &exe.shdrs {
        if sh.sh_type != elf::SHT_RELA {
            continue;
        }
        let sym_shndx = sh.sh_link as usize;
        if sym_shndx >= exe.shdrs.len() {
            continue;
        }
        let sym_sh = &exe.shdrs[sym_shndx];
        if sym_sh.sh_type != elf::SHT_DYNSYM && sym_sh.sh_type != elf::SHT_SYMTAB {
            continue;
        }
        let str_shndx = sym_sh.sh_link as usize;
        if str_shndx >= exe.shdrs.len() {
            continue;
        }
        let str_sh = &exe.shdrs[str_shndx];
        let str_off = str_sh.sh_offset as usize;
        let str_sz = str_sh.sh_size as usize;
        let sym_off = sym_sh.sh_offset as usize;
        let sym_sz = sym_sh.sh_size as usize;
        let sym_entsize = if sym_sh.sh_entsize == 0 {
            ELF64_SYM_SIZE
        } else {
            sym_sh.sh_entsize as usize
        };
        let rela_off = sh.sh_offset as usize;
        let rela_sz = sh.sh_size as usize;
        let rela_entsize = if sh.sh_entsize == 0 {
            ELF64_RELA_SIZE
        } else {
            sh.sh_entsize as usize
        };
        if str_off.saturating_add(str_sz) > buf.len()
            || sym_off.saturating_add(sym_sz) > buf.len()
            || rela_off.saturating_add(rela_sz) > buf.len()
            || sym_entsize < ELF64_SYM_SIZE
            || rela_entsize < ELF64_RELA_SIZE
        {
            continue;
        }
        let str_slice = &buf[str_off..str_off + str_sz];
        let sym_count = sym_sz / sym_entsize;
        let rela_count = rela_sz / rela_entsize;
        for i in 0..rela_count {
            let ro = rela_off + i * rela_entsize;
            let r_offset = read_le_u64(buf, ro)?;
            let r_info = read_le_u64(buf, ro + 8)?;
            let r_addend = read_le_u64(buf, ro + 16)? as i64;
            let r_type = (r_info & 0xFFFF_FFFF) as u32;
            let r_sym = (r_info >> 32) as usize;

            let sym_name = if r_sym > 0 && r_sym < sym_count {
                let so = sym_off + r_sym * sym_entsize;
                let st_name = read_le_u32(buf, so)? as usize;
                (st_name < str_slice.len()).then(|| cstr_at(str_slice, st_name))
            } else {
                None
            };

            match r_type {
                R_X86_64_TPOFF64 => {
                    if let Some(name) = sym_name.filter(|s| !s.is_empty()) {
                        info.gottpoff_slots.entry(name.to_string()).or_insert(r_offset);
                    } else {
                        info.gottpoff_by_tpoff.entry(r_addend).or_insert(r_offset);
                    }
                }
                R_X86_64_DTPMOD64 => {
                    if let Some(name) = sym_name.filter(|s| !s.is_empty()) {
                        dtpmod_by_sym.entry(name.to_string()).or_insert(r_offset);
                    } else {
                        info.tls_ld_slot.get_or_insert(r_offset);
                    }
                }
                R_X86_64_DTPOFF64 => {
                    if let Some(name) = sym_name.filter(|s| !s.is_empty()) {
                        dtpoff_by_sym.entry(name.to_string()).or_insert(r_offset);
                    }
                }
                _ => {}
            }
        }
    }

    for (sym, mod_got) in dtpmod_by_sym {
        let paired_ok = dtpoff_by_sym
            .get(&sym)
            .is_none_or(|&off_got| off_got == mod_got.wrapping_add(8));
        if paired_ok {
            info.tls_gd_slots.insert(sym, mod_got);
        }
    }
    Ok(info)
}

/// Apply a Linux ELF64 x86-64 TLS relocation (`TPOFF32`, `GOTTPOFF`, `TLSGD`,
/// `TLSLD`, `DTPOFF32`) targeting an existing base `PT_TLS` / GOT TLS symbol.
pub(crate) fn apply_elf_tls_reloc(
    bytes: &mut [u8],
    base_vaddr: u64,
    offset: usize,
    r_type: u32,
    sym_name: &str,
    addend: i64,
    tls: &ElfTlsInfo,
) -> Result<(), String> {
    if offset.checked_add(4).is_none_or(|end| end > bytes.len()) {
        return Err("TLS relocation out of bounds".into());
    }
    let compute_tpoff = || -> Result<i64, String> {
        let tcb = tls.tls_tcb_offset.ok_or_else(|| {
            format!("base ELF has no PT_TLS segment for TLS symbol `{sym_name}`")
        })?;
        let sym_off = *tls.tls_sym_offsets.get(sym_name).ok_or_else(|| {
            format!("unresolved base TLS symbol `{sym_name}` (not in base PT_TLS)")
        })?;
        Ok((sym_off as i64) - (tcb as i64))
    };

    match r_type {
        elf::R_X86_64_TPOFF32 => {
            let tpoff = compute_tpoff()?;
            let val = (tpoff as i128) + (addend as i128);
            let Ok(val32) = i32::try_from(val) else {
                return Err(format!("R_X86_64_TPOFF32 overflow for `{sym_name}`: {val}"));
            };
            bytes[offset..offset + 4].copy_from_slice(&val32.to_le_bytes());
            Ok(())
        }
        elf::R_X86_64_DTPOFF32 => {
            if tls.tls_tcb_offset.is_none() {
                return Err(format!(
                    "base ELF has no PT_TLS segment for DTPOFF32 symbol `{sym_name}`"
                ));
            }
            let sym_off = *tls.tls_sym_offsets.get(sym_name).ok_or_else(|| {
                format!("unresolved base TLS symbol `{sym_name}` for R_X86_64_DTPOFF32")
            })?;
            let val = (sym_off as i128) + (addend as i128);
            let Ok(val32) = i32::try_from(val) else {
                return Err(format!("R_X86_64_DTPOFF32 overflow for `{sym_name}`: {val}"));
            };
            bytes[offset..offset + 4].copy_from_slice(&val32.to_le_bytes());
            Ok(())
        }
        elf::R_X86_64_GOTTPOFF => {
            let existing_got = tls.gottpoff_slots.get(sym_name).copied().or_else(|| {
                compute_tpoff()
                    .ok()
                    .and_then(|tp| tls.gottpoff_by_tpoff.get(&tp).copied())
            });
            if let Some(got_vaddr) = existing_got {
                let p = base_vaddr
                    .checked_add(offset as u64)
                    .ok_or_else(|| "R_X86_64_GOTTPOFF vaddr overflow".to_string())?;
                let val = (got_vaddr as i128) + (addend as i128) - (p as i128);
                let Ok(disp32) = i32::try_from(val) else {
                    return Err(format!("R_X86_64_GOTTPOFF displacement overflow: {val}"));
                };
                bytes[offset..offset + 4].copy_from_slice(&disp32.to_le_bytes());
                return Ok(());
            }
            // No existing GOT `TPOFF64` slot: perform Initial-Exec -> Local-Exec relaxation
            // for known base `STT_TLS` symbols (fixed link-time TPOFF in main executable/PIE).
            let tpoff = compute_tpoff()?;
            if offset < 3 || addend != -4 {
                return Err(format!(
                    "cannot relax R_X86_64_GOTTPOFF for `{sym_name}` (offset={offset}, addend={addend})"
                ));
            }
            let rex = bytes[offset - 3];
            let op = bytes[offset - 2];
            let modrm = bytes[offset - 1];
            if (rex & 0xF8) != 0x48 || (modrm & 0xC7) != 0x05 {
                return Err(format!(
                    "cannot relax R_X86_64_GOTTPOFF opcode {rex:#x} {op:#x} {modrm:#x} for `{sym_name}`"
                ));
            }
            let reg = (modrm >> 3) & 0x07;
            let rex_r = (rex >> 2) & 1;
            let Ok(tpoff32) = i32::try_from(tpoff) else {
                return Err(format!("R_X86_64_GOTTPOFF tpoff overflow: {tpoff}"));
            };
            match op {
                0x8B => {
                    // `mov r64, [rip + disp32]` -> `mov r64, imm32` (sign-extended)
                    bytes[offset - 3] = 0x48 | rex_r;
                    bytes[offset - 2] = 0xC7;
                    bytes[offset - 1] = 0xC0 | reg;
                    bytes[offset..offset + 4].copy_from_slice(&tpoff32.to_le_bytes());
                    Ok(())
                }
                0x03 => {
                    // `add r64, [rip + disp32]` -> `add r64, imm32` (sign-extended)
                    bytes[offset - 3] = 0x48 | rex_r;
                    bytes[offset - 2] = 0x81;
                    bytes[offset - 1] = 0xC0 | reg;
                    bytes[offset..offset + 4].copy_from_slice(&tpoff32.to_le_bytes());
                    Ok(())
                }
                _ => Err(format!(
                    "cannot relax R_X86_64_GOTTPOFF instruction opcode {op:#x} for `{sym_name}`"
                )),
            }
        }
        elf::R_X86_64_TLSGD => {
            let Some(&got_vaddr) = tls.tls_gd_slots.get(sym_name) else {
                return Err(format!(
                    "unresolved base TLSGD GOT slot for TLS symbol `{sym_name}`"
                ));
            };
            let p = base_vaddr
                .checked_add(offset as u64)
                .ok_or_else(|| "R_X86_64_TLSGD vaddr overflow".to_string())?;
            let val = (got_vaddr as i128) + (addend as i128) - (p as i128);
            let Ok(disp32) = i32::try_from(val) else {
                return Err(format!("R_X86_64_TLSGD displacement overflow: {val}"));
            };
            bytes[offset..offset + 4].copy_from_slice(&disp32.to_le_bytes());
            Ok(())
        }
        elf::R_X86_64_TLSLD => {
            if !sym_name.is_empty() && !tls.tls_sym_offsets.contains_key(sym_name) {
                return Err(format!(
                    "unresolved base TLS symbol `{sym_name}` for R_X86_64_TLSLD"
                ));
            }
            let Some(got_vaddr) = tls.tls_ld_slot else {
                return Err(format!(
                    "unresolved base TLSLD GOT slot for TLS symbol `{sym_name}`"
                ));
            };
            let p = base_vaddr
                .checked_add(offset as u64)
                .ok_or_else(|| "R_X86_64_TLSLD vaddr overflow".to_string())?;
            let val = (got_vaddr as i128) + (addend as i128) - (p as i128);
            let Ok(disp32) = i32::try_from(val) else {
                return Err(format!("R_X86_64_TLSLD displacement overflow: {val}"));
            };
            bytes[offset..offset + 4].copy_from_slice(&disp32.to_le_bytes());
            Ok(())
        }
        other => Err(format!("unsupported ELF64 TLS relocation type {other}")),
    }
}
