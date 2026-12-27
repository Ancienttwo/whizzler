//! Reuse a linked Rust unwind record only for a verified single-body driver delta.
//! The entry point, extent, frame encoding, personality and entire exception table
//! atom must match. We never move the body or publish new unwind metadata.

use super::{ExeInfo, ObjFunc, ObjRelocTarget, ParsedObject, TextSlot, read_le_u32, read_le_u64};
use object::{Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget, macho};
use rustc_hash::FxHashMap;

pub(super) const PERSONALITY: &str = "_rust_eh_personality";
const HAS_LSDA: u32 = 0x4000_0000;
const PERSONALITY_MASK: u32 = 0x3000_0000;
const ARM64_FRAME: u32 = 0x0400_0000;
const ARM64_FRAMELESS: u32 = 0x0200_0000;

/// WZ emits these two forms for plain frames. Do not accept personalities,
/// DWARF pointers, saved-register flags or an LSDA on that path.
fn plain_frame(encoding: u32) -> bool {
    matches!(encoding, ARM64_FRAME | ARM64_FRAMELESS)
}

pub(super) struct Record {
    name: String,
    size: usize,
    encoding: u32,
    lsda: Option<Vec<u8>>,
}

fn word(buf: &[u8], offset: usize) -> Option<u32> {
    read_le_u32(buf, offset).ok()
}

fn half(buf: &[u8], offset: usize) -> Option<usize> {
    Some(u16::from_le_bytes(buf.get(offset..offset + 2)?.try_into().ok()?) as usize)
}

fn section<'a, 'data>(
    file: &'a object::File<'data>,
    segment: &str,
    name: &str,
) -> Option<object::Section<'data, 'a>> {
    let mut matches = file.sections().filter(|s| s.name().ok() == Some(name));
    let section = matches.next()?;
    (matches.next().is_none() && section.segment_name().ok()?? == segment).then_some(section)
}

impl Record {
    // Delta roots are externally visible. The compiler also bundles internal
    // monomorphizations and shims in case a new callee is needed. For this path
    // they must already resolve in the image. The compiler's ABI check rejects
    // changed generic/inline bodies and includes dirty callers in its roots.
    pub(super) fn parse(buf: &[u8], root: &str) -> Option<Self> {
        let file = object::File::parse(buf).ok()?;
        let text = section(&file, "__TEXT", "__text")?;
        let compact = section(&file, "__LD", "__compact_unwind")?;
        if file
            .sections()
            .any(|s| s.name().ok() == Some("__eh_frame") && s.size() != 0)
        {
            return None;
        }
        let name = format!("_{root}");
        let mut exports = file
            .symbols()
            .filter(|s| s.section_index() == Some(text.index()) && s.is_global());
        let function = exports.next()?;
        if function.name().ok()? != name || exports.next().is_some() {
            return None;
        }
        // Mach-O 64-bit compact unwind entries are 32 bytes with absolute
        // symbol relocations at 0 (start), 16 (personality) and 24 (LSDA).
        let records = compact.data().ok()?;
        if records.len() % 32 != 0 {
            return None;
        }
        let mut symbols = FxHashMap::default();
        for (offset, reloc) in compact.relocations() {
            let RelocationTarget::Symbol(idx) = reloc.target() else {
                return None;
            };
            let RelocationFlags::MachO {
                r_type: macho::ARM64_RELOC_UNSIGNED,
                r_pcrel: false,
                r_length: 3,
            } = reloc.flags()
            else {
                return None;
            };
            let offset = usize::try_from(offset).ok()?;
            if !matches!(offset % 32, 0 | 16 | 24)
                || offset >= records.len()
                || read_le_u64(records, offset).ok()? != 0
                || symbols.insert(offset, idx).is_some()
            {
                return None;
            }
        }
        let mut entries = (0..records.len())
            .step_by(32)
            .filter(|i| symbols.get(i) == Some(&function.index()));
        let offset = entries.next()?;
        let encoding = word(records, offset + 12)?;
        if entries.next().is_some() {
            return None;
        }
        let size = word(records, offset + 8)? as usize;
        if plain_frame(encoding) {
            // A caller can unwind through a body even when it owns no drops.
            // Removing the last cleanup must not silently move such a body.
            for pos in [offset + 16, offset + 24] {
                if symbols.contains_key(&pos) || read_le_u64(records, pos).ok()? != 0 {
                    return None;
                }
            }
            if file
                .sections()
                .any(|s| s.name().ok() == Some("__gcc_except_tab") && s.size() != 0)
            {
                return None;
            }
            return Some(Self {
                name,
                size,
                encoding,
                lsda: None,
            });
        }
        let table = section(&file, "__TEXT", "__gcc_except_tab")?;
        if encoding != (ARM64_FRAME | HAS_LSDA) || table.relocations().next().is_some() {
            return None;
        }
        let personality = file.symbol_by_index(*symbols.get(&(offset + 16))?).ok()?;
        if !personality.is_undefined() || personality.name().ok()? != PERSONALITY {
            return None;
        }
        let atom = file.symbol_by_index(*symbols.get(&(offset + 24))?).ok()?;
        if atom.section_index() != Some(table.index())
            || !atom.name().ok()?.starts_with("l_wz_lsda_")
        {
            return None;
        }
        // Include the whole atom, including any filter bytes after the type table.
        let end = file
            .symbols()
            .filter(|s| s.section_index() == Some(table.index()) && s.address() > atom.address())
            .map(|s| s.address())
            .min()
            .unwrap_or(table.address().checked_add(table.size())?);
        let atom_size = end.checked_sub(atom.address())?;
        let lsda = table.data_range(atom.address(), atom_size).ok()??;
        if lsda.is_empty() {
            return None;
        }
        Some(Self {
            name,
            size,
            encoding,
            lsda: Some(lsda.to_vec()),
        })
    }

    pub(super) fn has_cleanup(&self) -> bool {
        self.lsda.is_some()
    }

    pub(super) fn select_root(&self, funcs: &mut Vec<ObjFunc>) -> Result<(), String> {
        funcs.retain(|f| f.name == self.name);
        if funcs.len() != 1 || self.size == 0 || self.size != funcs[0].code.len() {
            return Err("unwind record does not cover exactly one root".into());
        }
        Ok(())
    }

    pub(super) fn verify(
        &self,
        buf: &[u8],
        exe: &ExeInfo,
        obj: &ParsedObject,
        f: &ObjFunc,
    ) -> Option<()> {
        let slot = exe.text_slots.get(&self.name)?;
        // Code folding can put unrelated functions at the same address. The
        // prepared index already checked every text symbol when it was built.
        if !slot.indexed_unique
            || slot.slot_size != self.size
            || exe.sym_addrs.get(&self.name) != Some(&slot.vmaddr)
        {
            return None;
        }
        let missing = |target: &ObjRelocTarget| matches!(target, ObjRelocTarget::LocalText(s) if !exe.text_slots.contains_key(s));
        if f.relocs.iter().any(|r| missing(&r.target))
            || (f.uses_local_const_data
                && obj
                    .const_data_sects
                    .iter()
                    .flat_map(|s| &s.relocs)
                    .any(|r| missing(&r.target)))
        {
            return None;
        }
        let image = object::File::parse(buf).ok()?;
        let text = section(&image, "__TEXT", "__text")?;
        let (offset, _) = text.file_range()?;
        if offset.checked_add(slot.vmaddr.checked_sub(text.address())?)? != slot.fileoff as u64
            || text
                .data_range(slot.vmaddr, self.size as u64)
                .ok()?
                .is_none()
        {
            return None;
        }
        let info = section(&image, "__TEXT", "__unwind_info")?.data().ok()?;
        let (encoding, lsda, personality) = linked_record(info, slot, exe.text_vmaddr)?;
        if encoding != self.encoding {
            return None;
        }
        let Some(atom) = self.lsda.as_deref() else {
            return plain_frame(encoding).then_some(());
        };
        let got = section(&image, "__DATA_CONST", "__got")
            .or_else(|| section(&image, "__DATA", "__got"))?;
        let ptr = got
            .data_range(exe.text_vmaddr.checked_add(personality as u64)?, 8)
            .ok()??;
        if read_le_u64(ptr, 0).ok()? != *exe.sym_addrs.get(PERSONALITY)? {
            return None;
        }
        let table = section(&image, "__TEXT", "__gcc_except_tab")?;
        let bytes = table
            .data_range(exe.text_vmaddr.checked_add(lsda as u64)?, atom.len() as u64)
            .ok()??;
        (bytes == atom).then_some(())
    }
}

// Decode only the indexed row for this exact function in Apple's version 1
// __unwind_info. The last first-level entry is a sentinel bounding the last page.
fn linked_record(info: &[u8], slot: &TextSlot, base: u64) -> Option<(u32, u32, u32)> {
    if word(info, 0)? != 1 {
        return None;
    }
    let start = u32::try_from(slot.vmaddr.checked_sub(base)?).ok()?;
    let end = start.checked_add(u32::try_from(slot.slot_size).ok()?)?;
    let index = word(info, 20)? as usize;
    let count = word(info, 24)? as usize;
    let rows = info.get(index..)?.get(..count.checked_mul(12)?)?;
    for i in 1..count {
        let prev = (i - 1) * 12;
        let first = word(rows, prev)?;
        let limit = word(rows, prev + 12)?;
        if !(first..limit).contains(&start) {
            continue;
        }
        if end > limit {
            return None;
        }
        let page = info.get(word(rows, prev + 4)? as usize..)?;
        let (address, encoding) = page_encoding(info, page, first, start, end)?;
        let descriptors =
            info.get(word(rows, prev + 8)? as usize..word(rows, prev + 20)? as usize)?;
        let (descriptors, []) = descriptors.as_chunks::<8>() else {
            return None;
        };
        let mut matching = descriptors
            .iter()
            .filter(|&r| word(r, 0).is_some_and(|v| (address..end).contains(&v)));
        // The linker coalesces adjacent ordinary rows with identical encodings.
        // A cleanup is function-relative, so it always needs its own exact row.
        if plain_frame(encoding) {
            return matching.next().is_none().then_some((encoding, 0, 0));
        }
        let p = (encoding & PERSONALITY_MASK) >> 28;
        if address != start || p == 0 || p > word(info, 16)? {
            return None;
        }
        let personality = word(info, word(info, 12)? as usize + (p as usize - 1) * 4)?;
        let descriptor = matching.next()?;
        if word(descriptor, 0)? != start || matching.next().is_some() {
            return None;
        }
        let lsda = word(descriptor, 4)?;
        return Some((encoding & !PERSONALITY_MASK, lsda, personality));
    }
    None
}

fn page_encoding(info: &[u8], page: &[u8], first: u32, start: u32, end: u32) -> Option<(u32, u32)> {
    let kind = word(page, 0)?;
    let entries = page.get(half(page, 4)?..)?;
    let mut covering = None;
    let mut previous = None;
    for i in 0..half(page, 6)? {
        let address = match kind {
            2 => word(entries, i * 8)?,
            3 => first.checked_add(word(entries, i * 4)? & 0x00ff_ffff)?,
            _ => return None,
        };
        if previous.map_or(address != first, |prev| address <= prev) {
            return None;
        }
        previous = Some(address);
        if address <= start {
            covering = Some((address, i));
        } else if address < end {
            return None;
        }
    }
    let (address, i) = covering?;
    let encoding = if kind == 2 {
        word(entries, i * 8 + 4)?
    } else {
        let index = word(entries, i * 4)? >> 24;
        let common = word(info, 8)?;
        if index < common {
            word(info, word(info, 4)? as usize + index as usize * 4)?
        } else {
            let local = (index - common) as usize;
            if local >= half(page, 10)? {
                return None;
            }
            word(page, half(page, 8)? + local * 4)?
        }
    };
    Some((address, encoding))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arm64_macho::{write_le_u16, write_le_u32};
    use object::write::{
        Mangling, Object as Writer, Relocation, StandardSection, Symbol, SymbolSection,
    };
    use object::{
        Architecture, BinaryFormat, Endianness, SectionKind, SymbolFlags, SymbolKind, SymbolScope,
    };

    const FRAME: u32 = ARM64_FRAME | HAS_LSDA;
    const ENCODING: u32 = FRAME | (1 << 28);
    const PAGE: usize = 68;
    const BASE: u64 = 0x1_0000_0000;

    // A single compiler root, one local LSDA atom and no DWARF fallback.
    fn delta(personality: &str, frame: u32, size: u32, addend: i64, second: bool) -> Vec<u8> {
        let mut file = Writer::new(
            BinaryFormat::MachO,
            Architecture::Aarch64,
            Endianness::Little,
        );
        file.set_mangling(Mangling::None);
        let text = file.section_id(StandardSection::Text);
        let table = file.add_section(
            b"__TEXT".to_vec(),
            b"__gcc_except_tab".to_vec(),
            SectionKind::ReadOnlyData,
        );
        let compact = file.add_section(
            b"__LD".to_vec(),
            b"__compact_unwind".to_vec(),
            SectionKind::ReadOnlyData,
        );
        file.append_section_data(text, &[0; 16], 4);
        file.append_section_data(table, &[0xff, 0xff, 1, 0], 1);
        let mut record = [0; 32];
        write_le_u32(&mut record, 8, size);
        write_le_u32(&mut record, 12, frame);
        file.append_section_data(compact, &record, 8);
        let mut symbol = |name: &str, kind, scope, section| {
            file.add_symbol(Symbol {
                name: name.as_bytes().to_vec(),
                value: 0,
                size: 0,
                kind,
                scope,
                weak: false,
                section,
                flags: SymbolFlags::None,
            })
        };
        let root = symbol(
            "_root",
            SymbolKind::Text,
            SymbolScope::Linkage,
            SymbolSection::Section(text),
        );
        let pers = symbol(
            personality,
            SymbolKind::Unknown,
            SymbolScope::Unknown,
            SymbolSection::Undefined,
        );
        let lsda = symbol(
            "l_wz_lsda_0",
            SymbolKind::Data,
            SymbolScope::Compilation,
            SymbolSection::Section(table),
        );
        if second {
            symbol(
                "_other",
                SymbolKind::Text,
                SymbolScope::Linkage,
                SymbolSection::Section(text),
            );
        }
        for (offset, symbol) in [(0, root), (16, pers), (24, lsda)] {
            file.add_relocation(
                compact,
                Relocation {
                    offset,
                    symbol,
                    addend: if offset == 24 { addend } else { 0 },
                    flags: RelocationFlags::MachO {
                        r_type: macho::ARM64_RELOC_UNSIGNED,
                        r_pcrel: false,
                        r_length: 3,
                    },
                },
            )
            .unwrap();
        }
        file.write().unwrap()
    }

    #[test]
    fn only_a_single_driver_root_can_reuse_a_complete_record() {
        use crate::arm64_macho::parse_object_file;

        let bytes = delta(PERSONALITY, FRAME, 16, 0, false);
        let parsed = parse_object_file(&bytes, Some("root")).unwrap();
        assert_eq!(parsed.funcs.len(), 1);
        assert_eq!(parsed.unwind.unwrap().lsda.unwrap(), [0xff, 0xff, 1, 0]);
        assert!(parse_object_file(&bytes, None).is_err());
        assert!(parse_object_file(&bytes, Some("other")).is_err());
        for bad in [
            delta("_foreign", FRAME, 16, 0, false),
            delta(PERSONALITY, ARM64_FRAME, 16, 0, false),
            delta(PERSONALITY, FRAME, 12, 0, false),
            delta(PERSONALITY, FRAME, 16, 1, false),
            delta(PERSONALITY, FRAME, 16, 0, true),
        ] {
            assert!(parse_object_file(&bad, Some("root")).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn prepared_slot_must_fit_the_file() {
        assert!(
            TextSlot::indexed(BASE, 4, BASE + 8, 4, true, 16)
                .unwrap()
                .indexed_unique
        );
        assert!(
            !TextSlot::indexed(BASE, 4, BASE + 8, 4, false, 16)
                .unwrap()
                .indexed_unique
        );
        assert!(TextSlot::indexed(BASE, 4, BASE - 4, 4, true, 16).is_none());
        assert!(TextSlot::indexed(BASE, 4, BASE + 8, 4, true, 15).is_none());
        assert!(TextSlot::indexed(0, 4, u64::MAX, 4, true, 16).is_none());
    }

    fn slot() -> TextSlot {
        TextSlot {
            vmaddr: BASE + 0x110,
            fileoff: 0x110,
            slot_size: 0x20,
            indexed_unique: true,
        }
    }

    fn image(compressed: bool) -> Vec<u8> {
        let mut bytes = vec![0; PAGE + 36];
        // Header, one common encoding, personality, index + sentinel, one LSDA entry.
        let words = [
            1,
            28,
            1,
            32,
            1,
            36,
            2,
            ENCODING,
            0x900,
            0x100,
            PAGE as u32,
            60,
            0x300,
            0,
            68,
            0x110,
            0x800,
        ];
        for (i, word) in words.into_iter().enumerate() {
            write_le_u32(&mut bytes, i * 4, word);
        }
        write_le_u32(&mut bytes, PAGE, if compressed { 3 } else { 2 });
        write_le_u16(&mut bytes, PAGE + 4, 12);
        write_le_u16(&mut bytes, PAGE + 6, 3);
        if compressed {
            write_le_u16(&mut bytes, PAGE + 8, 24);
            write_le_u16(&mut bytes, PAGE + 10, 1);
            write_le_u32(&mut bytes, PAGE + 16, (1 << 24) | 0x10);
            write_le_u32(&mut bytes, PAGE + 20, 0x30);
            write_le_u32(&mut bytes, PAGE + 24, ENCODING);
        } else {
            write_le_u32(&mut bytes, PAGE + 12, 0x100);
            write_le_u32(&mut bytes, PAGE + 20, 0x110);
            write_le_u32(&mut bytes, PAGE + 24, ENCODING);
            write_le_u32(&mut bytes, PAGE + 28, 0x130);
        }
        bytes
    }

    #[test]
    fn matches_regular_common_and_page_local_encodings() {
        let expected = Some((FRAME, 0x800, 0x900));
        for compressed in [false, true] {
            let mut bytes = image(compressed);
            assert_eq!(linked_record(&bytes, &slot(), BASE), expected);
            if compressed {
                write_le_u32(&mut bytes, PAGE + 16, 0x10);
                assert_eq!(linked_record(&bytes, &slot(), BASE), expected);
            }
            let mut wrong_slot = slot();
            wrong_slot.vmaddr += 4;
            assert_eq!(linked_record(&bytes, &wrong_slot, BASE), None);
            wrong_slot = slot();
            wrong_slot.slot_size += 4;
            assert_eq!(linked_record(&bytes, &wrong_slot, BASE), None);
        }
    }

    #[test]
    fn linker_can_coalesce_plain_frames_but_never_cleanups() {
        for compressed in [true, false] {
            let mut page = image(compressed);
            let mut body = slot();
            body.vmaddr += 4;
            body.slot_size -= 4;
            assert_eq!(linked_record(&page, &body, BASE), None);
            write_le_u32(&mut page, PAGE + 24, ARM64_FRAME);
            assert_eq!(linked_record(&page, &body, BASE), None, "stale LSDA");
            write_le_u32(&mut page, 56, 60);
            assert_eq!(linked_record(&page, &body, BASE), Some((ARM64_FRAME, 0, 0)));
            body.slot_size += 4;
            assert_eq!(linked_record(&page, &body, BASE), None, "spans next row");
        }
    }

    #[test]
    fn rejects_missing_out_of_range_and_truncated_records() {
        let bytes = image(true);
        for end in 0..PAGE + 28 {
            assert_eq!(linked_record(&bytes[..end], &slot(), BASE), None);
        }
        for (offset, invalid) in [
            (0, 2),
            (20, u32::MAX),
            (24, u32::MAX),
            (56, 69), // One complete LSDA descriptor and one trailing byte.
            (60, 0x111),
            (PAGE, 4),
            (PAGE + 16, (2 << 24) | 0x10),
            (PAGE + 24, FRAME),
        ] {
            let mut bad = bytes.clone();
            write_le_u32(&mut bad, offset, invalid);
            assert_eq!(linked_record(&bad, &slot(), BASE), None, "offset {offset}");
        }
    }
}
