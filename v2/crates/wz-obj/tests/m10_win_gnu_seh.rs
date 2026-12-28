//! Milestone 10B integration tests for Windows GNU / `gnullvm` COFF GCC SEH
//! (`UnwindRecord::CoffGccSeh`) across x86-64 and AArch64, standard COFF and
//! COFF BigObj, COMDAT associative `.pdata`/`.xdata`, typed & catch-all
//! `ItaniumLsda` encoding (`REL32` +4 implicit addend), debug info (`DWARF` auto
//! and `CodeView` `S_FRAMEPROC`), validation, and folding.

use std::io::Cursor;

use object::pe as coff;
use object::read::coff::ImageSymbol;
use object::{
    ComdatKind, File, LittleEndian, Object, ObjectComdat, ObjectSection, ObjectSymbol,
    RelocationFlags, RelocationTarget, SymbolFlags,
};
use wz_obj::{
    CV_SIGNATURE_C13, CoffGccUnwindBase, DEBUG_S_SYMBOLS, DataObject, DebugBaseEncoding,
    DebugFormat, DebugInfo, DebugType, DebugTypeId, DefinedFunction, DwarfVersion, ItaniumAction,
    ItaniumCallSite, ItaniumLsda, LineEntry, Linkage, ObjSymbolId, ObjectError, ObjectModule,
    ObjectOptions, RelocKind, Relocation, SectionKind, SymbolDecl, SymbolKind, UnwindRecord,
    Visibility, Win64UnwindCode, WinArm64EpilogScope, WinArm64UnwindData, write_object,
    write_object_to,
};
use wz_target::TargetSpec;

const DW_EH_PE_ULEB128: u8 = 0x01;
const DW_EH_PE_PCREL_SDATA4: u8 = 0x1b;
const DW_EH_PE_OMIT: u8 = 0xff;

fn make_sym(id: u32, name: &str, linkage: Linkage, kind: SymbolKind) -> SymbolDecl {
    SymbolDecl {
        id: ObjSymbolId(id),
        name: name.to_owned(),
        linkage,
        visibility: Visibility::Default,
        kind,
        weak_import: false,
        verbatim_name: false,
    }
}

fn make_fn(
    id: u32,
    name: &str,
    linkage: Linkage,
    bytes: Vec<u8>,
    align: u32,
    unwind: Option<UnwindRecord>,
) -> DefinedFunction {
    DefinedFunction {
        symbol: make_sym(id, name, linkage, SymbolKind::Function),
        bytes,
        align,
        relocs: Vec::new(),
        unwind,
        cold: false,
        address_significant: true,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    }
}

fn make_rodata(id: u32, name: &str, linkage: Linkage, bytes: Vec<u8>, addr_sig: bool) -> DataObject {
    DataObject {
        symbol: make_sym(id, name, linkage, SymbolKind::Data),
        section: SectionKind::Rodata,
        bytes,
        zero_fill_len: 0,
        align: 8,
        relocs: Vec::new(),
        address_significant: addr_sig,
        comdat: None,
        section_override: None,
    }
}

const fn pack_arm64(
    flag: u32,
    func_words: u32,
    reg_f: u32,
    reg_i: u32,
    h: bool,
    cr: u32,
    frame_units_16: u32,
) -> u32 {
    (flag & 0x3)
        | ((func_words & 0x7ff) << 2)
        | ((reg_f & 0x7) << 13)
        | ((reg_i & 0xf) << 16)
        | ((h as u32) << 20)
        | ((cr & 0x3) << 21)
        | ((frame_units_16 & 0x1ff) << 23)
}

fn decode_uleb128(data: &[u8]) -> (u64, usize) {
    let mut val = 0u64;
    let mut shift = 0u32;
    for (idx, &b) in data.iter().enumerate() {
        val |= u64::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return (val, idx + 1);
        }
        shift += 7;
    }
    panic!("unterminated ULEB128");
}

fn sample_typed_and_catchall_lsda(typeinfo_sym: ObjSymbolId, code_len: u32) -> ItaniumLsda {
    assert!(code_len >= 16);
    ItaniumLsda {
        call_sites: vec![
            ItaniumCallSite {
                start: 0,
                length: 4,
                landing_pad: 0,
                action: 0,
            },
            ItaniumCallSite {
                start: 4,
                length: 4,
                landing_pad: 8,
                action: 1,
            },
            ItaniumCallSite {
                start: 8,
                length: code_len - 8,
                landing_pad: 0,
                action: 0,
            },
        ],
        actions: vec![
            ItaniumAction {
                type_filter: 1,
                next_disp: 1,
            },
            ItaniumAction {
                type_filter: 2,
                next_disp: 1,
            },
            ItaniumAction {
                type_filter: 0,
                next_disp: 0,
            },
        ],
        type_table: vec![Some(typeinfo_sym), None],
        filter_table: Vec::new(),
    }
}

fn win64_base_40() -> CoffGccUnwindBase {
    CoffGccUnwindBase::Win64 {
        prolog_size: 4,
        frame_reg: 0,
        frame_offset: 0,
        codes: vec![Win64UnwindCode::AllocSmall {
            prolog_offset: 4,
            size: 40,
        }],
    }
}

fn reloc_symbol_name<'a>(file: &'a File<'a>, target: RelocationTarget) -> Option<&'a str> {
    match target {
        RelocationTarget::Symbol(idx) => file.symbol_by_index(idx).ok().and_then(|s| s.name().ok()),
        _ => None,
    }
}

fn parse_debug_s_subsections(ds: &[u8]) -> Vec<(u32, &[u8])> {
    assert!(ds.len() >= 4);
    assert_eq!(u32::from_le_bytes(ds[0..4].try_into().unwrap()), CV_SIGNATURE_C13);
    let mut out = Vec::new();
    let mut pos = 4usize;
    while pos + 8 <= ds.len() {
        let kind = u32::from_le_bytes(ds[pos..pos + 4].try_into().unwrap());
        let len = u32::from_le_bytes(ds[pos + 4..pos + 8].try_into().unwrap()) as usize;
        out.push((kind, &ds[pos + 8..pos + 8 + len]));
        pos += 8 + len;
        let rem = pos & 3;
        if rem != 0 {
            pos += 4 - rem;
        }
    }
    assert_eq!(pos, ds.len());
    out
}

fn parse_sym_records(body: &[u8]) -> Vec<(u16, &[u8])> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= body.len() {
        let rlen = u16::from_le_bytes(body[pos..pos + 2].try_into().unwrap()) as usize;
        let rkind = u16::from_le_bytes(body[pos + 2..pos + 4].try_into().unwrap());
        out.push((rkind, &body[pos + 4..pos + 2 + rlen]));
        pos += 2 + rlen;
    }
    assert_eq!(pos, body.len());
    out
}

// =============================================================================
// 1. x86_64 Windows GNU & gnullvm: `.pdata` + `.xdata` + inline Itanium LSDA
// =============================================================================

#[test]
fn coff_gcc_seh_x86_64_emits_pdata_xdata_and_inline_lsda_with_rel32_plus4() {
    for triple in ["x86_64-pc-windows-gnu", "x86_64-pc-windows-gnullvm"] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut m = ObjectModule::new(target);

        let pers_id = ObjSymbolId(100);
        let typeinfo_id = ObjSymbolId(101);
        m.extern_symbols.push(make_sym(
            pers_id.0,
            "__gcc_personality_seh0",
            Linkage::External,
            SymbolKind::Function,
        ));
        m.data.push(make_rodata(
            typeinfo_id.0,
            "my_rtti_typeinfo",
            Linkage::Global,
            vec![0xaa; 8],
            true,
        ));

        // Function 1: explicit handler + typed & catch-all LSDA.
        m.functions.push(make_fn(
            1,
            "eh_typed_fn",
            Linkage::Global,
            vec![0x90; 24],
            16,
            Some(UnwindRecord::CoffGccSeh {
                base: win64_base_40(),
                handler: Some(pers_id),
                lsda: Some(sample_typed_and_catchall_lsda(typeinfo_id, 24)),
            }),
        ));

        // Function 2: cleanup-only LSDA (empty type_table) inheriting `module.personality`.
        m.personality = Some(pers_id);
        m.functions.push(make_fn(
            2,
            "eh_cleanup_fn",
            Linkage::Global,
            vec![0x90; 16],
            16,
            Some(UnwindRecord::CoffGccSeh {
                base: win64_base_40(),
                handler: None,
                lsda: Some(ItaniumLsda {
                    call_sites: vec![ItaniumCallSite {
                        start: 0,
                        length: 8,
                        landing_pad: 8,
                        action: 0,
                    }],
                    actions: Vec::new(),
                    type_table: Vec::new(),
                    filter_table: Vec::new(),
                }),
            }),
        ));

        // Function 3 & 4: plain CoffGccSeh (no handler, no LSDA) deduplicating shared `.xdata`.
        m.functions.push(make_fn(
            3,
            "plain_gcc_a",
            Linkage::Global,
            vec![0x90; 16],
            16,
            Some(UnwindRecord::CoffGccSeh {
                base: win64_base_40(),
                handler: None,
                lsda: None,
            }),
        ));
        m.functions.push(make_fn(
            4,
            "plain_gcc_b",
            Linkage::Global,
            vec![0x90; 16],
            16,
            Some(UnwindRecord::CoffGccSeh {
                base: win64_base_40(),
                handler: None,
                lsda: None,
            }),
        ));

        let bytes = write_object(&target, &m, &ObjectOptions::default())
            .unwrap_or_else(|e| panic!("{triple}: write_object failed: {e}"));
        let parsed = File::parse(bytes.as_slice()).expect("COFF parse");

        // No `.eh_frame` or `.gcc_except_table` on COFF GCC SEH.
        assert!(parsed.section_by_name(".eh_frame").is_none());
        assert!(parsed.section_by_name(".gcc_except_table").is_none());

        let pdata = parsed.section_by_name(".pdata").expect("missing .pdata");
        let xdata = parsed.section_by_name(".xdata").expect("missing .xdata");
        let pdata_bytes = pdata.data().unwrap();
        let xdata_bytes = xdata.data().unwrap();
        assert_eq!(pdata_bytes.len(), 4 * 12, "{triple}: expected 4 RUNTIME_FUNCTION entries");

        let pdata_relocs: Vec<_> = pdata.relocations().collect();
        assert_eq!(pdata_relocs.len(), 4 * 3);
        for (_, rel) in &pdata_relocs {
            assert_eq!(
                rel.flags(),
                RelocationFlags::Coff {
                    typ: coff::IMAGE_REL_AMD64_ADDR32NB
                }
            );
        }

        // Locate each function's `.xdata` offset from `.pdata` (word 2 implicit addend).
        let mut fn_xdata_off = std::collections::HashMap::new();
        for idx in 0..4usize {
            let begin_off = (idx * 12) as u64;
            let (_, begin_rel) = pdata_relocs
                .iter()
                .find(|(off, _)| *off == begin_off)
                .expect("missing BeginAddress reloc");
            let fn_name = reloc_symbol_name(&parsed, begin_rel.target()).unwrap();
            let x_off = u32::from_le_bytes(
                pdata_bytes[idx * 12 + 8..idx * 12 + 12].try_into().unwrap(),
            ) as usize;
            fn_xdata_off.insert(fn_name, x_off);
        }

        // Plain functions deduplicate into the exact same `.xdata` entry.
        assert_eq!(fn_xdata_off["plain_gcc_a"], fn_xdata_off["plain_gcc_b"]);

        // Inspect `eh_typed_fn` `.xdata`:
        //   UNWIND_INFO header (4B) + 1 AllocSmall code (2B) + 2B align pad = 8B
        //   ExceptionHandler RVA (4B, ADDR32NB -> `__gcc_personality_seh0`)
        //   Inline Itanium LSDA starting at `off + 12`:
        //     [0] = 0xff (LPStart = omit)
        //     [1] = 0x1b (TType = DW_EH_PE_pcrel | DW_EH_PE_sdata4)
        //     ULEB128 TTypeOffset -> TTypeBase pointing immediately past 2 reversed 4-byte TType entries:
        //       entry[-2] (type_table[1] = None catch-all) = 0x0000_0000, no reloc
        //       entry[-1] (type_table[0] = Some(my_rtti_typeinfo)) = 0x0000_0004 (+4) + IMAGE_REL_AMD64_REL32!
        let typed_off = fn_xdata_off["eh_typed_fn"];
        let ver_flags = xdata_bytes[typed_off];
        assert_eq!(ver_flags & 0x07, 1, "UNWIND_INFO version must be 1");
        let flags = ver_flags >> 3;
        assert_eq!(flags, 0x03, "expected UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER");
        assert_eq!(xdata_bytes[typed_off + 1], 4, "prolog_size");
        assert_eq!(xdata_bytes[typed_off + 2], 1, "count_of_codes");

        let handler_off = (typed_off + 8) as u64;
        let xdata_relocs: Vec<_> = xdata.relocations().collect();
        let (_, h_rel) = xdata_relocs
            .iter()
            .find(|(off, _)| *off == handler_off)
            .expect("missing ExceptionHandler relocation");
        assert_eq!(
            h_rel.flags(),
            RelocationFlags::Coff {
                typ: coff::IMAGE_REL_AMD64_ADDR32NB
            }
        );
        assert_eq!(
            reloc_symbol_name(&parsed, h_rel.target()),
            Some("__gcc_personality_seh0")
        );

        let lsda_off = typed_off + 12;
        assert_eq!(xdata_bytes[lsda_off], DW_EH_PE_OMIT);
        assert_eq!(xdata_bytes[lsda_off + 1], DW_EH_PE_PCREL_SDATA4);
        let (ttype_rel_off, uleb_len) = decode_uleb128(&xdata_bytes[lsda_off + 2..]);
        let cs_enc_pos = lsda_off + 2 + uleb_len;
        assert_eq!(xdata_bytes[cs_enc_pos], DW_EH_PE_ULEB128);
        let ttype_base = cs_enc_pos + (ttype_rel_off as usize);
        assert_eq!(ttype_base % 4, 0, "TTypeBase must be 4-byte aligned");

        // Reversed type_table slots immediately preceding TTypeBase:
        // slot -2 (`ttype_base - 8`): `None` catch-all -> raw 0, NO reloc
        // slot -1 (`ttype_base - 4`): `Some(typeinfo)` -> raw +4, IMAGE_REL_AMD64_REL32
        let catchall_slot = ttype_base - 8;
        let typed_slot = ttype_base - 4;
        assert_eq!(
            u32::from_le_bytes(xdata_bytes[catchall_slot..catchall_slot + 4].try_into().unwrap()),
            0
        );
        assert!(
            !xdata_relocs.iter().any(|(off, _)| *off == catchall_slot as u64),
            "catch-all TType slot must have no relocation"
        );
        assert_eq!(
            i32::from_le_bytes(xdata_bytes[typed_slot..typed_slot + 4].try_into().unwrap()),
            4,
            "COFF REL32 TType slot must carry implicit +4 addend for DW_EH_PE_pcrel"
        );
        let (_, tt_rel) = xdata_relocs
            .iter()
            .find(|(off, _)| *off == typed_slot as u64)
            .expect("missing TType REL32 relocation");
        assert_eq!(
            tt_rel.flags(),
            RelocationFlags::Coff {
                typ: coff::IMAGE_REL_AMD64_REL32
            }
        );
        assert_eq!(
            reloc_symbol_name(&parsed, tt_rel.target()),
            Some("my_rtti_typeinfo")
        );

        // Inspect `eh_cleanup_fn`: inherited personality + TType=omit (0xff) + CallSite=uleb128.
        let cleanup_off = fn_xdata_off["eh_cleanup_fn"];
        assert_eq!(xdata_bytes[cleanup_off] >> 3, 0x03);
        let (_, ch_rel) = xdata_relocs
            .iter()
            .find(|(off, _)| *off == (cleanup_off + 8) as u64)
            .expect("missing cleanup handler relocation");
        assert_eq!(
            reloc_symbol_name(&parsed, ch_rel.target()),
            Some("__gcc_personality_seh0")
        );
        assert_eq!(xdata_bytes[cleanup_off + 12], DW_EH_PE_OMIT);
        assert_eq!(xdata_bytes[cleanup_off + 13], DW_EH_PE_OMIT);
        assert_eq!(xdata_bytes[cleanup_off + 14], DW_EH_PE_ULEB128);
    }
}

// =============================================================================
// 2. AArch64 Windows `gnullvm`: Packed unpacking, >1 MiB fragments, inline LSDA
// =============================================================================

#[test]
fn coff_gcc_seh_arm64_packed_unpack_and_large_function_fragments() {
    let target = TargetSpec::parse("aarch64-pc-windows-gnullvm").unwrap();
    let mut m = ObjectModule::new(target);

    let pers_id = ObjSymbolId(200);
    let typeinfo_id = ObjSymbolId(201);
    m.extern_symbols.push(make_sym(
        pers_id.0,
        "__gcc_personality_seh0",
        Linkage::External,
        SymbolKind::Function,
    ));
    m.data.push(make_rodata(
        typeinfo_id.0,
        "arm64_rtti_ti",
        Linkage::Global,
        vec![0x55; 8],
        true,
    ));

    // (a) Packed ARM64 unwind with GCC SEH handler + LSDA -> unpacked into extended `.xdata` (`X=1`).
    let packed = pack_arm64(1, 8, 0, 2, false, 3, 4); // CR=3, RegI=2, 64B frame, 32B code
    m.functions.push(make_fn(
        1,
        "arm64_packed_eh",
        Linkage::Global,
        vec![0u8; 32],
        4,
        Some(UnwindRecord::CoffGccSeh {
            base: CoffGccUnwindBase::WinArm64(WinArm64UnwindData::Packed(packed)),
            handler: Some(pers_id),
            lsda: Some(sample_typed_and_catchall_lsda(typeinfo_id, 32)),
        }),
    ));

    // (b) Plain Packed ARM64 CoffGccSeh (no handler, no LSDA) -> stays packed directly in `.pdata`!
    let plain_packed = pack_arm64(1, 4, 0, 0, false, 0, 2);
    m.functions.push(make_fn(
        2,
        "arm64_packed_plain",
        Linkage::Global,
        vec![0u8; 16],
        4,
        Some(UnwindRecord::CoffGccSeh {
            base: CoffGccUnwindBase::WinArm64(WinArm64UnwindData::Packed(plain_packed)),
            handler: None,
            lsda: None,
        }),
    ));

    // (c) > 1 MiB ARM64 Extended function with GCC SEH -> splits into 2 fragments, each with X=1 + LSDA!
    const MAX_FRAG: usize = 0x3_ffff * 4;
    let big_len = MAX_FRAG + 64;
    m.functions.push(make_fn(
        3,
        "arm64_giant_eh",
        Linkage::Global,
        vec![0u8; big_len],
        4,
        Some(UnwindRecord::CoffGccSeh {
            base: CoffGccUnwindBase::WinArm64(WinArm64UnwindData::Extended {
                epilog_in_header: false,
                epilog_scopes: vec![
                    WinArm64EpilogScope {
                        start_offset: 0x40,
                        start_index: 0,
                    },
                    WinArm64EpilogScope {
                        start_offset: (MAX_FRAG + 32) as u32,
                        start_index: 0,
                    },
                ],
                unwind_codes: vec![0x04, 0xe4],
            }),
            handler: Some(pers_id),
            lsda: Some(sample_typed_and_catchall_lsda(typeinfo_id, big_len as u32)),
        }),
    ));

    let bytes = write_object(&target, &m, &ObjectOptions::default())
        .expect("ARM64 gnullvm COFF GCC SEH emission failed");
    let parsed = File::parse(bytes.as_slice()).expect("ARM64 COFF parse");

    let pdata = parsed.section_by_name(".pdata").expect("missing .pdata");
    let xdata = parsed.section_by_name(".xdata").expect("missing .xdata");
    let pdata_bytes = pdata.data().unwrap();
    let xdata_bytes = xdata.data().unwrap();
    // 1 entry (arm64_packed_eh) + 1 entry (arm64_packed_plain) + 2 entries (arm64_giant_eh) = 4 entries * 8B.
    assert_eq!(pdata_bytes.len(), 4 * 8);

    let pdata_relocs: Vec<_> = pdata.relocations().collect();
    let xdata_relocs: Vec<_> = xdata.relocations().collect();

    // Verify all `.pdata` relocs are `IMAGE_REL_ARM64_ADDR32NB`.
    for (_, rel) in &pdata_relocs {
        assert_eq!(
            rel.flags(),
            RelocationFlags::Coff {
                typ: coff::IMAGE_REL_ARM64_ADDR32NB
            }
        );
    }

    // Check `arm64_packed_plain` kept its packed word directly in `.pdata` with no second reloc.
    let plain_entry_idx = (0..4usize)
        .find(|&idx| {
            pdata_relocs
                .iter()
                .find(|(off, _)| *off == (idx * 8) as u64)
                .and_then(|(_, r)| reloc_symbol_name(&parsed, r.target()))
                == Some("arm64_packed_plain")
        })
        .expect("missing arm64_packed_plain .pdata entry");
    assert!(
        !pdata_relocs
            .iter()
            .any(|(off, _)| *off == (plain_entry_idx * 8 + 4) as u64),
        "plain packed ARM64 unwind must not reference .xdata"
    );
    assert_eq!(
        u32::from_le_bytes(
            pdata_bytes[plain_entry_idx * 8 + 4..plain_entry_idx * 8 + 8]
                .try_into()
                .unwrap()
        ),
        plain_packed
    );

    // Check `arm64_packed_eh` and both `arm64_giant_eh` fragments have `X=1` in `.xdata`,
    // `IMAGE_REL_ARM64_ADDR32NB` to `__gcc_personality_seh0`, and `IMAGE_REL_ARM64_REL32`
    // with implicit `+4` addend to `arm64_rtti_ti`!
    let handler_relocs: Vec<_> = xdata_relocs
        .iter()
        .filter(|(_, r)| reloc_symbol_name(&parsed, r.target()) == Some("__gcc_personality_seh0"))
        .collect();
    assert_eq!(
        handler_relocs.len(),
        3,
        "expected 3 handler relocs (1 packed_eh + 2 giant_eh fragments)"
    );
    for &(off, rel) in &handler_relocs {
        assert_eq!(
            rel.flags(),
            RelocationFlags::Coff {
                typ: coff::IMAGE_REL_ARM64_ADDR32NB
            }
        );
        // Inline LSDA immediately follows the 4-byte ExceptionHandler RVA.
        let lsda_off = (*off as usize) + 4;
        assert_eq!(xdata_bytes[lsda_off], DW_EH_PE_OMIT);
        assert_eq!(xdata_bytes[lsda_off + 1], DW_EH_PE_PCREL_SDATA4);
    }

    let ttype_relocs: Vec<_> = xdata_relocs
        .iter()
        .filter(|(_, r)| reloc_symbol_name(&parsed, r.target()) == Some("arm64_rtti_ti"))
        .collect();
    assert_eq!(ttype_relocs.len(), 3);
    for &(off, rel) in &ttype_relocs {
        assert_eq!(
            rel.flags(),
            RelocationFlags::Coff {
                typ: coff::IMAGE_REL_ARM64_REL32
            }
        );
        let slot = *off as usize;
        assert_eq!(
            i32::from_le_bytes(xdata_bytes[slot..slot + 4].try_into().unwrap()),
            4,
            "ARM64 COFF REL32 TType slot must carry +4 implicit addend"
        );
    }

    // Verify all 3 `.xdata` header words have `X = 1` (bit 20).
    for idx in 0..4usize {
        if idx == plain_entry_idx {
            continue;
        }
        let x_off = u32::from_le_bytes(
            pdata_bytes[idx * 8 + 4..idx * 8 + 8].try_into().unwrap(),
        ) as usize;
        let hdr = u32::from_le_bytes(xdata_bytes[x_off..x_off + 4].try_into().unwrap());
        assert_ne!(hdr & (1 << 20), 0, "expected X=1 handler bit in ARM64 .xdata header");
    }
}

// =============================================================================
// 3. COMDAT Associative `.pdata`/`.xdata` for Weak & Per-Symbol COMDAT CoffGccSeh
// =============================================================================

#[test]
fn coff_gcc_seh_comdat_groups_associate_pdata_and_xdata_on_x64_and_arm64() {
    for (triple, is_arm64) in [
        ("x86_64-pc-windows-gnu", false),
        ("aarch64-pc-windows-gnullvm", true),
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut m = ObjectModule::new(target);

        let pers_id = ObjSymbolId(50);
        let ti_id = ObjSymbolId(51);
        m.extern_symbols.push(make_sym(
            pers_id.0,
            "__gcc_personality_seh0",
            Linkage::External,
            SymbolKind::Function,
        ));
        m.data.push(make_rodata(
            ti_id.0,
            "comdat_ti",
            Linkage::Global,
            vec![1; 8],
            true,
        ));

        let make_unwind = || {
            let base = if is_arm64 {
                CoffGccUnwindBase::WinArm64(WinArm64UnwindData::Packed(pack_arm64(
                    1, 4, 0, 0, false, 0, 2,
                )))
            } else {
                win64_base_40()
            };
            UnwindRecord::CoffGccSeh {
                base,
                handler: Some(pers_id),
                lsda: Some(sample_typed_and_catchall_lsda(ti_id, 16)),
            }
        };

        m.functions.push(make_fn(
            1,
            "weak_eh_fn",
            Linkage::Weak,
            vec![0x90; 16],
            16,
            Some(make_unwind()),
        ));
        m.functions.push(make_fn(
            2,
            "global_comdat_eh_fn",
            Linkage::Global,
            vec![0x90; 16],
            16,
            Some(make_unwind()),
        ));

        let opts = ObjectOptions {
            unwind_info: true,
            emit_per_symbol_comdats: true,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let bytes = write_object(&target, &m, &opts).expect("COMDAT CoffGccSeh emit failed");
        let parsed = File::parse(bytes.as_slice()).expect("COMDAT COFF parse");

        for (fn_name, expected_kind) in [
            ("weak_eh_fn", ComdatKind::Any),
            ("global_comdat_eh_fn", ComdatKind::NoDuplicates),
        ] {
            let sym = parsed
                .symbols()
                .find(|s| s.name().ok() == Some(fn_name))
                .expect("missing function symbol");
            let text_sec = sym.section_index().expect("missing section index");
            let comdat = parsed
                .comdats()
                .find(|c| c.sections().any(|s| s == text_sec))
                .unwrap_or_else(|| panic!("{triple}/{fn_name}: missing COMDAT group"));
            assert_eq!(comdat.kind(), expected_kind, "{triple}/{fn_name}");
            let names: Vec<String> = comdat
                .sections()
                .map(|idx| parsed.section_by_index(idx).unwrap().name().unwrap().to_owned())
                .collect();
            assert!(
                names.iter().any(|n| n.starts_with(".pdata")),
                "{triple}/{fn_name}: expected associative .pdata in {names:?}"
            );
            assert!(
                names.iter().any(|n| n.starts_with(".xdata")),
                "{triple}/{fn_name}: expected associative .xdata in {names:?}"
            );
        }
    }
}

// =============================================================================
// 4. COFF BigObj (`> 65,279` sections) with `CoffGccSeh` + `REL32` +4 LSDA
// =============================================================================

#[test]
fn coff_bigobj_gcc_seh_emits_associative_xdata_and_rel32_plus4() {
    const NUM_FUNCS: u32 = 65_600;
    let target = TargetSpec::parse("x86_64-pc-windows-gnullvm").unwrap();
    let mut m = ObjectModule::new(target);

    let pers_id = ObjSymbolId(NUM_FUNCS + 10);
    let ti_id = ObjSymbolId(NUM_FUNCS + 11);
    m.extern_symbols.push(make_sym(
        pers_id.0,
        "__gcc_personality_seh0",
        Linkage::External,
        SymbolKind::Function,
    ));
    m.data.push(make_rodata(
        ti_id.0,
        "bigobj_rtti_ti",
        Linkage::Global,
        vec![0x77; 8],
        true,
    ));

    m.functions.reserve(NUM_FUNCS as usize);
    for i in 0..NUM_FUNCS {
        let is_last = i + 1 == NUM_FUNCS;
        let name = format!("gnu_fn_{i:05}");
        let (bytes, unwind) = if is_last {
            (
                vec![0x90; 24],
                Some(UnwindRecord::CoffGccSeh {
                    base: win64_base_40(),
                    handler: Some(pers_id),
                    lsda: Some(sample_typed_and_catchall_lsda(ti_id, 24)),
                }),
            )
        } else {
            (vec![0xc3], None)
        };
        m.functions
            .push(make_fn(i + 1, &name, Linkage::Global, bytes, 16, unwind));
    }

    let opts = ObjectOptions {
        unwind_info: true,
        emit_per_symbol_comdats: true,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };
    let bytes = write_object(&target, &m, &opts).expect("BigObj CoffGccSeh emit failed");
    let mut stream = Cursor::new(Vec::new());
    write_object_to(&target, &m, &opts, &mut stream).expect("BigObj stream emit failed");
    assert_eq!(stream.into_inner(), bytes, "BigObj streaming must be bit-identical");

    assert_eq!(u16::from_le_bytes([bytes[0], bytes[1]]), 0x0000);
    assert_eq!(u16::from_le_bytes([bytes[2], bytes[3]]), 0xffff);
    assert_eq!(
        u16::from_le_bytes([bytes[6], bytes[7]]),
        coff::IMAGE_FILE_MACHINE_AMD64
    );

    let parsed = File::parse(bytes.as_slice()).expect("BigObj parse");
    let File::CoffBig(ref big) = parsed else {
        panic!("expected File::CoffBig");
    };

    let last_name = format!("gnu_fn_{:05}", NUM_FUNCS - 1);
    let last_sym = big
        .symbols()
        .find(|s| s.name().ok() == Some(last_name.as_str()))
        .expect("missing final BigObj function");
    let last_sec_idx = last_sym.section_index().expect("final function section");
    assert!(last_sec_idx.0 > 65_536);

    let symtab = big.coff_symbol_table();
    let mut assoc_pdata = None;
    let mut assoc_xdata = None;
    for (sym_idx, raw_sym) in symtab.iter() {
        if raw_sym.has_aux_section() {
            let aux = symtab.aux_section(sym_idx).expect("missing section aux");
            if aux.selection == coff::IMAGE_COMDAT_SELECT_ASSOCIATIVE {
                let full = u32::from(aux.number.get(LittleEndian))
                    | (u32::from(aux.high_number.get(LittleEndian)) << 16);
                if full as usize == last_sec_idx.0 {
                    let assoc_idx = raw_sym.section().expect("assoc section index");
                    let name = big.section_by_index(assoc_idx).unwrap().name().unwrap();
                    assert_eq!(
                        big.symbol_by_index(sym_idx).unwrap().flags(),
                        SymbolFlags::CoffSection {
                            selection: coff::IMAGE_COMDAT_SELECT_ASSOCIATIVE,
                            associative_section: Some(last_sec_idx),
                        }
                    );
                    if name.starts_with(".pdata") {
                        assoc_pdata = Some(assoc_idx);
                    } else if name.starts_with(".xdata") {
                        assoc_xdata = Some(assoc_idx);
                    }
                }
            }
        }
    }
    let _pdata_idx = assoc_pdata.expect("missing associative .pdata for BigObj CoffGccSeh");
    let xdata_idx = assoc_xdata.expect("missing associative .xdata for BigObj CoffGccSeh");
    let xdata_sec = big.section_by_index(xdata_idx).unwrap();
    let xdata_bytes = xdata_sec.data().unwrap();
    let xdata_relocs: Vec<_> = xdata_sec.relocations().collect();

    let (_, h_rel) = xdata_relocs
        .iter()
        .find(|(off, _)| *off == 8)
        .expect("missing BigObj ExceptionHandler reloc");
    assert_eq!(
        h_rel.flags(),
        RelocationFlags::Coff {
            typ: coff::IMAGE_REL_AMD64_ADDR32NB
        }
    );
    let (tt_off, tt_rel) = xdata_relocs
        .iter()
        .find(|(_, r)| {
            r.flags()
                == RelocationFlags::Coff {
                    typ: coff::IMAGE_REL_AMD64_REL32
                }
        })
        .expect("missing BigObj TType REL32 reloc");
    let slot = *tt_off as usize;
    assert_eq!(
        i32::from_le_bytes(xdata_bytes[slot..slot + 4].try_into().unwrap()),
        4,
        "BigObj REL32 TType slot must carry +4 implicit addend"
    );
    let RelocationTarget::Symbol(tt_sym_idx) = tt_rel.target() else {
        panic!("expected symbol relocation target");
    };
    assert_eq!(
        big.symbol_by_index(tt_sym_idx).unwrap().name().unwrap(),
        "bigobj_rtti_ti"
    );
}

// =============================================================================
// 5. Debug Info: Auto -> DWARF on Windows GNU, Explicit CodeView -> S_FRAMEPROC
// =============================================================================

#[test]
fn coff_gcc_seh_debug_auto_selects_dwarf_and_codeview_emits_frameproc() {
    for (triple, is_arm64, expected_frame_bytes) in [
        ("x86_64-pc-windows-gnu", false, 40u32),
        ("aarch64-pc-windows-gnullvm", true, 64u32),
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut m = ObjectModule::new(target);
        let pers_id = ObjSymbolId(10);
        m.extern_symbols.push(make_sym(
            pers_id.0,
            "__gcc_personality_seh0",
            Linkage::External,
            SymbolKind::Function,
        ));
        m.debug_info = Some(DebugInfo {
            producer: "whizzler-v2".into(),
            comp_dir: ".".into(),
            main_file: "src/lib.rs".into(),
            files: Vec::new(),
            dwarf_version: DwarfVersion::V4,
            emit_codeview: false,
            types: vec![DebugType::Primitive {
                id: DebugTypeId(1),
                name: "i32".into(),
                byte_size: 4,
                encoding: DebugBaseEncoding::Signed,
            }],
        });

        let unwind = if is_arm64 {
            UnwindRecord::CoffGccSeh {
                base: CoffGccUnwindBase::WinArm64(WinArm64UnwindData::Packed(pack_arm64(
                    1, 4, 0, 2, false, 3, 4,
                ))),
                handler: Some(pers_id),
                lsda: Some(ItaniumLsda {
                    call_sites: vec![ItaniumCallSite {
                        start: 0,
                        length: 8,
                        landing_pad: 8,
                        action: 0,
                    }],
                    actions: Vec::new(),
                    type_table: Vec::new(),
                    filter_table: Vec::new(),
                }),
            }
        } else {
            UnwindRecord::CoffGccSeh {
                base: win64_base_40(),
                handler: Some(pers_id),
                lsda: Some(ItaniumLsda {
                    call_sites: vec![ItaniumCallSite {
                        start: 0,
                        length: 8,
                        landing_pad: 8,
                        action: 0,
                    }],
                    actions: Vec::new(),
                    type_table: Vec::new(),
                    filter_table: Vec::new(),
                }),
            }
        };
        let mut f = make_fn(1, "dbg_gcc_seh_fn", Linkage::Global, vec![0x90; 16], 16, Some(unwind));
        f.line_entries.push(LineEntry {
            code_offset: 0,
            file_id: 0,
            line: 42,
            column: 1,
            is_stmt: true,
        });
        m.functions.push(f);

        // (a) `DebugFormat::Auto` on Windows GNU / gnullvm selects DWARF (no `.debug$S`).
        let auto_bytes = write_object(&target, &m, &ObjectOptions::default()).unwrap();
        let auto_parsed = File::parse(auto_bytes.as_slice()).unwrap();
        assert!(auto_parsed.section_by_name(".debug_info").is_some(), "{triple}");
        assert!(auto_parsed.section_by_name(".debug_line").is_some(), "{triple}");
        assert!(auto_parsed.section_by_name(".debug$S").is_none(), "{triple}");

        // (b) Explicit `DebugFormat::CodeView` emits `S_FRAMEPROC` (`0x1012`) summarizing CoffGccSeh.
        let cv_opts = ObjectOptions {
            debug_format: DebugFormat::CodeView,
            ..ObjectOptions::default()
        };
        let cv_bytes = write_object(&target, &m, &cv_opts).unwrap();
        let cv_parsed = File::parse(cv_bytes.as_slice()).unwrap();
        let ds = cv_parsed
            .section_by_name(".debug$S")
            .expect("missing .debug$S")
            .data()
            .unwrap();
        let subs = parse_debug_s_subsections(ds);
        let sym_body = subs.iter().find(|(k, _)| *k == DEBUG_S_SYMBOLS).unwrap().1;
        let (_, fp_body) = parse_sym_records(sym_body)
            .into_iter()
            .find(|(k, _)| *k == 0x1012)
            .expect("missing S_FRAMEPROC record for CoffGccSeh");
        let cb_frame = u32::from_le_bytes(fp_body[0..4].try_into().unwrap());
        let fp_flags = u32::from_le_bytes(fp_body[22..26].try_into().unwrap());
        assert_eq!(cb_frame, expected_frame_bytes, "{triple}: S_FRAMEPROC cbFrame mismatch");
        assert_eq!(
            fp_flags & (0x0000_0010 | 0x0000_0040),
            0x0000_0010 | 0x0000_0040,
            "{triple}: expected FRAMEPROC_HAS_EH | FRAMEPROC_HAS_SEH in S_FRAMEPROC"
        );
    }
}

// =============================================================================
// 6. Validation Failures for Invalid `CoffGccSeh` Records
// =============================================================================

#[test]
fn coff_gcc_seh_validation_rejects_mismatched_arch_format_and_malformed_records() {
    let x64_gnu = TargetSpec::parse("x86_64-pc-windows-gnu").unwrap();
    let arm64_gnu = TargetSpec::parse("aarch64-pc-windows-gnullvm").unwrap();
    let x64_elf = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let opts = ObjectOptions::default();

    // 1. Win64 base on ELF or ARM64 -> InvalidUnwindRecord.
    for target in [x64_elf, arm64_gnu] {
        let mut m = ObjectModule::new(target);
        m.functions.push(make_fn(
            1,
            "bad_base",
            Linkage::Global,
            vec![0x90; 16],
            16,
            Some(UnwindRecord::CoffGccSeh {
                base: win64_base_40(),
                handler: None,
                lsda: None,
            }),
        ));
        assert!(matches!(
            write_object(&target, &m, &opts),
            Err(ObjectError::InvalidUnwindRecord { .. })
        ));
    }

    // 2. WinArm64 base on x86_64 COFF -> InvalidUnwindRecord.
    {
        let mut m = ObjectModule::new(x64_gnu);
        m.functions.push(make_fn(
            1,
            "bad_arm64_on_x64",
            Linkage::Global,
            vec![0x90; 16],
            16,
            Some(UnwindRecord::CoffGccSeh {
                base: CoffGccUnwindBase::WinArm64(WinArm64UnwindData::Packed(pack_arm64(
                    1, 4, 0, 0, false, 0, 2,
                ))),
                handler: None,
                lsda: None,
            }),
        ));
        assert!(matches!(
            write_object(&x64_gnu, &m, &opts),
            Err(ObjectError::InvalidUnwindRecord { .. })
        ));
    }

    // 3. Undeclared handler -> UnresolvedSymbol.
    {
        let mut m = ObjectModule::new(x64_gnu);
        m.functions.push(make_fn(
            1,
            "missing_handler",
            Linkage::Global,
            vec![0x90; 16],
            16,
            Some(UnwindRecord::CoffGccSeh {
                base: win64_base_40(),
                handler: Some(ObjSymbolId(999)),
                lsda: None,
            }),
        ));
        assert!(matches!(
            write_object(&x64_gnu, &m, &opts),
            Err(ObjectError::UnresolvedSymbol { symbol: ObjSymbolId(999), .. })
        ));
    }

    // 4. LSDA present without handler or module.personality -> InvalidUnwindRecord.
    {
        let mut m = ObjectModule::new(x64_gnu);
        m.functions.push(make_fn(
            1,
            "lsda_no_handler",
            Linkage::Global,
            vec![0x90; 16],
            16,
            Some(UnwindRecord::CoffGccSeh {
                base: win64_base_40(),
                handler: None,
                lsda: Some(ItaniumLsda {
                    call_sites: vec![ItaniumCallSite {
                        start: 0,
                        length: 8,
                        landing_pad: 8,
                        action: 0,
                    }],
                    actions: Vec::new(),
                    type_table: Vec::new(),
                    filter_table: Vec::new(),
                }),
            }),
        ));
        assert!(matches!(
            write_object(&x64_gnu, &m, &opts),
            Err(ObjectError::InvalidUnwindRecord { .. })
        ));
    }

    // 5. Out-of-bounds LSDA call site -> InvalidUnwindRecord.
    {
        let mut m = ObjectModule::new(x64_gnu);
        m.extern_symbols.push(make_sym(
            10,
            "__gcc_personality_seh0",
            Linkage::External,
            SymbolKind::Function,
        ));
        m.functions.push(make_fn(
            1,
            "lsda_oob_cs",
            Linkage::Global,
            vec![0x90; 16],
            16,
            Some(UnwindRecord::CoffGccSeh {
                base: win64_base_40(),
                handler: Some(ObjSymbolId(10)),
                lsda: Some(ItaniumLsda {
                    call_sites: vec![ItaniumCallSite {
                        start: 8,
                        length: 32,
                        landing_pad: 0,
                        action: 0,
                    }],
                    actions: Vec::new(),
                    type_table: Vec::new(),
                    filter_table: Vec::new(),
                }),
            }),
        ));
        assert!(matches!(
            write_object(&x64_gnu, &m, &opts),
            Err(ObjectError::InvalidUnwindRecord { .. })
        ));
    }

    // 6. Undeclared type_table symbol inside CoffGccSeh LSDA -> UnresolvedSymbol.
    {
        let mut m = ObjectModule::new(x64_gnu);
        m.extern_symbols.push(make_sym(
            10,
            "__gcc_personality_seh0",
            Linkage::External,
            SymbolKind::Function,
        ));
        m.functions.push(make_fn(
            1,
            "lsda_missing_ti",
            Linkage::Global,
            vec![0x90; 16],
            16,
            Some(UnwindRecord::CoffGccSeh {
                base: win64_base_40(),
                handler: Some(ObjSymbolId(10)),
                lsda: Some(ItaniumLsda {
                    call_sites: vec![ItaniumCallSite {
                        start: 0,
                        length: 8,
                        landing_pad: 8,
                        action: 1,
                    }],
                    actions: vec![ItaniumAction {
                        type_filter: 1,
                        next_disp: 0,
                    }],
                    type_table: vec![Some(ObjSymbolId(888))],
                    filter_table: Vec::new(),
                }),
            }),
        ));
        assert!(matches!(
            write_object(&x64_gnu, &m, &opts),
            Err(ObjectError::UnresolvedSymbol { symbol: ObjSymbolId(888), .. })
        ));
    }

    // 7. Invalid Win64 frame_reg (> 15) and invalid unaligned WinArm64 code length.
    {
        let mut m = ObjectModule::new(x64_gnu);
        m.functions.push(make_fn(
            1,
            "bad_frame_reg",
            Linkage::Global,
            vec![0x90; 16],
            16,
            Some(UnwindRecord::CoffGccSeh {
                base: CoffGccUnwindBase::Win64 {
                    prolog_size: 4,
                    frame_reg: 16,
                    frame_offset: 0,
                    codes: Vec::new(),
                },
                handler: None,
                lsda: None,
            }),
        ));
        assert!(matches!(
            write_object(&x64_gnu, &m, &opts),
            Err(ObjectError::InvalidUnwindRecord { .. })
        ));
    }
    {
        let mut m = ObjectModule::new(arm64_gnu);
        m.functions.push(make_fn(
            1,
            "unaligned_arm64",
            Linkage::Global,
            vec![0u8; 15],
            4,
            Some(UnwindRecord::CoffGccSeh {
                base: CoffGccUnwindBase::WinArm64(WinArm64UnwindData::Extended {
                    epilog_in_header: true,
                    epilog_scopes: Vec::new(),
                    unwind_codes: vec![0x02, 0xe4],
                }),
                handler: None,
                lsda: None,
            }),
        ));
        assert!(matches!(
            write_object(&arm64_gnu, &m, &opts),
            Err(ObjectError::InvalidUnwindRecord { .. })
        ));
    }
}

// =============================================================================
// 7. Identical Code Folding & Rodata Folding Remap for `CoffGccSeh`
// =============================================================================

#[test]
fn coff_gcc_seh_folding_merges_identical_remaps_typeinfo_and_keeps_distinct_lsda() {
    let target = TargetSpec::parse("x86_64-pc-windows-gnu").unwrap();
    let mut m = ObjectModule::new(target);

    let pers_id = ObjSymbolId(100);
    m.extern_symbols.push(make_sym(
        pers_id.0,
        "__gcc_personality_seh0",
        Linkage::External,
        SymbolKind::Function,
    ));

    // Two identical non-address-significant rodata typeinfo blobs -> fold into one canonical symbol.
    let ti_a = ObjSymbolId(200);
    let ti_b = ObjSymbolId(201);
    let ti_distinct = ObjSymbolId(202);
    m.data.push(make_rodata(ti_a.0, "ti_dup_a", Linkage::Local, vec![0x42; 8], false));
    m.data.push(make_rodata(ti_b.0, "ti_dup_b", Linkage::Local, vec![0x42; 8], false));
    m.data.push(make_rodata(
        ti_distinct.0,
        "ti_distinct",
        Linkage::Local,
        vec![0x99; 8],
        false,
    ));

    let body = vec![0x48, 0x83, 0xec, 0x28, 0x90, 0x90, 0x90, 0x90, 0x48, 0x83, 0xc4, 0x28, 0xc3, 0x90, 0x90, 0x90];

    // `fold_a` and `fold_b` have identical bytes + semantically identical CoffGccSeh once `ti_dup_a`/`ti_dup_b` fold!
    let mut fn_a = make_fn(
        1,
        "fold_a",
        Linkage::Global,
        body.clone(),
        16,
        Some(UnwindRecord::CoffGccSeh {
            base: win64_base_40(),
            handler: Some(pers_id),
            lsda: Some(sample_typed_and_catchall_lsda(ti_a, 16)),
        }),
    );
    fn_a.address_significant = false;
    let mut fn_b = make_fn(
        2,
        "fold_b",
        Linkage::Global,
        body.clone(),
        16,
        Some(UnwindRecord::CoffGccSeh {
            base: win64_base_40(),
            handler: Some(pers_id),
            lsda: Some(sample_typed_and_catchall_lsda(ti_b, 16)),
        }),
    );
    fn_b.address_significant = false;

    // `distinct_lsda_fn` has identical machine bytes but a different type_table symbol -> MUST NOT fold!
    let mut fn_diff = make_fn(
        3,
        "distinct_lsda_fn",
        Linkage::Global,
        body,
        16,
        Some(UnwindRecord::CoffGccSeh {
            base: win64_base_40(),
            handler: Some(pers_id),
            lsda: Some(sample_typed_and_catchall_lsda(ti_distinct, 16)),
        }),
    );
    fn_diff.address_significant = false;

    // Reference all 3 functions from a table so local symbols stay alive and remapping is exercised.
    let mut table = make_rodata(300, "fn_table", Linkage::Global, vec![0u8; 24], true);
    table.relocs.extend([
        Relocation {
            offset: 0,
            symbol: ObjSymbolId(1),
            kind: RelocKind::CoffAddr64,
            addend: 0,
        },
        Relocation {
            offset: 8,
            symbol: ObjSymbolId(2),
            kind: RelocKind::CoffAddr64,
            addend: 0,
        },
        Relocation {
            offset: 16,
            symbol: ObjSymbolId(3),
            kind: RelocKind::CoffAddr64,
            addend: 0,
        },
    ]);
    m.data.push(table);
    m.functions.extend([fn_a, fn_b, fn_diff]);

    let opts = ObjectOptions {
        unwind_info: true,
        fold_identical: true,
        fold_rodata: true,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };
    let bytes = write_object(&target, &m, &opts).expect("folded CoffGccSeh emit failed");
    let parsed = File::parse(bytes.as_slice()).expect("folded COFF parse");

    let sym_addr = |name: &str| {
        parsed
            .symbols()
            .find(|s| s.name().ok() == Some(name))
            .unwrap_or_else(|| panic!("missing symbol {name}"))
            .address()
    };
    // `fold_a` and `fold_b` must share the exact same `.text` address, while `distinct_lsda_fn` stays separate!
    assert_eq!(sym_addr("fold_a"), sym_addr("fold_b"));
    assert_ne!(sym_addr("fold_a"), sym_addr("distinct_lsda_fn"));

    // Only 2 `.pdata` entries (one for folded `fold_a`/`fold_b`, one for `distinct_lsda_fn`).
    let pdata = parsed.section_by_name(".pdata").expect("missing .pdata");
    assert_eq!(pdata.data().unwrap().len(), 2 * 12);

    // Both surviving `.xdata` TType REL32 relocations point to valid defined symbols.
    let xdata = parsed.section_by_name(".xdata").expect("missing .xdata");
    let ttype_targets: Vec<&str> = xdata
        .relocations()
        .filter(|(_, r)| {
            r.flags()
                == RelocationFlags::Coff {
                    typ: coff::IMAGE_REL_AMD64_REL32
                }
        })
        .filter_map(|(_, r)| reloc_symbol_name(&parsed, r.target()))
        .collect();
    assert_eq!(ttype_targets.len(), 2);
    assert!(ttype_targets.contains(&"ti_distinct"));
    assert!(
        ttype_targets.contains(&"ti_dup_a") || ttype_targets.contains(&"ti_dup_b"),
        "expected canonical folded typeinfo target, got {ttype_targets:?}"
    );
}
