//! Tests for ELF64 PIC unwinding (`DW.ref.<sym>` indirect COMDAT slots),
//! per-symbol function/data sections (`emit_per_symbol_comdats`), COMDAT LSDA
//! `SHF_GROUP` attachment & post-reorder `SHT_GROUP` signature symbols,
//! `.init_array`/`.fini_array` `sh_entsize == 8`, and x86-64 TLS Local-Dynamic
//! (`TlsLdX86` / `Dtpoff32X86`) relocations.

use object::elf;
use object::read::elf::{ElfFile64, SectionHeader as _};
use object::{
    ComdatKind, Endianness, File, Object, ObjectComdat, ObjectSection, ObjectSymbol,
    RelocationFlags, RelocationTarget, SectionFlags, SymbolFlags,
};
use wz_obj::{
    CfiOp, DataObject, DebugFormat, DefinedFunction, ItaniumAction, ItaniumCallSite, ItaniumLsda,
    Linkage, ObjSymbolId, ObjectError, ObjectModule, ObjectOptions, RelocKind, Relocation,
    SectionKind, SymbolDecl, SymbolKind, UnwindRecord, Visibility, write_object,
};
use wz_target::TargetSpec;

const DW_EH_PE_INDIRECT_PCREL_SDATA4: u8 = 0x80 | 0x10 | 0x0b;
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
) -> DefinedFunction {
    DefinedFunction {
        symbol: make_sym(id, name, linkage, SymbolKind::Function),
        bytes,
        align,
        relocs: Vec::new(),
        unwind: None,
        cold: false,
        address_significant: false,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    }
}

fn make_data(
    id: u32,
    name: &str,
    linkage: Linkage,
    section: SectionKind,
    bytes: Vec<u8>,
    zero_fill_len: u64,
) -> DataObject {
    let kind = if matches!(section, SectionKind::TlsData | SectionKind::TlsBss) {
        SymbolKind::Tls
    } else {
        SymbolKind::Data
    };
    DataObject {
        symbol: make_sym(id, name, linkage, kind),
        section,
        bytes,
        zero_fill_len,
        align: 8,
        relocs: Vec::new(),
        address_significant: false,
        comdat: None,
        section_override: None,
    }
}

fn symtab_index_and_first_global(elf_file: &ElfFile64<'_, Endianness>) -> (u32, u32) {
    let endian = elf_file.endian();
    for (sec_idx, sh) in elf_file.elf_section_table().enumerate() {
        if sh.sh_type(endian) == elf::SHT_SYMTAB {
            return (sec_idx.0 as u32, sh.sh_info(endian));
        }
    }
    panic!("missing SHT_SYMTAB section");
}

#[test]
fn elf_eh_frame_and_lsda_use_indirect_dw_ref_comdat_slots() {
    let cases = [
        (
            "x86_64-unknown-linux-gnu",
            elf::R_X86_64_PC32,
            elf::R_X86_64_64,
            vec![0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xc3],
            16u32,
        ),
        (
            "aarch64-unknown-linux-gnu",
            elf::R_AARCH64_PREL32,
            elf::R_AARCH64_ABS64,
            vec![0x1f, 0x20, 0x03, 0xd5, 0xc0, 0x03, 0x5f, 0xd6],
            4u32,
        ),
    ];

    for (triple, expected_pcrel32, expected_abs64, code, align) in cases {
        let target = TargetSpec::parse(triple).unwrap();
        let mut module = ObjectModule::new(target);

        module.extern_symbols.push(make_sym(
            100,
            "rust_eh_personality",
            Linkage::External,
            SymbolKind::Function,
        ));
        module.extern_symbols.push(make_sym(
            101,
            "my_rtti_typeinfo",
            Linkage::External,
            SymbolKind::Data,
        ));

        let mut fn_a = make_fn(1, "fn_a", Linkage::Global, code.clone(), align);
        fn_a.address_significant = true;
        fn_a.unwind = Some(UnwindRecord::DwarfCfi {
            cfi_ops: vec![CfiOp::AdvanceLoc(4)],
            lsda: Some(ItaniumLsda {
                call_sites: vec![ItaniumCallSite {
                    start: 0,
                    length: 4,
                    landing_pad: 4,
                    action: 1,
                }],
                actions: vec![
                    ItaniumAction {
                        type_filter: 1,
                        next_disp: 1,
                    },
                    ItaniumAction {
                        type_filter: 2,
                        next_disp: 0,
                    },
                ],
                // Include both an RTTI symbol and a `None` catch-all entry.
                type_table: vec![Some(ObjSymbolId(101)), None],
                filter_table: Vec::new(),
            }),
            personality: Some(ObjSymbolId(100)),
        });

        let mut fn_b = make_fn(2, "fn_b", Linkage::Global, code, align);
        fn_b.unwind = Some(UnwindRecord::DwarfCfi {
            cfi_ops: vec![CfiOp::AdvanceLoc(4)],
            lsda: Some(ItaniumLsda {
                call_sites: vec![ItaniumCallSite {
                    start: 0,
                    length: 4,
                    landing_pad: 4,
                    action: 1,
                }],
                actions: vec![ItaniumAction {
                    type_filter: 1,
                    next_disp: 0,
                }],
                type_table: vec![Some(ObjSymbolId(101))],
                filter_table: Vec::new(),
            }),
            personality: Some(ObjSymbolId(100)),
        });

        module.functions.push(fn_a);
        module.functions.push(fn_b);

        let opts = ObjectOptions {
            unwind_info: true,
            emit_addrsig: true,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let bytes = write_object(&target, &module, &opts)
            .unwrap_or_else(|e| panic!("{triple}: emit failed: {e}"));
        let elf_file = ElfFile64::<Endianness>::parse(bytes.as_slice())
            .unwrap_or_else(|e| panic!("{triple}: parse failed: {e}"));
        let endian = elf_file.endian();
        let (symtab_idx, symtab_first_global) = symtab_index_and_first_global(&elf_file);

        // 1. Verify `.eh_frame` CIE personality uses `DW_EH_PE_INDIRECT | DW_EH_PE_PCREL | DW_EH_PE_SDATA4`
        //    targeting `DW.ref.rust_eh_personality`, and FDE pc_begin uses non-preemptible section symbols.
        let eh_sec = elf_file
            .section_by_name(".eh_frame")
            .unwrap_or_else(|| panic!("{triple}: missing .eh_frame"));
        let eh_data = eh_sec.data().unwrap();
        let mut saw_pers_reloc = false;
        let mut fde_section_relocs = 0usize;
        for (off, rel) in eh_sec.relocations() {
            assert_eq!(
                rel.flags(),
                RelocationFlags::Elf {
                    r_type: expected_pcrel32
                },
                "{triple}: unexpected .eh_frame reloc type at {off}"
            );
            let RelocationTarget::Symbol(sym_idx) = rel.target() else {
                panic!("{triple}: expected symbol target in .eh_frame");
            };
            let sym = elf_file.symbol_by_index(sym_idx).unwrap();
            if sym.name() == Ok("DW.ref.rust_eh_personality") {
                assert_eq!(rel.addend(), 0, "{triple}: personality addend must be 0");
                assert_eq!(
                    eh_data[(off - 1) as usize],
                    DW_EH_PE_INDIRECT_PCREL_SDATA4,
                    "{triple}: CIE personality encoding must be DW_EH_PE_INDIRECT|PCREL|SDATA4"
                );
                saw_pers_reloc = true;
            } else {
                assert_eq!(
                    sym.kind(),
                    object::SymbolKind::Section,
                    "{triple}: non-personality .eh_frame reloc must target STT_SECTION, got {:?}",
                    sym.name()
                );
                fde_section_relocs += 1;
            }
        }
        assert!(saw_pers_reloc, "{triple}: missing DW.ref.rust_eh_personality reloc in .eh_frame");
        // 2 functions * (pc_begin + lsda) = 4 section-relative FDE relocs.
        assert_eq!(fde_section_relocs, 4, "{triple}: expected 4 section-relative FDE relocs");

        // 2. Verify both `.gcc_except_table.fn_a` and `.gcc_except_table.fn_b` encode TType with
        //    `DW_EH_PE_INDIRECT | DW_EH_PE_PCREL | DW_EH_PE_SDATA4` targeting `DW.ref.my_rtti_typeinfo`.
        for lsda_name in [".gcc_except_table.fn_a", ".gcc_except_table.fn_b"] {
            let lsda_sec = elf_file
                .section_by_name(lsda_name)
                .unwrap_or_else(|| panic!("{triple}: missing {lsda_name}"));
            let lsda_data = lsda_sec.data().unwrap();
            assert_eq!(lsda_data[0], DW_EH_PE_OMIT, "{triple}: {lsda_name} LPStart");
            assert_eq!(
                lsda_data[1], DW_EH_PE_INDIRECT_PCREL_SDATA4,
                "{triple}: {lsda_name} TType encoding must be DW_EH_PE_INDIRECT|PCREL|SDATA4"
            );
            let rels: Vec<_> = lsda_sec.relocations().collect();
            assert_eq!(
                rels.len(),
                1,
                "{triple}: {lsda_name} should have exactly 1 RTTI reloc (catch-all has none)"
            );
            let (_, rel) = &rels[0];
            assert_eq!(
                rel.flags(),
                RelocationFlags::Elf {
                    r_type: expected_pcrel32
                }
            );
            assert_eq!(rel.addend(), 0);
            let RelocationTarget::Symbol(sym_idx) = rel.target() else {
                panic!("{triple}: expected symbol target in {lsda_name}");
            };
            let sym = elf_file.symbol_by_index(sym_idx).unwrap();
            assert_eq!(sym.name(), Ok("DW.ref.my_rtti_typeinfo"));
        }

        // 3. Verify deduplicated `.data.DW.ref.*` sections, hidden weak symbols, and SHT_GROUP COMDATs.
        assert_eq!(
            elf_file.comdats().count(),
            2,
            "{triple}: expected exactly 2 deduplicated DW.ref COMDAT groups"
        );
        for target_name in ["rust_eh_personality", "my_rtti_typeinfo"] {
            let dw_sym_name = format!("DW.ref.{target_name}");
            let dw_sec_name = format!(".data.{dw_sym_name}");

            let matching_secs: Vec<_> = elf_file
                .sections()
                .filter(|s| s.name().ok() == Some(dw_sec_name.as_str()))
                .collect();
            assert_eq!(
                matching_secs.len(),
                1,
                "{triple}: {dw_sec_name} must be deduplicated to 1 section"
            );
            let dw_sec = &matching_secs[0];
            assert_eq!(dw_sec.elf_section_header().sh_type(endian), elf::SHT_PROGBITS);
            assert_eq!(
                dw_sec.flags(),
                SectionFlags::Elf {
                    sh_flags: u64::from(elf::SHF_ALLOC | elf::SHF_WRITE | elf::SHF_GROUP),
                }
            );
            assert_eq!(dw_sec.align(), 8);
            assert_eq!(dw_sec.data().unwrap(), &[0u8; 8]);

            let sec_relocs: Vec<_> = dw_sec.relocations().collect();
            assert_eq!(sec_relocs.len(), 1, "{triple}: {dw_sec_name} must have 1 ABS64 reloc");
            let (rel_off, rel) = &sec_relocs[0];
            assert_eq!(*rel_off, 0);
            assert_eq!(
                rel.flags(),
                RelocationFlags::Elf {
                    r_type: expected_abs64
                }
            );
            assert_eq!(rel.addend(), 0);
            let RelocationTarget::Symbol(tgt_idx) = rel.target() else {
                panic!("{triple}: expected symbol target in {dw_sec_name}");
            };
            assert_eq!(
                elf_file.symbol_by_index(tgt_idx).unwrap().name(),
                Ok(target_name)
            );

            // Check hidden weak object symbol.
            let dw_sym = elf_file
                .symbol_by_name(&dw_sym_name)
                .unwrap_or_else(|| panic!("{triple}: missing symbol {dw_sym_name}"));
            assert_eq!(dw_sym.size(), 8);
            assert_eq!(dw_sym.section_index(), Some(dw_sec.index()));
            let SymbolFlags::Elf { st_info, st_other } = dw_sym.flags() else {
                panic!("{triple}: expected ELF symbol flags");
            };
            assert_eq!(st_info >> 4, elf::STB_WEAK, "{triple}: {dw_sym_name} must be STB_WEAK");
            assert_eq!(st_info & 0x0f, elf::STT_OBJECT, "{triple}: {dw_sym_name} must be STT_OBJECT");
            assert_eq!(st_other, elf::STV_HIDDEN, "{triple}: {dw_sym_name} must be STV_HIDDEN");

            // Check COMDAT SHT_GROUP header and membership.
            let comdat = elf_file
                .comdats()
                .find(|c| c.name().ok() == Some(dw_sym_name.as_str()))
                .unwrap_or_else(|| panic!("{triple}: missing COMDAT group {dw_sym_name}"));
            assert_eq!(comdat.kind(), ComdatKind::Any);
            let hdr = comdat.elf_section_header();
            assert_eq!(hdr.sh_type(endian), elf::SHT_GROUP);
            assert_eq!(hdr.sh_link(endian), symtab_idx);
            assert_eq!(hdr.sh_info(endian), dw_sym.index().0 as u32);
            assert!(hdr.sh_info(endian) >= symtab_first_global);
            assert_eq!(hdr.sh_entsize(endian), 4);
            let (grp_flag, members) = hdr.group(endian, bytes.as_slice()).unwrap().unwrap();
            assert_eq!(grp_flag, elf::GRP_COMDAT);
            assert_eq!(members.len(), 1);
            assert_eq!(members[0].get(endian) as usize, dw_sec.index().0);
        }

        // 4. DW.ref.* slots must NOT be listed in `.llvm_addrsig` (only `fn_a` is address_significant).
        let addrsig_data = elf_file
            .section_by_name(".llvm_addrsig")
            .unwrap()
            .data()
            .unwrap();
        let fn_a_idx = elf_file.symbol_by_name("fn_a").unwrap().index().0 as u64;
        let mut expected_addrsig = Vec::new();
        let mut v = fn_a_idx;
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            expected_addrsig.push(b);
            if v == 0 {
                break;
            }
        }
        assert_eq!(
            addrsig_data,
            expected_addrsig.as_slice(),
            "{triple}: .llvm_addrsig should contain only fn_a, never DW.ref.* slots"
        );
    }
}

#[test]
fn elf_per_symbol_sections_when_emit_per_symbol_comdats_enabled() {
    for triple in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut module = ObjectModule::new(target);

        let hot_fn = make_fn(1, "hot_fn", Linkage::Global, vec![0x90; 8], 16);
        let mut cold_fn = make_fn(2, "cold_fn", Linkage::Global, vec![0x90; 4], 16);
        cold_fn.cold = true;
        let mut override_fn = make_fn(3, "override_fn", Linkage::Global, vec![0x90; 4], 16);
        override_fn.section_override = Some(".text.custom_ov".to_owned());
        let mut comdat_fn = make_fn(4, "comdat_fn", Linkage::Weak, vec![0x90; 4], 16);
        comdat_fn.comdat = Some("comdat_fn".to_owned());
        module
            .functions
            .extend([hot_fn, cold_fn, override_fn, comdat_fn]);

        let mut custom_ov_data =
            make_data(19, "ov_data", Linkage::Global, SectionKind::Data, vec![9; 8], 0);
        custom_ov_data.section_override = Some(".data.explicit".to_owned());

        module.data.extend([
            make_data(10, "ro_sym", Linkage::Global, SectionKind::Rodata, vec![1; 8], 0),
            make_data(11, "relro_sym", Linkage::Global, SectionKind::DataRelRo, vec![2; 8], 0),
            make_data(12, "rw_sym", Linkage::Global, SectionKind::Data, vec![3; 8], 0),
            make_data(13, "bss_sym", Linkage::Global, SectionKind::Bss, Vec::new(), 32),
            make_data(14, "tdata_sym", Linkage::Global, SectionKind::TlsData, vec![4; 8], 0),
            make_data(15, "tbss_sym", Linkage::Global, SectionKind::TlsBss, Vec::new(), 16),
            make_data(16, "cstr_sym", Linkage::Local, SectionKind::RodataCString, b"hi\0".to_vec(), 0),
            make_data(17, "lit8_sym", Linkage::Local, SectionKind::Literal8, vec![5; 8], 0),
            make_data(18, "init_sym", Linkage::Local, SectionKind::InitArray, vec![0; 8], 0),
            custom_ov_data,
            make_data(20, "fini_sym", Linkage::Local, SectionKind::FiniArray, vec![0; 8], 0),
            make_data(
                21,
                "custom_sym",
                Linkage::Global,
                SectionKind::Custom(".my_custom".to_owned()),
                vec![6; 8],
                0,
            ),
        ]);

        // 1. With `emit_per_symbol_comdats = true` (even when `cold_section_split = false`).
        let split_opts = ObjectOptions {
            unwind_info: false,
            cold_section_split: false,
            emit_per_symbol_comdats: true,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let split_bytes = write_object(&target, &module, &split_opts).unwrap();
        let split_elf = ElfFile64::<Endianness>::parse(split_bytes.as_slice()).unwrap();

        assert!(
            split_elf.section_by_name(".text").is_none(),
            "{triple}: shared .text must not be emitted when emit_per_symbol_comdats=true"
        );
        let expected_placements = [
            ("hot_fn", ".text.hot_fn", false),
            ("cold_fn", ".text.unlikely.cold_fn", false),
            ("override_fn", ".text.custom_ov", false),
            ("comdat_fn", ".text.comdat_fn", true),
            ("ro_sym", ".rodata.ro_sym", false),
            ("relro_sym", ".data.rel.ro.relro_sym", false),
            ("rw_sym", ".data.rw_sym", false),
            ("bss_sym", ".bss.bss_sym", false),
            ("tdata_sym", ".tdata.tdata_sym", false),
            ("tbss_sym", ".tbss.tbss_sym", false),
            ("cstr_sym", ".rodata.str1.1", false),
            ("lit8_sym", ".rodata.cst8", false),
            ("init_sym", ".init_array", false),
            ("fini_sym", ".fini_array", false),
            ("ov_data", ".data.explicit", false),
            ("custom_sym", ".my_custom", false),
        ];
        for (sym_name, sec_name, expect_group) in expected_placements {
            let sym = split_elf
                .symbol_by_name(sym_name)
                .unwrap_or_else(|| panic!("{triple}: missing symbol {sym_name}"));
            let sec_idx = sym
                .section_index()
                .unwrap_or_else(|| panic!("{triple}: {sym_name} has no section"));
            let sec = split_elf.section_by_index(sec_idx).unwrap();
            assert_eq!(
                sec.name(),
                Ok(sec_name),
                "{triple}: symbol {sym_name} placed in wrong section"
            );
            let SectionFlags::Elf { sh_flags } = sec.flags() else {
                panic!("{triple}: expected ELF flags");
            };
            let has_group = (sh_flags & u64::from(elf::SHF_GROUP)) != 0;
            assert_eq!(
                has_group, expect_group,
                "{triple}: SHF_GROUP mismatch for {sec_name}"
            );
        }

        // Verify BSS/TBSS per-symbol sections preserve SHT_NOBITS and SHF_TLS.
        let endian = split_elf.endian();
        let bss_sec = split_elf.section_by_name(".bss.bss_sym").unwrap();
        assert_eq!(bss_sec.elf_section_header().sh_type(endian), elf::SHT_NOBITS);
        assert_eq!(bss_sec.size(), 32);
        let tbss_sec = split_elf.section_by_name(".tbss.tbss_sym").unwrap();
        assert_eq!(tbss_sec.elf_section_header().sh_type(endian), elf::SHT_NOBITS);
        assert_eq!(tbss_sec.size(), 16);
        assert!(matches!(
            tbss_sec.flags(),
            SectionFlags::Elf { sh_flags } if (sh_flags & u64::from(elf::SHF_TLS)) != 0
        ));

        // 2. With `emit_per_symbol_comdats = false`: non-COMDAT items remain in shared sections.
        let default_opts = ObjectOptions {
            unwind_info: false,
            cold_section_split: false,
            emit_per_symbol_comdats: false,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let def_bytes = write_object(&target, &module, &default_opts).unwrap();
        let def_elf = ElfFile64::<Endianness>::parse(def_bytes.as_slice()).unwrap();
        for (sym_name, sec_name) in [
            ("hot_fn", ".text"),
            ("cold_fn", ".text"),
            ("ro_sym", ".rodata"),
            ("relro_sym", ".data.rel.ro"),
            ("rw_sym", ".data"),
            ("bss_sym", ".bss"),
            ("tdata_sym", ".tdata"),
            ("tbss_sym", ".tbss"),
        ] {
            let sym = def_elf.symbol_by_name(sym_name).unwrap();
            let sec = def_elf.section_by_index(sym.section_index().unwrap()).unwrap();
            assert_eq!(
                sec.name(),
                Ok(sec_name),
                "{triple}: emit_per_symbol_comdats=false should keep {sym_name} in {sec_name}"
            );
        }
    }
}

#[test]
fn elf_comdat_lsda_shf_group_and_post_reorder_signature_symbol() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut module = ObjectModule::new(target);

    module.extern_symbols.push(make_sym(
        100,
        "rust_eh_personality",
        Linkage::External,
        SymbolKind::Function,
    ));
    module.extern_symbols.push(make_sym(
        101,
        "extern_group_key",
        Linkage::External,
        SymbolKind::Function,
    ));

    // Group 1: local helper sorts BEFORE weak signature function `weak_with_lsda`,
    // and `weak_with_lsda` carries an LSDA that MUST join the same COMDAT group.
    let mut helper = make_fn(1, "aaa_local_helper", Linkage::Local, vec![0xc3; 4], 16);
    helper.comdat = Some("weak_with_lsda".to_owned());

    let mut weak_fn = make_fn(2, "weak_with_lsda", Linkage::Weak, vec![0x90; 8], 16);
    weak_fn.comdat = Some("weak_with_lsda".to_owned());
    weak_fn.unwind = Some(UnwindRecord::DwarfCfi {
        cfi_ops: vec![CfiOp::AdvanceLoc(4)],
        lsda: Some(ItaniumLsda {
            call_sites: vec![ItaniumCallSite {
                start: 0,
                length: 4,
                landing_pad: 4,
                action: 0,
            }],
            actions: Vec::new(),
            type_table: Vec::new(),
            filter_table: Vec::new(),
        }),
        personality: Some(ObjSymbolId(100)),
    });

    // Group 2: COMDAT key `synthetic_group_key` has NO existing global/weak symbol in module.
    let mut local_only = make_fn(3, "local_only_member", Linkage::Local, vec![0xc3; 4], 16);
    local_only.comdat = Some("synthetic_group_key".to_owned());

    // Group 3: COMDAT key `extern_group_key` matches an existing external symbol.
    let mut ext_member = make_fn(4, "impl_under_extern_key", Linkage::Local, vec![0xc3; 4], 16);
    ext_member.comdat = Some("extern_group_key".to_owned());

    // Additional trailing local symbols to force local/global `.symtab` index reordering!
    let trailing_local_fn = make_fn(5, "zzz_local_non_comdat", Linkage::Local, vec![0xc3; 4], 16);
    module.functions.extend([
        helper,
        weak_fn,
        local_only,
        ext_member,
        trailing_local_fn,
    ]);
    module.data.push(make_data(
        6,
        "zzz_local_data",
        Linkage::Local,
        SectionKind::Rodata,
        vec![0xaa; 8],
        0,
    ));

    let opts = ObjectOptions {
        unwind_info: true,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };
    let bytes = write_object(&target, &module, &opts).expect("ELF emit failed");
    let elf_file = ElfFile64::<Endianness>::parse(bytes.as_slice()).expect("ELF parse failed");
    let endian = elf_file.endian();
    let (symtab_idx, symtab_first_global) = symtab_index_and_first_global(&elf_file);

    // 1. Group `weak_with_lsda`: contains `.text.aaa_local_helper`, `.text.weak_with_lsda`,
    //    AND `.gcc_except_table.weak_with_lsda` (all with SHF_GROUP), with `sh_info` pointing
    //    to the post-reorder `.symtab` index of `weak_with_lsda`.
    let weak_sig = elf_file.symbol_by_name("weak_with_lsda").unwrap();
    assert!(weak_sig.index().0 as u32 >= symtab_first_global);
    let grp1 = elf_file
        .comdats()
        .find(|c| c.name().ok() == Some("weak_with_lsda"))
        .expect("missing weak_with_lsda COMDAT group");
    let hdr1 = grp1.elf_section_header();
    assert_eq!(hdr1.sh_type(endian), elf::SHT_GROUP);
    assert_eq!(hdr1.sh_link(endian), symtab_idx);
    assert_eq!(hdr1.sh_info(endian), weak_sig.index().0 as u32);
    assert_eq!(hdr1.sh_entsize(endian), 4);
    let (flag1, _) = hdr1.group(endian, bytes.as_slice()).unwrap().unwrap();
    assert_eq!(flag1, elf::GRP_COMDAT);

    let grp1_sec_names: Vec<String> = grp1
        .sections()
        .map(|sid| {
            let sec = elf_file.section_by_index(sid).unwrap();
            let SectionFlags::Elf { sh_flags } = sec.flags() else {
                panic!("expected ELF section flags");
            };
            assert_ne!(
                sh_flags & u64::from(elf::SHF_GROUP),
                0,
                "section {:?} in COMDAT group must have SHF_GROUP",
                sec.name()
            );
            sec.name().unwrap().to_owned()
        })
        .collect();
    assert!(
        grp1_sec_names.contains(&".text.aaa_local_helper".to_owned()),
        "missing helper text section: {grp1_sec_names:?}"
    );
    assert!(
        grp1_sec_names.contains(&".text.weak_with_lsda".to_owned()),
        "missing weak_with_lsda text section: {grp1_sec_names:?}"
    );
    assert!(
        grp1_sec_names.contains(&".gcc_except_table.weak_with_lsda".to_owned()),
        "COMDAT function LSDA must be attached to the same SHT_GROUP: {grp1_sec_names:?}"
    );

    // 2. Group `synthetic_group_key`: dedicated hidden weak non-section signature symbol created.
    let grp2 = elf_file
        .comdats()
        .find(|c| c.name().ok() == Some("synthetic_group_key"))
        .expect("missing synthetic_group_key COMDAT group");
    let hdr2 = grp2.elf_section_header();
    assert_eq!(hdr2.sh_link(endian), symtab_idx);
    assert_eq!(hdr2.sh_entsize(endian), 4);
    assert!(hdr2.sh_info(endian) >= symtab_first_global);
    let synth_sym = elf_file.symbol_by_index(grp2.symbol()).unwrap();
    assert_eq!(synth_sym.name(), Ok("synthetic_group_key"));
    assert_ne!(synth_sym.kind(), object::SymbolKind::Section);
    assert!(!synth_sym.is_undefined());
    let SymbolFlags::Elf { st_info, st_other } = synth_sym.flags() else {
        panic!("expected ELF flags on synthetic COMDAT signature symbol");
    };
    assert_eq!(st_info >> 4, elf::STB_WEAK);
    assert_eq!(st_other, elf::STV_HIDDEN);
    let grp2_sec_names: Vec<String> = grp2
        .sections()
        .map(|sid| elf_file.section_by_index(sid).unwrap().name().unwrap().to_owned())
        .collect();
    assert_eq!(grp2_sec_names, vec![".text.local_only_member".to_owned()]);

    // 3. Group `extern_group_key`: reuses existing external symbol `extern_group_key`.
    let ext_sig = elf_file.symbol_by_name("extern_group_key").unwrap();
    let grp3 = elf_file
        .comdats()
        .find(|c| c.name().ok() == Some("extern_group_key"))
        .expect("missing extern_group_key COMDAT group");
    assert_eq!(grp3.elf_section_header().sh_info(endian), ext_sig.index().0 as u32);
    assert!(grp3.elf_section_header().sh_info(endian) >= symtab_first_global);
}

#[test]
fn elf_init_array_and_fini_array_have_sh_entsize_8() {
    for triple in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut module = ObjectModule::new(target);

        let ctor = make_fn(1, "my_ctor", Linkage::Global, vec![0x90; 4], 4);
        let dtor = make_fn(2, "my_dtor", Linkage::Global, vec![0x90; 4], 4);
        module.functions.extend([ctor, dtor]);

        let mut init_entry =
            make_data(10, "init_slot", Linkage::Local, SectionKind::InitArray, vec![0; 8], 0);
        init_entry.relocs.push(Relocation {
            offset: 0,
            symbol: ObjSymbolId(1),
            kind: RelocKind::Abs64,
            addend: 0,
        });

        let mut prio_init = make_data(
            11,
            "init_prio_slot",
            Linkage::Local,
            SectionKind::InitArray,
            vec![0; 8],
            0,
        );
        prio_init.section_override = Some(".init_array.00101".to_owned());
        prio_init.relocs.push(Relocation {
            offset: 0,
            symbol: ObjSymbolId(1),
            kind: RelocKind::Abs64,
            addend: 0,
        });

        let mut fini_entry =
            make_data(12, "fini_slot", Linkage::Local, SectionKind::FiniArray, vec![0; 8], 0);
        fini_entry.relocs.push(Relocation {
            offset: 0,
            symbol: ObjSymbolId(2),
            kind: RelocKind::Abs64,
            addend: 0,
        });

        module.data.extend([init_entry, prio_init, fini_entry]);

        let opts = ObjectOptions {
            unwind_info: false,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let bytes = write_object(&target, &module, &opts).unwrap();
        let elf_file = ElfFile64::<Endianness>::parse(bytes.as_slice()).unwrap();
        let endian = elf_file.endian();

        for (sec_name, expected_type) in [
            (".init_array", elf::SHT_INIT_ARRAY),
            (".init_array.00101", elf::SHT_INIT_ARRAY),
            (".fini_array", elf::SHT_FINI_ARRAY),
        ] {
            let sec = elf_file
                .section_by_name(sec_name)
                .unwrap_or_else(|| panic!("{triple}: missing {sec_name}"));
            let hdr = sec.elf_section_header();
            assert_eq!(hdr.sh_type(endian), expected_type, "{triple}: {sec_name} sh_type");
            assert_eq!(
                hdr.sh_entsize(endian),
                8,
                "{triple}: {sec_name} sh_entsize must be 8 (ELF64 pointer width)"
            );
            assert_eq!(
                sec.flags(),
                SectionFlags::Elf {
                    sh_flags: u64::from(elf::SHF_ALLOC | elf::SHF_WRITE),
                }
            );
        }
    }
}

#[test]
fn elf_x86_64_tls_ld_and_dtpoff32_roundtrip_and_validation() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut module = ObjectModule::new(target);

    module.data.push(make_data(
        10,
        "local_tls_var",
        Linkage::Local,
        SectionKind::TlsData,
        42u64.to_le_bytes().to_vec(),
        0,
    ));

    let mut f = make_fn(1, "tls_ld_access", Linkage::Global, vec![0x90; 32], 16);
    f.relocs = vec![
        Relocation {
            offset: 3,
            symbol: ObjSymbolId(10),
            kind: RelocKind::TlsLdX86,
            addend: 0,
        },
        Relocation {
            offset: 11,
            symbol: ObjSymbolId(10),
            kind: RelocKind::TlsLdX86,
            addend: 8,
        },
        Relocation {
            offset: 18,
            symbol: ObjSymbolId(10),
            kind: RelocKind::Dtpoff32X86,
            addend: 0,
        },
        Relocation {
            offset: 26,
            symbol: ObjSymbolId(10),
            kind: RelocKind::Dtpoff32X86,
            addend: 12,
        },
    ];
    module.functions.push(f);

    let opts = ObjectOptions {
        unwind_info: false,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };
    let bytes = write_object(&target, &module, &opts).expect("ELF TLS LD emit failed");
    let parsed = File::parse(bytes.as_slice()).expect("ELF TLS LD parse failed");
    let text = parsed.section_by_name(".text").expect("missing .text");
    let relocs: Vec<(u64, u32, i64)> = text
        .relocations()
        .map(|(off, r)| match r.flags() {
            RelocationFlags::Elf { r_type } => (off, r_type, r.addend()),
            other => panic!("unexpected reloc flags {other:?}"),
        })
        .collect();
    assert_eq!(
        relocs,
        vec![
            (3, elf::R_X86_64_TLSLD, -4),
            (11, elf::R_X86_64_TLSLD, 4),
            (18, elf::R_X86_64_DTPOFF32, 0),
            (26, elf::R_X86_64_DTPOFF32, 12),
        ]
    );

    // `TlsLdX86` with `i64::MIN` addend must fail validation cleanly (PC-bias underflow).
    let mut bad_addend = ObjectModule::new(target);
    bad_addend.extern_symbols.push(make_sym(
        2,
        "ext_tls",
        Linkage::External,
        SymbolKind::Tls,
    ));
    let mut bf = make_fn(1, "bad_tls_ld", Linkage::Global, vec![0x90; 16], 16);
    bf.relocs.push(Relocation {
        offset: 0,
        symbol: ObjSymbolId(2),
        kind: RelocKind::TlsLdX86,
        addend: i64::MIN,
    });
    bad_addend.functions.push(bf);
    assert!(matches!(
        write_object(&target, &bad_addend, &opts),
        Err(ObjectError::InvalidRelocationAddend { .. })
    ));

    // Both `TlsLdX86` and `Dtpoff32X86` must be rejected on non-(ELF, x86_64) targets.
    for bad_triple in [
        "aarch64-unknown-linux-gnu",
        "x86_64-apple-darwin",
        "x86_64-pc-windows-msvc",
    ] {
        let bad_target = TargetSpec::parse(bad_triple).unwrap();
        for kind in [RelocKind::TlsLdX86, RelocKind::Dtpoff32X86] {
            let mut m = ObjectModule::new(bad_target);
            m.extern_symbols.push(make_sym(
                2,
                "ext_tls",
                Linkage::External,
                SymbolKind::Tls,
            ));
            let mut tf = make_fn(1, "bad_target_fn", Linkage::Global, vec![0x90; 16], 4);
            tf.relocs.push(Relocation {
                offset: 0,
                symbol: ObjSymbolId(2),
                kind,
                addend: 0,
            });
            m.functions.push(tf);
            assert!(
                matches!(
                    write_object(&bad_target, &m, &opts),
                    Err(ObjectError::UnsupportedRelocation { .. })
                ),
                "{bad_triple}: {kind:?} should be rejected with UnsupportedRelocation"
            );
        }
    }
}
