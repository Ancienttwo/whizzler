use super::*;
use object::write::{Object, Relocation as WriteReloc, StandardSection, Symbol, SymbolSection};
use object::{
    Architecture, BinaryFormat, Endianness, RelocationEncoding, RelocationKind, SymbolFlags,
    SymbolScope,
};

#[test]
fn parses_real_msvc_map_format() {
    let map = r#"
 main

 Timestamp is 6b217e5d

 Preferred load address is 0000000140000000

 Address         Publics by Value              Rva+Base               Lib:Object

 0000:00000000       __AbsoluteZero             0000000000000000     <absolute>
 0001:00000010       my_public_fn               0000000140001010 f   app.obj
 0002:00000000       __imp_GetLastError         0000000140017000     kernel32:KERNEL32.dll

 Static symbols

 0001:00000040       _RNvCseS14_4main6helper    0000000140001040 f   app.obj
"#;
    let (base, syms) = parse_msvc_map(map, 0).unwrap();
    assert_eq!(base, 0x1_4000_0000);
    assert_eq!(syms.len(), 3);
    assert!(
        syms.iter()
            .any(|s| s.name == "my_public_fn" && s.rva == 0x1010)
    );
    assert!(
        syms.iter()
            .any(|s| s.name == "__imp_GetLastError" && s.rva == 0x17000)
    );
    assert!(
        syms.iter()
            .any(|s| s.name == "_RNvCseS14_4main6helper" && s.rva == 0x1040)
    );
}

#[test]
fn prepares_pe64_and_patches_delta_coff_with_trampoline_and_dir64_reloc() {
    let dir = std::env::temp_dir().join(format!("wz-pe-patch-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let src_exe = dir.join("base.prev");
    let map_path = dir.join("base.map");
    let prep_exe = dir.join("base.prev.prepared");
    let work_exe = dir.join("work.exe");
    let delta_obj = dir.join("delta.o");

    // Two functions in `.text`: `target_fn` at RVA 0x1000 (16 bytes), `base_callee` at RVA 0x1010 (16 bytes).
    let text = [0x90u8; 32];
    fs::write(&src_exe, make_synthetic_pe64(&text)).unwrap();
    fs::write(
        &map_path,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       target_fn                  0000000140001000 f   app.obj\n\
         0001:00000010       base_callee                0000000140001010 f   app.obj\n",
    )
    .unwrap();

    assert!(prepare_patchable_pe_base(&src_exe, &map_path, &prep_exe).unwrap());
    let symidx_path = prep_exe.with_extension("prepared.symidx");
    assert!(symidx_path.is_file());

    // Verify `PeBaseBinarySymbols` presence check.
    let base_syms = PeBaseBinarySymbols::open(&symidx_path).unwrap();
    let hits = base_syms.present_indices(&[b"target_fn", b"missing_fn", b"base_callee"]);
    assert_eq!(hits.len(), 2);
    assert!(hits.contains(&0));
    assert!(hits.contains(&2));

    // Build a synthetic delta COFF `.obj` defining `target_fn` (calling `base_callee` via REL32)
    // and a `.rdata` vtable holding an ADDR64 pointer to `target_fn`.
    let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let text_sec = obj.section_id(StandardSection::Text);
    let rdata_sec = obj.section_id(StandardSection::ReadOnlyData);
    let callee_sym = obj.add_symbol(Symbol {
        name: b"base_callee".to_vec(),
        value: 0,
        size: 0,
        kind: SymbolKind::Text,
        scope: SymbolScope::Dynamic,
        weak: false,
        section: SymbolSection::Undefined,
        flags: SymbolFlags::None,
    });
    // `e8 00 00 00 00 c3` (`call base_callee; ret`)
    let fn_off = obj.append_section_data(text_sec, &[0xE8, 0, 0, 0, 0, 0xC3], 16);
    let fn_sym = obj.add_symbol(Symbol {
        name: b"target_fn".to_vec(),
        value: fn_off,
        size: 6,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text_sec),
        flags: SymbolFlags::None,
    });
    obj.add_relocation(
        text_sec,
        WriteReloc {
            offset: fn_off + 1,
            symbol: callee_sym,
            addend: -4,
            flags: RelocationFlags::Generic {
                kind: RelocationKind::Relative,
                encoding: RelocationEncoding::Generic,
                size: 32,
            },
        },
    )
    .unwrap();
    let vt_off = obj.append_section_data(rdata_sec, &[0u8; 8], 8);
    obj.add_relocation(
        rdata_sec,
        WriteReloc {
            offset: vt_off,
            symbol: fn_sym,
            addend: 0,
            flags: RelocationFlags::Generic {
                kind: RelocationKind::Absolute,
                encoding: RelocationEncoding::Generic,
                size: 64,
            },
        },
    )
    .unwrap();
    fs::write(&delta_obj, obj.write().unwrap()).unwrap();

    fs::copy(&prep_exe, &work_exe).unwrap();
    let outcome = patch_pe_amd64_with_roots(
        &work_exe,
        &[delta_obj.as_path()],
        &["target_fn"],
        &symidx_path,
    )
    .unwrap();
    match outcome {
        PatchOutcome::Patched(rep) => {
            assert_eq!(rep.functions_trampolined, 1);
            assert!(rep.patch_segment_bytes >= 14);
        }
        PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
    }

    // Verify the patched PE: valid headers, E9 trampoline at .text+0, REL32 call target, ADDR64 + BASERELOC.
    let patched = fs::read(&work_exe).unwrap();
    let pe = PeInfo::parse(&patched).unwrap();
    let wztxt = pe.find_section(&WZTXT_NAME).unwrap();
    let wzdat = pe.find_section(&WZDAT_NAME).unwrap();
    let wzrel = pe.find_section(&WZREL_NAME).unwrap();

    // Check 5-byte E9 trampoline at .text offset 0x400 -> wztxt.virtual_address
    assert_eq!(patched[0x400], 0xE9);
    let tramp_disp = i32::from_le_bytes(patched[0x401..0x405].try_into().unwrap());
    assert_eq!(
        (0x1000i64 + 5 + tramp_disp as i64) as u32,
        wztxt.virtual_address
    );

    // Check call displacement inside .wztxt points to `base_callee` (RVA 0x1010)
    let wztxt_off = wztxt.pointer_to_raw_data as usize;
    assert_eq!(patched[wztxt_off], 0xE8);
    let call_disp =
        i32::from_le_bytes(patched[wztxt_off + 1..wztxt_off + 5].try_into().unwrap());
    assert_eq!(
        (wztxt.virtual_address as i64 + 5 + call_disp as i64) as u32,
        0x1010
    );

    // Check ADDR64 pointer in .wzdat holds `image_base + wztxt.virtual_address`
    let wzdat_off = wzdat.pointer_to_raw_data as usize;
    let vt_va = u64::from_le_bytes(patched[wzdat_off..wzdat_off + 8].try_into().unwrap());
    assert_eq!(vt_va, pe.image_base + wztxt.virtual_address as u64);

    // Check BASERELOC directory now points to `.wzrel` with extended size (12 original + 12 new DIR64 block).
    assert_eq!(pe.basereloc_rva, wzrel.virtual_address);
    assert_eq!(pe.basereloc_size, 24);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rejects_short_slot_and_unresolved_symbol_fail_closed() {
    let dir = std::env::temp_dir().join(format!("wz-pe-patch-fail-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let src_exe = dir.join("base.prev");
    let map_path = dir.join("base.map");
    let prep_exe = dir.join("base.prev.prepared");
    let work_exe = dir.join("work.exe");
    let delta_obj = dir.join("delta.o");

    // `tiny_fn` has only 3 bytes before `next_fn` (< 5-byte trampoline).
    fs::write(&src_exe, make_synthetic_pe64(&[0xC3; 16])).unwrap();
    fs::write(
        &map_path,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       tiny_fn                    0000000140001000 f   app.obj\n\
         0001:00000003       next_fn                    0000000140001003 f   app.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src_exe, &map_path, &prep_exe).unwrap());
    let symidx_path = prep_exe.with_extension("prepared.symidx");

    let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let text_sec = obj.section_id(StandardSection::Text);
    // 6-byte body (> 3-byte `tiny_fn` slot) cannot fit in-place and needs a 5-byte trampoline.
    let fn_off = obj.append_section_data(text_sec, &[0x90, 0x90, 0x90, 0x90, 0x90, 0xC3], 16);
    obj.add_symbol(Symbol {
        name: b"tiny_fn".to_vec(),
        value: fn_off,
        size: 6,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text_sec),
        flags: SymbolFlags::None,
    });
    fs::write(&delta_obj, obj.write().unwrap()).unwrap();

    fs::copy(&prep_exe, &work_exe).unwrap();
    let outcome =
        patch_pe_amd64_with_roots(&work_exe, &[delta_obj.as_path()], &["tiny_fn"], &symidx_path)
            .unwrap();
    assert!(matches!(outcome, PatchOutcome::Fallback(msg) if msg.contains("slot too small")));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mixed_delta_and_nondelta_objects_both_trampoline_and_emit_pdata() {
    let dir = std::env::temp_dir().join(format!("wz-pe-mixed-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let src_exe = dir.join("base.prev");
    let map_path = dir.join("base.map");
    let prep_exe = dir.join("base.prev.prepared");
    let work_exe = dir.join("work.exe");
    let delta_obj = dir.join("delta.o");
    let other_obj = dir.join("other.o");

    fs::write(&src_exe, make_synthetic_pe64(&[0x90; 64])).unwrap();
    fs::write(
        &map_path,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       delta_fn                   0000000140001000 f   a.obj\n\
         0001:00000010       other_fn                   0000000140001010 f   b.obj\n\
         0001:00000020       tail_fn                    0000000140001020 f   b.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src_exe, &map_path, &prep_exe).unwrap());
    let symidx_path = prep_exe.with_extension("prepared.symidx");

    // Object 1: delta_fn with `.pdata` + `.xdata`
    let mut obj1 = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let text1 = obj1.section_id(StandardSection::Text);
    let xdata1 = obj1.add_section(vec![], b".xdata".to_vec(), SectionKind::ReadOnlyData);
    let pdata1 = obj1.add_section(vec![], b".pdata".to_vec(), SectionKind::ReadOnlyData);
    let fn1_off = obj1.append_section_data(
        text1,
        &[0x48, 0x83, 0xEC, 0x28, 0x48, 0x83, 0xC4, 0x28, 0xC3],
        16,
    );
    let fn1_sym = obj1.add_symbol(Symbol {
        name: b"delta_fn".to_vec(),
        value: fn1_off,
        size: 9,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text1),
        flags: SymbolFlags::None,
    });
    let x1_off = obj1.append_section_data(
        xdata1,
        &[0x01, 0x04, 0x01, 0x00, 0x04, 0x42, 0x00, 0x00],
        4,
    );
    let x1_sym = obj1.add_symbol(Symbol {
        name: b"$unwind$delta_fn".to_vec(),
        value: x1_off,
        size: 8,
        kind: SymbolKind::Data,
        scope: SymbolScope::Compilation,
        weak: false,
        section: SymbolSection::Section(xdata1),
        flags: SymbolFlags::None,
    });
    let p1_off = obj1.append_section_data(pdata1, &[0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0], 4);
    for (rel_off, sym) in [
        (p1_off, fn1_sym),
        (p1_off + 4, fn1_sym),
        (p1_off + 8, x1_sym),
    ] {
        obj1.add_relocation(
            pdata1,
            WriteReloc {
                offset: rel_off,
                symbol: sym,
                addend: 0,
                flags: RelocationFlags::Coff {
                    typ: pe::IMAGE_REL_AMD64_ADDR32NB,
                },
            },
        )
        .unwrap();
    }
    fs::write(&delta_obj, obj1.write().unwrap()).unwrap();

    // Object 2: non-delta object editing `other_fn` (17 bytes > 16B slot -> trampolines into `.wztxt`)
    let mut obj2 = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let text2 = obj2.section_id(StandardSection::Text);
    let other_code = [
        0xB8, 42, 0, 0, 0, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xC3,
    ];
    let fn2_off = obj2.append_section_data(text2, &other_code, 16);
    obj2.add_symbol(Symbol {
        name: b"other_fn".to_vec(),
        value: fn2_off,
        size: other_code.len() as u64,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text2),
        flags: SymbolFlags::None,
    });
    fs::write(&other_obj, obj2.write().unwrap()).unwrap();

    fs::copy(&prep_exe, &work_exe).unwrap();
    let outcome = patch_pe_amd64_with_roots(
        &work_exe,
        &[delta_obj.as_path(), other_obj.as_path()],
        &["delta_fn"],
        &symidx_path,
    )
    .unwrap();
    match outcome {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 2),
        PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
    }

    let patched = fs::read(&work_exe).unwrap();
    let pe = PeInfo::parse(&patched).unwrap();
    let wztxt = pe.find_section(&WZTXT_NAME).unwrap();
    let wzpda = pe.find_section(&WZPDA_NAME).unwrap();
    // Both `delta_fn` (0x400) and `other_fn` (0x410) must be trampolined.
    assert_eq!(patched[0x400], 0xE9);
    assert_eq!(patched[0x410], 0xE9);
    // EXCEPTION directory points to `.wzpda` with 1 sorted RUNTIME_FUNCTION entry (12 B).
    assert_eq!(pe.exception_rva, wzpda.virtual_address);
    assert_eq!(pe.exception_size, 12);
    let pda_off = wzpda.pointer_to_raw_data as usize;
    let rf_begin = u32::from_le_bytes(patched[pda_off..pda_off + 4].try_into().unwrap());
    let rf_end = u32::from_le_bytes(patched[pda_off + 4..pda_off + 8].try_into().unwrap());
    assert_eq!(rf_begin, wztxt.virtual_address);
    assert_eq!(rf_end, wztxt.virtual_address + 9);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rejects_mutable_data_custom_sections_and_redefined_rdata_statics() {
    let dir = std::env::temp_dir().join(format!("wz-pe-sec-fail-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let src_exe = dir.join("base.prev");
    let map_path = dir.join("base.map");
    let prep_exe = dir.join("base.prev.prepared");
    let work_exe = dir.join("work.exe");

    fs::write(&src_exe, make_synthetic_pe64(&[0x90; 32])).unwrap();
    fs::write(
        &map_path,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       target_fn                  0000000140001000 f   a.obj\n\
         0001:00000010       tail_fn                    0000000140001010 f   a.obj\n\
         0002:00000000       EXPORTED_CONST             0000000140002000     a.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src_exe, &map_path, &prep_exe).unwrap());
    let symidx_path = prep_exe.with_extension("prepared.symidx");

    // Case 1: mutable `.data` section must fail closed.
    let obj_data = dir.join("data.o");
    let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let text = obj.section_id(StandardSection::Text);
    let data = obj.section_id(StandardSection::Data);
    let off = obj.append_section_data(text, &[0xC3], 16);
    obj.add_symbol(Symbol {
        name: b"target_fn".to_vec(),
        value: off,
        size: 1,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text),
        flags: SymbolFlags::None,
    });
    obj.append_section_data(data, &[1, 2, 3, 4], 4);
    fs::write(&obj_data, obj.write().unwrap()).unwrap();
    fs::copy(&prep_exe, &work_exe).unwrap();
    let out = patch_pe_amd64_with_roots(
        &work_exe,
        &[obj_data.as_path()],
        &["target_fn"],
        &symidx_path,
    )
    .unwrap();
    assert!(matches!(out, PatchOutcome::Fallback(m) if m.contains("mutable data/bss")));

    // Case 2: custom section (`.CRT$XCU`) must fail closed.
    let obj_crt = dir.join("crt.o");
    let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let text = obj.section_id(StandardSection::Text);
    let crt = obj.add_section(vec![], b".CRT$XCU".to_vec(), SectionKind::ReadOnlyData);
    let off = obj.append_section_data(text, &[0xC3], 16);
    obj.add_symbol(Symbol {
        name: b"target_fn".to_vec(),
        value: off,
        size: 1,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text),
        flags: SymbolFlags::None,
    });
    obj.append_section_data(crt, &[0u8; 8], 8);
    fs::write(&obj_crt, obj.write().unwrap()).unwrap();
    fs::copy(&prep_exe, &work_exe).unwrap();
    let out = patch_pe_amd64_with_roots(
        &work_exe,
        &[obj_crt.as_path()],
        &["target_fn"],
        &symidx_path,
    )
    .unwrap();
    assert!(matches!(out, PatchOutcome::Fallback(m) if m.contains("unsupported section")));

    // Case 3: redefining an exported `.rdata` symbol present in base PE must fail closed.
    let obj_rdata = dir.join("rdata.o");
    let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let text = obj.section_id(StandardSection::Text);
    let rdata = obj.section_id(StandardSection::ReadOnlyData);
    let off = obj.append_section_data(text, &[0xC3], 16);
    obj.add_symbol(Symbol {
        name: b"target_fn".to_vec(),
        value: off,
        size: 1,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text),
        flags: SymbolFlags::None,
    });
    let r_off = obj.append_section_data(rdata, &[2, 0, 0, 0], 4);
    obj.add_symbol(Symbol {
        name: b"EXPORTED_CONST".to_vec(),
        value: r_off,
        size: 4,
        kind: SymbolKind::Data,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(rdata),
        flags: SymbolFlags::None,
    });
    fs::write(&obj_rdata, obj.write().unwrap()).unwrap();
    fs::copy(&prep_exe, &work_exe).unwrap();
    let out = patch_pe_amd64_with_roots(
        &work_exe,
        &[obj_rdata.as_path()],
        &["target_fn"],
        &symidx_path,
    )
    .unwrap();
    assert!(matches!(out, PatchOutcome::Fallback(m) if m.contains("exported .rdata symbol")));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn duplicate_named_static_symbols_bound_slots_and_are_excluded() {
    let dir = std::env::temp_dir().join(format!("wz-pe-dupstat-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let src_exe = dir.join("base.prev");
    let map_path = dir.join("base.map");
    let prep_exe = dir.join("base.prev.prepared");

    fs::write(&src_exe, make_synthetic_pe64(&[0x90; 64])).unwrap();
    // `dup_static` appears twice at 0x1000 and 0x1013; `short_fn` at 0x1010 has only 3 bytes
    // before the second `dup_static` (0x1013).
    fs::write(
        &map_path,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000010       short_fn                   0000000140001010 f   a.obj\n\
         Static symbols\n\
         0001:00000000       dup_static                 0000000140001000 f   a.obj\n\
         0001:00000013       dup_static                 0000000140001013 f   b.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src_exe, &map_path, &prep_exe).unwrap());
    let symidx_path = prep_exe.with_extension("prepared.symidx");
    let symidx = PeBaseBinarySymbols::open(&symidx_path).unwrap();

    // Ambiguous duplicate-named static symbol must NOT resolve via `lookup_bytes`,
    // while `lookup_raw_bytes` marks it explicitly ambiguous so dead-root skipping never fires.
    assert!(symidx.lookup_bytes(b"dup_static").is_none());
    assert!(
        symidx
            .lookup_raw_bytes(b"dup_static")
            .is_some_and(SymLookup::ambiguous)
    );
    // `short_fn` slot size must be bounded by 0x1013 - 0x1010 = 3 bytes (not inflated!).
    let short_sym = symidx.lookup_bytes(b"short_fn").unwrap();
    assert_eq!(short_sym.slot_size, 3);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn encodes_5b_rel32_and_14b_wide_pe_trampolines_with_aslr_reloc_and_bounds() {
    let base = 0x0000_0001_4000_0000u64;

    // 1. Standard 5-byte `E9 rel32` when displacement fits i32 and !force_wide.
    let near = encode_pe_x86_64_trampoline(base, 0x1000, 0x3000, 5, false).unwrap();
    assert_eq!(near.bytes.len(), 5);
    assert_eq!(near.bytes[0], 0xE9);
    assert_eq!(
        i32::from_le_bytes(near.bytes[1..5].try_into().unwrap()),
        0x3000 - (0x1000 + 5)
    );
    assert_eq!(near.dir64_reloc_rva, None);
    assert!(encode_pe_x86_64_trampoline(base, 0x1000, 0x3000, 4, false).is_err());

    // 2. Explicit wide mode forces 14-byte `FF 25 00 00 00 00 <u64 target_va>` + DIR64 reloc.
    let forced = encode_pe_x86_64_trampoline(base, 0x1000, 0x3000, 14, true).unwrap();
    assert_eq!(forced.bytes.len(), 14);
    assert_eq!(&forced.bytes[0..6], &[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
    assert_eq!(
        u64::from_le_bytes(forced.bytes[6..14].try_into().unwrap()),
        base + 0x3000
    );
    assert_eq!(forced.dir64_reloc_rva, Some(0x1006));
    assert!(encode_pe_x86_64_trampoline(base, 0x1000, 0x3000, 13, true).is_err());

    // 3. Displacement > ±2 GiB (> i32::MAX) automatically upgrades to 14B wide trampoline.
    let far = encode_pe_x86_64_trampoline(base, 0x1000, 0x8000_2000, 16, false).unwrap();
    assert_eq!(far.bytes.len(), 14);
    assert_eq!(&far.bytes[0..6], &[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
    assert_eq!(
        u64::from_le_bytes(far.bytes[6..14].try_into().unwrap()),
        base + 0x8000_2000
    );
    assert_eq!(far.dir64_reloc_rva, Some(0x1006));
    assert!(encode_pe_x86_64_trampoline(base, 0x1000, 0x8000_2000, 13, false).is_err());
}

#[test]
fn patches_pe64_with_14b_wide_trampoline_and_aslr_dir64_relocation() {
    let dir = std::env::temp_dir().join(format!("wz-pe-wide-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let src_exe = dir.join("base.prev");
    let map_path = dir.join("base.map");
    let prep_exe = dir.join("base.prev.prepared");
    let work_exe = dir.join("work.exe");
    let delta_obj = dir.join("delta.o");

    // `wide_fn` at RVA 0x1000 (16B slot), `short_fn` at RVA 0x1010 (10B slot), `tail_fn` at RVA 0x101A.
    fs::write(&src_exe, make_synthetic_pe64(&[0x90; 64])).unwrap();
    fs::write(
        &map_path,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       wide_fn                    0000000140001000 f   app.obj\n\
         0001:00000010       short_fn                   0000000140001010 f   app.obj\n\
         0001:0000001A       tail_fn                    000000014000101A f   app.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src_exe, &map_path, &prep_exe).unwrap());
    let symidx_path = prep_exe.with_extension("prepared.symidx");

    // Delta object defining `wide_fn`.
    let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let text_sec = obj.section_id(StandardSection::Text);
    let fn_off = obj.append_section_data(text_sec, &[0xB8, 99, 0, 0, 0, 0xC3], 16);
    obj.add_symbol(Symbol {
        name: b"wide_fn".to_vec(),
        value: fn_off,
        size: 6,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text_sec),
        flags: SymbolFlags::None,
    });
    fs::write(&delta_obj, obj.write().unwrap()).unwrap();

    fs::copy(&prep_exe, &work_exe).unwrap();
    let out = patch_pe_amd64_with_options(
        &work_exe,
        &[delta_obj.as_path()],
        &["wide_fn"],
        &symidx_path,
        PePatchOptions {
            wide_trampolines: true,
            ..PePatchOptions::default()
        },
    )
    .unwrap();
    match out {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
    }

    let patched = fs::read(&work_exe).unwrap();
    let pe = PeInfo::parse(&patched).unwrap();
    let wztxt = pe.find_section(&WZTXT_NAME).unwrap();
    let wzrel = pe.find_section(&WZREL_NAME).unwrap();

    // Verify 14-byte indirect absolute trampoline at `.text+0` (file offset 0x400).
    assert_eq!(&patched[0x400..0x406], &[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
    let target_va = u64::from_le_bytes(patched[0x406..0x40E].try_into().unwrap());
    assert_eq!(target_va, pe.image_base + wztxt.virtual_address as u64);

    // Verify ASLR DIR64 base relocation block appended in `.wzrel` covers RVA 0x1006!
    assert_eq!(pe.basereloc_rva, wzrel.virtual_address);
    assert_eq!(pe.basereloc_size, 24); // 12B orig + 12B new block
    let new_blk = wzrel.pointer_to_raw_data as usize + 12;
    assert_eq!(read_le_u32(&patched, new_blk).unwrap(), 0x1000); // PageRVA
    assert_eq!(read_le_u32(&patched, new_blk + 4).unwrap(), 12); // BlockSize
    assert_eq!(
        read_le_u16(&patched, new_blk + 8).unwrap(),
        (IMAGE_REL_BASED_DIR64 << 12) | 0x006
    );

    // Now verify fail-closed rejection when `short_fn` (10B slot < 14B) is patched in wide mode.
    let mut obj2 = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let text2 = obj2.section_id(StandardSection::Text);
    let fn2_off = obj2.append_section_data(text2, &[0xC3], 16);
    obj2.add_symbol(Symbol {
        name: b"short_fn".to_vec(),
        value: fn2_off,
        size: 1,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text2),
        flags: SymbolFlags::None,
    });
    let delta2 = dir.join("delta2.o");
    fs::write(&delta2, obj2.write().unwrap()).unwrap();
    fs::copy(&prep_exe, &work_exe).unwrap();
    let orig = fs::read(&work_exe).unwrap();
    let out2 = patch_pe_amd64_with_options(
        &work_exe,
        &[delta2.as_path()],
        &["short_fn"],
        &symidx_path,
        PePatchOptions {
            wide_trampolines: true,
            ..PePatchOptions::default()
        },
    )
    .unwrap();
    assert!(
        matches!(out2, PatchOutcome::Fallback(ref m) if m.contains("14-byte")),
        "{out2:?}"
    );
    assert_eq!(fs::read(&work_exe).unwrap(), orig);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pe_patcher_packs_align1_rdata_and_handles_comdat_static_and_drectve() {
    let dir = std::env::temp_dir().join(format!(
        "wz-pe-comdat-rdata-align-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let src_exe = dir.join("base.exe");
    let map_path = dir.join("base.map");
    let prep_exe = dir.join("base.prev.prepared");
    let work_exe = dir.join("work.exe");
    let delta_obj = dir.join("delta.o");

    fs::write(&src_exe, make_synthetic_pe64(&[0x90; 64])).unwrap();
    fs::write(
        &map_path,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       root_fn                    0000000140001000 f   app.obj\n\
         0001:00000010       tail_fn                    0000000140001010 f   app.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src_exe, &map_path, &prep_exe).unwrap());
    let symidx_path = prep_exe.with_extension("prepared.symidx");

    // Build a COFF object mimicking per-symbol NoDuplicates COMDAT output:
    // - `.text$mn` with GLOBAL leader `root_fn` (zero `.pdata` leaf)
    // - `.rdata$r` with two 1-byte align-1 constants (`LOCAL` STATIC leaders)
    // - `.drectve` linker directive section (must be skipped cleanly)
    let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);

    let text_sec = obj.add_section(Vec::new(), b".text$mn".to_vec(), object::SectionKind::Text);
    obj.section_symbol(text_sec);
    let root_sym = obj.add_symbol(Symbol {
        name: b"root_fn".to_vec(),
        value: 0,
        size: 0,
        kind: SymbolKind::Text,
        scope: SymbolScope::Dynamic,
        weak: false,
        section: SymbolSection::Undefined,
        flags: SymbolFlags::None,
    });
    // 17-byte body (> 16B slot) forces `.wztxt` + `.wzdat` placement.
    let root_code = [
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        0x90, 0xC3,
    ];
    obj.add_symbol_data(root_sym, text_sec, &root_code, 16);
    obj.add_comdat(object::write::Comdat {
        kind: object::ComdatKind::NoDuplicates,
        symbol: root_sym,
        sections: vec![text_sec],
    });

    for (name, byte) in [(b"loc_a".as_slice(), b'A'), (b"loc_b".as_slice(), b'B')] {
        let rsec = obj.add_section(
            Vec::new(),
            b".rdata$r".to_vec(),
            object::SectionKind::ReadOnlyData,
        );
        obj.section_symbol(rsec);
        let rsym = obj.add_symbol(Symbol {
            name: name.to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        obj.add_symbol_data(rsym, rsec, &[byte], 1);
        obj.add_comdat(object::write::Comdat {
            kind: object::ComdatKind::NoDuplicates,
            symbol: rsym,
            sections: vec![rsec],
        });
    }

    let drectve = obj.add_section(Vec::new(), b".drectve".to_vec(), object::SectionKind::Linker);
    obj.append_section_data(drectve, b" /INCLUDE:root_fn", 1);

    fs::write(&delta_obj, obj.write().unwrap()).unwrap();
    fs::copy(&prep_exe, &work_exe).unwrap();

    let out = patch_pe_amd64_with_options(
        &work_exe,
        &[delta_obj.as_path()],
        &["root_fn"],
        &symidx_path,
        PePatchOptions::default(),
    )
    .unwrap();
    match out {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
    }

    // Verify the two 1-byte align-1 `.rdata$r` sections were packed tightly at offsets 0 and 1
    // (NOT inflated to 16-byte alignment padding).
    let patched = fs::read(&work_exe).unwrap();
    let pe = PeInfo::parse(&patched).unwrap();
    let wzdat = pe.find_section(&WZDAT_NAME).unwrap();
    let base = wzdat.pointer_to_raw_data as usize;
    assert_eq!(&patched[base..base + 2], b"AB");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dead_stripped_roots_succeed_as_noop_by_default_and_fail_closed_when_strict() {
    let dir = std::env::temp_dir().join(format!("wz-pe-dead-root-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let src_exe = dir.join("base.prev");
    let map_path = dir.join("base.map");
    let prep_exe = dir.join("base.prev.prepared");
    let work_exe = dir.join("work.exe");
    let delta_obj = dir.join("delta.o");

    fs::write(&src_exe, make_synthetic_pe64(&[0x90; 32])).unwrap();
    fs::write(
        &map_path,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       live_fn                    0000000140001000 f   app.obj\n\
         0001:00000010       tail_fn                    0000000140001010 f   app.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src_exe, &map_path, &prep_exe).unwrap());
    let symidx_path = prep_exe.with_extension("prepared.symidx");

    // Delta defines `/OPT:REF`-stripped `dead_probe` calling stripped `dead_callee`.
    let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let text_sec = obj.section_id(StandardSection::Text);
    let dead_callee = obj.add_symbol(Symbol {
        name: b"dead_callee".to_vec(),
        value: 0,
        size: 0,
        kind: SymbolKind::Text,
        scope: SymbolScope::Dynamic,
        weak: false,
        section: SymbolSection::Undefined,
        flags: SymbolFlags::None,
    });
    let fn_off = obj.append_section_data(text_sec, &[0xE8, 0, 0, 0, 0, 0xC3], 16);
    obj.add_symbol(Symbol {
        name: b"dead_probe".to_vec(),
        value: fn_off,
        size: 6,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text_sec),
        flags: SymbolFlags::None,
    });
    obj.add_relocation(
        text_sec,
        WriteReloc {
            offset: fn_off + 1,
            symbol: dead_callee,
            addend: -4,
            flags: RelocationFlags::Generic {
                kind: RelocationKind::Relative,
                encoding: RelocationEncoding::Generic,
                size: 32,
            },
        },
    )
    .unwrap();
    fs::write(&delta_obj, obj.write().unwrap()).unwrap();

    // Strict mode (`allow_dead_stripped_roots: false`) stays fail-closed.
    fs::copy(&prep_exe, &work_exe).unwrap();
    let strict = patch_pe_amd64_with_options(
        &work_exe,
        &[delta_obj.as_path()],
        &["dead_probe"],
        &symidx_path,
        PePatchOptions {
            allow_dead_stripped_roots: false,
            ..PePatchOptions::default()
        },
    )
    .unwrap();
    assert!(
        matches!(strict, PatchOutcome::Fallback(ref m) if m.contains("not found in base PE symbol index")),
        "{strict:?}"
    );

    // Default options (`allow_dead_stripped_roots: true`) return a clean 0-trampoline no-op
    // before Phase 4 relocation resolution, leaving the prepared base image untouched.
    let orig = fs::read(&prep_exe).unwrap();
    fs::copy(&prep_exe, &work_exe).unwrap();
    let lenient = patch_pe_amd64_with_roots(
        &work_exe,
        &[delta_obj.as_path()],
        &["dead_probe"],
        &symidx_path,
    )
    .unwrap();
    match lenient {
        PatchOutcome::Patched(rep) => {
            assert_eq!(rep.functions_trampolined, 0);
            assert_eq!(rep.functions_unchanged, 1);
            assert_eq!(rep.patch_segment_bytes, 0);
        }
        PatchOutcome::Fallback(why) => panic!("expected dead-root no-op patch, got fallback: {why}"),
    }
    assert_eq!(fs::read(&work_exe).unwrap(), orig);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mixed_live_and_dead_stripped_roots_patch_live_root_only() {
    let dir = std::env::temp_dir().join(format!("wz-pe-mixed-dead-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let src_exe = dir.join("base.prev");
    let map_path = dir.join("base.map");
    let prep_exe = dir.join("base.prev.prepared");
    let work_exe = dir.join("work.exe");
    let delta_obj = dir.join("delta.o");

    fs::write(&src_exe, make_synthetic_pe64(&[0x90; 32])).unwrap();
    fs::write(
        &map_path,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       live_fn                    0000000140001000 f   app.obj\n\
         0001:00000010       tail_fn                    0000000140001010 f   app.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src_exe, &map_path, &prep_exe).unwrap());
    let symidx_path = prep_exe.with_extension("prepared.symidx");

    let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let text_sec = obj.section_id(StandardSection::Text);
    let live_off = obj.append_section_data(text_sec, &[0xB8, 7, 0, 0, 0, 0xC3], 16);
    obj.add_symbol(Symbol {
        name: b"live_fn".to_vec(),
        value: live_off,
        size: 6,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text_sec),
        flags: SymbolFlags::None,
    });
    let dead_off = obj.append_section_data(text_sec, &[0xC3], 16);
    obj.add_symbol(Symbol {
        name: b"dead_fn".to_vec(),
        value: dead_off,
        size: 1,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text_sec),
        flags: SymbolFlags::None,
    });
    fs::write(&delta_obj, obj.write().unwrap()).unwrap();

    fs::copy(&prep_exe, &work_exe).unwrap();
    let out = patch_pe_amd64_with_roots(
        &work_exe,
        &[delta_obj.as_path()],
        &["live_fn", "dead_fn"],
        &symidx_path,
    )
    .unwrap();
    match out {
        PatchOutcome::Patched(rep) => {
            assert_eq!(rep.functions_patched_in_place, 1);
            assert_eq!(rep.functions_trampolined, 0);
            assert_eq!(rep.functions_unchanged, 1);
        }
        PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
    }
    let patched = fs::read(&work_exe).unwrap();
    assert_eq!(&patched[0x400..0x406], &[0xB8, 7, 0, 0, 0, 0xC3]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ambiguous_duplicate_static_root_fails_closed_even_when_dead_stripped_allowed() {
    let dir = std::env::temp_dir().join(format!("wz-pe-ambig-dead-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let src_exe = dir.join("base.prev");
    let map_path = dir.join("base.map");
    let prep_exe = dir.join("base.prev.prepared");
    let work_exe = dir.join("work.exe");
    let delta_obj = dir.join("delta.o");

    fs::write(&src_exe, make_synthetic_pe64(&[0x90; 64])).unwrap();
    fs::write(
        &map_path,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000020       tail_fn                    0000000140001020 f   a.obj\n\
         Static symbols\n\
         0001:00000000       dup_static                 0000000140001000 f   a.obj\n\
         0001:00000010       dup_static                 0000000140001010 f   b.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src_exe, &map_path, &prep_exe).unwrap());
    let symidx_path = prep_exe.with_extension("prepared.symidx");

    let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let text_sec = obj.section_id(StandardSection::Text);
    let fn_off = obj.append_section_data(text_sec, &[0xC3], 16);
    obj.add_symbol(Symbol {
        name: b"dup_static".to_vec(),
        value: fn_off,
        size: 1,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text_sec),
        flags: SymbolFlags::None,
    });
    fs::write(&delta_obj, obj.write().unwrap()).unwrap();

    fs::copy(&prep_exe, &work_exe).unwrap();
    let out = patch_pe_amd64_with_options(
        &work_exe,
        &[delta_obj.as_path()],
        &["dup_static"],
        &symidx_path,
        PePatchOptions {
            allow_dead_stripped_roots: true,
            ..PePatchOptions::default()
        },
    )
    .unwrap();
    assert!(
        matches!(out, PatchOutcome::Fallback(ref m) if m.contains("ambiguous")),
        "{out:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}
