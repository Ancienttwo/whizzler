//! Milestone 6C parity integration tests for PE64 (`x86_64_pe`) and Linux ELF64
//! (`x86_64_elf`) delta binary patchers plus multi-format `BaseBinarySymbols`.

use std::fs;
use std::path::PathBuf;

use object::write::{
    Comdat, Object, Relocation as WriteReloc, SectionId, StandardSection, Symbol, SymbolId,
    SymbolSection,
};
use object::{
    Architecture, BinaryFormat, ComdatKind, Endianness, Object as _, ObjectSection as _,
    RelocationEncoding, RelocationFlags, RelocationKind, SectionKind, SymbolFlags, SymbolKind,
    SymbolScope, elf, pe,
};
use wz_patcher::x86_64_elf::{
    patch_elf_x86_64_with_roots, prepare_patchable_elf_base_with_sizes, read_elf_eh_frame_delta,
};
use wz_patcher::x86_64_pe::{
    PePatchOptions, patch_pe_amd64_with_options, patch_pe_amd64_with_roots,
    prepare_patchable_pe_base,
};
use wz_patcher::{BaseBinarySymbols, PatchOutcome};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wz-m6c-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_le_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn write_le_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn write_le_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn read_le_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn read_le_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

fn align_up_usize(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

fn add_def_sym(
    obj: &mut Object<'_>,
    name: &[u8],
    sec: SectionId,
    value: u64,
    size: u64,
    kind: SymbolKind,
    scope: SymbolScope,
) -> SymbolId {
    obj.add_symbol(Symbol {
        name: name.to_vec(),
        value,
        size,
        kind,
        scope,
        weak: false,
        section: SymbolSection::Section(sec),
        flags: SymbolFlags::None,
    })
}

fn add_undef_sym(obj: &mut Object<'_>, name: &[u8], kind: SymbolKind) -> SymbolId {
    obj.add_symbol(Symbol {
        name: name.to_vec(),
        value: 0,
        size: 0,
        kind,
        scope: SymbolScope::Dynamic,
        weak: false,
        section: SymbolSection::Undefined,
        flags: SymbolFlags::None,
    })
}

fn add_reloc(
    obj: &mut Object<'_>,
    sec: SectionId,
    offset: u64,
    symbol: SymbolId,
    addend: i64,
    flags: RelocationFlags,
) {
    obj.add_relocation(
        sec,
        WriteReloc {
            offset,
            symbol,
            addend,
            flags,
        },
    )
    .unwrap();
}

fn encode_pe_sec_hdr(
    name: [u8; 8],
    vsize: u32,
    vaddr: u32,
    raw_size: u32,
    raw_ptr: u32,
    chars: u32,
) -> [u8; 40] {
    let mut h = [0u8; 40];
    h[0..8].copy_from_slice(&name);
    write_le_u32(&mut h, 8, vsize);
    write_le_u32(&mut h, 12, vaddr);
    write_le_u32(&mut h, 16, raw_size);
    write_le_u32(&mut h, 20, raw_ptr);
    write_le_u32(&mut h, 36, chars);
    h
}

/// Build a synthetic PE32+ executable with `.text` (RVA 0x1000), `.reloc` (RVA 0x2000),
/// optional `.pdata`, and optional `.idata` import directory. Returns `(pe_bytes, iat_rvas)`.
fn build_synthetic_pe64(
    text_bytes: &[u8],
    base_pdata: &[(u32, u32, u32)],
    imports: &[&str],
) -> (Vec<u8>, Vec<u32>) {
    let mut sec_hdrs = Vec::new();
    let mut raw_sections: Vec<(usize, Vec<u8>)> = Vec::new();

    let mut text_raw = vec![0u8; 0x200];
    text_raw[..text_bytes.len()].copy_from_slice(text_bytes);
    sec_hdrs.push(encode_pe_sec_hdr(
        *b".text\0\0\0",
        text_bytes.len() as u32,
        0x1000,
        0x200,
        0x400,
        0x6000_0020,
    ));
    raw_sections.push((0x400, text_raw));

    let mut reloc_raw = vec![0u8; 0x200];
    write_le_u32(&mut reloc_raw, 0, 0x1000);
    write_le_u32(&mut reloc_raw, 4, 12);
    sec_hdrs.push(encode_pe_sec_hdr(
        *b".reloc\0\0",
        12,
        0x2000,
        0x200,
        0x600,
        0x4200_0040,
    ));
    raw_sections.push((0x600, reloc_raw));

    let mut next_raw = 0x800usize;
    let mut next_rva = 0x3000u32;

    let (pdata_rva, pdata_size) = if !base_pdata.is_empty() {
        let mut p_raw = vec![0u8; 0x200];
        for (i, &(b, e, u)) in base_pdata.iter().enumerate() {
            write_le_u32(&mut p_raw, i * 12, b);
            write_le_u32(&mut p_raw, i * 12 + 4, e);
            write_le_u32(&mut p_raw, i * 12 + 8, u);
        }
        let sz = (base_pdata.len() * 12) as u32;
        let rva = next_rva;
        sec_hdrs.push(encode_pe_sec_hdr(
            *b".pdata\0\0",
            sz,
            rva,
            0x200,
            next_raw as u32,
            0x4000_0040,
        ));
        raw_sections.push((next_raw, p_raw));
        next_raw += 0x200;
        next_rva += 0x1000;
        (rva, sz)
    } else {
        (0, 0)
    };

    let mut iat_rvas = Vec::new();
    let (import_rva, import_size) = if !imports.is_empty() {
        let idata_rva = next_rva;
        let mut idata = vec![0u8; 0x400];
        let (ilt_off, iat_off, dll_name_off) = (0x40usize, 0x100usize, 0x1C0usize);
        idata[dll_name_off..dll_name_off + 13].copy_from_slice(b"KERNEL32.dll\0");
        write_le_u32(&mut idata, 0, idata_rva + ilt_off as u32);
        write_le_u32(&mut idata, 12, idata_rva + dll_name_off as u32);
        write_le_u32(&mut idata, 16, idata_rva + iat_off as u32);

        let mut hn_cur = 0x200usize;
        for (idx, &sym) in imports.iter().enumerate() {
            hn_cur = align_up_usize(hn_cur, 2);
            let hn_rva = idata_rva + hn_cur as u32;
            write_le_u16(&mut idata, hn_cur, idx as u16);
            idata[hn_cur + 2..hn_cur + 2 + sym.len()].copy_from_slice(sym.as_bytes());
            idata[hn_cur + 2 + sym.len()] = 0;
            hn_cur += 2 + sym.len() + 1;
            write_le_u64(&mut idata, ilt_off + idx * 8, hn_rva as u64);
            write_le_u64(&mut idata, iat_off + idx * 8, hn_rva as u64);
            iat_rvas.push(idata_rva + (iat_off + idx * 8) as u32);
        }

        sec_hdrs.push(encode_pe_sec_hdr(
            *b".idata\0\0",
            0x400,
            idata_rva,
            0x400,
            next_raw as u32,
            0xC000_0040,
        ));
        raw_sections.push((next_raw, idata));
        next_raw += 0x400;
        next_rva += 0x1000;
        (idata_rva, 40u32)
    } else {
        (0, 0)
    };

    let mut buf = vec![0u8; next_raw];
    buf[0..2].copy_from_slice(b"MZ");
    write_le_u32(&mut buf, 0x3c, 0x80);
    buf[0x80..0x84].copy_from_slice(b"PE\0\0");
    let fh = 0x84;
    write_le_u16(&mut buf, fh, pe::IMAGE_FILE_MACHINE_AMD64);
    write_le_u16(&mut buf, fh + 2, sec_hdrs.len() as u16);
    write_le_u16(&mut buf, fh + 16, 240);
    let oh = fh + 20;
    write_le_u16(&mut buf, oh, pe::IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_le_u64(&mut buf, oh + 24, 0x0000_0001_4000_0000);
    write_le_u32(&mut buf, oh + 32, 0x1000);
    write_le_u32(&mut buf, oh + 36, 0x200);
    write_le_u32(&mut buf, oh + 56, next_rva);
    write_le_u32(&mut buf, oh + 60, 0x400);
    write_le_u16(&mut buf, oh + 70, 0x0040);
    write_le_u32(&mut buf, oh + 108, 16);

    let dd = oh + 112;
    if import_size > 0 {
        write_le_u32(&mut buf, dd + 8, import_rva);
        write_le_u32(&mut buf, dd + 12, import_size);
    }
    if pdata_size > 0 {
        let ex_off = dd + pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8;
        write_le_u32(&mut buf, ex_off, pdata_rva);
        write_le_u32(&mut buf, ex_off + 4, pdata_size);
    }
    let rel_off = dd + pe::IMAGE_DIRECTORY_ENTRY_BASERELOC * 8;
    write_le_u32(&mut buf, rel_off, 0x2000);
    write_le_u32(&mut buf, rel_off + 4, 12);

    let st = oh + 240;
    for (idx, hdr) in sec_hdrs.iter().enumerate() {
        buf[st + idx * 40..st + (idx + 1) * 40].copy_from_slice(hdr);
    }
    for (off, data) in raw_sections {
        buf[off..off + data.len()].copy_from_slice(&data);
    }
    (buf, iat_rvas)
}

fn pe_data_dir(buf: &[u8], dir_idx: usize) -> (u32, u32) {
    let pe_off = read_le_u32(buf, 0x3c) as usize;
    let dd_off = pe_off + 24 + 112 + dir_idx * 8;
    (read_le_u32(buf, dd_off), read_le_u32(buf, dd_off + 4))
}

fn find_pe_section(buf: &[u8], name: &str) -> (u32, u32, u32) {
    let pe_off = read_le_u32(buf, 0x3c) as usize;
    let num_secs = u16::from_le_bytes(buf[pe_off + 6..pe_off + 8].try_into().unwrap()) as usize;
    let opt_sz = u16::from_le_bytes(buf[pe_off + 20..pe_off + 22].try_into().unwrap()) as usize;
    let st = pe_off + 24 + opt_sz;
    for i in 0..num_secs {
        let o = st + i * 40;
        let end = buf[o..o + 8].iter().position(|&b| b == 0).unwrap_or(8);
        if &buf[o..o + end] == name.as_bytes() {
            return (
                read_le_u32(buf, o + 12),
                read_le_u32(buf, o + 16),
                read_le_u32(buf, o + 20),
            );
        }
    }
    panic!("PE section `{name}` not found");
}

// ===========================================================================
// PART 1: PE64 Delta Patcher Parity Tests
// ===========================================================================

#[test]
fn pe64_default_dead_stripped_roots_mixed_and_all_dead_noop() {
    assert!(PePatchOptions::default().allow_dead_stripped_roots);

    let dir = temp_dir("pe64-dead-roots");
    let (src, map, prep, work) = (
        dir.join("base.exe"),
        dir.join("base.map"),
        dir.join("base.prev.prepared"),
        dir.join("work.exe"),
    );
    let (dead_obj, mixed_obj) = (dir.join("dead.o"), dir.join("mixed.o"));

    let (pe_bytes, _) = build_synthetic_pe64(&[0x90; 48], &[], &[]);
    fs::write(&src, &pe_bytes).unwrap();
    fs::write(
        &map,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       live_fn                    0000000140001000 f   app.obj\n\
         0001:00000010       tail_fn                    0000000140001010 f   app.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src, &map, &prep).unwrap());
    let symidx = prep.with_extension("prepared.symidx");

    // 1. All dead-stripped roots -> clean Patched no-op by default.
    let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let text = obj.section_id(StandardSection::Text);
    let off = obj.append_section_data(text, &[0xC3], 16);
    add_def_sym(&mut obj, b"stripped_only", text, off, 1, SymbolKind::Text, SymbolScope::Linkage);
    fs::write(&dead_obj, obj.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    let orig = fs::read(&work).unwrap();
    let out = patch_pe_amd64_with_roots(&work, &[dead_obj.as_path()], &["stripped_only"], &symidx)
        .unwrap();
    match out {
        PatchOutcome::Patched(rep) => {
            assert_eq!(rep.functions_unchanged, 1);
            assert_eq!(rep.functions_patched_in_place, 0);
            assert_eq!(rep.functions_trampolined, 0);
            assert_eq!(rep.patch_segment_bytes, 0);
        }
        PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
    }
    assert_eq!(fs::read(&work).unwrap(), orig);

    // Explicit strict override (`allow_dead_stripped_roots: false`) still fails closed.
    let strict = patch_pe_amd64_with_options(
        &work,
        &[dead_obj.as_path()],
        &["stripped_only"],
        &symidx,
        PePatchOptions {
            allow_dead_stripped_roots: false,
            ..PePatchOptions::default()
        },
    )
    .unwrap();
    assert!(matches!(strict, PatchOutcome::Fallback(_)));

    // 2. Mixed live + dead-stripped roots -> patches live root cleanly by default.
    let mut obj2 = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let text2 = obj2.section_id(StandardSection::Text);
    let live_off = obj2.append_section_data(text2, &[0xB8, 9, 0, 0, 0, 0xC3], 16);
    add_def_sym(&mut obj2, b"live_fn", text2, live_off, 6, SymbolKind::Text, SymbolScope::Linkage);
    let dead_off = obj2.append_section_data(text2, &[0xC3], 16);
    add_def_sym(&mut obj2, b"stripped_only", text2, dead_off, 1, SymbolKind::Text, SymbolScope::Linkage);
    fs::write(&mixed_obj, obj2.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    let out2 = patch_pe_amd64_with_roots(
        &work,
        &[mixed_obj.as_path()],
        &["live_fn", "stripped_only"],
        &symidx,
    )
    .unwrap();
    match out2 {
        PatchOutcome::Patched(rep) => {
            assert_eq!(rep.functions_patched_in_place, 1);
            assert_eq!(rep.functions_unchanged, 1);
        }
        PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pe64_local_static_function_supported_as_root() {
    let dir = temp_dir("pe64-local-root");
    let (src, map, prep, work, delta) = (
        dir.join("base.exe"),
        dir.join("base.map"),
        dir.join("base.prev.prepared"),
        dir.join("work.exe"),
        dir.join("delta.o"),
    );

    let (pe_bytes, _) = build_synthetic_pe64(&[0x90; 48], &[], &[]);
    fs::write(&src, &pe_bytes).unwrap();
    fs::write(
        &map,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000010       tail_fn                    0000000140001010 f   app.obj\n\
         Static symbols\n\
         0001:00000000       _RNvCstest6static_fn       0000000140001000 f   app.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src, &map, &prep).unwrap());
    let symidx = prep.with_extension("prepared.symidx");

    let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let text = obj.section_id(StandardSection::Text);
    let code = [
        0xB8, 77, 0, 0, 0, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xC3,
    ];
    let off = obj.append_section_data(text, &code, 16);
    add_def_sym(
        &mut obj,
        b"_RNvCstest6static_fn",
        text,
        off,
        code.len() as u64,
        SymbolKind::Text,
        SymbolScope::Compilation,
    );
    fs::write(&delta, obj.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    let out = patch_pe_amd64_with_roots(
        &work,
        &[delta.as_path()],
        &["_RNvCstest6static_fn"],
        &symidx,
    )
    .unwrap();
    match out {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("local static root failed: {why}"),
    }
    let patched = fs::read(&work).unwrap();
    assert_eq!(patched[0x400], 0xE9);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pe64_import_table_iat_resolution_without_map_entries() {
    let dir = temp_dir("pe64-iat");
    let (src, map, prep, work, delta) = (
        dir.join("base.exe"),
        dir.join("base.map"),
        dir.join("base.prev.prepared"),
        dir.join("work.exe"),
        dir.join("delta.o"),
    );

    let (pe_bytes, iat_rvas) =
        build_synthetic_pe64(&[0x90; 48], &[], &["GetLastError", "VirtualAlloc"]);
    let (get_last_err_iat, virtual_alloc_iat) = (iat_rvas[0], iat_rvas[1]);

    // Verify `BaseBinarySymbols::from_bytes` resolves IAT imports without `/MAP` or sidecar.
    let mem_syms = BaseBinarySymbols::from_bytes(pe_bytes.clone()).unwrap();
    assert!(mem_syms.contains_extern("__imp_GetLastError"));
    assert!(mem_syms.contains_extern("GetLastError"));
    assert!(mem_syms.contains_extern("__imp_VirtualAlloc"));
    assert!(!mem_syms.contains_extern("__imp_NoSuchApi"));
    assert_eq!(
        mem_syms.address_of("__imp_GetLastError"),
        Some(0x1_4000_0000 + get_last_err_iat as u64)
    );
    let hits = mem_syms.present_indices(&[
        b"__imp_GetLastError",
        b"VirtualAlloc",
        b"__imp_MissingApi",
    ]);
    assert!(hits.contains(&0) && hits.contains(&1) && !hits.contains(&2));

    fs::write(&src, &pe_bytes).unwrap();
    fs::write(
        &map,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       caller_fn                  0000000140001000 f   app.obj\n\
         0001:00000010       tail_fn                    0000000140001010 f   app.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src, &map, &prep).unwrap());
    let symidx = prep.with_extension("prepared.symidx");

    let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let text = obj.section_id(StandardSection::Text);
    let rdata = obj.section_id(StandardSection::ReadOnlyData);
    let imp_gle = add_undef_sym(&mut obj, b"__imp_GetLastError", SymbolKind::Data);
    let imp_va = add_undef_sym(&mut obj, b"__imp_VirtualAlloc", SymbolKind::Data);
    let mut code = [0x90u8; 20];
    code[0..6].copy_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    code[19] = 0xC3;
    let fn_off = obj.append_section_data(text, &code, 16);
    add_def_sym(&mut obj, b"caller_fn", text, fn_off, code.len() as u64, SymbolKind::Text, SymbolScope::Linkage);
    add_reloc(
        &mut obj,
        text,
        fn_off + 2,
        imp_gle,
        -4,
        RelocationFlags::Generic {
            kind: RelocationKind::Relative,
            encoding: RelocationEncoding::Generic,
            size: 32,
        },
    );
    let rd_off = obj.append_section_data(rdata, &[0u8; 8], 8);
    add_reloc(
        &mut obj,
        rdata,
        rd_off,
        imp_va,
        0,
        RelocationFlags::Generic {
            kind: RelocationKind::Absolute,
            encoding: RelocationEncoding::Generic,
            size: 64,
        },
    );
    fs::write(&delta, obj.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    let out = patch_pe_amd64_with_roots(&work, &[delta.as_path()], &["caller_fn"], &symidx)
        .unwrap();
    match out {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("IAT resolution failed: {why}"),
    }

    let patched = fs::read(&work).unwrap();
    let (wztxt_rva, _, wztxt_raw) = find_pe_section(&patched, ".wztxt");
    let (_, _, wzdat_raw) = find_pe_section(&patched, ".wzdat");
    let call_disp = i32::from_le_bytes(
        patched[wztxt_raw as usize + 2..wztxt_raw as usize + 6]
            .try_into()
            .unwrap(),
    );
    assert_eq!((wztxt_rva as i64 + 6 + call_disp as i64) as u32, get_last_err_iat);
    assert_eq!(
        read_le_u64(&patched, wzdat_raw as usize),
        0x1_4000_0000 + virtual_alloc_iat as u64
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pe64_sequential_double_repatch_resets_wzpda_and_wzrel_cleanly() {
    let dir = temp_dir("pe64-repatch");
    let (src, map, prep, work, delta1, delta2) = (
        dir.join("base.exe"),
        dir.join("base.map"),
        dir.join("base.prev.prepared"),
        dir.join("work.exe"),
        dir.join("delta1.o"),
        dir.join("delta2.o"),
    );

    let (pe_bytes, _) = build_synthetic_pe64(&[0x90; 64], &[(0x1010, 0x1020, 0x1800)], &[]);
    fs::write(&src, &pe_bytes).unwrap();
    fs::write(
        &map,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       target_fn                  0000000140001000 f   app.obj\n\
         0001:00000010       base_helper                0000000140001010 f   app.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src, &map, &prep).unwrap());
    let symidx = prep.with_extension("prepared.symidx");

    let build_nonleaf_delta = |code: &[u8]| -> Vec<u8> {
        let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
        let text = obj.section_id(StandardSection::Text);
        let rdata = obj.section_id(StandardSection::ReadOnlyData);
        let xdata = obj.add_section(vec![], b".xdata".to_vec(), SectionKind::ReadOnlyData);
        let pdata = obj.add_section(vec![], b".pdata".to_vec(), SectionKind::ReadOnlyData);

        let fn_off = obj.append_section_data(text, code, 16);
        let fn_sym = add_def_sym(
            &mut obj,
            b"target_fn",
            text,
            fn_off,
            code.len() as u64,
            SymbolKind::Text,
            SymbolScope::Linkage,
        );
        let rd_off = obj.append_section_data(rdata, &[0u8; 8], 8);
        add_reloc(
            &mut obj,
            rdata,
            rd_off,
            fn_sym,
            0,
            RelocationFlags::Generic {
                kind: RelocationKind::Absolute,
                encoding: RelocationEncoding::Generic,
                size: 64,
            },
        );
        let x_off = obj.append_section_data(xdata, &[1, 4, 1, 0, 4, 0x42, 0, 0], 4);
        let x_sym = add_def_sym(
            &mut obj,
            b"$unwind$target_fn",
            xdata,
            x_off,
            8,
            SymbolKind::Data,
            SymbolScope::Compilation,
        );
        let mut p_rec = [0u8; 12];
        write_le_u32(&mut p_rec, 4, code.len() as u32);
        let p_off = obj.append_section_data(pdata, &p_rec, 4);
        let nb = RelocationFlags::Coff {
            typ: pe::IMAGE_REL_AMD64_ADDR32NB,
        };
        add_reloc(&mut obj, pdata, p_off, fn_sym, 0, nb);
        add_reloc(&mut obj, pdata, p_off + 4, fn_sym, 0, nb);
        add_reloc(&mut obj, pdata, p_off + 8, x_sym, 0, nb);
        obj.write().unwrap()
    };

    fs::write(&delta1, build_nonleaf_delta(&[0x48, 0x83, 0xEC, 0x28, 0x48, 0x83, 0xC4, 0x28, 0xC3]))
        .unwrap();
    fs::write(
        &delta2,
        build_nonleaf_delta(&[0x48, 0x83, 0xEC, 0x28, 0xB8, 42, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3]),
    )
    .unwrap();

    fs::copy(&prep, &work).unwrap();
    let r1 = patch_pe_amd64_with_roots(&work, &[delta1.as_path()], &["target_fn"], &symidx).unwrap();
    assert!(matches!(r1, PatchOutcome::Patched(ref r) if r.functions_trampolined == 1), "{r1:?}");

    // Patch #2 directly on top of already-patched `work.exe`!
    let r2 = patch_pe_amd64_with_roots(&work, &[delta2.as_path()], &["target_fn"], &symidx).unwrap();
    assert!(matches!(r2, PatchOutcome::Patched(ref r) if r.functions_trampolined == 1), "{r2:?}");

    let patched = fs::read(&work).unwrap();
    let (wztxt_rva, _, _) = find_pe_section(&patched, ".wztxt");
    let (wzpda_rva, _, wzpda_raw) = find_pe_section(&patched, ".wzpda");
    let (wzrel_rva, _, _) = find_pe_section(&patched, ".wzrel");

    let (ex_rva, ex_sz) = pe_data_dir(&patched, pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION);
    assert_eq!((ex_rva, ex_sz), (wzpda_rva, 24));
    let p_off = wzpda_raw as usize;
    let (b0, e0) = (read_le_u32(&patched, p_off), read_le_u32(&patched, p_off + 4));
    let (b1, e1) = (read_le_u32(&patched, p_off + 12), read_le_u32(&patched, p_off + 16));
    assert_eq!((b0, e0), (0x1010, 0x1020));
    assert_eq!((b1, e1), (wztxt_rva, wztxt_rva + 14));
    assert!(e0 <= b1 && b1 < e1);

    let (rel_rva, rel_sz) = pe_data_dir(&patched, pe::IMAGE_DIRECTORY_ENTRY_BASERELOC);
    assert_eq!((rel_rva, rel_sz), (wzrel_rva, 24));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pe64_multi_object_comdat_and_weak_deduplication() {
    let dir = temp_dir("pe64-comdat-dedup");
    let (src, map, prep, work, obj1_path, obj2_path) = (
        dir.join("base.exe"),
        dir.join("base.map"),
        dir.join("base.prev.prepared"),
        dir.join("work.exe"),
        dir.join("cgu1.o"),
        dir.join("cgu2.o"),
    );

    let (pe_bytes, _) = build_synthetic_pe64(&[0x90; 64], &[], &[]);
    fs::write(&src, &pe_bytes).unwrap();
    fs::write(
        &map,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       shared_comdat_fn           0000000140001000 f   a.obj\n\
         0001:00000010       prefer_strong_fn           0000000140001010 f   a.obj\n\
         0001:00000020       tail_fn                    0000000140001020 f   a.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src, &map, &prep).unwrap());
    let symidx = prep.with_extension("prepared.symidx");

    let add_comdat_nonleaf = |obj: &mut Object<'_>, name: &[u8], code: &[u8], kind: ComdatKind| {
        let tsec = obj.add_section(vec![], b".text$mn".to_vec(), SectionKind::Text);
        let xsec = obj.add_section(vec![], b".xdata".to_vec(), SectionKind::ReadOnlyData);
        let psec = obj.add_section(vec![], b".pdata".to_vec(), SectionKind::ReadOnlyData);
        obj.section_symbol(tsec);
        obj.section_symbol(xsec);
        obj.section_symbol(psec);

        let fn_sym = add_undef_sym(obj, name, SymbolKind::Text);
        obj.add_symbol_data(fn_sym, tsec, code, 16);
        let x_off = obj.append_section_data(xsec, &[1, 4, 1, 0, 4, 0x42, 0, 0], 4);
        let x_sym = add_def_sym(
            obj,
            &[b"$unwind$".as_slice(), name].concat(),
            xsec,
            x_off,
            8,
            SymbolKind::Data,
            SymbolScope::Compilation,
        );
        let mut p_rec = [0u8; 12];
        write_le_u32(&mut p_rec, 4, code.len() as u32);
        let p_off = obj.append_section_data(psec, &p_rec, 4);
        let nb = RelocationFlags::Coff {
            typ: pe::IMAGE_REL_AMD64_ADDR32NB,
        };
        add_reloc(obj, psec, p_off, fn_sym, 0, nb);
        add_reloc(obj, psec, p_off + 4, fn_sym, 0, nb);
        add_reloc(obj, psec, p_off + 8, x_sym, 0, nb);
        obj.add_comdat(Comdat {
            kind,
            symbol: fn_sym,
            sections: vec![tsec, psec, xsec],
        });
    };

    let mut obj1 = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    add_comdat_nonleaf(
        &mut obj1,
        b"shared_comdat_fn",
        &[0x48, 0x83, 0xEC, 0x28, 0xB8, 11, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3],
        ComdatKind::Any,
    );
    add_comdat_nonleaf(
        &mut obj1,
        b"prefer_strong_fn",
        &[0x48, 0x83, 0xEC, 0x28, 0xB8, 1, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3],
        ComdatKind::Any,
    );
    fs::write(&obj1_path, obj1.write().unwrap()).unwrap();

    let mut obj2 = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    add_comdat_nonleaf(
        &mut obj2,
        b"shared_comdat_fn",
        &[0x48, 0x83, 0xEC, 0x28, 0xB8, 22, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3],
        ComdatKind::Any,
    );
    add_comdat_nonleaf(
        &mut obj2,
        b"prefer_strong_fn",
        &[0x48, 0x83, 0xEC, 0x28, 0xB8, 99, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3],
        ComdatKind::NoDuplicates,
    );
    fs::write(&obj2_path, obj2.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    let out = patch_pe_amd64_with_roots(
        &work,
        &[obj1_path.as_path(), obj2_path.as_path()],
        &["shared_comdat_fn", "prefer_strong_fn"],
        &symidx,
    )
    .unwrap();
    match out {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 2),
        PatchOutcome::Fallback(why) => panic!("multi-obj COMDAT dedup failed: {why}"),
    }

    let patched = fs::read(&work).unwrap();
    let (_, ex_sz) = pe_data_dir(&patched, pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION);
    assert_eq!(ex_sz, 24);

    let (wztxt_rva, _, wztxt_raw) = find_pe_section(&patched, ".wztxt");
    assert_eq!(patched[0x410], 0xE9);
    let disp = i32::from_le_bytes(patched[0x411..0x415].try_into().unwrap());
    let strong_rva = (0x1010i64 + 5 + disp as i64) as u32;
    let strong_off = wztxt_raw as usize + (strong_rva - wztxt_rva) as usize;
    assert_eq!(patched[strong_off + 5], 99, "strong COMDAT must override weak");

    let disp0 = i32::from_le_bytes(patched[0x401..0x405].try_into().unwrap());
    let shared_rva = (0x1000i64 + 5 + disp0 as i64) as u32;
    let shared_off = wztxt_raw as usize + (shared_rva - wztxt_rva) as usize;
    assert_eq!(patched[shared_off + 5], 11, "first COMDAT copy must win");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pe64_in_place_leaf_patching_and_unchanged_skipping() {
    let dir = temp_dir("pe64-inplace");
    let (src, map, prep, work, delta) = (
        dir.join("base.exe"),
        dir.join("base.map"),
        dir.join("base.prev.prepared"),
        dir.join("work.exe"),
        dir.join("delta.o"),
    );

    let (pe_bytes, _) = build_synthetic_pe64(&[0x90; 48], &[], &[]);
    fs::write(&src, &pe_bytes).unwrap();
    fs::write(
        &map,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       leaf_fn                    0000000140001000 f   app.obj\n\
         0001:00000010       tail_fn                    0000000140001010 f   app.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src, &map, &prep).unwrap());
    let symidx = prep.with_extension("prepared.symidx");

    let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let text = obj.section_id(StandardSection::Text);
    let leaf_code = [0xB8, 42, 0, 0, 0, 0xC3];
    let off = obj.append_section_data(text, &leaf_code, 16);
    add_def_sym(&mut obj, b"leaf_fn", text, off, leaf_code.len() as u64, SymbolKind::Text, SymbolScope::Linkage);
    fs::write(&delta, obj.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    let out1 =
        patch_pe_amd64_with_roots(&work, &[delta.as_path()], &["leaf_fn"], &symidx).unwrap();
    match out1 {
        PatchOutcome::Patched(rep) => {
            assert_eq!(rep.functions_patched_in_place, 1);
            assert_eq!(rep.functions_trampolined, 0);
            assert_eq!(rep.functions_unchanged, 0);
            assert_eq!(rep.patch_segment_bytes, 0);
        }
        PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
    }
    let patched = fs::read(&work).unwrap();
    assert_eq!(&patched[0x400..0x406], &leaf_code);
    assert!(patched[0x406..0x410].iter().all(|&b| b == 0xCC));

    let out2 =
        patch_pe_amd64_with_roots(&work, &[delta.as_path()], &["leaf_fn"], &symidx).unwrap();
    match out2 {
        PatchOutcome::Patched(rep) => {
            assert_eq!(rep.functions_unchanged, 1);
            assert_eq!(rep.functions_patched_in_place, 0);
            assert_eq!(rep.functions_trampolined, 0);
            assert_eq!(rep.patch_segment_bytes, 0);
        }
        PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
    }

    let _ = fs::remove_dir_all(&dir);
}

// ===========================================================================
// PART 2: Linux ELF64 Delta Patcher Parity Tests
// ===========================================================================

type TlsSymSpec<'a> = (&'a str, u64, bool);
type TlsSegmentSpec<'a> = (u64, u64, &'a [TlsSymSpec<'a>]);

struct RichElfSpec<'a> {
    is_pie: bool,
    text_bytes: &'a [u8],
    text_symbols: &'a [(&'a str, u64, u64)],
    rodata_symbols: &'a [(&'a str, &'a [u8])],
    plt_imports: &'a [&'a str],
    got_globals: &'a [&'a str],
    with_dynamic_rela: bool,
    tls_spec: Option<TlsSegmentSpec<'a>>,
}

fn push_elf_sym(
    symtab: &mut Vec<u8>,
    strtab: &mut Vec<u8>,
    name: &str,
    info: u8,
    shndx: u16,
    value: u64,
    size: u64,
) -> u64 {
    let name_off = strtab.len() as u32;
    strtab.extend_from_slice(name.as_bytes());
    strtab.push(0);
    let mut sym = [0u8; 24];
    write_le_u32(&mut sym, 0, name_off);
    sym[4] = info;
    write_le_u16(&mut sym, 6, shndx);
    write_le_u64(&mut sym, 8, value);
    write_le_u64(&mut sym, 16, size);
    let idx = (symtab.len() / 24) as u64;
    symtab.extend_from_slice(&sym);
    idx
}

fn push_elf_rela(out: &mut Vec<u8>, offset: u64, sym_idx: u64, r_type: u32, addend: u64) {
    let mut r = [0u8; 24];
    write_le_u64(&mut r, 0, offset);
    write_le_u64(&mut r, 8, (sym_idx << 32) | r_type as u64);
    write_le_u64(&mut r, 16, addend);
    out.extend_from_slice(&r);
}

fn build_rich_elf64(spec: &RichElfSpec<'_>) -> Vec<u8> {
    let base: u64 = if spec.is_pie { 0 } else { 0x40_0000 };
    let (text_va, plt_va, rodata_va, rela_dyn_va) =
        (base + 0x1000, base + 0x2000, base + 0x3000, base + 0x3800);
    let (got_va, dynamic_va, tls_va) = (base + 0x4000, base + 0x4800, base + 0x4C00);

    let mut buf = vec![0u8; 0x5000];
    buf[0x1000..0x1000 + spec.text_bytes.len()].copy_from_slice(spec.text_bytes);

    let mut next_got_idx = 0usize;
    let mut alloc_got = || -> u64 {
        let va = got_va + (next_got_idx * 8) as u64;
        next_got_idx += 1;
        va
    };

    let mut plt_got_slots = Vec::new();
    for (i, _) in spec.plt_imports.iter().enumerate() {
        let got_slot_va = alloc_got();
        plt_got_slots.push(got_slot_va);
        let stub_off = 0x2000 + i * 16;
        let stub_va = plt_va + (i * 16) as u64;
        let disp = (got_slot_va as i64 - (stub_va + 10) as i64) as i32;
        buf[stub_off..stub_off + 6].copy_from_slice(&[0xF3, 0x0F, 0x1E, 0xFA, 0xFF, 0x25]);
        buf[stub_off + 6..stub_off + 10].copy_from_slice(&disp.to_le_bytes());
    }
    let glob_dat_slots: Vec<u64> = spec.got_globals.iter().map(|_| alloc_got()).collect();
    let tls_got_slots: Vec<Option<u64>> = spec
        .tls_spec
        .map(|(_, _, syms)| {
            syms.iter()
                .map(|&(_, _, has_got)| has_got.then(&mut alloc_got))
                .collect()
        })
        .unwrap_or_default();

    let mut ro_cur = 0usize;
    let mut ro_defs = Vec::new();
    for &(name, data) in spec.rodata_symbols {
        ro_cur = align_up_usize(ro_cur, 8);
        buf[0x3000 + ro_cur..0x3000 + ro_cur + data.len()].copy_from_slice(data);
        ro_defs.push((name, rodata_va + ro_cur as u64, data.len() as u64));
        ro_cur += data.len();
    }

    let (mut dynstr, mut dynsym) = (vec![0u8], vec![0u8; 24]);
    let (mut rela_plt, mut rela_dyn) = (Vec::new(), Vec::new());
    let mut relacount = 0u64;

    if spec.with_dynamic_rela {
        push_elf_rela(&mut rela_dyn, got_va + 0x200, 0, 8, rodata_va);
        relacount += 1;
    }
    for (i, &name) in spec.plt_imports.iter().enumerate() {
        let idx = push_elf_sym(&mut dynsym, &mut dynstr, name, (elf::STB_GLOBAL << 4) | elf::STT_FUNC, 0, 0, 0);
        push_elf_rela(&mut rela_plt, plt_got_slots[i], idx, elf::R_X86_64_JUMP_SLOT, 0);
    }
    for (i, &name) in spec.got_globals.iter().enumerate() {
        let idx = push_elf_sym(&mut dynsym, &mut dynstr, name, (elf::STB_GLOBAL << 4) | elf::STT_OBJECT, 0, 0, 0);
        push_elf_rela(&mut rela_dyn, glob_dat_slots[i], idx, elf::R_X86_64_GLOB_DAT, 0);
    }
    if let Some((_, _, tls_syms)) = spec.tls_spec {
        for (i, &(name, tls_off, _)) in tls_syms.iter().enumerate() {
            if let Some(got_slot) = tls_got_slots[i] {
                let idx = push_elf_sym(
                    &mut dynsym,
                    &mut dynstr,
                    name,
                    (elf::STB_GLOBAL << 4) | elf::STT_TLS,
                    4,
                    tls_off,
                    8,
                );
                push_elf_rela(&mut rela_dyn, got_slot, idx, 18, 0); // R_X86_64_TPOFF64
            }
        }
    }

    assert!(rela_dyn.len() <= 0x800);
    buf[0x3800..0x3800 + rela_dyn.len()].copy_from_slice(&rela_dyn);

    let mut dyn_bytes = Vec::new();
    if spec.with_dynamic_rela {
        for (tag, val) in [
            (7u64, rela_dyn_va),
            (8, rela_dyn.len() as u64),
            (9, 24),
            (0x6fff_fff9, relacount),
            (0, 0),
        ] {
            dyn_bytes.extend_from_slice(&tag.to_le_bytes());
            dyn_bytes.extend_from_slice(&val.to_le_bytes());
        }
        buf[0x4800..0x4800 + dyn_bytes.len()].copy_from_slice(&dyn_bytes);
    }

    let (mut strtab, mut symtab) = (vec![0u8], vec![0u8; 24]);
    for &(name, off, sz) in spec.text_symbols {
        push_elf_sym(&mut symtab, &mut strtab, name, (elf::STB_GLOBAL << 4) | elf::STT_FUNC, 1, text_va + off, sz);
    }
    for &(name, va, sz) in &ro_defs {
        push_elf_sym(&mut symtab, &mut strtab, name, (elf::STB_GLOBAL << 4) | elf::STT_OBJECT, 3, va, sz);
    }
    if let Some((_, _, tls_syms)) = spec.tls_spec {
        for &(name, tls_off, _) in tls_syms {
            push_elf_sym(&mut symtab, &mut strtab, name, (elf::STB_GLOBAL << 4) | elf::STT_TLS, 4, tls_off, 8);
        }
    }

    let mut shstrtab = vec![0u8];
    let mut add_name = |s: &str| -> u32 {
        let o = shstrtab.len() as u32;
        shstrtab.extend_from_slice(s.as_bytes());
        shstrtab.push(0);
        o
    };
    let names = [
        add_name(".text"),
        add_name(".plt"),
        add_name(".rodata"),
        add_name(".got"),
        add_name(".dynsym"),
        add_name(".dynstr"),
        add_name(".rela.plt"),
        add_name(".rela.dyn"),
        add_name(".symtab"),
        add_name(".strtab"),
        add_name(".shstrtab"),
    ];

    let append_aligned = |b: &mut Vec<u8>, data: &[u8], align: usize| -> u64 {
        let off = align_up_usize(b.len(), align);
        b.resize(off, 0);
        b.extend_from_slice(data);
        off as u64
    };
    let dynsym_off = append_aligned(&mut buf, &dynsym, 8);
    let dynstr_off = append_aligned(&mut buf, &dynstr, 1);
    let rela_plt_off = append_aligned(&mut buf, &rela_plt, 8);
    let symtab_off = append_aligned(&mut buf, &symtab, 8);
    let strtab_off = append_aligned(&mut buf, &strtab, 1);
    let shstrtab_off = append_aligned(&mut buf, &shstrtab, 1);

    let shdr = |name: u32, typ: u32, flags: u64, addr: u64, off: u64, sz: u64, link: u32, info: u32, align: u64, esz: u64| {
        let mut s = [0u8; 64];
        write_le_u32(&mut s, 0, name);
        write_le_u32(&mut s, 4, typ);
        write_le_u64(&mut s, 8, flags);
        write_le_u64(&mut s, 16, addr);
        write_le_u64(&mut s, 24, off);
        write_le_u64(&mut s, 32, sz);
        write_le_u32(&mut s, 40, link);
        write_le_u32(&mut s, 44, info);
        write_le_u64(&mut s, 48, align);
        write_le_u64(&mut s, 56, esz);
        s
    };
    let ax = (elf::SHF_ALLOC | elf::SHF_EXECINSTR) as u64;
    let aw = (elf::SHF_ALLOC | elf::SHF_WRITE) as u64;
    let shdrs = [
        shdr(0, elf::SHT_NULL, 0, 0, 0, 0, 0, 0, 0, 0),
        shdr(names[0], elf::SHT_PROGBITS, ax, text_va, 0x1000, spec.text_bytes.len() as u64, 0, 0, 16, 0),
        shdr(names[1], elf::SHT_PROGBITS, ax, plt_va, 0x2000, (spec.plt_imports.len() * 16).max(16) as u64, 0, 0, 16, 16),
        shdr(names[2], elf::SHT_PROGBITS, elf::SHF_ALLOC as u64, rodata_va, 0x3000, ro_cur.max(16) as u64, 0, 0, 8, 0),
        shdr(names[3], elf::SHT_PROGBITS, aw, got_va, 0x4000, (next_got_idx * 8).max(8) as u64, 0, 0, 8, 8),
        shdr(names[4], elf::SHT_DYNSYM, 0, 0, dynsym_off, dynsym.len() as u64, 6, 1, 8, 24),
        shdr(names[5], elf::SHT_STRTAB, 0, 0, dynstr_off, dynstr.len() as u64, 0, 0, 1, 0),
        shdr(names[6], elf::SHT_RELA, 0, 0, rela_plt_off, rela_plt.len() as u64, 5, 2, 8, 24),
        shdr(names[7], elf::SHT_RELA, elf::SHF_ALLOC as u64, rela_dyn_va, 0x3800, rela_dyn.len() as u64, 5, 0, 8, 24),
        shdr(names[8], elf::SHT_SYMTAB, 0, 0, symtab_off, symtab.len() as u64, 10, 1, 8, 24),
        shdr(names[9], elf::SHT_STRTAB, 0, 0, strtab_off, strtab.len() as u64, 0, 0, 1, 0),
        shdr(names[10], elf::SHT_STRTAB, 0, 0, shstrtab_off, shstrtab.len() as u64, 0, 0, 1, 0),
    ];

    let shoff = align_up_usize(buf.len(), 8);
    buf.resize(shoff, 0);
    for s in &shdrs {
        buf.extend_from_slice(s);
    }

    let phdr = |typ: u32, flags: u32, off: u64, va: u64, filesz: u64, memsz: u64, align: u64| {
        let mut p = [0u8; 56];
        write_le_u32(&mut p, 0, typ);
        write_le_u32(&mut p, 4, flags);
        write_le_u64(&mut p, 8, off);
        write_le_u64(&mut p, 16, va);
        write_le_u64(&mut p, 24, va);
        write_le_u64(&mut p, 32, filesz);
        write_le_u64(&mut p, 40, memsz);
        write_le_u64(&mut p, 48, align);
        p
    };
    let mut phdrs = vec![
        phdr(elf::PT_PHDR, elf::PF_R, 64, base + 64, 0, 0, 8),
        phdr(elf::PT_LOAD, elf::PF_R | elf::PF_X, 0, base, 0x4000, 0x4000, 0x1000),
        phdr(elf::PT_LOAD, elf::PF_R | elf::PF_W, 0x4000, got_va, 0x1000, 0x1000, 0x1000),
    ];
    if spec.with_dynamic_rela {
        let len = dyn_bytes.len() as u64;
        phdrs.push(phdr(2, elf::PF_R | elf::PF_W, 0x4800, dynamic_va, len, len, 8));
    }
    if let Some((memsz, align, _)) = spec.tls_spec {
        phdrs.push(phdr(7, elf::PF_R, 0x4C00, tls_va, memsz, memsz, align));
    }
    let ph_bytes = (phdrs.len() * 56) as u64;
    write_le_u64(&mut phdrs[0], 32, ph_bytes);
    write_le_u64(&mut phdrs[0], 40, ph_bytes);

    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = elf::ELFCLASS64;
    buf[5] = elf::ELFDATA2LSB;
    buf[6] = 1;
    write_le_u16(&mut buf, 16, if spec.is_pie { elf::ET_DYN } else { elf::ET_EXEC });
    write_le_u16(&mut buf, 18, elf::EM_X86_64);
    write_le_u32(&mut buf, 20, 1);
    write_le_u64(&mut buf, 24, text_va);
    write_le_u64(&mut buf, 32, 64);
    write_le_u64(&mut buf, 40, shoff as u64);
    write_le_u16(&mut buf, 52, 64);
    write_le_u16(&mut buf, 54, 56);
    write_le_u16(&mut buf, 56, phdrs.len() as u16);
    write_le_u16(&mut buf, 58, 64);
    write_le_u16(&mut buf, 60, shdrs.len() as u16);
    write_le_u16(&mut buf, 62, (shdrs.len() - 1) as u16);
    for (i, p) in phdrs.iter().enumerate() {
        buf[64 + i * 56..64 + (i + 1) * 56].copy_from_slice(p);
    }
    buf
}

fn read_elf_dynamic_tags(buf: &[u8]) -> (u64, u64, u64) {
    let phoff = read_le_u64(buf, 32) as usize;
    let phnum = u16::from_le_bytes(buf[56..58].try_into().unwrap()) as usize;
    for i in 0..phnum {
        let o = phoff + i * 56;
        if read_le_u32(buf, o) == 2 {
            let dyn_off = read_le_u64(buf, o + 8) as usize;
            let dyn_sz = read_le_u64(buf, o + 32) as usize;
            let (mut rela, mut relasz, mut relacount) = (0, 0, 0);
            let mut p = 0;
            while p + 16 <= dyn_sz {
                let tag = read_le_u64(buf, dyn_off + p);
                let val = read_le_u64(buf, dyn_off + p + 8);
                match tag {
                    0 => break,
                    7 => rela = val,
                    8 => relasz = val,
                    0x6fff_fff9 => relacount = val,
                    _ => {}
                }
                p += 16;
            }
            return (rela, relasz, relacount);
        }
    }
    panic!("PT_DYNAMIC not found");
}

#[test]
fn elf64_pie_abs64_updates_dt_rela_relative_and_relacount_invariant() {
    let dir = temp_dir("elf64-pie-rela");
    let (src, prep, work, delta) = (
        dir.join("app.prev"),
        dir.join("app.prev.prepared"),
        dir.join("app"),
        dir.join("delta.o"),
    );

    let raw = build_rich_elf64(&RichElfSpec {
        is_pie: true,
        text_bytes: &[0x90; 48],
        text_symbols: &[("target_fn", 0, 16), ("callee_fn", 16, 16)],
        rodata_symbols: &[("BASE_RO", b"base\0")],
        plt_imports: &[],
        got_globals: &["ext_global"],
        with_dynamic_rela: true,
        tls_spec: None,
    });
    fs::write(&src, &raw).unwrap();
    assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
    fs::copy(&prep, &work).unwrap();

    let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let text = obj.section_id(StandardSection::Text);
    let relro = obj.add_section(vec![], b".data.rel.ro".to_vec(), SectionKind::ReadOnlyDataWithRel);
    let callee_sym = add_undef_sym(&mut obj, b"callee_fn", SymbolKind::Text);
    let vt_off = obj.append_section_data(relro, &[0u8; 8], 8);
    let vt_sym = add_def_sym(&mut obj, b".Lvtable", relro, vt_off, 8, SymbolKind::Data, SymbolScope::Compilation);
    add_reloc(&mut obj, relro, vt_off, callee_sym, 0, RelocationFlags::Elf { r_type: elf::R_X86_64_64 });
    let fn_code = [0x48, 0x8D, 0x05, 0, 0, 0, 0, 0xC3];
    let fn_off = obj.append_section_data(text, &fn_code, 16);
    add_def_sym(&mut obj, b"target_fn", text, fn_off, fn_code.len() as u64, SymbolKind::Text, SymbolScope::Linkage);
    add_reloc(&mut obj, text, fn_off + 3, vt_sym, -4, RelocationFlags::Elf { r_type: elf::R_X86_64_PC32 });
    fs::write(&delta, obj.write().unwrap()).unwrap();

    let out = patch_elf_x86_64_with_roots(&work, &[delta.as_path()], &["target_fn"]).unwrap();
    match out {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("PIE R_X86_64_64 patch failed: {why}"),
    }

    let patched = fs::read(&work).unwrap();
    let parsed = object::File::parse(patched.as_slice()).unwrap();
    let wz_data = parsed.section_by_name(".wz.data").unwrap();
    let wz_data_va = wz_data.address();
    let wz_data_off = wz_data.file_range().unwrap().0 as usize;

    let (dt_rela, dt_relasz, dt_relacount) = read_elf_dynamic_tags(&patched);
    assert!((wz_data_va..wz_data_va + wz_data.size()).contains(&dt_rela));
    assert_eq!((dt_relasz, dt_relacount), (3 * 24, 2));

    // Verify glibc `ld.so` invariant: contiguous leading `R_X86_64_RELATIVE` run, then `GLOB_DAT`.
    let rela_foff = wz_data_off + (dt_rela - wz_data_va) as usize;
    assert_eq!(read_le_u64(&patched, rela_foff + 8) as u32, 8);
    assert_eq!(read_le_u64(&patched, rela_foff + 24), wz_data_va);
    assert_eq!(read_le_u64(&patched, rela_foff + 32) as u32, 8);
    assert_eq!(read_le_u64(&patched, rela_foff + 40), 0x1010);
    assert_eq!(read_le_u64(&patched, rela_foff + 56) as u32, elf::R_X86_64_GLOB_DAT);

    // Patch #2 on the same PIE binary stays idempotent at 3 * 24 bytes (no leak).
    let out2 = patch_elf_x86_64_with_roots(&work, &[delta.as_path()], &["target_fn"]).unwrap();
    assert!(matches!(out2, PatchOutcome::Patched(_)));
    let patched2 = fs::read(&work).unwrap();
    let (_, dt_relasz2, dt_relacount2) = read_elf_dynamic_tags(&patched2);
    assert_eq!((dt_relasz2, dt_relacount2), (3 * 24, 2));

    let _ = fs::remove_dir_all(&dir);
}

fn build_eh_frame_with_lsda(pc_range: u32) -> (Vec<u8>, usize, usize) {
    let mut cie_body = vec![0, 0, 0, 0, 1, b'z', b'L', b'R', 0, 1, 0x78, 16, 2, 0x1B, 0x1B];
    while !(cie_body.len() + 4).is_multiple_of(8) {
        cie_body.push(0);
    }
    let mut out = Vec::new();
    out.extend_from_slice(&(cie_body.len() as u32).to_le_bytes());
    out.extend_from_slice(&cie_body);

    let fde_start = out.len();
    let mut fde_body = Vec::new();
    fde_body.extend_from_slice(&((fde_start + 4) as u32).to_le_bytes());
    let pc_begin_off = fde_start + 4 + fde_body.len();
    fde_body.extend_from_slice(&0i32.to_le_bytes());
    fde_body.extend_from_slice(&pc_range.to_le_bytes());
    fde_body.push(4);
    let lsda_off = fde_start + 4 + fde_body.len();
    fde_body.extend_from_slice(&0i32.to_le_bytes());
    while !(fde_body.len() + 4).is_multiple_of(8) {
        fde_body.push(0);
    }
    out.extend_from_slice(&(fde_body.len() as u32).to_le_bytes());
    out.extend_from_slice(&fde_body);
    out.extend_from_slice(&0u32.to_le_bytes());
    (out, pc_begin_off, lsda_off)
}

#[test]
fn elf64_gcc_except_table_placement_and_eh_frame_lsda_relocation() {
    let dir = temp_dir("elf64-lsda");
    let (src, prep, work, delta) = (
        dir.join("app.prev"),
        dir.join("app.prev.prepared"),
        dir.join("app"),
        dir.join("delta.o"),
    );

    let raw = build_rich_elf64(&RichElfSpec {
        is_pie: true,
        text_bytes: &[0x90; 48],
        text_symbols: &[("drop_fn", 0, 16), ("tail_fn", 16, 16)],
        rodata_symbols: &[("TYPE_INFO_SYM", b"typeinfo\0")],
        plt_imports: &[],
        got_globals: &[],
        with_dynamic_rela: true,
        tls_spec: None,
    });
    fs::write(&src, &raw).unwrap();
    assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
    fs::copy(&prep, &work).unwrap();

    let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let text = obj.section_id(StandardSection::Text);
    let lsda_sec = obj.add_section(vec![], b".gcc_except_table.drop_fn".to_vec(), SectionKind::ReadOnlyData);
    let eh_sec = obj.add_section(vec![], b".eh_frame".to_vec(), SectionKind::ReadOnlyData);
    let pc32 = RelocationFlags::Elf { r_type: elf::R_X86_64_PC32 };

    let typeinfo_sym = add_undef_sym(&mut obj, b"TYPE_INFO_SYM", SymbolKind::Data);
    let lsda_off = obj.append_section_data(lsda_sec, &[0xFF, 0x1B, 0x04, 0x00, 0, 0, 0, 0], 4);
    let lsda_sym = add_def_sym(&mut obj, b".Llsda0", lsda_sec, lsda_off, 8, SymbolKind::Data, SymbolScope::Compilation);
    add_reloc(&mut obj, lsda_sec, lsda_off + 4, typeinfo_sym, 0, pc32);

    let fn_code = [0x90u8; 20];
    let fn_off = obj.append_section_data(text, &fn_code, 16);
    let fn_sym = add_def_sym(&mut obj, b"drop_fn", text, fn_off, fn_code.len() as u64, SymbolKind::Text, SymbolScope::Linkage);

    let (eh_bytes, pc_begin_off, fde_lsda_off) = build_eh_frame_with_lsda(fn_code.len() as u32);
    let eh_off = obj.append_section_data(eh_sec, &eh_bytes, 8);
    add_reloc(&mut obj, eh_sec, eh_off + pc_begin_off as u64, fn_sym, 0, pc32);
    add_reloc(&mut obj, eh_sec, eh_off + fde_lsda_off as u64, lsda_sym, 0, pc32);
    fs::write(&delta, obj.write().unwrap()).unwrap();

    let out = patch_elf_x86_64_with_roots(&work, &[delta.as_path()], &["drop_fn"]).unwrap();
    match out {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!(".gcc_except_table patch failed: {why}"),
    }

    let patched = fs::read(&work).unwrap();
    let parsed = object::File::parse(patched.as_slice()).unwrap();
    let wz_data = parsed.section_by_name(".wz.data").unwrap();
    let wz_data_va = wz_data.address();
    let wz_data_off = wz_data.file_range().unwrap().0 as usize;

    assert_eq!(&patched[wz_data_off..wz_data_off + 4], &[0xFF, 0x1B, 0x04, 0x00]);
    let ti_disp = i32::from_le_bytes(patched[wz_data_off + 4..wz_data_off + 8].try_into().unwrap());
    assert_eq!(((wz_data_va + 4) as i64 + ti_disp as i64) as u64, 0x3000);

    let eh_info = read_elf_eh_frame_delta(&patched).unwrap().unwrap();
    let lsda_field_foff = eh_info.fileoff as usize + fde_lsda_off;
    let lsda_field_va = eh_info.vaddr + fde_lsda_off as u64;
    let lsda_disp = i32::from_le_bytes(
        patched[lsda_field_foff..lsda_field_foff + 4]
            .try_into()
            .unwrap(),
    );
    assert_eq!((lsda_field_va as i64 + lsda_disp as i64) as u64, wz_data_va);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn elf64_tls_tpoff32_and_gottpoff_resolution_and_new_tls_fail_closed() {
    let dir = temp_dir("elf64-tls");
    let (src, prep, work, delta_ok, delta_bad) = (
        dir.join("app.prev"),
        dir.join("app.prev.prepared"),
        dir.join("app"),
        dir.join("tls_ok.o"),
        dir.join("tls_new.o"),
    );

    // PT_TLS: memsz=16, align=16 -> tcb=16. TLS_VAR_A@0 (tpoff=-16, relax), TLS_VAR_B@8 (GOT 0x4000).
    let raw = build_rich_elf64(&RichElfSpec {
        is_pie: true,
        text_bytes: &[0x90; 48],
        text_symbols: &[("tls_reader", 0, 16), ("tail_fn", 16, 16)],
        rodata_symbols: &[],
        plt_imports: &[],
        got_globals: &[],
        with_dynamic_rela: true,
        tls_spec: Some((16, 16, &[("TLS_VAR_A", 0, false), ("TLS_VAR_B", 8, true)])),
    });
    fs::write(&src, &raw).unwrap();
    assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
    fs::copy(&prep, &work).unwrap();

    let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let text = obj.section_id(StandardSection::Text);
    let tls_a = add_undef_sym(&mut obj, b"TLS_VAR_A", SymbolKind::Tls);
    let tls_b = add_undef_sym(&mut obj, b"TLS_VAR_B", SymbolKind::Tls);
    let code: [u8; 24] = [
        0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0,
        0x48, 0x8B, 0x05, 0, 0, 0, 0,
        0x48, 0x8B, 0x0D, 0, 0, 0, 0,
        0xC3,
    ];
    let fn_off = obj.append_section_data(text, &code, 16);
    add_def_sym(&mut obj, b"tls_reader", text, fn_off, code.len() as u64, SymbolKind::Text, SymbolScope::Linkage);
    add_reloc(&mut obj, text, fn_off + 5, tls_a, 0, RelocationFlags::Elf { r_type: elf::R_X86_64_TPOFF32 });
    add_reloc(&mut obj, text, fn_off + 12, tls_b, -4, RelocationFlags::Elf { r_type: elf::R_X86_64_GOTTPOFF });
    add_reloc(&mut obj, text, fn_off + 19, tls_a, -4, RelocationFlags::Elf { r_type: elf::R_X86_64_GOTTPOFF });
    fs::write(&delta_ok, obj.write().unwrap()).unwrap();

    let out = patch_elf_x86_64_with_roots(&work, &[delta_ok.as_path()], &["tls_reader"]).unwrap();
    match out {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("base TLS patch failed: {why}"),
    }

    let patched = fs::read(&work).unwrap();
    let parsed = object::File::parse(patched.as_slice()).unwrap();
    let wz_patch = parsed.section_by_name(".wz.patch").unwrap();
    let patch_va = wz_patch.address();
    let patch_off = wz_patch.file_range().unwrap().0 as usize;
    let body = &patched[patch_off..patch_off + code.len()];

    assert_eq!(i32::from_le_bytes(body[5..9].try_into().unwrap()), -16);
    let got_disp = i32::from_le_bytes(body[12..16].try_into().unwrap());
    assert_eq!(((patch_va + 16) as i64 + got_disp as i64) as u64, 0x4000);
    assert_eq!(&body[16..19], &[0x48, 0xC7, 0xC1]);
    assert_eq!(i32::from_le_bytes(body[19..23].try_into().unwrap()), -16);

    // Unknown/new TLS symbol must fail closed cleanly.
    let mut bad = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let btext = bad.section_id(StandardSection::Text);
    let new_tls = add_undef_sym(&mut bad, b"BRAND_NEW_TLS", SymbolKind::Tls);
    let boff = bad.append_section_data(btext, &[0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0, 0xC3], 16);
    add_def_sym(&mut bad, b"tls_reader", btext, boff, 10, SymbolKind::Text, SymbolScope::Linkage);
    add_reloc(&mut bad, btext, boff + 5, new_tls, 0, RelocationFlags::Elf { r_type: elf::R_X86_64_TPOFF32 });
    fs::write(&delta_bad, bad.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    let bad_out =
        patch_elf_x86_64_with_roots(&work, &[delta_bad.as_path()], &["tls_reader"]).unwrap();
    assert!(
        matches!(bad_out, PatchOutcome::Fallback(ref m) if m.contains("TLS")),
        "expected fail-closed TLS fallback, got {bad_out:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn elf64_wzelfsy1_sidecar_lookup_and_present_indices_plt_got() {
    let dir = temp_dir("elf64-wzelfsy1");
    let (src, prep, stripped, delta) = (
        dir.join("app.prev"),
        dir.join("app.prev.prepared"),
        dir.join("app.stripped.prepared"),
        dir.join("delta.o"),
    );

    let raw = build_rich_elf64(&RichElfSpec {
        is_pie: true,
        text_bytes: &[0x90; 48],
        text_symbols: &[("target_fn", 0, 16), ("callee_fn", 16, 16)],
        rodata_symbols: &[("CONST_RO", b"hello\0")],
        plt_imports: &["puts"],
        got_globals: &["global_got_sym"],
        with_dynamic_rela: true,
        tls_spec: None,
    });
    fs::write(&src, &raw).unwrap();
    assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());

    let prep_symidx = prep.with_extension("prepared.symidx");
    assert!(prep_symidx.is_file());

    let base_syms = BaseBinarySymbols::open(&prep).unwrap();
    let hits = base_syms.present_indices(&[
        b"target_fn",
        b"puts",
        b"global_got_sym",
        b"missing_sym",
    ]);
    assert!(hits.contains(&0) && hits.contains(&1) && hits.contains(&2) && !hits.contains(&3));

    // Strip `.symtab` AND `.wz.symidx` (sh_size = 0) while keeping ONLY the external `WZELFSY1`
    // sidecar file to prove both `BaseBinarySymbols::open` and `patch_elf_x86_64_with_roots`
    // resolve symbols purely through the `WZELFSY1` sidecar reader!
    let mut stripped_bytes = fs::read(&prep).unwrap();
    let shoff = read_le_u64(&stripped_bytes, 40) as usize;
    let shnum = u16::from_le_bytes(stripped_bytes[60..62].try_into().unwrap()) as usize;
    let shstrndx = u16::from_le_bytes(stripped_bytes[62..64].try_into().unwrap()) as usize;
    let shstr_off = read_le_u64(&stripped_bytes, shoff + shstrndx * 64 + 24) as usize;
    for i in 0..shnum {
        let o = shoff + i * 64;
        let sh_name = read_le_u32(&stripped_bytes, o) as usize;
        let is_wz_symidx = stripped_bytes
            .get(shstr_off + sh_name..shstr_off + sh_name + 11)
            .is_some_and(|s| s == b".wz.symidx\0");
        if read_le_u32(&stripped_bytes, o + 4) == elf::SHT_SYMTAB || is_wz_symidx {
            write_le_u64(&mut stripped_bytes, o + 32, 0);
        }
    }
    fs::write(&stripped, &stripped_bytes).unwrap();
    fs::copy(&prep_symidx, stripped.with_extension("prepared.symidx")).unwrap();

    let stripped_syms = BaseBinarySymbols::open(&stripped).unwrap();
    assert_eq!(stripped_syms.address_of("target_fn"), Some(0x1000));
    assert_eq!(stripped_syms.address_of("CONST_RO"), Some(0x3000));
    assert!(stripped_syms.contains_extern("puts"));
    assert!(stripped_syms.contains_extern("global_got_sym"));

    let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let text = obj.section_id(StandardSection::Text);
    let callee = add_undef_sym(&mut obj, b"callee_fn", SymbolKind::Text);
    let fn_off = obj.append_section_data(text, &[0xE8, 0, 0, 0, 0, 0xC3], 16);
    add_def_sym(&mut obj, b"target_fn", text, fn_off, 6, SymbolKind::Text, SymbolScope::Linkage);
    add_reloc(&mut obj, text, fn_off + 1, callee, -4, RelocationFlags::Elf { r_type: elf::R_X86_64_PLT32 });
    fs::write(&delta, obj.write().unwrap()).unwrap();

    let out =
        patch_elf_x86_64_with_roots(&stripped, &[delta.as_path()], &["target_fn"]).unwrap();
    match out {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_patched_in_place, 1),
        PatchOutcome::Fallback(why) => panic!("WZELFSY1 sidecar patch failed: {why}"),
    }

    let _ = fs::remove_dir_all(&dir);
}
