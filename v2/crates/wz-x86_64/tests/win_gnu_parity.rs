//! Milestone 10B integration tests for Windows GNU (`x86_64-pc-windows-gnu`) and
//! `gnullvm` (`x86_64-pc-windows-gnullvm`) end-to-end compilation in `wz-x86_64`:
//! - Itanium `Invoke` / `LandingPad` / `Resume` lowering -> COFF `.pdata`/`.xdata` GCC SEH LSDA
//! - Shared landing-pad splitting (`plan_split_landing_pads`)
//! - Non-EH Win64 functions -> plain `Win64Unwind`
//! - DWARF debug info (`DebugFormat::Auto` -> `.debug_info`/`.debug_line`, no `.debug$S`)
//! - PE/COFF `dllimport` (`__imp_<name>`), COFF TLS (`_tls_index` / `.tls$`), and `global_asm!`

use object::pe as coff;
use object::{Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget};
use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    DataSection, EhClause, FuncEntry, FuncId, GlobalRef, ICmpPred, Linkage, Module, ModuleBuilder,
    Signature, TypeId, verify_module,
};
use wz_obj::{
    CoffGccUnwindBase, DataObject, DebugFile, DebugFormat, DebugInfo, DefinedFunction,
    DwarfVersion, LineEntry, Linkage as ObjLinkage, ObjSymbolId, ObjectModule, ObjectOptions,
    RelocKind, Relocation, SectionKind, SymbolDecl, SymbolKind, UnwindRecord,
    Visibility as ObjVisibility, write_object,
};
use wz_target::{CallingConv, TargetSpec};
use wz_x86_64::{
    CompiledModule, DllImportMap, ModuleCtx, SymRef, compile_module,
    compile_module_with_mono_cache_threads_and_dllimport,
};

const DW_EH_PE_ULEB128: u8 = 0x01;
const DW_EH_PE_PCREL_SDATA4: u8 = 0x1b;
const DW_EH_PE_OMIT: u8 = 0xff;

fn map_linkage(l: Linkage) -> ObjLinkage {
    match l {
        Linkage::Internal | Linkage::Private | Linkage::AvailableExternally => ObjLinkage::Local,
        Linkage::External => ObjLinkage::Global,
        Linkage::WeakAny | Linkage::WeakOdr | Linkage::LinkOnceAny | Linkage::LinkOnceOdr => {
            ObjLinkage::Weak
        }
        Linkage::Common => ObjLinkage::Common,
    }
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

fn reloc_symbol_name<'a>(file: &'a object::File<'a>, target: RelocationTarget) -> Option<&'a str> {
    match target {
        RelocationTarget::Symbol(idx) => file.symbol_by_index(idx).ok().and_then(|s| s.name().ok()),
        _ => None,
    }
}

fn compile_win_gnu_to_coff(
    ir: &Module,
    extern_data: &[bool],
    dllimport_funcs: &FxHashSet<FuncId>,
    dllimport_data: &FxHashSet<wz_ir::DataId>,
    emit_debug: bool,
    debug_info: Option<DebugInfo>,
) -> (CompiledModule, Vec<u8>) {
    verify_module(ir).unwrap_or_else(|e| {
        panic!("wz-ir verification failed: {e:#?}\n{}", wz_ir::print_module(ir))
    });

    let mut next_sym = 1u32;
    let mut alloc_sym = || {
        let s = SymRef(next_sym);
        next_sym += 1;
        s
    };

    let func_syms: Vec<SymRef> = (0..ir.func_index.len()).map(|_| alloc_sym()).collect();
    let data_syms: Vec<SymRef> = (0..ir.data_objects.len()).map(|_| alloc_sym()).collect();

    let mut imp_func_syms: FxHashMap<FuncId, SymRef> = FxHashMap::default();
    let mut imp_data_syms: FxHashMap<wz_ir::DataId, SymRef> = FxHashMap::default();
    let mut imp_extern_decls: Vec<SymbolDecl> = Vec::new();
    let mut bare_dllimport_ids: FxHashSet<ObjSymbolId> = FxHashSet::default();

    for (idx, entry) in ir.func_index.iter().enumerate() {
        let FuncEntry::Extern(ei) = *entry else {
            continue;
        };
        let fid = FuncId::new(idx as u32);
        if !dllimport_funcs.contains(&fid) {
            continue;
        }
        let ext = &ir.extern_funcs[ei as usize];
        let imp_sym = alloc_sym();
        imp_func_syms.insert(fid, imp_sym);
        bare_dllimport_ids.insert(ObjSymbolId(func_syms[idx].0));
        imp_extern_decls.push(SymbolDecl {
            id: ObjSymbolId(imp_sym.0),
            name: format!("__imp_{}", ext.name),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Data,
            weak_import: false,
            verbatim_name: true,
        });
    }
    for (idx, d) in ir.data_objects.iter().enumerate() {
        let did = wz_ir::DataId::from_usize(idx);
        if !extern_data.get(idx).copied().unwrap_or(false) || !dllimport_data.contains(&did) {
            continue;
        }
        let imp_sym = alloc_sym();
        imp_data_syms.insert(did, imp_sym);
        bare_dllimport_ids.insert(ObjSymbolId(data_syms[idx].0));
        imp_extern_decls.push(SymbolDecl {
            id: ObjSymbolId(imp_sym.0),
            name: format!("__imp_{}", d.name),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Data,
            weak_import: false,
            verbatim_name: true,
        });
    }

    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data,
        first_free_sym: next_sym,
        pic: true,
        emit_debug,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let compiled = if imp_func_syms.is_empty() && imp_data_syms.is_empty() {
        compile_module(ir, &ctx)
    } else {
        compile_module_with_mono_cache_threads_and_dllimport(
            ir,
            &ctx,
            None,
            1,
            Some(DllImportMap {
                func_imp_syms: &imp_func_syms,
                data_imp_syms: &imp_data_syms,
            }),
        )
    }
    .unwrap_or_else(|e| panic!("wz-x86_64 compile failed for {}: {e}", ir.target));

    let promoted_fn_syms: FxHashSet<u32> = compiled
        .global_asm_functions
        .iter()
        .map(|gf| gf.sym.0)
        .collect();

    let mut obj = ObjectModule::new(ir.target);
    obj.debug_info = debug_info;

    for (idx, entry) in ir.func_index.iter().enumerate() {
        let id = ObjSymbolId(func_syms[idx].0);
        match *entry {
            FuncEntry::Extern(ei) => {
                if bare_dllimport_ids.contains(&id) || promoted_fn_syms.contains(&id.0) {
                    continue;
                }
                let ext = &ir.extern_funcs[ei as usize];
                obj.extern_symbols.push(SymbolDecl {
                    id,
                    name: ext.name.clone(),
                    linkage: ObjLinkage::External,
                    visibility: ObjVisibility::Default,
                    kind: SymbolKind::Function,
                    weak_import: false,
                    verbatim_name: false,
                });
            }
            FuncEntry::Defined(fi) => {
                let f = &ir.functions[fi as usize];
                let cf = compiled
                    .functions
                    .iter()
                    .find(|c| c.func == f.id)
                    .expect("missing compiled function");
                let line_entries: Vec<LineEntry> = if emit_debug {
                    cf.inst_offsets
                        .iter()
                        .enumerate()
                        .map(|(i, &(_ir, off))| LineEntry {
                            code_offset: off,
                            file_id: 0,
                            line: (i as u32) + 10,
                            column: 1,
                            is_stmt: true,
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                obj.functions.push(DefinedFunction {
                    symbol: SymbolDecl {
                        id,
                        name: f.name.clone(),
                        linkage: map_linkage(f.meta.linkage),
                        visibility: ObjVisibility::Default,
                        kind: SymbolKind::Function,
                        weak_import: false,
                        verbatim_name: false,
                    },
                    bytes: cf.bytes.clone(),
                    align: cf.align,
                    relocs: cf.relocs.clone(),
                    unwind: Some(cf.unwind.clone()),
                    cold: false,
                    address_significant: true,
                    comdat: None,
                    section_override: None,
                    line_entries,
                    local_vars: Vec::new(),
                });
            }
        }
    }

    for gf in &compiled.global_asm_functions {
        obj.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(gf.sym.0),
                name: gf.name.clone(),
                linkage: gf.linkage,
                visibility: gf.visibility,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: true,
            },
            bytes: gf.bytes.clone(),
            align: gf.align,
            relocs: gf.relocs.clone(),
            unwind: None,
            cold: false,
            address_significant: true,
            comdat: None,
            section_override: gf.section_override.clone(),
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
    }

    for (idx, d) in ir.data_objects.iter().enumerate() {
        let id = ObjSymbolId(data_syms[idx].0);
        let is_tls = d.section == DataSection::Tls;
        if extern_data.get(idx).copied().unwrap_or(false) {
            if !bare_dllimport_ids.contains(&id) {
                obj.extern_symbols.push(SymbolDecl {
                    id,
                    name: d.name.clone(),
                    linkage: ObjLinkage::External,
                    visibility: ObjVisibility::Default,
                    kind: if is_tls {
                        SymbolKind::Tls
                    } else {
                        SymbolKind::Data
                    },
                    weak_import: false,
                    verbatim_name: false,
                });
            }
            continue;
        }
        let section = match d.section {
            DataSection::Rodata => SectionKind::Rodata,
            DataSection::Data => SectionKind::Data,
            DataSection::Bss => SectionKind::Bss,
            DataSection::Tls => SectionKind::TlsData,
            DataSection::InitArray => SectionKind::InitArray,
            DataSection::PgoCnt => SectionKind::Custom(".wz_pgo_cnt".to_owned()),
            DataSection::PgoMeta => SectionKind::Custom(".wz_pgo_meta".to_owned()),
        };
        let relocs: Vec<Relocation> = d
            .relocs
            .iter()
            .map(|r| {
                let sym = match r.target {
                    GlobalRef::Func(fid) => ObjSymbolId(func_syms[fid.index()].0),
                    GlobalRef::Data(did) => ObjSymbolId(data_syms[did.index()].0),
                };
                Relocation {
                    offset: r.offset,
                    symbol: sym,
                    kind: RelocKind::CoffAddr64,
                    addend: r.addend,
                }
            })
            .collect();
        obj.data.push(DataObject {
            symbol: SymbolDecl {
                id,
                name: d.name.clone(),
                linkage: map_linkage(d.linkage),
                visibility: ObjVisibility::Default,
                kind: if is_tls {
                    SymbolKind::Tls
                } else {
                    SymbolKind::Data
                },
                weak_import: false,
                verbatim_name: false,
            },
            section,
            bytes: d.bytes.clone(),
            zero_fill_len: 0,
            align: d.align.max(1),
            relocs,
            address_significant: true,
            comdat: None,
            section_override: None,
        });
    }
    obj.data.extend(compiled.const_pools.iter().cloned());
    obj.extern_symbols.extend(imp_extern_decls);
    for h in &compiled.helper_externs {
        obj.extern_symbols.push(SymbolDecl {
            id: ObjSymbolId(h.sym.0),
            name: h.name.clone(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: if h.name == "_tls_index" {
                SymbolKind::Data
            } else {
                SymbolKind::Function
            },
            weak_import: false,
            verbatim_name: false,
        });
    }
    for ge in &compiled.global_asm_externs {
        obj.extern_symbols.push(SymbolDecl {
            id: ObjSymbolId(ge.sym.0),
            name: ge.name.clone(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: ge.weak_import,
            verbatim_name: true,
        });
    }

    let bytes = write_object(&ir.target, &obj, &ObjectOptions {
        debug_format: DebugFormat::Auto,
        ..ObjectOptions::default()
    })
    .unwrap_or_else(|e| panic!("write_object failed for {}: {e}", ir.target));
    (compiled, bytes)
}

// =============================================================================
// 1. End-to-End Windows GNU & gnullvm: Invoke / LandingPad / Resume + DWARF
// =============================================================================

#[test]
fn win_gnu_and_gnullvm_invoke_landingpad_resume_emits_coff_gcc_seh_and_dwarf() {
    let empty_f = FxHashSet::default();
    let empty_d = FxHashSet::default();

    for (triple, pers_name) in [
        ("x86_64-pc-windows-gnu", "__gcc_personality_seh0"),
        ("x86_64-pc-windows-gnullvm", "rust_eh_personality"),
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        assert!(target.uses_gcc_seh());
        assert!(!target.uses_msvc_seh());

        let mut mb = ModuleBuilder::new(target);
        let personality = mb.declare_extern(
            pers_name,
            Signature::new(vec![], vec![TypeId::I32], CallingConv::Win64),
        );
        let may_throw = mb.declare_extern(
            "may_throw",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64),
        );
        let cleanup_hook = mb.declare_extern(
            "cleanup_hook",
            Signature::new(vec![TypeId::I64], vec![], CallingConv::Win64),
        );
        let typeinfo_sym = mb.add_data(
            "my_rtti_typeinfo",
            8,
            DataSection::Rodata,
            vec![0x11u8; 8],
        );

        // Function 1: Invoke -> LandingPad (typed catch + catch-all + cleanup) -> Resume.
        let eh_fn = mb.declare_function(
            "win_gnu_invoke_catch",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(eh_fn);
            let bb_entry = fb.create_block();
            let bb_ok = fb.create_block();
            let bb_lpad = fb.create_block();
            let bb_caught = fb.create_block();
            let bb_resume = fb.create_block();

            let arg = fb.param(0);

            fb.switch_to_block(bb_entry);
            let (_, res_opt) = fb.invoke(
                may_throw,
                &[arg],
                TypeId::I64,
                bb_ok,
                bb_lpad,
                None,
                None,
            );
            let res = res_opt.unwrap();

            fb.switch_to_block(bb_ok);
            fb.ret(&[res]);

            fb.switch_to_block(bb_lpad);
            let (_, lp) = fb.landingpad(
                TypeId::pair(TypeId::PTR, TypeId::I32).unwrap(),
                personality,
                true,
                vec![
                    EhClause::Catch(GlobalRef::Data(typeinfo_sym)),
                    EhClause::CatchAll,
                ],
            );
            let sel = fb.extract_result(lp, 1);
            let zero = fb.const_int(TypeId::I32, 0);
            let is_catch = fb.icmp(ICmpPred::Ne, sel, zero);
            fb.branch(is_catch, bb_caught, bb_resume);

            fb.switch_to_block(bb_caught);
            let caught_val = fb.const_int(TypeId::I64, 777);
            fb.ret(&[caught_val]);

            fb.switch_to_block(bb_resume);
            fb.call(cleanup_hook, &[arg], TypeId::VOID, None, None);
            fb.resume(lp);
            fb.finish();
        }

        // Function 2: plain Win64 non-EH function -> emits `Win64Unwind` with `handler: None`.
        let plain_fn = mb.declare_function(
            "win_gnu_plain_add",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(plain_fn);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let b = fb.param(1);
            let sum = fb.add(a, b);
            fb.ret(&[sum]);
            fb.finish();
        }

        let dbg_info = DebugInfo {
            producer: "whizzler-v2".to_owned(),
            comp_dir: ".".to_owned(),
            main_file: "src/win_gnu.rs".to_owned(),
            files: vec![DebugFile {
                path: "src/win_gnu.rs".to_owned(),
                directory: None,
                md5: None,
            }],
            dwarf_version: DwarfVersion::V4,
            emit_codeview: false,
            types: Vec::new(),
        };

        let (compiled, obj_bytes) = compile_win_gnu_to_coff(
            mb.module(),
            &[false],
            &empty_f,
            &empty_d,
            true,
            Some(dbg_info),
        );

        // No MSVC funclets generated for Windows GNU / gnullvm!
        assert!(
            compiled.funclets.is_empty(),
            "{triple}: Windows GNU must not emit MSVC funclets"
        );
        // `_Unwind_Resume` helper extern emitted for `Resume`.
        assert!(
            compiled
                .helper_externs
                .iter()
                .any(|h| h.name == "_Unwind_Resume"),
            "{triple}: expected _Unwind_Resume helper extern"
        );

        // Inspect compiled EH function's `UnwindRecord::CoffGccSeh`.
        let cf_eh = compiled
            .functions
            .iter()
            .find(|c| c.func == eh_fn)
            .expect("missing eh_fn");
        match &cf_eh.unwind {
            UnwindRecord::CoffGccSeh {
                base: CoffGccUnwindBase::Win64 { .. },
                handler,
                lsda,
            } => {
                assert!(handler.is_some(), "{triple}: handler must be attached");
                let lsda = lsda.as_ref().expect("LSDA must be present");
                let mut cursor = 0u32;
                for cs in &lsda.call_sites {
                    assert_eq!(cs.start, cursor, "{triple}: gap in LSDA call_sites");
                    assert!(cs.length > 0);
                    cursor += cs.length;
                }
                assert_eq!(cursor, cf_eh.bytes.len() as u32);
                assert_eq!(
                    lsda.call_sites.iter().filter(|cs| cs.landing_pad != 0).count(),
                    1
                );
                assert_eq!(lsda.actions.len(), 3);
                assert_eq!(lsda.type_table.len(), 2);
                assert!(lsda.type_table[0].is_some());
                assert!(lsda.type_table[1].is_none());
            }
            other => panic!("{triple}: expected CoffGccSeh(Win64), got {other:?}"),
        }

        // Plain non-EH function keeps plain `Win64Unwind` with `handler: None`.
        let cf_plain = compiled
            .functions
            .iter()
            .find(|c| c.func == plain_fn)
            .expect("missing plain_fn");
        assert!(
            matches!(
                cf_plain.unwind,
                UnwindRecord::Win64Unwind { handler: None, .. }
            ),
            "{triple}: expected plain Win64Unwind for non-EH function, got {:?}",
            cf_plain.unwind
        );

        // Parse emitted PE/COFF object and inspect `.pdata`, `.xdata`, `.text`, and DWARF sections.
        let parsed = object::File::parse(obj_bytes.as_slice()).expect("COFF parse");
        assert!(parsed.section_by_name(".pdata").is_some(), "{triple}");
        let xdata = parsed.section_by_name(".xdata").expect("missing .xdata");
        let xdata_bytes = xdata.data().unwrap();
        let xdata_relocs: Vec<_> = xdata.relocations().collect();

        // Personality relocation via `IMAGE_REL_AMD64_ADDR32NB`.
        let (h_off, h_rel) = xdata_relocs
            .iter()
            .find(|(_, r)| reloc_symbol_name(&parsed, r.target()) == Some(pers_name))
            .unwrap_or_else(|| panic!("{triple}: missing personality reloc in .xdata"));
        assert_eq!(
            h_rel.flags(),
            RelocationFlags::Coff {
                typ: coff::IMAGE_REL_AMD64_ADDR32NB
            }
        );

        // Inline Itanium LSDA immediately after ExceptionHandler RVA.
        let lsda_off = (*h_off as usize) + 4;
        assert_eq!(xdata_bytes[lsda_off], DW_EH_PE_OMIT);
        assert_eq!(xdata_bytes[lsda_off + 1], DW_EH_PE_PCREL_SDATA4);
        let (ttype_rel_off, uleb_len) = decode_uleb128(&xdata_bytes[lsda_off + 2..]);
        let cs_enc_pos = lsda_off + 2 + uleb_len;
        assert_eq!(xdata_bytes[cs_enc_pos], DW_EH_PE_ULEB128);
        let ttype_base = cs_enc_pos + (ttype_rel_off as usize);
        let typed_slot = ttype_base - 4;
        assert_eq!(
            i32::from_le_bytes(xdata_bytes[typed_slot..typed_slot + 4].try_into().unwrap()),
            4
        );
        let (_, tt_rel) = xdata_relocs
            .iter()
            .find(|(off, _)| *off == typed_slot as u64)
            .expect("missing TType REL32 reloc in .xdata");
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

        // `.text` contains call reloc to `_Unwind_Resume`.
        let text = parsed.section_by_name(".text").expect("missing .text");
        assert!(
            text.relocations()
                .any(|(_, r)| reloc_symbol_name(&parsed, r.target()) == Some("_Unwind_Resume")),
            "{triple}: expected _Unwind_Resume relocation in .text"
        );

        // DWARF debug sections emitted automatically on Windows GNU / gnullvm (no `.debug$S` or `.eh_frame`).
        assert!(parsed.section_by_name(".debug_info").is_some(), "{triple}");
        assert!(parsed.section_by_name(".debug_line").is_some(), "{triple}");
        assert!(parsed.section_by_name(".debug$S").is_none(), "{triple}");
        assert!(parsed.section_by_name(".eh_frame").is_none(), "{triple}");
    }
}

// =============================================================================
// 2. Shared Landing Pad Splitting (`plan_split_landing_pads`) on Windows GNU
// =============================================================================

#[test]
fn win_gnu_shared_landing_pad_splits_for_multiple_invokes() {
    let target = TargetSpec::parse("x86_64-pc-windows-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let personality = mb.declare_extern(
        "__gcc_personality_seh0",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::Win64),
    );
    let step = mb.declare_extern(
        "may_throw_step",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64),
    );
    let fid = mb.declare_function(
        "two_invokes_shared_lpad",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        let bb1 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_lpad = fb.create_block();

        let arg = fb.param(0);
        fb.switch_to_block(bb0);
        let (_, r1) = fb.invoke(step, &[arg], TypeId::I64, bb1, bb_lpad, None, None);

        fb.switch_to_block(bb1);
        let (_, r2) = fb.invoke(step, &[r1.unwrap()], TypeId::I64, bb_ok, bb_lpad, None, None);

        fb.switch_to_block(bb_ok);
        fb.ret(&[r2.unwrap()]);

        fb.switch_to_block(bb_lpad);
        let (_, lp) = fb.landingpad(
            TypeId::pair(TypeId::PTR, TypeId::I32).unwrap(),
            personality,
            true,
            Vec::new(),
        );
        fb.resume(lp);
        fb.finish();
    }

    let empty_f = FxHashSet::default();
    let empty_d = FxHashSet::default();
    let (compiled, obj_bytes) =
        compile_win_gnu_to_coff(mb.module(), &[], &empty_f, &empty_d, false, None);

    assert!(compiled.funclets.is_empty());
    let cf = &compiled.functions[0];
    let UnwindRecord::CoffGccSeh {
        lsda: Some(lsda), ..
    } = &cf.unwind
    else {
        panic!("expected CoffGccSeh with LSDA, got {:?}", cf.unwind);
    };
    let invoke_sites: Vec<_> = lsda
        .call_sites
        .iter()
        .filter(|cs| cs.landing_pad != 0)
        .collect();
    assert_eq!(
        invoke_sites.len(),
        2,
        "expected 2 distinct invoke call-sites sharing landing pad"
    );

    let parsed = object::File::parse(obj_bytes.as_slice()).expect("COFF parse");
    assert!(parsed.section_by_name(".pdata").is_some());
    assert!(parsed.section_by_name(".xdata").is_some());
}

// =============================================================================
// 3. `dllimport`, COFF TLS (`_tls_index`), and `global_asm!` on Windows GNU
// =============================================================================

#[test]
fn win_gnu_supports_dllimport_coff_tls_and_global_asm() {
    for triple in ["x86_64-pc-windows-gnu", "x86_64-pc-windows-gnullvm"] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut mb = ModuleBuilder::new(target);

        let imp_fn = mb.declare_extern(
            "dll_compute",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64),
        );
        let imp_data = mb.add_data("dll_seed", 8, DataSection::Rodata, Vec::new());
        let tls_slot = mb.add_data(
            "gnu_tls_val",
            8,
            DataSection::Tls,
            42i64.to_le_bytes().to_vec(),
        );
        let asm_fn = mb.declare_extern(
            "gnu_asm_helper",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64),
        );
        mb.add_global_asm(
            ".text\n\
             .globl gnu_asm_helper\n\
             gnu_asm_helper:\n\
             lea rax, [rcx + 1]\n\
             ret\n",
        );

        let driver = mb.declare_function(
            "win_gnu_combo",
            vec![],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(driver);
            let bb = fb.create_block();
            fb.switch_to_block(bb);

            let dp = fb.addr_of_data(imp_data);
            let seed = fb.load(dp, TypeId::I64, 8);
            let tp = fb.addr_of_data(tls_slot);
            let tls_v = fb.load(tp, TypeId::I64, 8);
            let sum = fb.add(seed, tls_v);
            let r1 = fb.call(imp_fn, &[sum], TypeId::I64, None, None).unwrap();
            let r2 = fb.call(asm_fn, &[r1], TypeId::I64, None, None).unwrap();
            fb.ret(&[r2]);
            fb.finish();
        }

        let dllimport_funcs: FxHashSet<_> = [imp_fn].into_iter().collect();
        let dllimport_data: FxHashSet<_> = [imp_data].into_iter().collect();
        let (compiled, obj_bytes) = compile_win_gnu_to_coff(
            mb.module(),
            &[true, false],
            &dllimport_funcs,
            &dllimport_data,
            false,
            None,
        );

        assert!(
            compiled.helper_externs.iter().any(|h| h.name == "_tls_index"),
            "{triple}: expected _tls_index helper extern for COFF TLS"
        );
        assert!(
            compiled
                .global_asm_functions
                .iter()
                .any(|f| f.name == "gnu_asm_helper"),
            "{triple}: expected global_asm gnu_asm_helper definition"
        );

        let parsed = object::File::parse(obj_bytes.as_slice()).expect("COFF parse");
        let text = parsed.section_by_name(".text").expect("missing .text");
        let reloc_targets: Vec<&str> = text
            .relocations()
            .filter_map(|(_, r)| reloc_symbol_name(&parsed, r.target()))
            .collect();
        assert!(
            reloc_targets.contains(&"__imp_dll_compute"),
            "{triple}: expected __imp_dll_compute reloc, got {reloc_targets:?}"
        );
        assert!(
            reloc_targets.contains(&"__imp_dll_seed"),
            "{triple}: expected __imp_dll_seed reloc, got {reloc_targets:?}"
        );
        assert!(
            reloc_targets.contains(&"_tls_index"),
            "{triple}: expected _tls_index reloc, got {reloc_targets:?}"
        );
        assert!(
            reloc_targets.contains(&"gnu_tls_val"),
            "{triple}: expected gnu_tls_val SECREL reloc, got {reloc_targets:?}"
        );
        assert!(
            parsed.symbols().any(|s| s.name().ok() == Some("gnu_asm_helper") && !s.is_undefined()),
            "{triple}: expected defined gnu_asm_helper symbol"
        );
        assert!(
            parsed
                .sections()
                .any(|s| s.name().ok().is_some_and(|n| n.starts_with(".tls"))),
            "{triple}: expected .tls$ section"
        );
    }
}
