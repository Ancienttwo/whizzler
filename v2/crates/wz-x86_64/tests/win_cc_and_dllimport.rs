//! Tests for Windows calling conventions (`CallingConv::Vectorcall`, `CallingConv::EfiApi`)
//! and PE/COFF `dllimport` (`__imp_<name>` IAT indirection) in `wz-x86_64`.

use object::{Object, ObjectSection, ObjectSymbol, RelocationTarget};
use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    DataSection, FuncEntry, FuncId, InstFlags, Linkage, Module, ModuleBuilder, Opcode, Signature,
    TypeId, verify_module,
};
use wz_obj::{
    DataObject, DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule, ObjectOptions,
    RelocKind, SectionKind, SymbolDecl, SymbolKind, UnwindRecord, Visibility as ObjVisibility,
    Win64UnwindCode, write_object,
};
use wz_target::{CallingConv, CpuFeatures, TargetSpec, X86_64Features};
use wz_x86_64::abi::{AbiKind, ArgLoc, RetLoc, plan_call_abi, plan_func_abi};
use wz_x86_64::enc::regs::{Gpr, VecWidth};
use wz_x86_64::regs::{callee_saved_reg_set, preg_gpr, preg_vec, preg_xmm};
use wz_x86_64::{
    CompiledModule, DllImportMap, ModuleCtx, SymRef,
    compile_module_with_mono_cache_threads_and_dllimport,
};

fn win64_target(v3: bool) -> TargetSpec {
    let mut t = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    t.features = CpuFeatures::X86_64(if v3 {
        X86_64Features::x86_64_v3()
    } else {
        X86_64Features::baseline()
    });
    t
}

fn linux_x64_target() -> TargetSpec {
    let mut t = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    t.features = CpuFeatures::X86_64(X86_64Features::baseline());
    t
}

fn map_linkage(l: Linkage) -> ObjLinkage {
    match l {
        Linkage::Internal | Linkage::Private => ObjLinkage::Local,
        Linkage::External => ObjLinkage::Global,
        Linkage::WeakAny | Linkage::WeakOdr | Linkage::LinkOnceAny | Linkage::LinkOnceOdr => {
            ObjLinkage::Weak
        }
        Linkage::Common => ObjLinkage::Common,
        Linkage::AvailableExternally => ObjLinkage::Local,
    }
}

struct CompiledCoffArtifact {
    compiled: CompiledModule,
    obj_bytes: Vec<u8>,
    func_syms: Vec<SymRef>,
    data_syms: Vec<SymRef>,
    imp_func_syms: FxHashMap<FuncId, SymRef>,
    imp_data_syms: FxHashMap<wz_ir::DataId, SymRef>,
}

/// Compiles `module` with optional PE/COFF `dllimport` sets and `dllexport` sets and emits
/// a validated PE/COFF `.obj` via `wz_obj::write_object`.
fn compile_and_emit_coff(
    module: &Module,
    extern_data: &FxHashSet<wz_ir::DataId>,
    dllimport_funcs: &FxHashSet<FuncId>,
    dllimport_data: &FxHashSet<wz_ir::DataId>,
    dllexport_funcs: &FxHashSet<FuncId>,
    dllexport_data: &FxHashSet<wz_ir::DataId>,
) -> CompiledCoffArtifact {
    if let Err(errs) = verify_module(module) {
        panic!(
            "wz-ir verification failed: {errs:#?}\n{}",
            wz_ir::print_module(module)
        );
    }

    let mut next_sym: u32 = 1;
    let mut alloc_sym = || {
        let s = SymRef(next_sym);
        next_sym += 1;
        s
    };

    let func_syms: Vec<SymRef> = (0..module.func_index.len()).map(|_| alloc_sym()).collect();
    let data_syms: Vec<SymRef> = (0..module.data_objects.len()).map(|_| alloc_sym()).collect();
    let extern_data_vec: Vec<bool> = (0..module.data_objects.len())
        .map(|i| extern_data.contains(&wz_ir::DataId::from_usize(i)))
        .collect();

    let mut imp_func_syms: FxHashMap<FuncId, SymRef> = FxHashMap::default();
    let mut imp_data_syms: FxHashMap<wz_ir::DataId, SymRef> = FxHashMap::default();
    let mut imp_extern_decls: Vec<SymbolDecl> = Vec::new();
    let mut bare_dllimport_ids: FxHashSet<ObjSymbolId> = FxHashSet::default();

    for (idx, entry) in module.func_index.iter().enumerate() {
        let FuncEntry::Extern(ei) = *entry else {
            continue;
        };
        let fid = FuncId::new(idx as u32);
        if !dllimport_funcs.contains(&fid) {
            continue;
        }
        let ext = &module.extern_funcs[ei as usize];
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
    for (idx, d) in module.data_objects.iter().enumerate() {
        let did = wz_ir::DataId::from_usize(idx);
        if !extern_data.contains(&did) || !dllimport_data.contains(&did) {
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
        extern_data: &extern_data_vec,
        first_free_sym: next_sym,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let dllimport = if imp_func_syms.is_empty() && imp_data_syms.is_empty() {
        None
    } else {
        Some(DllImportMap {
            func_imp_syms: &imp_func_syms,
            data_imp_syms: &imp_data_syms,
        })
    };
    let compiled = compile_module_with_mono_cache_threads_and_dllimport(
        module, &ctx, None, 1, dllimport,
    )
    .unwrap_or_else(|e| {
        panic!(
            "wz-x86_64 compilation failed: {e}\n{}",
            wz_ir::print_module(module)
        )
    });

    let mut obj = ObjectModule::new(module.target);
    for cf in &compiled.functions {
        let ir_f = module.defined_func(cf.func).expect("defined func");
        let id = ObjSymbolId(func_syms[cf.func.index()].0);
        if dllexport_funcs.contains(&cf.func) {
            obj.dllexport_symbols.push(id);
        }
        obj.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id,
                name: ir_f.name.clone(),
                linkage: map_linkage(ir_f.meta.linkage),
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
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
    }
    for fl in &compiled.funclets {
        obj.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(fl.sym.0),
                name: fl.name.clone(),
                linkage: ObjLinkage::Local,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: fl.bytes.clone(),
            align: fl.align,
            relocs: fl.relocs.clone(),
            unwind: Some(fl.unwind.clone()),
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: fl.section_override.clone(),
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
    }
    for (idx, d) in module.data_objects.iter().enumerate() {
        let did = wz_ir::DataId::from_usize(idx);
        let id = ObjSymbolId(data_syms[idx].0);
        if extern_data.contains(&did) {
            if !bare_dllimport_ids.contains(&id) {
                obj.extern_symbols.push(SymbolDecl {
                    id,
                    name: d.name.clone(),
                    linkage: ObjLinkage::External,
                    visibility: ObjVisibility::Default,
                    kind: SymbolKind::Data,
                    weak_import: false,
                    verbatim_name: false,
                });
            }
            continue;
        }
        if dllexport_data.contains(&did) {
            obj.dllexport_symbols.push(id);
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
        obj.data.push(DataObject {
            symbol: SymbolDecl {
                id,
                name: d.name.clone(),
                linkage: map_linkage(d.linkage),
                visibility: ObjVisibility::Default,
                kind: if d.section == DataSection::Tls {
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
            relocs: Vec::new(),
            address_significant: true,
            comdat: None,
            section_override: None,
        });
    }
    obj.data.extend(compiled.const_pools.iter().cloned());

    for ext in &module.extern_funcs {
        let id = ObjSymbolId(func_syms[ext.id.index()].0);
        if !bare_dllimport_ids.contains(&id) {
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
    }
    obj.extern_symbols.extend(imp_extern_decls);
    for helper in &compiled.helper_externs {
        obj.extern_symbols.push(SymbolDecl {
            id: ObjSymbolId(helper.sym.0),
            name: helper.name.clone(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: if helper.name == "_tls_index" {
                SymbolKind::Data
            } else {
                SymbolKind::Function
            },
            weak_import: false,
            verbatim_name: false,
        });
    }

    let obj_bytes = write_object(&module.target, &obj, &ObjectOptions::default())
        .expect("wz_obj::write_object COFF emission");
    CompiledCoffArtifact {
        compiled,
        obj_bytes,
        func_syms,
        data_syms,
        imp_func_syms,
        imp_data_syms,
    }
}

/// Verifies that the machine code bytes right before a `CoffRel32` relocation encode a
/// 64-bit RIP-relative memory load (`mov r64, qword ptr [rip + __imp_<name>]`, opcode `0x8B`),
/// confirming the IAT slot is dereferenced rather than referenced via `lea` or direct `call`.
fn assert_rip_iat_load(bytes: &[u8], reloc_offset: u32, label: &str) {
    let off = reloc_offset as usize;
    assert!(
        off >= 3 && off + 4 <= bytes.len(),
        "{label}: CoffRel32 offset {off} out of bounds for {} bytes",
        bytes.len()
    );
    let rex = bytes[off - 3];
    let opcode = bytes[off - 2];
    let modrm = bytes[off - 1];
    assert!(
        rex == 0x48 || rex == 0x4C,
        "{label}: expected REX.W (0x48/0x4C) before mov [rip+__imp], got 0x{rex:02x} at {}",
        off - 3
    );
    assert_eq!(
        opcode, 0x8B,
        "{label}: expected MOV r64, r/m64 (0x8B) for IAT dereference, got 0x{opcode:02x}"
    );
    assert_eq!(
        modrm & 0xC7,
        0x05,
        "{label}: expected RIP-relative ModRM (mod=00, rm=101), got 0x{modrm:02x}"
    );
}

#[test]
fn vectorcall_abi_planning_6_vec_4_gpr_direct_v128_v256_hva_and_returns() {
    let win = win64_target(true);
    let linux = linux_x64_target();
    let feats = X86_64Features::x86_64_v3();

    assert_eq!(
        AbiKind::from_target_and_cc(&win, CallingConv::Vectorcall).unwrap(),
        AbiKind::Win64
    );
    assert_eq!(
        AbiKind::from_target_and_cc(&linux, CallingConv::Vectorcall).unwrap(),
        AbiKind::Win64
    );

    // Case A: 6 FP/SIMD args (`xmm0..xmm5`), direct `V128`/`V256` passing & `V256` direct return.
    let sig_6vec = Signature::new(
        vec![
            TypeId::F64,
            TypeId::F32,
            TypeId::V128_F32,
            TypeId::V256_F64,
            TypeId::V128_I32,
            TypeId::F64,
        ],
        vec![TypeId::V256_F64],
        CallingConv::Vectorcall,
    );
    let fl_6vec = plan_func_abi(&win, &sig_6vec).unwrap();
    assert_eq!(fl_6vec.abi, AbiKind::Win64);
    assert_eq!(fl_6vec.shadow_space_bytes, 32);
    assert_eq!(fl_6vec.max_red_zone_bytes, 0);
    assert_eq!(fl_6vec.params[0].locs, vec![ArgLoc::Reg(preg_xmm(0))]);
    assert_eq!(fl_6vec.params[1].locs, vec![ArgLoc::Reg(preg_xmm(1))]);
    assert_eq!(
        fl_6vec.params[2].locs,
        vec![ArgLoc::Reg(preg_vec(2, VecWidth::V128))]
    );
    assert_eq!(
        fl_6vec.params[3].locs,
        vec![ArgLoc::Reg(preg_vec(3, VecWidth::V256))]
    );
    assert_eq!(
        fl_6vec.params[4].locs,
        vec![ArgLoc::Reg(preg_vec(4, VecWidth::V128))]
    );
    assert_eq!(fl_6vec.params[5].locs, vec![ArgLoc::Reg(preg_xmm(5))]);
    assert_eq!(fl_6vec.ret, RetLoc::Regs(vec![preg_vec(0, VecWidth::V256)]));
    let cl_6vec = plan_call_abi(&win, &sig_6vec, &sig_6vec.params, None, feats).unwrap();
    assert_eq!(cl_6vec.outgoing_arg_bytes, 48);

    // Case B: Microsoft x64 __vectorcall mixed GPR + SIMD + stack (official example2 layout).
    let sig_mixed = Signature::new(
        vec![
            TypeId::I64,
            TypeId::V128_F32,
            TypeId::I64,
            TypeId::V128_F32,
            TypeId::V256_F32,
            TypeId::F32,
            TypeId::I64,
        ],
        vec![TypeId::V256_F32],
        CallingConv::Vectorcall,
    );
    let fl_mixed = plan_func_abi(&win, &sig_mixed).unwrap();
    assert_eq!(fl_mixed.params[0].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::Rcx))]);
    assert_eq!(
        fl_mixed.params[1].locs,
        vec![ArgLoc::Reg(preg_vec(1, VecWidth::V128))]
    );
    assert_eq!(fl_mixed.params[2].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::R8))]);
    assert_eq!(
        fl_mixed.params[3].locs,
        vec![ArgLoc::Reg(preg_vec(3, VecWidth::V128))]
    );
    assert_eq!(
        fl_mixed.params[4].locs,
        vec![ArgLoc::Reg(preg_vec(4, VecWidth::V256))]
    );
    assert_eq!(fl_mixed.params[5].locs, vec![ArgLoc::Reg(preg_xmm(5))]);
    assert_eq!(fl_mixed.params[6].locs, vec![ArgLoc::Stack(48)]);
    assert_eq!(fl_mixed.ret, RetLoc::Regs(vec![preg_vec(0, VecWidth::V256)]));

    // Case C: 4 GPR args (`rcx, rdx, r8, r9`) + 2 FP args (`xmm4, xmm5`) + stack arg.
    let sig_4gpr = Signature::new(
        vec![
            TypeId::I64,
            TypeId::I64,
            TypeId::I64,
            TypeId::I64,
            TypeId::F64,
            TypeId::F64,
            TypeId::I64,
        ],
        vec![TypeId::F64],
        CallingConv::Vectorcall,
    );
    let fl_4gpr = plan_func_abi(&win, &sig_4gpr).unwrap();
    assert_eq!(fl_4gpr.params[0].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::Rcx))]);
    assert_eq!(fl_4gpr.params[1].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::Rdx))]);
    assert_eq!(fl_4gpr.params[2].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::R8))]);
    assert_eq!(fl_4gpr.params[3].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::R9))]);
    assert_eq!(fl_4gpr.params[4].locs, vec![ArgLoc::Reg(preg_xmm(4))]);
    assert_eq!(fl_4gpr.params[5].locs, vec![ArgLoc::Reg(preg_xmm(5))]);
    assert_eq!(fl_4gpr.params[6].locs, vec![ArgLoc::Stack(48)]);
    assert_eq!(fl_4gpr.ret, RetLoc::Regs(vec![preg_xmm(0)]));

    // Case D: Two-pass HVA assignment (`pair(V128, V128)` receives unused `xmm0, xmm1`) + pair return.
    let hva2 = TypeId::pair(TypeId::V128_F32, TypeId::V128_F32).unwrap();
    let sig_hva = Signature::new(
        vec![TypeId::I64, hva2, TypeId::I64, TypeId::V128_F32],
        vec![TypeId::V128_F32, TypeId::V128_F32],
        CallingConv::Vectorcall,
    );
    let fl_hva = plan_func_abi(&win, &sig_hva).unwrap();
    assert_eq!(fl_hva.params[0].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::Rcx))]);
    assert_eq!(
        fl_hva.params[1].locs,
        vec![
            ArgLoc::Reg(preg_vec(0, VecWidth::V128)),
            ArgLoc::Reg(preg_vec(1, VecWidth::V128)),
        ]
    );
    assert_eq!(fl_hva.params[2].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::R8))]);
    assert_eq!(
        fl_hva.params[3].locs,
        vec![ArgLoc::Reg(preg_vec(3, VecWidth::V128))]
    );
    assert_eq!(
        fl_hva.ret,
        RetLoc::Regs(vec![
            preg_vec(0, VecWidth::V128),
            preg_vec(1, VecWidth::V128),
        ])
    );

    // Case E: Caller clobbers and callee-saved register sets match Win64 identically.
    let cs_vc = callee_saved_reg_set(AbiKind::Win64, CallingConv::Vectorcall);
    let cs_w64 = callee_saved_reg_set(AbiKind::Win64, CallingConv::Win64);
    assert_eq!(cs_vc, cs_w64);
    for g in [Gpr::Rax, Gpr::Rcx, Gpr::Rdx, Gpr::R8, Gpr::R9, Gpr::R10, Gpr::R11] {
        assert!(cl_6vec.clobbers.contains(preg_gpr(g)));
        assert!(!cs_vc.contains(preg_gpr(g)));
    }
    for g in [Gpr::Rbx, Gpr::Rdi, Gpr::Rsi, Gpr::R12, Gpr::R13, Gpr::R14, Gpr::R15] {
        assert!(!cl_6vec.clobbers.contains(preg_gpr(g)));
        assert!(cs_vc.contains(preg_gpr(g)));
    }
    for x in 0..6 {
        assert!(cl_6vec.clobbers.contains(preg_xmm(x)));
        assert!(!cs_vc.contains(preg_xmm(x)));
    }
    for x in 6..16 {
        assert!(!cl_6vec.clobbers.contains(preg_xmm(x)));
        assert!(cs_vc.contains(preg_xmm(x)));
    }
}

#[test]
fn efiapi_maps_to_win64_on_linux_and_windows_targets() {
    let linux = linux_x64_target();
    let win = win64_target(false);
    let feats = X86_64Features::baseline();

    for target in [&linux, &win] {
        assert_eq!(
            AbiKind::from_target_and_cc(target, CallingConv::EfiApi).unwrap(),
            AbiKind::Win64
        );
        let sig = Signature::new(
            vec![
                TypeId::I64,
                TypeId::I64,
                TypeId::I64,
                TypeId::I64,
                TypeId::I64,
                TypeId::F64,
            ],
            vec![TypeId::I64],
            CallingConv::EfiApi,
        );
        let fl = plan_func_abi(target, &sig).unwrap();
        assert_eq!(fl.abi, AbiKind::Win64);
        assert_eq!(fl.shadow_space_bytes, 32);
        assert_eq!(fl.max_red_zone_bytes, 0);
        assert_eq!(fl.chkstk_threshold, Some(4096));
        assert_eq!(fl.params[0].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::Rcx))]);
        assert_eq!(fl.params[1].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::Rdx))]);
        assert_eq!(fl.params[2].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::R8))]);
        assert_eq!(fl.params[3].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::R9))]);
        assert_eq!(fl.params[4].locs, vec![ArgLoc::Stack(32)]);
        assert_eq!(fl.params[5].locs, vec![ArgLoc::Stack(40)]);
        assert_eq!(fl.ret, RetLoc::Regs(vec![preg_gpr(Gpr::Rax)]));

        let cl = plan_call_abi(target, &sig, &sig.params, None, feats).unwrap();
        assert_eq!(cl.abi, AbiKind::Win64);
        assert_eq!(cl.outgoing_arg_bytes, 48);

        let cs = callee_saved_reg_set(AbiKind::SysV64, CallingConv::EfiApi);
        assert_eq!(cs, callee_saved_reg_set(AbiKind::Win64, CallingConv::Win64));
        assert!(cs.contains(preg_gpr(Gpr::Rdi)));
        assert!(cs.contains(preg_gpr(Gpr::Rsi)));
        for x in 6..16 {
            assert!(cs.contains(preg_xmm(x)));
        }
    }

    // End-to-end Linux x86_64 codegen of an `EfiApi` function calling an extern `EfiApi` helper.
    let mut mb = ModuleBuilder::new(linux);
    let ext = mb.declare_extern(
        "uefi_boot_svc",
        Signature::new(
            vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::EfiApi,
        ),
    );
    let entry = mb.declare_function(
        "efi_main",
        vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::EfiApi,
    );
    {
        let mut fb = mb.build_function(entry);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.param(0);
        let b = fb.param(1);
        let c = fb.param(2);
        let d = fb.param(3);
        let e = fb.param(4);
        let r = fb.call(ext, &[a, b, c, d], TypeId::I64, None, None).unwrap();
        let sum = fb.add(r, e);
        fb.ret(&[sum]);
        fb.finish();
    }
    let ir = mb.finish();
    verify_module(&ir).expect("verify efiapi module");
    let func_syms = vec![SymRef(1), SymRef(2)];
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 3,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let compiled = compile_module_with_mono_cache_threads_and_dllimport(&ir, &ctx, None, 1, None)
        .expect("compile linux efiapi module");
    assert_eq!(compiled.functions.len(), 1);
    assert!(!compiled.functions[0].bytes.is_empty());
}

#[test]
fn vectorcall_codegen_direct_v128_v256_xmm6_preservation_and_tail_call() {
    let target = win64_target(true);
    let mut mb = ModuleBuilder::new(target);

    let ext_vc = mb.declare_extern(
        "ext_vc_v128",
        Signature::new(
            vec![TypeId::V128_F32; 6],
            vec![TypeId::V128_F32],
            CallingConv::Vectorcall,
        ),
    );

    // 1. Direct 6x V256_F64 args -> V256_F64 return in ymm0.
    let fn_v256 = mb.declare_function(
        "vc_sum_v256",
        vec![TypeId::V256_F64; 6],
        vec![TypeId::V256_F64],
        CallingConv::Vectorcall,
    );
    {
        let mut fb = mb.build_function(fn_v256);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let s01 = fb.binop(Opcode::FAdd, InstFlags::NONE, fb.param(0), fb.param(1));
        let s23 = fb.binop(Opcode::FAdd, InstFlags::NONE, fb.param(2), fb.param(3));
        let s45 = fb.binop(Opcode::FAdd, InstFlags::NONE, fb.param(4), fb.param(5));
        let s03 = fb.binop(Opcode::FAdd, InstFlags::NONE, s01, s23);
        let total = fb.binop(Opcode::FAdd, InstFlags::NONE, s03, s45);
        fb.ret(&[total]);
        fb.finish();
    }

    // 2. Keep 6 V128_F32 params live across a Vectorcall extern call -> forces xmm6..xmm15 saves.
    let fn_preserve = mb.declare_function(
        "vc_preserve_xmm6",
        vec![TypeId::V128_F32; 6],
        vec![TypeId::V128_F32],
        CallingConv::Vectorcall,
    );
    {
        let mut fb = mb.build_function(fn_preserve);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p0 = fb.param(0);
        let p1 = fb.param(1);
        let p2 = fb.param(2);
        let p3 = fb.param(3);
        let p4 = fb.param(4);
        let p5 = fb.param(5);
        let r = fb
            .call(ext_vc, &[p0, p1, p2, p3, p4, p5], TypeId::V128_F32, None, None)
            .unwrap();
        let a = fb.binop(Opcode::FAdd, InstFlags::NONE, r, p0);
        let b = fb.binop(Opcode::FAdd, InstFlags::NONE, a, p1);
        let c = fb.binop(Opcode::FAdd, InstFlags::NONE, b, p2);
        let d = fb.binop(Opcode::FAdd, InstFlags::NONE, c, p3);
        let e = fb.binop(Opcode::FAdd, InstFlags::NONE, d, p4);
        let f = fb.binop(Opcode::FAdd, InstFlags::NONE, e, p5);
        fb.ret(&[f]);
        fb.finish();
    }

    // 3. Win64 caller tail-calling a Vectorcall callee must fall back cleanly to call+ret.
    let vc_callee = mb.declare_extern(
        "vc_scalar_callee",
        Signature::new(
            vec![TypeId::F64, TypeId::F64],
            vec![TypeId::F64],
            CallingConv::Vectorcall,
        ),
    );
    let fn_w64_tail = mb.declare_function(
        "win64_tail_to_vc",
        vec![TypeId::F64, TypeId::F64],
        vec![TypeId::F64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fn_w64_tail);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p0 = fb.param(0);
        let p1 = fb.param(1);
        fb.tail_call(vc_callee, &[p0, p1], None);
        fb.finish();
    }

    let ir = mb.finish();
    let empty_f = FxHashSet::default();
    let empty_d = FxHashSet::default();
    let art = compile_and_emit_coff(&ir, &empty_d, &empty_f, &empty_d, &empty_f, &empty_d);

    let cf_preserve = art
        .compiled
        .functions
        .iter()
        .find(|f| f.func == fn_preserve)
        .expect("vc_preserve_xmm6 compiled");
    match &cf_preserve.unwind {
        UnwindRecord::Win64Unwind { codes, .. } => {
            let saved_xmms: Vec<u8> = codes
                .iter()
                .filter_map(|c| match *c {
                    Win64UnwindCode::SaveXmm128 { reg, .. }
                    | Win64UnwindCode::SaveXmm128Far { reg, .. } => Some(reg),
                    _ => None,
                })
                .collect();
            assert!(
                !saved_xmms.is_empty(),
                "expected callee-saved XMM6..15 unwind codes for vc_preserve_xmm6"
            );
            assert!(
                saved_xmms.iter().all(|&r| (6..=15).contains(&r)),
                "unexpected XMM unwind save registers: {saved_xmms:?}"
            );
        }
        other => panic!("expected Win64Unwind for Vectorcall, got {other:?}"),
    }

    let cf_tail = art
        .compiled
        .functions
        .iter()
        .find(|f| f.func == fn_w64_tail)
        .expect("win64_tail_to_vc compiled");
    assert_eq!(
        cf_tail.bytes.last().copied(),
        Some(0xC3),
        "Win64 -> Vectorcall tail call must fall back to call+ret (ending in 0xC3)"
    );

    let parsed = object::File::parse(&*art.obj_bytes).expect("parse COFF .obj");
    assert!(parsed.section_by_name(".pdata").is_some());
    assert!(parsed.section_by_name(".xdata").is_some());
    assert!(parsed.symbols().any(|s| s.name() == Ok("vc_sum_v256")));
    assert!(parsed.symbols().any(|s| s.name() == Ok("vc_preserve_xmm6")));
}

#[test]
fn coff_dllimport_call_invoke_tailcall_and_addr_of_global_use_imp_relocs() {
    let target = win64_target(false);
    let mut mb = ModuleBuilder::new(target);

    let imp_add = mb.declare_extern(
        "imp_add",
        Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], CallingConv::Win64),
    );
    let imp_may_throw = mb.declare_extern(
        "imp_may_throw",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64),
    );
    let imp_cleanup = mb.declare_extern(
        "imp_cleanup",
        Signature::new(vec![TypeId::I64], vec![], CallingConv::Win64),
    );
    let imp_tail = mb.declare_extern(
        "imp_tail",
        Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], CallingConv::Win64),
    );
    let imp_counter = mb.add_data("imp_counter", 8, DataSection::Data, Vec::new());

    // 1. Direct Call + AddrOfGlobal(Func) + AddrOfGlobal(Data).
    let fn_direct = mb.declare_function(
        "call_and_addr",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fn_direct);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let data_ptr = fb.addr_of_data(imp_counter);
        let val = fb.load(data_ptr, TypeId::I64, 8);
        let sum = fb.call(imp_add, &[x, val], TypeId::I64, None, None).unwrap();
        let fn_ptr = fb.addr_of_func(imp_add);
        let fn_bits = fb.cast(Opcode::PtrToInt, fn_ptr, TypeId::I64);
        let out = fb.add(sum, fn_bits);
        fb.ret(&[out]);
        fb.finish();
    }

    // 2. Invoke + SEH CleanupPad calling another dllimport function.
    let fn_invoke = mb.declare_function(
        "invoke_dllimport",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fn_invoke);
        let bb_entry = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_cleanup = fb.create_block();
        let x = fb.param(0);

        fb.switch_to_block(bb_entry);
        let (_, r_opt) = fb.invoke(
            imp_may_throw,
            &[x],
            TypeId::I64,
            bb_ok,
            bb_cleanup,
            None,
            None,
        );
        let r = r_opt.unwrap();

        fb.switch_to_block(bb_ok);
        fb.ret(&[r]);

        fb.switch_to_block(bb_cleanup);
        let (_, tok) = fb.cleanup_pad(None, &[]);
        fb.call(imp_cleanup, &[x], TypeId::VOID, None, Some(tok));
        fb.cleanup_ret(tok, None);
        fb.finish();
    }

    // 3. Direct TailCall to a dllimport function (lowers via IAT load + indirect sibling jmp).
    let fn_tail = mb.declare_function(
        "tail_dllimport",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fn_tail);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.param(0);
        let b = fb.param(1);
        fb.tail_call(imp_tail, &[a, b], None);
        fb.finish();
    }

    let ir = mb.finish();
    let extern_data: FxHashSet<_> = [imp_counter].into_iter().collect();
    let dllimport_funcs: FxHashSet<_> = [imp_add, imp_may_throw, imp_cleanup, imp_tail]
        .into_iter()
        .collect();
    let dllimport_data: FxHashSet<_> = [imp_counter].into_iter().collect();
    let empty_f = FxHashSet::default();
    let empty_d = FxHashSet::default();

    let art = compile_and_emit_coff(
        &ir,
        &extern_data,
        &dllimport_funcs,
        &dllimport_data,
        &empty_f,
        &empty_d,
    );

    let bare_syms: FxHashSet<ObjSymbolId> = [
        ObjSymbolId(art.func_syms[imp_add.index()].0),
        ObjSymbolId(art.func_syms[imp_may_throw.index()].0),
        ObjSymbolId(art.func_syms[imp_cleanup.index()].0),
        ObjSymbolId(art.func_syms[imp_tail.index()].0),
        ObjSymbolId(art.data_syms[imp_counter.index()].0),
    ]
    .into_iter()
    .collect();
    let imp_add_sym = ObjSymbolId(art.imp_func_syms[&imp_add].0);
    let imp_throw_sym = ObjSymbolId(art.imp_func_syms[&imp_may_throw].0);
    let imp_clean_sym = ObjSymbolId(art.imp_func_syms[&imp_cleanup].0);
    let imp_tail_sym = ObjSymbolId(art.imp_func_syms[&imp_tail].0);
    let imp_data_sym = ObjSymbolId(art.imp_data_syms[&imp_counter].0);

    // Every relocation in every compiled function and outlined SEH funclet must avoid bare syms.
    for cf in &art.compiled.functions {
        for r in &cf.relocs {
            assert!(
                !bare_syms.contains(&r.symbol),
                "function {:?} referenced bare dllimport symbol {:?}",
                cf.func,
                r.symbol
            );
        }
    }
    for fl in &art.compiled.funclets {
        for r in &fl.relocs {
            assert!(
                !bare_syms.contains(&r.symbol),
                "funclet `{}` referenced bare dllimport symbol {:?}",
                fl.name,
                r.symbol
            );
        }
    }

    // 1. Check `call_and_addr`: has `CoffRel32` IAT loads for both `__imp_imp_counter` and `__imp_imp_add`.
    let cf_direct = art
        .compiled
        .functions
        .iter()
        .find(|f| f.func == fn_direct)
        .unwrap();
    let mut saw_imp_add = 0usize;
    let mut saw_imp_data = 0usize;
    for r in &cf_direct.relocs {
        if r.symbol == imp_add_sym {
            assert_eq!(r.kind, RelocKind::CoffRel32);
            assert_eq!(r.addend, 0);
            assert_rip_iat_load(&cf_direct.bytes, r.offset, "call_and_addr __imp_imp_add");
            saw_imp_add += 1;
        } else if r.symbol == imp_data_sym {
            assert_eq!(r.kind, RelocKind::CoffRel32);
            assert_eq!(r.addend, 0);
            assert_rip_iat_load(&cf_direct.bytes, r.offset, "call_and_addr __imp_imp_counter");
            saw_imp_data += 1;
        }
    }
    assert!(saw_imp_add >= 2, "expected IAT loads for direct call and addr_of_func, got {saw_imp_add}");
    assert_eq!(saw_imp_data, 1, "expected IAT load for addr_of_data");

    // 2. Check `invoke_dllimport` + its SEH cleanup funclet.
    let cf_invoke = art
        .compiled
        .functions
        .iter()
        .find(|f| f.func == fn_invoke)
        .unwrap();
    let invoke_reloc = cf_invoke
        .relocs
        .iter()
        .find(|r| r.symbol == imp_throw_sym)
        .expect("invoke_dllimport must reference __imp_imp_may_throw");
    assert_eq!(invoke_reloc.kind, RelocKind::CoffRel32);
    assert_rip_iat_load(&cf_invoke.bytes, invoke_reloc.offset, "invoke __imp_imp_may_throw");

    let cleanup_fl = art
        .compiled
        .funclets
        .iter()
        .find(|fl| fl.relocs.iter().any(|r| r.symbol == imp_clean_sym))
        .expect("SEH cleanup funclet must reference __imp_imp_cleanup");
    let clean_reloc = cleanup_fl
        .relocs
        .iter()
        .find(|r| r.symbol == imp_clean_sym)
        .unwrap();
    assert_eq!(clean_reloc.kind, RelocKind::CoffRel32);
    assert_rip_iat_load(&cleanup_fl.bytes, clean_reloc.offset, "cleanup __imp_imp_cleanup");

    // 3. Check `tail_dllimport`: IAT load to `__imp_imp_tail` followed by indirect `jmp rax`.
    let cf_tail = art
        .compiled
        .functions
        .iter()
        .find(|f| f.func == fn_tail)
        .unwrap();
    let tail_reloc = cf_tail
        .relocs
        .iter()
        .find(|r| r.symbol == imp_tail_sym)
        .expect("tail_dllimport must reference __imp_imp_tail");
    assert_eq!(tail_reloc.kind, RelocKind::CoffRel32);
    assert_rip_iat_load(&cf_tail.bytes, tail_reloc.offset, "tail __imp_imp_tail");
    assert!(
        cf_tail.bytes.windows(2).any(|w| w == [0xFF, 0xE0]),
        "expected sibling indirect `jmp rax` (FF E0) in tail_dllimport, got {:02x?}",
        cf_tail.bytes
    );

    // 4. Parse the emitted PE/COFF `.obj` and confirm only `__imp_*` extern symbols are referenced.
    let parsed = object::File::parse(&*art.obj_bytes).expect("parse COFF .obj");
    let sym_names: FxHashSet<String> = parsed
        .symbols()
        .filter_map(|s| s.name().ok().map(str::to_owned))
        .collect();
    for expected in [
        "__imp_imp_add",
        "__imp_imp_may_throw",
        "__imp_imp_cleanup",
        "__imp_imp_tail",
        "__imp_imp_counter",
    ] {
        assert!(sym_names.contains(expected), "missing COFF symbol `{expected}`");
    }
    for bare in ["imp_add", "imp_may_throw", "imp_cleanup", "imp_tail", "imp_counter"] {
        assert!(!sym_names.contains(bare), "unreferenced bare symbol `{bare}` leaked into COFF");
    }
    let mut reloc_targets = FxHashSet::default();
    for sec in parsed.sections() {
        if sec.name().ok().is_some_and(|n| n.starts_with(".text")) {
            for (_, reloc) in sec.relocations() {
                if let RelocationTarget::Symbol(idx) = reloc.target()
                    && let Ok(sym) = parsed.symbol_by_index(idx)
                    && let Ok(name) = sym.name()
                {
                    reloc_targets.insert(name.to_owned());
                }
            }
        }
    }
    assert!(reloc_targets.contains("__imp_imp_add"));
    assert!(reloc_targets.contains("__imp_imp_counter"));
    assert!(reloc_targets.contains("__imp_imp_may_throw"));
    assert!(reloc_targets.contains("__imp_imp_cleanup"));
    assert!(reloc_targets.contains("__imp_imp_tail"));

    // 5. Verify non-COFF (ELF) ignores `DllImportMap` and keeps direct calls.
    let mut mb_elf = ModuleBuilder::new(linux_x64_target());
    let elf_ext = mb_elf.declare_extern(
        "imp_add",
        Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], CallingConv::C),
    );
    let elf_fn = mb_elf.declare_function(
        "elf_caller",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb_elf.build_function(elf_fn);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.param(0);
        let b = fb.param(1);
        let r = fb.call(elf_ext, &[a, b], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let elf_ir = mb_elf.finish();
    let elf_func_syms = vec![SymRef(1), SymRef(2)];
    let mut elf_imp = FxHashMap::default();
    elf_imp.insert(elf_ext, SymRef(99));
    let empty_data_imp = FxHashMap::default();
    let elf_ctx = ModuleCtx {
        func_syms: &elf_func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 100,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let elf_compiled = compile_module_with_mono_cache_threads_and_dllimport(
        &elf_ir,
        &elf_ctx,
        None,
        1,
        Some(DllImportMap {
            func_imp_syms: &elf_imp,
            data_imp_syms: &empty_data_imp,
        }),
    )
    .expect("compile ELF module");
    assert!(
        elf_compiled.functions[0]
            .relocs
            .iter()
            .any(|r| r.symbol == ObjSymbolId(1) && r.kind == RelocKind::CallRel32),
        "ELF must ignore DllImportMap and emit direct CallRel32 to bare symbol"
    );
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod native_win64_exec {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};
    use wz_ir::{FunctionMeta, ICmpPred};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn new(tag: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "wz_x86_64_win_cc_{tag}_{}_{}",
                std::process::id(),
                seq
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn run_link(args: &[String], tag: &str) {
        let out = Command::new("link.exe")
            .args(args)
            .output()
            .expect("invoke MSVC link.exe");
        assert!(
            out.status.success(),
            "MSVC link.exe failed for {tag}:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn run_exe(exe: &Path) -> i32 {
        let out = Command::new(exe)
            .output()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", exe.display()));
        out.status
            .code()
            .unwrap_or_else(|| panic!("{} exited without status code", exe.display()))
    }

    fn emit_check_chain(fb: &mut wz_ir::FunctionBuilder<'_>, checks: &[wz_ir::ValueId]) {
        let mut cur_bb = fb.current_block();
        for (idx, &ok) in checks.iter().enumerate() {
            let next_bb = fb.create_block();
            let fail_bb = fb.create_block();
            fb.switch_to_block(cur_bb);
            fb.branch(ok, next_bb, fail_bb);

            fb.switch_to_block(fail_bb);
            let code = fb.const_int(TypeId::I32, (idx + 1) as u128);
            fb.ret(&[code]);

            cur_bb = next_bb;
        }
        fb.switch_to_block(cur_bb);
        let zero = fb.const_int(TypeId::I32, 0);
        fb.ret(&[zero]);
    }

    fn f32x4_bytes(vals: [f32; 4]) -> [u8; 16] {
        let mut out = [0u8; 16];
        for (i, v) in vals.into_iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn native_win64_exec_vectorcall_6_f64_4_i64_v128_and_efiapi() {
        let target = win64_target(false);
        let mut mb = ModuleBuilder::new(target);

        // 1. Vectorcall: 6 f64 args (xmm0..xmm5) + 4 i64 args (stack [rsp+48..80)) -> f64.
        let vc_6f64_4i64 = mb.declare_function(
            "vc_6f64_4i64",
            vec![
                TypeId::F64,
                TypeId::F64,
                TypeId::F64,
                TypeId::F64,
                TypeId::F64,
                TypeId::F64,
                TypeId::I64,
                TypeId::I64,
                TypeId::I64,
                TypeId::I64,
            ],
            vec![TypeId::F64],
            CallingConv::Vectorcall,
        );
        {
            let mut fb = mb.build_function(vc_6f64_4i64);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let mut acc = fb.const_f64(0.0);
            let f_weights = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
            for (i, w) in f_weights.into_iter().enumerate() {
                let c = fb.const_f64(w);
                let term = fb.binop(Opcode::FMul, InstFlags::NONE, fb.param(i), c);
                acc = fb.binop(Opcode::FAdd, InstFlags::NONE, acc, term);
            }
            let i_weights = [7i64, 8, 9, 10];
            for (j, w) in i_weights.into_iter().enumerate() {
                let p = fb.param(6 + j);
                let cw = fb.const_int(TypeId::I64, w as u128);
                let prod = fb.mul(p, cw);
                let fprod = fb.cast(Opcode::SIToFP, prod, TypeId::F64);
                acc = fb.binop(Opcode::FAdd, InstFlags::NONE, acc, fprod);
            }
            fb.ret(&[acc]);
            fb.finish();
        }

        // 2. Vectorcall: 4 i64 args (rcx, rdx, r8, r9) + 6 f64 args (xmm4, xmm5, stack) -> i64.
        let vc_4i64_6f64 = mb.declare_function(
            "vc_4i64_6f64",
            vec![
                TypeId::I64,
                TypeId::I64,
                TypeId::I64,
                TypeId::I64,
                TypeId::F64,
                TypeId::F64,
                TypeId::F64,
                TypeId::F64,
                TypeId::F64,
                TypeId::F64,
            ],
            vec![TypeId::I64],
            CallingConv::Vectorcall,
        );
        {
            let mut fb = mb.build_function(vc_4i64_6f64);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let mut isum = fb.const_int(TypeId::I64, 0);
            for i in 0..4 {
                let w = fb.const_int(TypeId::I64, (i + 1) as u128);
                let t = fb.mul(fb.param(i), w);
                isum = fb.add(isum, t);
            }
            let mut fsum = fb.const_f64(0.0);
            for j in 0..6 {
                let w = fb.const_f64((5 + j) as f64);
                let t = fb.binop(Opcode::FMul, InstFlags::NONE, fb.param(4 + j), w);
                fsum = fb.binop(Opcode::FAdd, InstFlags::NONE, fsum, t);
            }
            let f_as_i = fb.cast(Opcode::FPToSI, fsum, TypeId::I64);
            let total = fb.add(isum, f_as_i);
            fb.ret(&[total]);
            fb.finish();
        }

        // 3. Vectorcall: 6 V128_F32 args (xmm0..xmm5) -> direct V128_F32 return in xmm0.
        let vc_6v128 = mb.declare_function(
            "vc_6v128",
            vec![TypeId::V128_F32; 6],
            vec![TypeId::V128_F32],
            CallingConv::Vectorcall,
        );
        {
            let mut fb = mb.build_function(vc_6v128);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let s01 = fb.binop(Opcode::FAdd, InstFlags::NONE, fb.param(0), fb.param(1));
            let s23 = fb.binop(Opcode::FAdd, InstFlags::NONE, fb.param(2), fb.param(3));
            let s45 = fb.binop(Opcode::FAdd, InstFlags::NONE, fb.param(4), fb.param(5));
            let s03 = fb.binop(Opcode::FAdd, InstFlags::NONE, s01, s23);
            let sum = fb.binop(Opcode::FAdd, InstFlags::NONE, s03, s45);
            fb.ret(&[sum]);
            fb.finish();
        }

        // 4. EfiApi function: 5 i64 args -> weighted sum (verifies Win64 rcx/rdx/r8/r9 + stack).
        let efi_fn = mb.declare_function(
            "efi_weighted",
            vec![TypeId::I64; 5],
            vec![TypeId::I64],
            CallingConv::EfiApi,
        );
        {
            let mut fb = mb.build_function(efi_fn);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let mut sum = fb.const_int(TypeId::I64, 0);
            for i in 0..5 {
                let w = fb.const_int(TypeId::I64, (10 * (i + 1)) as u128);
                let t = fb.mul(fb.param(i), w);
                sum = fb.add(sum, t);
            }
            fb.ret(&[sum]);
            fb.finish();
        }

        // 5. `main() -> i32` invoking all four and checking exact results.
        let main_fn = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_fn);
            let bb = fb.create_block();
            fb.switch_to_block(bb);

            let mut checks = Vec::new();

            // Check 1: vc_6f64_4i64(1..6, 11..14) = 1*1+2*2+3*3+4*4+5*5+6*6 + 7*11+8*12+9*13+10*14 = 91 + 430 = 521.
            let args1 = [
                fb.const_f64(1.0),
                fb.const_f64(2.0),
                fb.const_f64(3.0),
                fb.const_f64(4.0),
                fb.const_f64(5.0),
                fb.const_f64(6.0),
                fb.const_int(TypeId::I64, 11),
                fb.const_int(TypeId::I64, 12),
                fb.const_int(TypeId::I64, 13),
                fb.const_int(TypeId::I64, 14),
            ];
            let r1 = fb
                .call(vc_6f64_4i64, &args1, TypeId::F64, None, None)
                .unwrap();
            let r1_i = fb.cast(Opcode::FPToSI, r1, TypeId::I64);
            let exp1 = fb.const_int(TypeId::I64, 521);
            checks.push(fb.icmp(ICmpPred::Eq, r1_i, exp1));

            // Check 2: vc_4i64_6f64(2,3,4,5, 1,2,3,4,5,6) = (2+6+12+20) + (5+12+21+32+45+60) = 40 + 175 = 215.
            let args2 = [
                fb.const_int(TypeId::I64, 2),
                fb.const_int(TypeId::I64, 3),
                fb.const_int(TypeId::I64, 4),
                fb.const_int(TypeId::I64, 5),
                fb.const_f64(1.0),
                fb.const_f64(2.0),
                fb.const_f64(3.0),
                fb.const_f64(4.0),
                fb.const_f64(5.0),
                fb.const_f64(6.0),
            ];
            let r2 = fb
                .call(vc_4i64_6f64, &args2, TypeId::I64, None, None)
                .unwrap();
            let exp2 = fb.const_int(TypeId::I64, 215);
            checks.push(fb.icmp(ICmpPred::Eq, r2, exp2));

            // Check 3: vc_6v128 sums 6 vectors lane-wise -> expected [21, 27, 33, 39].
            let v0 = fb.const_vec(TypeId::V128_F32, &f32x4_bytes([1.0, 2.0, 3.0, 4.0]));
            let v1 = fb.const_vec(TypeId::V128_F32, &f32x4_bytes([2.0, 3.0, 4.0, 5.0]));
            let v2 = fb.const_vec(TypeId::V128_F32, &f32x4_bytes([3.0, 4.0, 5.0, 6.0]));
            let v3 = fb.const_vec(TypeId::V128_F32, &f32x4_bytes([4.0, 5.0, 6.0, 7.0]));
            let v4 = fb.const_vec(TypeId::V128_F32, &f32x4_bytes([5.0, 6.0, 7.0, 8.0]));
            let v5 = fb.const_vec(TypeId::V128_F32, &f32x4_bytes([6.0, 7.0, 8.0, 9.0]));
            let rv = fb
                .call(vc_6v128, &[v0, v1, v2, v3, v4, v5], TypeId::V128_F32, None, None)
                .unwrap();
            for (lane, expected) in [21i32, 27, 33, 39].into_iter().enumerate() {
                let lf = fb.vec_extract_lane(rv, lane as u8);
                let li = fb.cast(Opcode::FPToSI, lf, TypeId::I32);
                let exp = fb.const_int(TypeId::I32, expected as u128);
                checks.push(fb.icmp(ICmpPred::Eq, li, exp));
            }

            // Check 4: efi_weighted(1,2,3,4,5) = 10 + 40 + 90 + 160 + 250 = 550.
            let e_args = [
                fb.const_int(TypeId::I64, 1),
                fb.const_int(TypeId::I64, 2),
                fb.const_int(TypeId::I64, 3),
                fb.const_int(TypeId::I64, 4),
                fb.const_int(TypeId::I64, 5),
            ];
            let re = fb.call(efi_fn, &e_args, TypeId::I64, None, None).unwrap();
            let expe = fb.const_int(TypeId::I64, 550);
            checks.push(fb.icmp(ICmpPred::Eq, re, expe));

            emit_check_chain(&mut fb, &checks);
            fb.finish();
        }

        let ir = mb.finish();
        let empty_f = FxHashSet::default();
        let empty_d = FxHashSet::default();
        let art = compile_and_emit_coff(&ir, &empty_d, &empty_f, &empty_d, &empty_f, &empty_d);

        let dir = TempDirGuard::new("vectorcall_exec");
        let obj_path = dir.0.join("vc_test.obj");
        let exe_path = dir.0.join("vc_test.exe");
        std::fs::write(&obj_path, &art.obj_bytes).expect("write vc_test.obj");

        run_link(
            &[
                "/NOLOGO".to_owned(),
                "/SUBSYSTEM:CONSOLE".to_owned(),
                "/INCREMENTAL:NO".to_owned(),
                format!("/OUT:{}", exe_path.display()),
                obj_path.display().to_string(),
                "libcmt.lib".to_owned(),
                "libvcruntime.lib".to_owned(),
                "libucrt.lib".to_owned(),
                "kernel32.lib".to_owned(),
            ],
            "vectorcall_exec",
        );

        let exit_code = run_exe(&exe_path);
        assert_eq!(exit_code, 0, "vc_test.exe failed at check #{exit_code}");
    }

    #[test]
    fn native_win64_exec_dllimport_local_dll_and_kernel32() {
        let target = win64_target(false);
        let dir = TempDirGuard::new("dllimport_exec");

        // 1. Build a real DLL (`test_lib.dll` + `test_lib.lib`) exporting function `dll_add`
        //    and data global `dll_magic` via COFF `.drectve` `/EXPORT:` directives.
        let mut mb_dll = ModuleBuilder::new(target);
        let dll_add = mb_dll.declare_function(
            "dll_add",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb_dll.build_function(dll_add);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let b = fb.param(1);
            let three = fb.const_int(TypeId::I64, 3);
            let t = fb.mul(a, three);
            let sum = fb.add(t, b);
            fb.ret(&[sum]);
            fb.finish();
        }
        let magic_val: u64 = 0x0000_0000_1337_C0DE;
        let dll_magic = mb_dll.add_data(
            "dll_magic",
            8,
            DataSection::Data,
            magic_val.to_le_bytes().to_vec(),
        );
        let dll_ir = mb_dll.finish();
        let empty_f = FxHashSet::default();
        let empty_d = FxHashSet::default();
        let dllexport_f: FxHashSet<_> = [dll_add].into_iter().collect();
        let dllexport_d: FxHashSet<_> = [dll_magic].into_iter().collect();
        let dll_art = compile_and_emit_coff(
            &dll_ir,
            &empty_d,
            &empty_f,
            &empty_d,
            &dllexport_f,
            &dllexport_d,
        );

        let dll_obj_path = dir.0.join("test_lib.obj");
        let dll_path = dir.0.join("test_lib.dll");
        let lib_path = dir.0.join("test_lib.lib");
        std::fs::write(&dll_obj_path, &dll_art.obj_bytes).expect("write test_lib.obj");

        run_link(
            &[
                "/NOLOGO".to_owned(),
                "/DLL".to_owned(),
                "/NOENTRY".to_owned(),
                "/INCREMENTAL:NO".to_owned(),
                format!("/OUT:{}", dll_path.display()),
                format!("/IMPLIB:{}", lib_path.display()),
                dll_obj_path.display().to_string(),
            ],
            "test_lib.dll",
        );

        // 2. Build the client executable importing `dll_add`, `dll_magic`, and `kernel32`'s
        //    `GetCurrentProcessId` exclusively via `__imp_` IAT indirection.
        let mut mb_app = ModuleBuilder::new(target);
        let add_sig = Signature::new(
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        let imp_add = mb_app.declare_extern("dll_add", add_sig.clone());
        let imp_pid = mb_app.declare_extern(
            "GetCurrentProcessId",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::Win64),
        );
        let imp_magic = mb_app.add_data("dll_magic", 8, DataSection::Data, Vec::new());

        let tail_wrap = {
            let mut meta = FunctionMeta::new(target.features);
            meta.linkage = Linkage::Internal;
            mb_app.declare_function_with_meta("tail_to_dll_add", add_sig.clone(), meta)
        };
        {
            let mut fb = mb_app.build_function(tail_wrap);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let b = fb.param(1);
            fb.tail_call(imp_add, &[a, b], None);
            fb.finish();
        }

        let main_fn = mb_app.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb_app.build_function(main_fn);
            let bb = fb.create_block();
            fb.switch_to_block(bb);

            let mut checks = Vec::new();

            // Check 1: direct dllimport call `dll_add(10, 7) == 37`.
            let c10 = fb.const_int(TypeId::I64, 10);
            let c7 = fb.const_int(TypeId::I64, 7);
            let r1 = fb.call(imp_add, &[c10, c7], TypeId::I64, None, None).unwrap();
            let e1 = fb.const_int(TypeId::I64, 37);
            checks.push(fb.icmp(ICmpPred::Eq, r1, e1));

            // Check 2: `AddrOfGlobal(Func)` + indirect call `(&dll_add)(20, 5) == 65`.
            let fp = fb.addr_of_func(imp_add);
            let c20 = fb.const_int(TypeId::I64, 20);
            let c5 = fb.const_int(TypeId::I64, 5);
            let r2 = fb
                .indirect_call(fp, add_sig, &[c20, c5], None, None)
                .unwrap();
            let e2 = fb.const_int(TypeId::I64, 65);
            checks.push(fb.icmp(ICmpPred::Eq, r2, e2));

            // Check 3: sibling `TailCall` to dllimport `dll_add(100, 23) == 323`.
            let c100 = fb.const_int(TypeId::I64, 100);
            let c23 = fb.const_int(TypeId::I64, 23);
            let r3 = fb
                .call(tail_wrap, &[c100, c23], TypeId::I64, None, None)
                .unwrap();
            let e3 = fb.const_int(TypeId::I64, 323);
            checks.push(fb.icmp(ICmpPred::Eq, r3, e3));

            // Check 4: `AddrOfGlobal(Data)` + load from imported DLL global `dll_magic`.
            let dp = fb.addr_of_data(imp_magic);
            let loaded_magic = fb.load(dp, TypeId::I64, 8);
            let e4 = fb.const_int(TypeId::I64, magic_val as u128);
            checks.push(fb.icmp(ICmpPred::Eq, loaded_magic, e4));

            // Check 5: `kernel32.lib` `__imp_GetCurrentProcessId() != 0`.
            let pid = fb.call(imp_pid, &[], TypeId::I32, None, None).unwrap();
            let z32 = fb.const_int(TypeId::I32, 0);
            checks.push(fb.icmp(ICmpPred::Ne, pid, z32));

            emit_check_chain(&mut fb, &checks);
            fb.finish();
        }

        let app_ir = mb_app.finish();
        let app_ext_d: FxHashSet<_> = [imp_magic].into_iter().collect();
        let app_imp_f: FxHashSet<_> = [imp_add, imp_pid].into_iter().collect();
        let app_imp_d: FxHashSet<_> = [imp_magic].into_iter().collect();
        let app_art = compile_and_emit_coff(
            &app_ir,
            &app_ext_d,
            &app_imp_f,
            &app_imp_d,
            &empty_f,
            &empty_d,
        );

        let app_obj_path = dir.0.join("test_app.obj");
        let exe_path = dir.0.join("test_app.exe");
        std::fs::write(&app_obj_path, &app_art.obj_bytes).expect("write test_app.obj");

        run_link(
            &[
                "/NOLOGO".to_owned(),
                "/SUBSYSTEM:CONSOLE".to_owned(),
                "/INCREMENTAL:NO".to_owned(),
                format!("/OUT:{}", exe_path.display()),
                app_obj_path.display().to_string(),
                lib_path.display().to_string(),
                "libcmt.lib".to_owned(),
                "libvcruntime.lib".to_owned(),
                "libucrt.lib".to_owned(),
                "kernel32.lib".to_owned(),
            ],
            "test_app.exe",
        );

        let exit_code = run_exe(&exe_path);
        assert_eq!(exit_code, 0, "test_app.exe failed at check #{exit_code}");
    }
}
