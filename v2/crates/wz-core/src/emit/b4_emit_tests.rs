use super::*;
use crate::emit::obj_builder::WzLinkMeta;
use crate::lto::{dedup_cross_partition_rodata, gc_and_reinternalize_partitions};
use crate::pre_lto::WzModuleMeta;
use wz_ir::{
    DataReloc as IrReloc, DataRelocKind as IrRelocKind, DataSection as IrSec, FunctionMeta,
    ICmpPred, Linkage as IrLink, ModuleBuilder, Signature, TypeId, Visibility as IrVis,
};
use wz_target::{CallingConv, OptLevel, TargetSpec};

#[test]
fn literal4_8_16_routed_with_non_addr_sig_and_guards_respected() {
    for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut m = IrModule::new(target);

        let push_ro = |m: &mut IrModule,
                       name: &str,
                       bytes: Vec<u8>,
                       align: u32,
                       linkage: IrLink,
                       writable: bool|
         -> DataId {
            let id = DataId::from_usize(m.data_objects.len());
            m.data_objects.push(IrDataObject {
                id,
                name: name.to_owned(),
                bytes,
                align,
                relocs: Vec::new(),
                section: IrSec::Rodata,
                writable,
                linkage,
                visibility: IrVis::Default,
            });
            id
        };

        let lit4 = push_ro(&mut m, "__wz_rodata_lit4", vec![1, 2, 3, 4], 1, IrLink::Internal, false);
        let lit8 = push_ro(&mut m, "__wz_rodata_lit8", vec![5; 8], 4, IrLink::Internal, false);
        let lit16 = push_ro(&mut m, "__wz_rodata_lit16", vec![9; 16], 8, IrLink::Internal, false);
        let cstr4 = push_ro(&mut m, "__wz_str_cstr4", b"abc\0".to_vec(), 1, IrLink::Internal, false);
        let over_align = push_ro(&mut m, "__wz_rodata_over4", vec![7; 4], 8, IrLink::Internal, false);
        let nonzero_target = push_ro(&mut m, "__wz_rodata_nz8", vec![8; 8], 8, IrLink::Internal, false);
        let alias_target = push_ro(&mut m, "__wz_rodata_al8", vec![6; 8], 8, IrLink::Internal, false);
        let alias_id = push_ro(&mut m, "__wz_rodata_alias", Vec::new(), 8, IrLink::Internal, false);
        let used_lit = push_ro(&mut m, "__wz_rodata_used4", vec![3; 4], 4, IrLink::Internal, false);
        let global_lit = push_ro(&mut m, "__wz_rodata_glob4", vec![4; 4], 4, IrLink::External, false);

        // DataRelRo referencing `nonzero_target` with addend = 4 -> disqualifies Literal8.
        let relro_id = DataId::from_usize(m.data_objects.len());
        m.data_objects.push(IrDataObject {
            id: relro_id,
            name: "__wz_rodata_ref".to_owned(),
            bytes: vec![0u8; 8],
            align: 8,
            relocs: vec![IrReloc {
                offset: 0,
                target: GlobalRef::Data(nonzero_target),
                kind: IrRelocKind::AbsPtr,
                addend: 4,
            }],
            section: IrSec::Rodata,
            writable: false,
            linkage: IrLink::Internal,
            visibility: IrVis::Default,
        });

        let mut wz_mod = WzModule::from_ir("lit_test".to_owned(), m);
        wz_mod.data_aliases = vec![(alias_id, alias_target, IrLink::Internal, IrVis::Default)];
        wz_mod.used_symbols = vec!["__wz_rodata_used4".to_owned()];
        let wz_meta = WzLinkMeta::from_module(&wz_mod);

        let obj = build_object_module_with_meta(
            &wz_mod.ir,
            &FxHashSet::default(),
            &target,
            &EmitOptions::default(),
            None,
            Some(&wz_meta),
        )
        .expect("build object module");

        let find = |name: &str| {
            obj.data
                .iter()
                .find(|d| d.symbol.name == name)
                .unwrap_or_else(|| panic!("{triple}: missing {name}"))
        };

        let d4 = find("__wz_rodata_lit4");
        assert_eq!(d4.section, SectionKind::Literal4, "{triple}");
        assert_eq!(d4.align, 4, "{triple}");
        assert!(!d4.address_significant, "{triple}");

        let d8 = find("__wz_rodata_lit8");
        assert_eq!(d8.section, SectionKind::Literal8, "{triple}");
        assert_eq!(d8.align, 8, "{triple}");
        assert!(!d8.address_significant, "{triple}");

        let d16 = find("__wz_rodata_lit16");
        assert_eq!(d16.section, SectionKind::Literal16, "{triple}");
        assert_eq!(d16.align, 16, "{triple}");
        assert!(!d16.address_significant, "{triple}");

        assert_eq!(find("__wz_str_cstr4").section, SectionKind::RodataCString);
        assert!(!find("__wz_str_cstr4").address_significant);
        assert_eq!(find("__wz_rodata_over4").section, SectionKind::Rodata);
        assert_eq!(find("__wz_rodata_nz8").section, SectionKind::Rodata);
        assert_eq!(find("__wz_rodata_al8").section, SectionKind::Rodata);
        assert_eq!(find("__wz_rodata_used4").section, SectionKind::Rodata);
        assert!(find("__wz_rodata_used4").address_significant);
        assert_eq!(find("__wz_rodata_glob4").section, SectionKind::Rodata);

        let bytes = wz_obj::write_object(&target, &obj, &obj.options).expect("serialize obj");
        assert!(!bytes.is_empty());
        let _ = (lit4, lit8, lit16, cstr4, over_align, used_lit, global_lit);
    }
}

#[test]
fn two_phase_cross_partition_datarelro_fixpoint_and_gc_demote() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

    let build_part = |part_tag: u32| -> (IrModule, WzModuleMeta) {
        let mut mb = ModuleBuilder::new(target);
        let mut f_meta = FunctionMeta::new(target.features);
        f_meta.linkage = IrLink::External;
        let root_fid = mb.declare_function_with_meta(
            format!("root_part_{part_tag}"),
            Signature::new(vec![], vec![TypeId::PTR], CallingConv::C),
            f_meta,
        );
        let mut m = mb.finish();

        // 1. Short 6B filename string ("lib.rs") referenced by a DataRelRo `panic::Location`.
        let str_did = DataId::from_usize(m.data_objects.len());
        m.data_objects.push(IrDataObject {
            id: str_did,
            name: format!("__wz_str_file_{part_tag}"),
            bytes: b"lib.rs".to_vec(),
            align: 1,
            relocs: Vec::new(),
            section: IrSec::Rodata,
            writable: false,
            linkage: IrLink::Internal,
            visibility: IrVis::Default,
        });
        // 2. Unreferenced-by-RelRo 8B literal -> stays local on Mach-O (handled by Literal8).
        let lit8_did = DataId::from_usize(m.data_objects.len());
        m.data_objects.push(IrDataObject {
            id: lit8_did,
            name: format!("__wz_rodata_f64_{part_tag}"),
            bytes: 0x3FF0_0000_0000_0000u64.to_le_bytes().to_vec(),
            align: 8,
            relocs: Vec::new(),
            section: IrSec::Rodata,
            writable: false,
            linkage: IrLink::Internal,
            visibility: IrVis::Default,
        });
        // 3. Hop-1 DataRelRo (`panic::Location`-like struct referencing `str_did`).
        let loc_did = DataId::from_usize(m.data_objects.len());
        m.data_objects.push(IrDataObject {
            id: loc_did,
            name: format!("__wz_rodata_loc_{part_tag}"),
            bytes: vec![0u8; 24],
            align: 8,
            relocs: vec![IrReloc {
                offset: 0,
                target: GlobalRef::Data(str_did),
                kind: IrRelocKind::AbsPtr,
                addend: 0,
            }],
            section: IrSec::Rodata,
            writable: false,
            linkage: IrLink::Internal,
            visibility: IrVis::Default,
        });
        // 4. Hop-2 DataRelRo referencing `loc_did` (collapsed in Phase 2 round 2!).
        let table_did = DataId::from_usize(m.data_objects.len());
        m.data_objects.push(IrDataObject {
            id: table_did,
            name: format!("__wz_rodata_tbl_{part_tag}"),
            bytes: vec![0u8; 16],
            align: 8,
            relocs: vec![IrReloc {
                offset: 0,
                target: GlobalRef::Data(loc_did),
                kind: IrRelocKind::AbsPtr,
                addend: 0,
            }],
            section: IrSec::Rodata,
            writable: false,
            linkage: IrLink::Internal,
            visibility: IrVis::Default,
        });
        // 5. Cyclic 2-node DataRelRo pair (must never be promoted).
        let cyc_a = DataId::from_usize(m.data_objects.len());
        let cyc_b = DataId::from_usize(m.data_objects.len() + 1);
        m.data_objects.push(IrDataObject {
            id: cyc_a,
            name: format!("__wz_rodata_cyca_{part_tag}"),
            bytes: vec![1u8; 8],
            align: 8,
            relocs: vec![IrReloc {
                offset: 0,
                target: GlobalRef::Data(cyc_b),
                kind: IrRelocKind::AbsPtr,
                addend: 0,
            }],
            section: IrSec::Rodata,
            writable: false,
            linkage: IrLink::Internal,
            visibility: IrVis::Default,
        });
        m.data_objects.push(IrDataObject {
            id: cyc_b,
            name: format!("__wz_rodata_cycb_{part_tag}"),
            bytes: vec![2u8; 8],
            align: 8,
            relocs: vec![IrReloc {
                offset: 0,
                target: GlobalRef::Data(cyc_a),
                kind: IrRelocKind::AbsPtr,
                addend: 0,
            }],
            section: IrSec::Rodata,
            writable: false,
            linkage: IrLink::Internal,
            visibility: IrVis::Default,
        });

        // Root function references `table_did`, `lit8_did`, and `cyc_a` so all are live.
        {
            let f = m.defined_func_mut(root_fid).unwrap();
            let bb = f.create_block();
            let mut fb = wz_ir::FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let p_tbl = fb.addr_of_data(table_did);
            let p_lit = fb.addr_of_data(lit8_did);
            let p_cyc = fb.addr_of_data(cyc_a);
            let _ = fb.load(p_lit, TypeId::I64, 8);
            let _ = fb.load(p_cyc, TypeId::I64, 8);
            fb.ret(&[p_tbl]);
        }
        (m, WzModuleMeta::default())
    };

    let mut parts = vec![build_part(0), build_part(1)];
    let deduped = dedup_cross_partition_rodata(&mut parts);
    // 3 deduplicated items: `str_did` (Phase 1), `loc_did` (Phase 2 round 1), `table_did` (Phase 2 round 2).
    assert_eq!(deduped, 3, "expected 3 two-phase dedup hits (str + hop1 loc + hop2 table)");

    // Unreferenced-by-RelRo 8B literal stays Local (for Literal8 linker merging).
    assert_eq!(parts[0].0.data_objects[1].linkage, IrLink::Internal);
    assert_eq!(parts[1].0.data_objects[1].linkage, IrLink::Internal);
    // Cyclic pair stays Local.
    assert_eq!(parts[0].0.data_objects[4].linkage, IrLink::Internal);
    assert_eq!(parts[1].0.data_objects[4].linkage, IrLink::Internal);
    // Hop-2 table promoted in part 0 and AvailableExternally in part 1 with matching `__wz_shrod_*` name.
    assert!(parts[0].0.data_objects[3].name.starts_with("__wz_shrod_"));
    assert_eq!(parts[0].0.data_objects[3].name, parts[1].0.data_objects[3].name);
    assert_eq!(parts[0].0.data_objects[3].linkage, IrLink::External);
    assert_eq!(parts[0].0.data_objects[3].visibility, IrVis::Hidden);
    assert_eq!(parts[1].0.data_objects[3].linkage, IrLink::AvailableExternally);
    assert!(parts[1].1.extern_data.contains(&DataId::from_usize(3)));

    // Run `gc_and_reinternalize_partitions` + `demote_available_externally_in_place`:
    // `table_did` stays External (cross-used by part 1), while `str_did` and `loc_did`
    // are only used within part 0 and cleanly re-internalize!
    let mut ext_roots: FxHashSet<String> = FxHashSet::default();
    ext_roots.insert("root_part_0".to_owned());
    ext_roots.insert("root_part_1".to_owned());
    let (_dropped, reint) = gc_and_reinternalize_partitions(&mut parts, &ext_roots);
    assert!(reint >= 2, "leaf str and hop-1 loc should re-internalize after hop-2 dedup (reint={reint})");

    for (ir, meta) in &mut parts {
        demote_available_externally_in_place(ir);
        let obj = build_object_module_with_options(
            ir,
            &meta.extern_data,
            &target,
            &EmitOptions::default(),
            None,
        )
        .expect("object build after GC+demote");
        let bytes = wz_obj::write_object(&target, &obj, &obj.options).expect("serialize");
        assert!(!bytes.is_empty());
    }
    let table_sym = parts[0]
        .0
        .data_objects
        .iter()
        .find(|d| d.linkage == IrLink::External && d.name.starts_with("__wz_shrod_"))
        .expect("part 0 must still export promoted hop-2 __wz_shrod_* table");
    assert!(
        parts[1]
            .0
            .data_objects
            .iter()
            .enumerate()
            .any(|(di, d)| d.name == table_sym.name
                && parts[1].1.extern_data.contains(&DataId::from_usize(di))),
        "part 1 must reference promoted hop-2 table as extern_data"
    );
}

fn build_outlinable_panic_module(
    target: TargetSpec,
    fn_prefix: &str,
    use_local_panic: bool,
) -> IrModule {
    let mut mb = ModuleBuilder::new(target);
    let panic_fid = if use_local_panic {
        let mut pm = FunctionMeta::new(target.features);
        pm.linkage = IrLink::Internal;
        let fid = mb.declare_function_with_meta(
            format!("{fn_prefix}_local_panic"),
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::C),
            pm,
        );
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.trap(wz_ir::TrapCode::BoundsCheck);
        fb.finish();
        fid
    } else {
        mb.declare_extern(
            "shared_panic_sink",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::C),
        )
    };
    let work_ext = mb.declare_extern(
        "shared_work_helper",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
    );

    for i in 0..4 {
        let mut fm = FunctionMeta::new(target.features);
        fm.linkage = IrLink::External;
        let fid = mb.declare_function_with_meta(
            format!("{fn_prefix}_fn_{i}"),
            Signature::new(
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::C,
            ),
            fm,
        );
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let panic_bb = fb.create_block();
        let ok_bb = fb.create_block();
        fb.switch_to_block(entry);
        let (a, b) = (fb.param(0), fb.param(1));
        let w = fb.call(work_ext, &[a], TypeId::I64, None, None).unwrap();
        let cond = fb.icmp(ICmpPred::Eq, w, b);
        fb.branch(cond, panic_bb, ok_bb);

        fb.switch_to_block(panic_bb);
        let k1 = fb.const_int(TypeId::I64, 0x1111);
        let k2 = fb.const_int(TypeId::I64, 0x2222);
        fb.call(panic_fid, &[k1, k2], TypeId::VOID, None, None);
        fb.unreachable();

        fb.switch_to_block(ok_bb);
        let add_k = fb.const_int(TypeId::I64, (i + 1) as u128);
        let sum = fb.add(w, add_k);
        fb.ret(&[sum]);
        fb.finish();
    }
    mb.finish()
}

#[test]
fn shared_content_hashed_weak_hidden_stubs_and_local_fallback_across_formats() {
    let emitter = Arm64Emitter;
    for triple in [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "aarch64-pc-windows-msvc",
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        let opt_level = if target.object_format() == ObjectFormat::Coff {
            OptLevel::Size
        } else {
            OptLevel::Default
        };
        let opts = EmitOptions {
            opt_level,
            pic: true,
            emit_debug: false,
            object_options: ObjectOptions::default(),
        };

        let mod_a = build_outlinable_panic_module(target, "part_a", false);
        let mod_b = build_outlinable_panic_module(target, "part_b", false);
        let (obj_a, _, _) = emitter
            .build_object_with_debug(
                &mod_a,
                &FxHashSet::default(),
                None,
                None,
                &target,
                &opts,
                1,
                None,
                None,
                false,
                false,
                None,
            )
            .expect("build part_a");
        let (obj_b, _, _) = emitter
            .build_object_with_debug(
                &mod_b,
                &FxHashSet::default(),
                None,
                None,
                &target,
                &opts,
                1,
                None,
                None,
                false,
                false,
                None,
            )
            .expect("build part_b");

        let stub_a = obj_a
            .functions
            .iter()
            .find(|f| f.symbol.name.starts_with("__wz_out_"))
            .unwrap_or_else(|| panic!("{triple}: expected outlined stub in part_a"));
        let stub_b = obj_b
            .functions
            .iter()
            .find(|f| f.symbol.name.starts_with("__wz_out_"))
            .unwrap_or_else(|| panic!("{triple}: expected outlined stub in part_b"));

        assert_eq!(
            stub_a.symbol.name, stub_b.symbol.name,
            "{triple}: identical cross-partition stubs must share deterministic content-hashed name"
        );
        assert_eq!(
            stub_a.symbol.name.len(),
            "__wz_out_".len() + 16,
            "{triple}: expected 16-hex content hash suffix, got {}",
            stub_a.symbol.name
        );
        assert_eq!(stub_a.symbol.linkage, ObjLinkage::Weak, "{triple}");
        assert_eq!(stub_a.symbol.visibility, ObjVisibility::Hidden, "{triple}");
        if target.object_format() == ObjectFormat::Coff {
            assert_eq!(stub_a.comdat.as_deref(), Some(stub_a.symbol.name.as_str()));
        } else {
            assert!(stub_a.comdat.is_none());
        }

        // Stub referencing a Local symbol must remain `ObjLinkage::Local` (`__wz_out_0`).
        let mod_local = build_outlinable_panic_module(target, "part_loc", true);
        let (obj_loc, _, _) = emitter
            .build_object_with_debug(
                &mod_local,
                &FxHashSet::default(),
                None,
                None,
                &target,
                &opts,
                1,
                None,
                None,
                false,
                false,
                None,
            )
            .expect("build part_loc");
        let loc_stub = obj_loc
            .functions
            .iter()
            .find(|f| f.symbol.name.starts_with("__wz_out_"))
            .unwrap_or_else(|| panic!("{triple}: expected local stub in part_loc"));
        assert_eq!(loc_stub.symbol.linkage, ObjLinkage::Local, "{triple}");
        assert_eq!(loc_stub.symbol.name, "__wz_out_0", "{triple}");
    }
}

#[test]
fn arm64_mono_cache_persists_outline_meta_and_outlines_on_cache_hit() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let module = build_outlinable_panic_module(target, "mc_out", false);
    let cache = ContentCache::in_memory(4 * 1024 * 1024);
    let info = MonoEmitInfo {
        build_id: [0x42u8; 32],
        cpu_tune: "apple-m1".to_owned(),
        reloc_model: "pic".to_owned(),
        unwind_model: "macho-compact".to_owned(),
    };
    let func_syms: Vec<wz_arm64::enc::SymRef> = (0..module.func_index.len())
        .map(|i| wz_arm64::enc::SymRef(i as u32))
        .collect();
    let ctx = wz_arm64::ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: func_syms.len() as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let hook = WzMonoBodyHook {
        cache: &cache,
        info: &info,
        target,
        opt_level: OptLevel::Default,
        min_insts: 1,
        arm64_nounwind_by_fid: None,
        local_hits: AtomicU64::new(0),
        local_misses: AtomicU64::new(0),
        local_stores: AtomicU64::new(0),
        local_skips: AtomicU64::new(0),
    };

    let first = wz_arm64::compile_module_with_opt_mono_cache_and_threads(
        &module,
        &ctx,
        OptLevel::Default,
        Some(&hook),
        1,
    )
    .expect("first compile (cache miss)");
    assert_eq!(first.outlined_functions.len(), 1);
    assert!(hook.local_stores.load(AtomicOrdering::Relaxed) >= 4);

    let second = wz_arm64::compile_module_with_opt_mono_cache_and_threads(
        &module,
        &ctx,
        OptLevel::Default,
        Some(&hook),
        1,
    )
    .expect("second compile (cache hit)");
    assert!(
        hook.local_hits.load(AtomicOrdering::Relaxed) >= 4,
        "expected mono_cache hits on second compile"
    );
    assert_eq!(
        second.outlined_functions.len(),
        1,
        "mono_cache hits must still outline using persisted OutlineFuncMeta"
    );
    for (a, b) in first.functions.iter().zip(second.functions.iter()) {
        assert_eq!(a.bytes, b.bytes, "hit-outlined bytes must match miss-outlined bytes");
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn macos_ld64_links_and_runs_shared_weak_hidden_stubs_and_icf_thunks() {
    use std::process::Command;

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let emitter = Arm64Emitter;
    let opts = EmitOptions {
        opt_level: OptLevel::Size,
        pic: true,
        emit_debug: false,
        object_options: ObjectOptions {
            fold_rodata: true,
            fold_identical: true,
            ..ObjectOptions::default()
        },
    };

    // Two separate object files with identical outlined stubs (`__wz_out_<hex16>` via
    // Arm64Call26/Branch26 AND `__wz_epil_<hex16>` via Arm64Branch26) plus two identical
    // address_significant functions (`icf_a` and `icf_b` -> 4B `b` thunk).
    let mut mod_a = build_outlinable_panic_module(target, "link_a", false);
    let mod_b = build_outlinable_panic_module(target, "link_b", false);

    // Add two identical address_significant functions in `mod_a` so `wz-obj` ICF thunks `icf_b`.
    {
        for name in ["icf_a", "icf_b"] {
            let mut fm = FunctionMeta::new(target.features);
            fm.linkage = IrLink::External;
            fm.address_significant = true;
            let fid = FuncId::from_usize(mod_a.func_index.len());
            let fi = mod_a.functions.len() as u32;
            mod_a.func_index.push(FuncEntry::Defined(fi));
            let mut f = IrFunction::new(
                fid,
                name.to_owned(),
                Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
                fm,
            );
            let bb = f.create_block();
            {
                let mut fb = wz_ir::FunctionBuilder::new(&mut f);
                fb.switch_to_block(bb);
                let x = fb.param(0);
                let c1 = fb.const_int(TypeId::I64, 13);
                let c2 = fb.const_int(TypeId::I64, 29);
                let t = fb.mul(x, c1);
                let r = fb.add(t, c2);
                fb.ret(&[r]);
            }
            mod_a.functions.push(f);
        }
    }

    let obj_a_bytes = emitter
        .emit_object(&mod_a, &target, &opts)
        .expect("emit mod_a.o");
    let obj_b_bytes = emitter
        .emit_object(&mod_b, &target, &opts)
        .expect("emit mod_b.o");

    let dir = std::env::temp_dir().join(format!(
        "wz_b4_ld64_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    let a_o = dir.join("a.o");
    let b_o = dir.join("b.o");
    let main_c = dir.join("main.c");
    let bin = dir.join("test_bin");
    fs::write(&a_o, &obj_a_bytes).unwrap();
    fs::write(&b_o, &obj_b_bytes).unwrap();
    fs::write(
        &main_c,
        r#"
#include <stdint.h>
#include <stdlib.h>
extern int64_t link_a_fn_0(int64_t, int64_t);
extern int64_t link_b_fn_0(int64_t, int64_t);
extern int64_t icf_a(int64_t);
extern int64_t icf_b(int64_t);
void shared_panic_sink(int64_t a, int64_t b) { (void)a; (void)b; abort(); }
int64_t shared_work_helper(int64_t x) { return x + 10; }
int main(void) {
    int64_t r1 = link_a_fn_0(5, 999);
    int64_t r2 = link_b_fn_0(7, 999);
    int64_t (*pa)(int64_t) = icf_a;
    int64_t (*pb)(int64_t) = icf_b;
    if ((uintptr_t)pa == (uintptr_t)pb) return 2;
    if (pa(3) != 68 || pb(3) != 68) return 3;
    if (r1 != 16 || r2 != 18) return 4;
    return 0;
}
"#,
    )
    .unwrap();

    let status = Command::new("cc")
        .arg(&main_c)
        .arg(&a_o)
        .arg(&b_o)
        .arg("-o")
        .arg(&bin)
        .status()
        .expect("invoke cc/ld64");
    assert!(status.success(), "ld64 link failed with {status}");

    let run = Command::new(&bin).status().expect("run linked binary");
    let _ = fs::remove_dir_all(&dir);
    assert!(run.success(), "linked binary exited with {run}");
}

#[test]
fn outlined_stub_referencing_local_data_alias_in_extern_data_stays_local() {
    for triple in [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "aarch64-pc-windows-msvc",
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut m = IrModule::new(target);

        // Data 0: defined local target data object.
        let target_did = DataId::from_usize(0);
        m.data_objects.push(IrDataObject {
            id: target_did,
            name: "__wz_rodata_target".to_owned(),
            bytes: b"local-alias-payload".to_vec(),
            align: 8,
            relocs: Vec::new(),
            section: IrSec::Rodata,
            writable: false,
            linkage: IrLink::Internal,
            visibility: IrVis::Default,
        });
        // Data 1: Local `data_alias` pointing to `target_did`, ALSO present in `extern_data`
        // (mirroring `cx.rs` / `partition.rs` / `obj_builder.rs:777`).
        let local_alias_did = DataId::from_usize(1);
        m.data_objects.push(IrDataObject {
            id: local_alias_did,
            name: "local_data_alias_sym".to_owned(),
            bytes: Vec::new(),
            align: 8,
            relocs: Vec::new(),
            section: IrSec::Rodata,
            writable: false,
            linkage: IrLink::External,
            visibility: IrVis::Default,
        });
        // Data 2: External Hidden `data_alias` pointing to `target_did`, ALSO in `extern_data`.
        let ext_alias_did = DataId::from_usize(2);
        m.data_objects.push(IrDataObject {
            id: ext_alias_did,
            name: "ext_data_alias_sym".to_owned(),
            bytes: Vec::new(),
            align: 8,
            relocs: Vec::new(),
            section: IrSec::Rodata,
            writable: false,
            linkage: IrLink::External,
            visibility: IrVis::Hidden,
        });

        let mut wz_mod = WzModule::from_ir("data_alias_stub_test".to_owned(), m);
        wz_mod.extern_data.insert(local_alias_did);
        wz_mod.extern_data.insert(ext_alias_did);
        wz_mod.data_aliases = vec![
            (local_alias_did, target_did, IrLink::Internal, IrVis::Default),
            (ext_alias_did, target_did, IrLink::External, IrVis::Hidden),
        ];
        let wz_meta = WzLinkMeta::from_module(&wz_mod);

        let map = ObjectSymbolMap {
            func_syms: Vec::new(),
            data_syms: vec![0, 1, 2],
            extern_data: vec![false, true, true],
            dllimport_imp_func_syms: rustc_hash::FxHashMap::default(),
            dllimport_imp_data_syms: rustc_hash::FxHashMap::default(),
            first_free_sym: 3,
        };
        let opts = EmitOptions {
            opt_level: OptLevel::Default,
            pic: true,
            emit_debug: false,
            object_options: ObjectOptions::default(),
        };
        let stub_unwind = wz_obj::UnwindRecord::MachoCompact {
            encoding: wz_obj::UNWIND_ARM64_MODE_FRAME,
            fallback_cfi: None,
            lsda: None,
            personality: None,
        };
        let stub_bytes = vec![
            0x00, 0x00, 0x00, 0x90, // adrp x0, sym
            0x00, 0x00, 0x00, 0x91, // add x0, x0, sym@PAGEOFF
            0x20, 0x00, 0x20, 0xd4, // brk #1
        ];
        let mk_stub = |sym_id: u32, name: &str, data_sym: u32| wz_arm64::OutlinedFunction {
            sym: wz_arm64::enc::SymRef(sym_id),
            name: name.to_owned(),
            bytes: stub_bytes.clone(),
            relocs: vec![
                ObjRelocation {
                    offset: 0,
                    symbol: ObjSymbolId(data_sym),
                    kind: RelocKind::Arm64Page21,
                    addend: 0,
                },
                ObjRelocation {
                    offset: 4,
                    symbol: ObjSymbolId(data_sym),
                    kind: RelocKind::Arm64PageOff12,
                    addend: 0,
                },
            ],
            align: 4,
            unwind: stub_unwind.clone(),
        };

        let built = build_outlined_obj_functions(
            vec![
                mk_stub(3, "__wz_out_0", 1), // references Local data_alias (in extern_data)
                mk_stub(4, "__wz_out_1", 2), // references External Hidden data_alias (in extern_data)
            ],
            &[],
            &wz_mod.ir,
            &map,
            Some(&wz_meta),
            &target,
            &opts,
        );
        assert_eq!(built.len(), 2);

        // Stub 0 references a Local data_alias (even though it is in `extern_data`):
        // MUST stay `ObjLinkage::Local` and keep its local name `__wz_out_0`.
        assert_eq!(built[0].symbol.linkage, ObjLinkage::Local, "{triple}");
        assert_eq!(built[0].symbol.visibility, ObjVisibility::Default, "{triple}");
        assert_eq!(built[0].symbol.name, "__wz_out_0", "{triple}");
        assert!(built[0].comdat.is_none(), "{triple}");

        // Stub 1 references an External Hidden data_alias: safe to share as Weak + Hidden.
        assert_eq!(built[1].symbol.linkage, ObjLinkage::Weak, "{triple}");
        assert_eq!(built[1].symbol.visibility, ObjVisibility::Hidden, "{triple}");
        assert_eq!(built[1].symbol.name.len(), "__wz_out_".len() + 16, "{triple}");
    }
}
