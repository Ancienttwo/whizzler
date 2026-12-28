//! Win64 MSVC `__CxxFrameHandler3` SEH completeness tests:
//! - Nested `CleanupPad` inside `CatchPad` (normal `CatchRet` + throw-in-catch LIFO unwind)
//! - Non-terminate nested `CleanupPad` and nested `CatchPad` inside outer `CleanupPad`
//! - Nested `CatchSwitch`/`CatchPad` inside outer `CatchPad` (nested `catch_unwind`)
//! - Cross-scope & `CatchRet`-boundary SEH demotion of pair types (`(ptr, i64)`, `(i64, i1)`),
//!   pair `Phi`s, scalar `f16`, `i128`, `v128<i32>`, and multi-output `InlineAsm` (`token`).

use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, GlobalRef, ModuleBuilder, Opcode, Signature, TypeId,
    verify_module,
};
use wz_obj::{
    DataObject, DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule, ObjectOptions,
    RelocKind, Relocation, SectionKind, SymbolDecl, SymbolKind, UnwindRecord,
    Visibility as ObjVisibility, write_object,
};
use wz_target::{CallingConv, TargetSpec};
use wz_x86_64::{CompiledModule, ModuleCtx, SymRef, compile_module};

fn build_coff_object(ir: &wz_ir::Module) -> (CompiledModule, Vec<u8>) {
    verify_module(ir).expect("IR module must verify");
    let num_funcs = ir.func_index.len();
    let num_data = ir.data_objects.len();
    let func_syms: Vec<SymRef> = (0..num_funcs as u32).map(SymRef).collect();
    let data_syms: Vec<SymRef> = (0..num_data as u32)
        .map(|i| SymRef(num_funcs as u32 + i))
        .collect();
    let first_free_sym = (num_funcs + num_data) as u32;

    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data: &[],
        first_free_sym,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let compiled = compile_module(ir, &ctx).expect("compile_module must succeed");

    let mut obj = ObjectModule::new(ir.target);
    for (idx, entry) in ir.func_index.iter().enumerate() {
        let id = ObjSymbolId(func_syms[idx].0);
        match *entry {
            wz_ir::FuncEntry::Extern(ei) => {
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
            wz_ir::FuncEntry::Defined(fi) => {
                let f = &ir.functions[fi as usize];
                let cf = compiled
                    .functions
                    .iter()
                    .find(|c| c.func == f.id)
                    .expect("compiled function");
                obj.functions.push(DefinedFunction {
                    symbol: SymbolDecl {
                        id,
                        name: f.name.clone(),
                        linkage: ObjLinkage::Global,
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
        }
    }

    for (idx, d) in ir.data_objects.iter().enumerate() {
        let id = ObjSymbolId(data_syms[idx].0);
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
                linkage: ObjLinkage::Local,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section: SectionKind::Data,
            bytes: d.bytes.clone(),
            zero_fill_len: 0,
            align: d.align,
            relocs,
            address_significant: true,
            comdat: None,
            section_override: None,
        });
    }

    for h in &compiled.helper_externs {
        obj.extern_symbols.push(SymbolDecl {
            id: ObjSymbolId(h.sym.0),
            name: h.name.clone(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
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
    obj.data.extend(compiled.const_pools.iter().cloned());

    let coff_bytes =
        write_object(&ir.target, &obj, &ObjectOptions::default()).expect("write_object COFF");
    (compiled, coff_bytes)
}

#[test]
fn win64_seh_nested_catch_inside_catch_xdata_ordering() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let may_throw = mb.declare_extern(
        "may_throw",
        Signature::new(vec![TypeId::I64], vec![], CallingConv::Win64),
    );
    let drop_fn = mb.declare_extern(
        "record_event",
        Signature::new(vec![TypeId::I64], vec![], CallingConv::Win64),
    );
    let fid = mb.declare_function(
        "nested_catch_in_catch_struct",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );

    {
        let mut fb = mb.build_function(fid);
        let x = fb.param(0);
        let b0 = fb.create_block();
        let b_ok = fb.create_block();
        let b_cs_outer = fb.create_block();
        let b_catch_outer = fb.create_block();
        let b_catch_outer_after = fb.create_block();
        let b_cs_inner = fb.create_block();
        let b_dtor_in_inner_try = fb.create_block();
        let b_catch_inner = fb.create_block();
        let b_outer_caught = fb.create_block();

        fb.switch_to_block(b0);
        let null_ptr = fb.const_zero(TypeId::PTR);
        let adj64 = fb.const_int(TypeId::I32, 64);
        fb.invoke(may_throw, &[x], TypeId::VOID, b_ok, b_cs_outer, None, None);

        fb.switch_to_block(b_ok);
        let c1 = fb.const_int(TypeId::I64, 1);
        fb.ret(&[c1]);

        fb.switch_to_block(b_cs_outer);
        let (_, cs_outer) = fb.catch_switch(None, vec![b_catch_outer], None);

        fb.switch_to_block(b_catch_outer);
        let (_, cp_outer) = fb.catch_pad(cs_outer, &[null_ptr, adj64, null_ptr]);
        fb.invoke(
            may_throw,
            &[x],
            TypeId::VOID,
            b_catch_outer_after,
            b_dtor_in_inner_try,
            None,
            Some(cp_outer),
        );

        fb.switch_to_block(b_dtor_in_inner_try);
        let (_, dtor_inner) = fb.cleanup_pad(Some(cp_outer), &[]);
        let d50 = fb.const_int(TypeId::I64, 50);
        fb.call(drop_fn, &[d50], TypeId::VOID, None, Some(dtor_inner));
        fb.cleanup_ret(dtor_inner, Some(b_cs_inner));

        fb.switch_to_block(b_cs_inner);
        let (_, cs_inner) = fb.catch_switch(Some(cp_outer), vec![b_catch_inner], None);

        fb.switch_to_block(b_catch_inner);
        let (_, cp_inner) = fb.catch_pad(cs_inner, &[null_ptr, adj64, null_ptr]);
        let d60 = fb.const_int(TypeId::I64, 60);
        fb.call(drop_fn, &[d60], TypeId::VOID, None, Some(cp_inner));
        fb.catch_ret(cp_inner, b_catch_outer_after);

        fb.switch_to_block(b_catch_outer_after);
        fb.catch_ret(cp_outer, b_outer_caught);

        fb.switch_to_block(b_outer_caught);
        let c2 = fb.const_int(TypeId::I64, 2);
        fb.ret(&[c2]);
        fb.finish();
    }

    let (compiled, coff) = build_coff_object(mb.module());
    // Topological order: depth 1 (`?catch$0`), then depth 2 (`?dtor$1`, `?catch$2`).
    assert_eq!(compiled.funclets.len(), 3);
    let outer_catch = &compiled.funclets[0];
    let inner_catch = &compiled.funclets[2];
    assert!(outer_catch.name.starts_with("?catch$0@"));
    assert!(compiled.funclets[1].name.starts_with("?dtor$1@"));
    assert!(inner_catch.name.starts_with("?catch$2@"));

    // Inner CatchPad's CatchRet relocation must target the OUTER CatchPad funclet symbol!
    assert!(
        inner_catch.relocs.iter().any(|r| {
            r.symbol.0 == outer_catch.sym.0 && r.kind == RelocKind::CoffRel32 && r.addend > 0
        }),
        "inner CatchRet must target outer CatchPad symbol: {:?}",
        inner_catch.relocs
    );

    let UnwindRecord::Win64Unwind {
        seh_func_info: Some(seh),
        ..
    } = &compiled.functions[0].unwind
    else {
        panic!("expected parent MsvcSehFuncInfo");
    };
    assert_eq!(seh.try_blocks.len(), 2);
    // Outer TryBlock MUST precede inner-in-catch TryBlock for reverse CatchTryBlock scan!
    let tb_outer = &seh.try_blocks[0];
    let tb_inner = &seh.try_blocks[1];
    assert_eq!(tb_outer.try_low, 0);
    assert_eq!(tb_outer.try_high, 0);
    assert!(tb_inner.try_low > tb_outer.try_high);
    assert!(tb_inner.catch_high <= tb_outer.catch_high);
    assert_eq!(tb_outer.catch_high, tb_inner.catch_high);
    assert!(coff.len() > 256);
}

#[test]
fn win64_seh_non_terminate_nested_cleanup_inside_cleanup_subdomain() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let may_throw = mb.declare_extern(
        "may_throw_dtor",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let drop_fn = mb.declare_extern(
        "record_dtor",
        Signature::new(vec![TypeId::I64], vec![], CallingConv::Win64),
    );
    let fid = mb.declare_function(
        "nested_cleanup_in_cleanup_struct",
        vec![],
        vec![],
        CallingConv::Win64,
    );

    {
        let mut fb = mb.build_function(fid);
        let b0 = fb.create_block();
        let b_ok = fb.create_block();
        let b_outer_dtor = fb.create_block();
        let b_outer_after = fb.create_block();
        let b_inner_dtor1 = fb.create_block();
        let b_inner_dtor2 = fb.create_block();

        fb.switch_to_block(b0);
        fb.invoke(may_throw, &[], TypeId::VOID, b_ok, b_outer_dtor, None, None);

        fb.switch_to_block(b_ok);
        fb.ret(&[]);

        fb.switch_to_block(b_outer_dtor);
        let (_, outer_tok) = fb.cleanup_pad(None, &[]);
        fb.invoke(
            may_throw,
            &[],
            TypeId::VOID,
            b_outer_after,
            b_inner_dtor1,
            None,
            Some(outer_tok),
        );

        fb.switch_to_block(b_outer_after);
        let c3 = fb.const_int(TypeId::I64, 3);
        fb.call(drop_fn, &[c3], TypeId::VOID, None, Some(outer_tok));
        fb.cleanup_ret(outer_tok, None);

        // Chained non-terminate nested CleanupPads inside outer CleanupPad.
        fb.switch_to_block(b_inner_dtor1);
        let (_, in1_tok) = fb.cleanup_pad(Some(outer_tok), &[]);
        let c1 = fb.const_int(TypeId::I64, 1);
        fb.call(drop_fn, &[c1], TypeId::VOID, None, Some(in1_tok));
        fb.cleanup_ret(in1_tok, Some(b_inner_dtor2));

        fb.switch_to_block(b_inner_dtor2);
        let (_, in2_tok) = fb.cleanup_pad(Some(outer_tok), &[]);
        let c2 = fb.const_int(TypeId::I64, 2);
        fb.call(drop_fn, &[c2], TypeId::VOID, None, Some(in2_tok));
        fb.cleanup_ret(in2_tok, None);

        fb.finish();
    }

    let (compiled, coff) = build_coff_object(mb.module());
    assert_eq!(compiled.funclets.len(), 3);
    assert!(compiled.funclets[0].name.starts_with("?dtor$0@"));
    assert!(compiled.funclets[1].name.starts_with("?dtor$1@"));
    assert!(compiled.funclets[2].name.starts_with("?dtor$2@"));

    let UnwindRecord::Win64Unwind {
        seh_func_info: Some(parent_seh),
        ..
    } = &compiled.functions[0].unwind
    else {
        panic!("expected parent MsvcSehFuncInfo");
    };
    let UnwindRecord::Win64Unwind {
        seh_func_info: Some(dtor_seh),
        ..
    } = &compiled.funclets[0].unwind
    else {
        panic!("outer CleanupPad with nested EH must carry isolated Cleanup Sub-Domain FuncInfo");
    };
    // Isolated UnwindHelp slot so nested EH in CleanupPad never clobbers parent's UnwindHelp.
    assert_ne!(dtor_seh.disp_unwind_help, parent_seh.disp_unwind_help);
    // Wrapper TryBlockMap[0] (try_low=0, try_high=0, catch_high=3, handler=?dtor$0).
    assert_eq!(dtor_seh.try_blocks.len(), 1);
    assert_eq!(dtor_seh.try_blocks[0].try_low, 0);
    assert_eq!(dtor_seh.try_blocks[0].try_high, 0);
    assert_eq!(dtor_seh.try_blocks[0].catch_high, 3);
    assert_eq!(
        dtor_seh.try_blocks[0].handlers[0].catch_handler,
        ObjSymbolId(compiled.funclets[0].sym.0)
    );
    // State 0: sentinel, State 1: dtor base, State 2: in2 (-> 1), State 3: in1 (-> 2).
    assert_eq!(dtor_seh.unwind_map.len(), 4);
    assert_eq!(dtor_seh.unwind_map[2].to_state, 1);
    assert_eq!(dtor_seh.unwind_map[3].to_state, 2);
    assert_eq!(dtor_seh.ip_to_state[0].ip_offset, 0);
    assert_eq!(dtor_seh.ip_to_state[0].state, 1);
    assert!(dtor_seh.ip_to_state.iter().any(|e| e.state == 3));

    // Leaf nested CleanupPads carry no FuncInfo of their own.
    for leaf in &compiled.funclets[1..] {
        let UnwindRecord::Win64Unwind { seh_func_info, .. } = &leaf.unwind else {
            panic!("expected Win64Unwind on leaf funclet");
        };
        assert!(seh_func_info.is_none());
    }
    assert!(coff.len() > 256);
}

#[test]
fn win64_seh_cross_scope_pair_f16_i128_v128_and_multi_asm_demotion() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let may_throw = mb.declare_extern(
        "may_throw_demote",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let make_pair = mb.declare_extern(
        "make_slice_pair_ext",
        Signature::new(
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::PTR, TypeId::I64],
            CallingConv::Win64,
        ),
    );
    let sink = mb.declare_extern(
        "sink_values",
        Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Win64,
        ),
    );

    let fid = mb.declare_function(
        "demote_all_types_seh",
        vec![TypeId::PTR, TypeId::I64, TypeId::I16, TypeId::I32],
        vec![TypeId::I64],
        CallingConv::Win64,
    );

    {
        let mut fb = mb.build_function(fid);
        let ptr_in = fb.param(0);
        let len_in = fb.param(1);
        let h_bits = fb.param(2);
        let lane_in = fb.param(3);

        let b0 = fb.create_block();
        let b_after_pair = fb.create_block();
        let b_ok = fb.create_block();
        let b_cl = fb.create_block();
        let b_cs = fb.create_block();
        let b_catch = fb.create_block();
        let b_merge = fb.create_block();

        let pair_ty = TypeId::pair(TypeId::PTR, TypeId::I64).unwrap();

        fb.switch_to_block(b0);
        let null_ptr = fb.const_zero(TypeId::PTR);
        let adj64 = fb.const_int(TypeId::I32, 64);
        // Scalar f16, i128, V128_I32, (i64, i1) overflow pair, and multi-output InlineAsm token.
        let h_f16 = fb.cast(Opcode::Bitcast, h_bits, TypeId::F16);
        let big_i128 = fb.cast(Opcode::ZExt, len_in, TypeId::I128);
        let v128 = fb.vec_splat(lane_in, TypeId::V128_I32);
        let c5 = fb.const_int(TypeId::I64, 5);
        let ov_pair = fb.int_overflow(Opcode::AddOverflow, false, len_in, c5);
        let asm_tok = fb
            .inline_asm(
                AsmData {
                    template: "mov {0}, 11\nmov {1}, 29".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::LateOut {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I64,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::TOKEN,
            )
            .unwrap();
        let slice_pair = fb
            .invoke(
                make_pair,
                &[ptr_in, len_in],
                pair_ty,
                b_after_pair,
                b_cs,
                None,
                None,
            )
            .1
            .unwrap();

        fb.switch_to_block(b_after_pair);
        fb.invoke(may_throw, &[], TypeId::VOID, b_ok, b_cl, None, None);

        fb.switch_to_block(b_ok);
        fb.jump(b_merge);

        // CleanupPad consumes pair, overflow pair, f16, i128, v128, AND multi-output InlineAsm!
        fb.switch_to_block(b_cl);
        let (_, cl_tok) = fb.cleanup_pad(None, &[]);
        let sp = fb.extract_result(slice_pair, 0);
        let sl = fb.extract_result(slice_pair, 1);
        let ov_sum = fb.extract_result(ov_pair, 0);
        let ov_flag = fb.extract_result(ov_pair, 1);
        let ov_flag_64 = fb.cast(Opcode::ZExt, ov_flag, TypeId::I64);
        let h_back = fb.cast(Opcode::Bitcast, h_f16, TypeId::I16);
        let h_64 = fb.cast(Opcode::ZExt, h_back, TypeId::I64);
        let big_lo = fb.cast(Opcode::Trunc, big_i128, TypeId::I64);
        let lane0 = fb.vec_extract_lane(v128, 0);
        let lane0_64 = fb.cast(Opcode::ZExt, lane0, TypeId::I64);
        let asm0 = fb.extract_result(asm_tok, 0);
        let asm1 = fb.extract_result(asm_tok, 1);
        let acc1 = fb.add(ov_sum, ov_flag_64);
        let acc2 = fb.add(h_64, big_lo);
        let acc3 = fb.add(lane0_64, asm0);
        let acc4 = fb.add(acc2, acc3);
        let acc5 = fb.add(acc4, asm1);
        fb.call(sink, &[sp, sl, acc1, acc5], TypeId::VOID, None, Some(cl_tok));
        fb.cleanup_ret(cl_tok, Some(b_cs));

        fb.switch_to_block(b_cs);
        let (_, cs_tok) = fb.catch_switch(None, vec![b_catch], None);

        fb.switch_to_block(b_catch);
        let (_, cp_tok) = fb.catch_pad(cs_tok, &[null_ptr, adj64, null_ptr]);
        let fallback_pair = fb.const_zero(pair_ty);
        fb.catch_ret(cp_tok, b_merge);

        // Pair-typed Phi on a CatchRet target + post-CatchRet reloads of f16, i128, v128, asm!
        fb.switch_to_block(b_merge);
        let (_, merged_pair) = fb.phi(pair_ty, &[(b_ok, slice_pair), (b_catch, fallback_pair)]);
        let mp_len = fb.extract_result(merged_pair, 1);
        let h_post = fb.cast(Opcode::Bitcast, h_f16, TypeId::I16);
        let h_post_64 = fb.cast(Opcode::ZExt, h_post, TypeId::I64);
        let big_post = fb.cast(Opcode::Trunc, big_i128, TypeId::I64);
        let v_post = fb.vec_extract_lane(v128, 2);
        let v_post_64 = fb.cast(Opcode::ZExt, v_post, TypeId::I64);
        let asm_post = fb.extract_result(asm_tok, 1);
        let r1 = fb.add(mp_len, h_post_64);
        let r2 = fb.add(big_post, v_post_64);
        let r3 = fb.add(r1, r2);
        let res = fb.add(r3, asm_post);
        fb.ret(&[res]);

        fb.finish();
    }

    let (compiled, coff) = build_coff_object(mb.module());
    assert_eq!(compiled.funclets.len(), 2);
    assert!(coff.len() > 256);
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[test]
fn win64_native_seh_completeness_live_execution() {
    use std::process::Command;
    use wz_ir::{ICmpPred, InstFlags};

    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let pers = mb.declare_extern(
        "__CxxFrameHandler3",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let may_throw = mb.declare_extern(
        "seh_c_may_throw",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64),
    );
    let record_ev = mb.declare_extern(
        "seh_c_record",
        Signature::new(vec![TypeId::I64], vec![], CallingConv::Win64),
    );
    let record_pair = mb.declare_extern(
        "seh_c_record_pair",
        Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Win64,
        ),
    );
    let record_types = mb.declare_extern(
        "seh_c_record_types",
        Signature::new(
            vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Win64,
        ),
    );

    // Helper defined inside the IR module returning a 2-value `(PTR, I64)` slice pair via
    // native Win64 register pair (`rax`, `rdx`).
    let make_slice_pair = mb.declare_function(
        "wz_make_slice_pair",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::PTR, TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(make_slice_pair);
        let p = fb.param(0);
        let len = fb.param(1);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let c10 = fb.const_int(TypeId::I64, 10);
        let len2 = fb.add(len, c10);
        fb.ret(&[p, len2]);
        fb.finish();
    }

    // -------------------------------------------------------------------------
    // 1. Nested CleanupPad inside CatchPad (normal CatchRet + throw-in-catch LIFO).
    // -------------------------------------------------------------------------
    let fn_cleanup_in_catch = mb.declare_function(
        "test_nested_cleanup_in_catch",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fn_cleanup_in_catch);
        let mode = fb.param(0);
        let b0 = fb.create_block();
        let b_ok = fb.create_block();
        let b_outer_cl = fb.create_block();
        let b_cs = fb.create_block();
        let b_catch = fb.create_block();
        let b_catch_ok = fb.create_block();
        let b_inner_cl = fb.create_block();
        let b_caught = fb.create_block();

        fb.switch_to_block(b0);
        let null_ptr = fb.const_zero(TypeId::PTR);
        let adj64 = fb.const_int(TypeId::I32, 64);
        let m1 = fb.const_int(TypeId::I64, 1);
        let m2 = fb.const_int(TypeId::I64, 2);
        let outer_flag = fb.binop(Opcode::And, InstFlags::NONE, mode, m1);
        let inner_flag = fb.binop(Opcode::And, InstFlags::NONE, mode, m2);
        let r = fb
            .invoke(may_throw, &[outer_flag], TypeId::I64, b_ok, b_cs, None, None)
            .1
            .unwrap();

        fb.switch_to_block(b_ok);
        fb.ret(&[r]);

        // Outer try wraps b0; if CatchPad itself throws, unwind runs b_outer_cl (drop 10)!
        fb.switch_to_block(b_cs);
        let (_, cs_tok) = fb.catch_switch(None, vec![b_catch], Some(b_outer_cl));

        fb.switch_to_block(b_outer_cl);
        let (_, outer_dtor) = fb.cleanup_pad(None, &[]);
        let d10 = fb.const_int(TypeId::I64, 10);
        fb.call(record_ev, &[d10], TypeId::VOID, None, Some(outer_dtor));
        fb.cleanup_ret(outer_dtor, None);

        fb.switch_to_block(b_catch);
        let (_, cp_tok) = fb.catch_pad(cs_tok, &[null_ptr, adj64, null_ptr]);
        fb.invoke(
            may_throw,
            &[inner_flag],
            TypeId::I64,
            b_catch_ok,
            b_inner_cl,
            None,
            Some(cp_tok),
        );

        fb.switch_to_block(b_catch_ok);
        fb.catch_ret(cp_tok, b_caught);

        fb.switch_to_block(b_inner_cl);
        let (_, inner_dtor) = fb.cleanup_pad(Some(cp_tok), &[]);
        let d20 = fb.const_int(TypeId::I64, 20);
        fb.call(record_ev, &[d20], TypeId::VOID, None, Some(inner_dtor));
        fb.cleanup_ret(inner_dtor, None);

        fb.switch_to_block(b_caught);
        let c100 = fb.const_int(TypeId::I64, 100);
        fb.ret(&[c100]);
        fb.finish();
    }

    // -------------------------------------------------------------------------
    // 2. Non-terminate nested CleanupPad chain + nested CatchPad inside outer CleanupPad.
    //    `mode=1` -> [30, 40], returns 888; `mode=3` -> [11, 22, 25, 30, 40], returns 888!
    // -------------------------------------------------------------------------
    let fn_cleanup_in_cleanup = mb.declare_function(
        "test_nested_cleanup_in_cleanup",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fn_cleanup_in_cleanup);
        let mode = fb.param(0);
        let b0 = fb.create_block();
        let b_ok = fb.create_block();
        let b_outer_cl = fb.create_block();
        let b_outer_after = fb.create_block();
        let b_in1 = fb.create_block();
        let b_in2 = fb.create_block();
        let b_in_cs = fb.create_block();
        let b_in_catch = fb.create_block();
        let b_top_cl = fb.create_block();
        let b_top_cs = fb.create_block();
        let b_top_catch = fb.create_block();
        let b_top_caught = fb.create_block();

        fb.switch_to_block(b0);
        let null_ptr = fb.const_zero(TypeId::PTR);
        let adj64 = fb.const_int(TypeId::I32, 64);
        let m1 = fb.const_int(TypeId::I64, 1);
        let m2 = fb.const_int(TypeId::I64, 2);
        let outer_flag = fb.binop(Opcode::And, InstFlags::NONE, mode, m1);
        let inner_flag = fb.binop(Opcode::And, InstFlags::NONE, mode, m2);
        let r = fb
            .invoke(
                may_throw,
                &[outer_flag],
                TypeId::I64,
                b_ok,
                b_outer_cl,
                None,
                None,
            )
            .1
            .unwrap();

        fb.switch_to_block(b_ok);
        fb.ret(&[r]);

        // Outer CleanupPad with nested non-terminate CleanupPad chain (`b_in1 -> b_in2 -> b_in_cs`)
        // and nested CatchPad returning into `b_outer_after`, then chaining to `b_top_cl`.
        fb.switch_to_block(b_outer_cl);
        let (_, outer_tok) = fb.cleanup_pad(None, &[]);
        fb.invoke(
            may_throw,
            &[inner_flag],
            TypeId::I64,
            b_outer_after,
            b_in1,
            None,
            Some(outer_tok),
        );

        fb.switch_to_block(b_in1);
        let (_, in1_tok) = fb.cleanup_pad(Some(outer_tok), &[]);
        let d11 = fb.const_int(TypeId::I64, 11);
        fb.call(record_ev, &[d11], TypeId::VOID, None, Some(in1_tok));
        fb.cleanup_ret(in1_tok, Some(b_in2));

        fb.switch_to_block(b_in2);
        let (_, in2_tok) = fb.cleanup_pad(Some(outer_tok), &[]);
        let d22 = fb.const_int(TypeId::I64, 22);
        fb.call(record_ev, &[d22], TypeId::VOID, None, Some(in2_tok));
        fb.cleanup_ret(in2_tok, Some(b_in_cs));

        fb.switch_to_block(b_in_cs);
        let (_, in_cs_tok) = fb.catch_switch(Some(outer_tok), vec![b_in_catch], None);

        fb.switch_to_block(b_in_catch);
        let (_, in_cp_tok) = fb.catch_pad(in_cs_tok, &[null_ptr, adj64, null_ptr]);
        let d25 = fb.const_int(TypeId::I64, 25);
        fb.call(record_ev, &[d25], TypeId::VOID, None, Some(in_cp_tok));
        fb.catch_ret(in_cp_tok, b_outer_after);

        fb.switch_to_block(b_outer_after);
        let d30 = fb.const_int(TypeId::I64, 30);
        fb.call(record_ev, &[d30], TypeId::VOID, None, Some(outer_tok));
        fb.cleanup_ret(outer_tok, Some(b_top_cl));

        fb.switch_to_block(b_top_cl);
        let (_, top_tok) = fb.cleanup_pad(None, &[]);
        let d40 = fb.const_int(TypeId::I64, 40);
        fb.call(record_ev, &[d40], TypeId::VOID, None, Some(top_tok));
        fb.cleanup_ret(top_tok, Some(b_top_cs));

        fb.switch_to_block(b_top_cs);
        let (_, top_cs_tok) = fb.catch_switch(None, vec![b_top_catch], None);

        fb.switch_to_block(b_top_catch);
        let (_, top_cp_tok) = fb.catch_pad(top_cs_tok, &[null_ptr, adj64, null_ptr]);
        fb.catch_ret(top_cp_tok, b_top_caught);

        fb.switch_to_block(b_top_caught);
        let c888 = fb.const_int(TypeId::I64, 888);
        fb.ret(&[c888]);
        fb.finish();
    }

    // -------------------------------------------------------------------------
    // 3. Nested CatchSwitch/CatchPad inside outer CatchPad (nested `catch_unwind`).
    //    `mode=3` -> [60], returns 200; `mode=7` -> throws out with log [60, 50]!
    // -------------------------------------------------------------------------
    let fn_catch_in_catch = mb.declare_function(
        "test_nested_catch_in_catch",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fn_catch_in_catch);
        let mode = fb.param(0);
        let b0 = fb.create_block();
        let b_ok = fb.create_block();
        let b_cs_outer = fb.create_block();
        let b_catch_outer = fb.create_block();
        let b_after_inner = fb.create_block();
        let b_outer_catch_ok = fb.create_block();
        let b_dtor_outer_catch = fb.create_block();
        let b_cs_inner = fb.create_block();
        let b_catch_inner = fb.create_block();
        let b_outer_caught = fb.create_block();

        fb.switch_to_block(b0);
        let null_ptr = fb.const_zero(TypeId::PTR);
        let adj64 = fb.const_int(TypeId::I32, 64);
        let m1 = fb.const_int(TypeId::I64, 1);
        let m2 = fb.const_int(TypeId::I64, 2);
        let m4 = fb.const_int(TypeId::I64, 4);
        let f1 = fb.binop(Opcode::And, InstFlags::NONE, mode, m1);
        let f2 = fb.binop(Opcode::And, InstFlags::NONE, mode, m2);
        let f4 = fb.binop(Opcode::And, InstFlags::NONE, mode, m4);
        let r = fb
            .invoke(may_throw, &[f1], TypeId::I64, b_ok, b_cs_outer, None, None)
            .1
            .unwrap();

        fb.switch_to_block(b_ok);
        fb.ret(&[r]);

        fb.switch_to_block(b_cs_outer);
        let (_, cs_outer) = fb.catch_switch(None, vec![b_catch_outer], None);

        fb.switch_to_block(b_catch_outer);
        let (_, cp_outer) = fb.catch_pad(cs_outer, &[null_ptr, adj64, null_ptr]);
        fb.invoke(
            may_throw,
            &[f2],
            TypeId::I64,
            b_after_inner,
            b_cs_inner,
            None,
            Some(cp_outer),
        );

        fb.switch_to_block(b_cs_inner);
        let (_, cs_inner) =
            fb.catch_switch(Some(cp_outer), vec![b_catch_inner], Some(b_dtor_outer_catch));

        fb.switch_to_block(b_catch_inner);
        let (_, cp_inner) = fb.catch_pad(cs_inner, &[null_ptr, adj64, null_ptr]);
        let d60 = fb.const_int(TypeId::I64, 60);
        fb.call(record_ev, &[d60], TypeId::VOID, None, Some(cp_inner));
        fb.catch_ret(cp_inner, b_after_inner);

        fb.switch_to_block(b_after_inner);
        fb.invoke(
            may_throw,
            &[f4],
            TypeId::I64,
            b_outer_catch_ok,
            b_dtor_outer_catch,
            None,
            Some(cp_outer),
        );

        fb.switch_to_block(b_dtor_outer_catch);
        let (_, dtor_oc) = fb.cleanup_pad(Some(cp_outer), &[]);
        let d50 = fb.const_int(TypeId::I64, 50);
        fb.call(record_ev, &[d50], TypeId::VOID, None, Some(dtor_oc));
        fb.cleanup_ret(dtor_oc, None);

        fb.switch_to_block(b_outer_catch_ok);
        fb.catch_ret(cp_outer, b_outer_caught);

        fb.switch_to_block(b_outer_caught);
        let c200 = fb.const_int(TypeId::I64, 200);
        fb.ret(&[c200]);
        fb.finish();
    }

    // -------------------------------------------------------------------------
    // 4. Live cross-scope demotion of Pair `(ptr, i64)` & Pair `(i64, i1)`.
    // -------------------------------------------------------------------------
    let fn_demote_pairs = mb.declare_function(
        "test_demote_pairs_live",
        vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fn_demote_pairs);
        let ptr_in = fb.param(0);
        let a = fb.param(1);
        let b = fb.param(2);
        let throw_flag = fb.param(3);

        let b0 = fb.create_block();
        let b_init_cl = fb.create_block();
        let b_after_mk = fb.create_block();
        let b_ok = fb.create_block();
        let b_cl = fb.create_block();
        let b_cs = fb.create_block();
        let b_catch = fb.create_block();
        let b_caught = fb.create_block();

        let slice_pair_ty = TypeId::pair(TypeId::PTR, TypeId::I64).unwrap();

        fb.switch_to_block(b0);
        let null_ptr = fb.const_zero(TypeId::PTR);
        let adj64 = fb.const_int(TypeId::I32, 64);
        let ov_pair = fb.int_overflow(Opcode::AddOverflow, false, a, b);
        let slice_pair = fb
            .invoke(
                make_slice_pair,
                &[ptr_in, a],
                slice_pair_ty,
                b_after_mk,
                b_init_cl,
                None,
                None,
            )
            .1
            .unwrap();

        fb.switch_to_block(b_init_cl);
        let (_, init_tok) = fb.cleanup_pad(None, &[]);
        fb.cleanup_ret(init_tok, None);

        fb.switch_to_block(b_after_mk);
        fb.invoke(
            may_throw,
            &[throw_flag],
            TypeId::I64,
            b_ok,
            b_cl,
            None,
            None,
        );

        fb.switch_to_block(b_ok);
        let ok_len = fb.extract_result(slice_pair, 1);
        fb.ret(&[ok_len]);

        // CleanupPad extracts both `(ptr, i64)` and `(i64, i1)` across the Invoke!
        fb.switch_to_block(b_cl);
        let (_, cl_tok) = fb.cleanup_pad(None, &[]);
        let sp = fb.extract_result(slice_pair, 0);
        let sl = fb.extract_result(slice_pair, 1);
        let ov_sum = fb.extract_result(ov_pair, 0);
        let ov_flag = fb.extract_result(ov_pair, 1);
        let ov_flag_64 = fb.cast(Opcode::ZExt, ov_flag, TypeId::I64);
        fb.call(
            record_pair,
            &[sp, sl, ov_sum, ov_flag_64],
            TypeId::VOID,
            None,
            Some(cl_tok),
        );
        fb.cleanup_ret(cl_tok, Some(b_cs));

        fb.switch_to_block(b_cs);
        let (_, cs_tok) = fb.catch_switch(None, vec![b_catch], None);

        fb.switch_to_block(b_catch);
        let (_, cp_tok) = fb.catch_pad(cs_tok, &[null_ptr, adj64, null_ptr]);
        // Also extract inside CatchPad before CatchRet.
        let cp_p = fb.extract_result(slice_pair, 0);
        let cp_l = fb.extract_result(slice_pair, 1);
        let cp_sum = fb.extract_result(ov_pair, 0);
        let cp_fl = fb.extract_result(ov_pair, 1);
        let cp_fl64 = fb.cast(Opcode::ZExt, cp_fl, TypeId::I64);
        fb.call(
            record_pair,
            &[cp_p, cp_l, cp_sum, cp_fl64],
            TypeId::VOID,
            None,
            Some(cp_tok),
        );
        fb.catch_ret(cp_tok, b_caught);

        // Post-CatchRet continuation also reads both pairs!
        fb.switch_to_block(b_caught);
        let rp = fb.extract_result(slice_pair, 0);
        let rl = fb.extract_result(slice_pair, 1);
        let rsum = fb.extract_result(ov_pair, 0);
        let rfl = fb.extract_result(ov_pair, 1);
        let rfl64 = fb.cast(Opcode::ZExt, rfl, TypeId::I64);
        let same_ptr = fb.icmp(ICmpPred::Eq, rp, ptr_in);
        let same_ptr_64 = fb.cast(Opcode::ZExt, same_ptr, TypeId::I64);
        let t1 = fb.add(rl, rsum);
        let t2 = fb.add(t1, rfl64);
        let out = fb.add(t2, same_ptr_64);
        fb.ret(&[out]);
        fb.finish();
    }

    // -------------------------------------------------------------------------
    // 5. Live cross-scope demotion of `f16`, `i128`, and `V128_I32`.
    // -------------------------------------------------------------------------
    let fn_demote_types = mb.declare_function(
        "test_demote_f16_i128_v128_live",
        vec![TypeId::I16, TypeId::I64, TypeId::I64, TypeId::I32, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fn_demote_types);
        let h_bits = fb.param(0);
        let lo_in = fb.param(1);
        let hi_in = fb.param(2);
        let v_base = fb.param(3);
        let throw_flag = fb.param(4);

        let b0 = fb.create_block();
        let b_ok = fb.create_block();
        let b_cl = fb.create_block();
        let b_cs = fb.create_block();
        let b_catch = fb.create_block();
        let b_caught = fb.create_block();

        fb.switch_to_block(b0);
        let null_ptr = fb.const_zero(TypeId::PTR);
        let adj64 = fb.const_int(TypeId::I32, 64);

        let h_f16 = fb.cast(Opcode::Bitcast, h_bits, TypeId::F16);
        let lo_128 = fb.cast(Opcode::ZExt, lo_in, TypeId::I128);
        let hi_128 = fb.cast(Opcode::ZExt, hi_in, TypeId::I128);
        let sh64 = fb.const_int(TypeId::I128, 64);
        let hi_sh = fb.binop(Opcode::Shl, InstFlags::NONE, hi_128, sh64);
        let big = fb.binop(Opcode::Or, InstFlags::NONE, hi_sh, lo_128);

        let c10_32 = fb.const_int(TypeId::I32, 10);
        let c20_32 = fb.const_int(TypeId::I32, 20);
        let c30_32 = fb.const_int(TypeId::I32, 30);
        let v1 = fb.add(v_base, c10_32);
        let v2 = fb.add(v_base, c20_32);
        let v3 = fb.add(v_base, c30_32);
        let vec0 = fb.vec_splat(v_base, TypeId::V128_I32);
        let vec1 = fb.vec_insert_lane(vec0, 1, v1);
        let vec2 = fb.vec_insert_lane(vec1, 2, v2);
        let vec_full = fb.vec_insert_lane(vec2, 3, v3);

        fb.invoke(
            may_throw,
            &[throw_flag],
            TypeId::I64,
            b_ok,
            b_cl,
            None,
            None,
        );

        fb.switch_to_block(b_ok);
        let c0 = fb.const_zero(TypeId::I64);
        fb.ret(&[c0]);

        fb.switch_to_block(b_cl);
        let (_, cl_tok) = fb.cleanup_pad(None, &[]);
        let h_cl = fb.cast(Opcode::Bitcast, h_f16, TypeId::I16);
        let h_cl64 = fb.cast(Opcode::ZExt, h_cl, TypeId::I64);
        let big_lo_cl = fb.cast(Opcode::Trunc, big, TypeId::I64);
        let sh64_cl = fb.const_int(TypeId::I128, 64);
        let big_hi_128 = fb.binop(Opcode::LShr, InstFlags::NONE, big, sh64_cl);
        let big_hi_cl = fb.cast(Opcode::Trunc, big_hi_128, TypeId::I64);
        let l0 = fb.vec_extract_lane(vec_full, 0);
        let l1 = fb.vec_extract_lane(vec_full, 1);
        let l2 = fb.vec_extract_lane(vec_full, 2);
        let l3 = fb.vec_extract_lane(vec_full, 3);
        let s01 = fb.add(l0, l1);
        let s23 = fb.add(l2, l3);
        let vsum = fb.add(s01, s23);
        let vsum64 = fb.cast(Opcode::ZExt, vsum, TypeId::I64);
        fb.call(
            record_types,
            &[h_cl64, big_lo_cl, big_hi_cl, vsum64],
            TypeId::VOID,
            None,
            Some(cl_tok),
        );
        fb.cleanup_ret(cl_tok, Some(b_cs));

        fb.switch_to_block(b_cs);
        let (_, cs_tok) = fb.catch_switch(None, vec![b_catch], None);

        fb.switch_to_block(b_catch);
        let (_, cp_tok) = fb.catch_pad(cs_tok, &[null_ptr, adj64, null_ptr]);
        fb.catch_ret(cp_tok, b_caught);

        fb.switch_to_block(b_caught);
        let h_post = fb.cast(Opcode::Bitcast, h_f16, TypeId::I16);
        let h_post64 = fb.cast(Opcode::ZExt, h_post, TypeId::I64);
        let blo = fb.cast(Opcode::Trunc, big, TypeId::I64);
        let sh64_p = fb.const_int(TypeId::I128, 64);
        let bhi_128 = fb.binop(Opcode::LShr, InstFlags::NONE, big, sh64_p);
        let bhi = fb.cast(Opcode::Trunc, bhi_128, TypeId::I64);
        let pl0 = fb.vec_extract_lane(vec_full, 0);
        let pl3 = fb.vec_extract_lane(vec_full, 3);
        let pvs = fb.add(pl0, pl3);
        let pvs64 = fb.cast(Opcode::ZExt, pvs, TypeId::I64);
        let a1 = fb.add(h_post64, blo);
        let a2 = fb.add(bhi, pvs64);
        let res = fb.add(a1, a2);
        fb.ret(&[res]);
        fb.finish();
    }

    let mut module = mb.finish();
    for fid in [
        fn_cleanup_in_catch,
        fn_cleanup_in_cleanup,
        fn_catch_in_catch,
        fn_demote_pairs,
        fn_demote_types,
    ] {
        module.defined_func_mut(fid).unwrap().meta.personality = Some(pers);
    }

    let (_compiled, coff) = build_coff_object(&module);

    let dir = {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("wz_seh_complete_{n}_{}", std::process::id()))
    };
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir temp seh completeness dir");
    let obj_path = dir.join("m.obj");
    let cpp_path = dir.join("h.cpp");
    let cpp_obj = dir.join("h.obj");
    let exe_path = dir.join("seh_completeness_live.exe");
    std::fs::write(&obj_path, &coff).expect("write m.obj");

    let cpp_src = r#"
#include <stdint.h>
static int64_t g_log[32];
static int g_nlog = 0;

static const void* g_pair_ptr[4];
static int64_t g_pair_len[4];
static int64_t g_pair_sum[4];
static int64_t g_pair_flag[4];
static int g_npair = 0;

static int64_t g_ty_h = 0, g_ty_lo = 0, g_ty_hi = 0, g_ty_vsum = 0;

extern "C" {
    int64_t test_nested_cleanup_in_catch(int64_t mode);
    int64_t test_nested_cleanup_in_cleanup(int64_t mode);
    int64_t test_nested_catch_in_catch(int64_t mode);
    int64_t test_demote_pairs_live(const void* p, int64_t a, int64_t b, int64_t throw_flag);
    int64_t test_demote_f16_i128_v128_live(uint16_t h, int64_t lo, int64_t hi, int32_t v, int64_t throw_flag);

    int64_t seh_c_may_throw(int64_t code) {
        if (code != 0) throw (int)code;
        return 42;
    }
    void seh_c_record(int64_t id) {
        if (g_nlog < 32) g_log[g_nlog++] = id;
    }
    void seh_c_record_pair(const void* p, int64_t len, int64_t sum, int64_t flag) {
        if (g_npair < 4) {
            g_pair_ptr[g_npair] = p;
            g_pair_len[g_npair] = len;
            g_pair_sum[g_npair] = sum;
            g_pair_flag[g_npair] = flag;
            g_npair++;
        }
    }
    void seh_c_record_types(int64_t h, int64_t lo, int64_t hi, int64_t vsum) {
        g_ty_h = h;
        g_ty_lo = lo;
        g_ty_hi = hi;
        g_ty_vsum = vsum;
    }
}

int main() {
    // 1. Nested CleanupPad inside CatchPad.
    g_nlog = 0;
    if (test_nested_cleanup_in_catch(0) != 42 || g_nlog != 0) return 1;
    g_nlog = 0;
    if (test_nested_cleanup_in_catch(1) != 100 || g_nlog != 0) return 2;
    g_nlog = 0;
    int caught_rethrow = 0;
    try {
        (void)test_nested_cleanup_in_catch(3);
    } catch (int code) {
        caught_rethrow = code;
    }
    if (caught_rethrow != 2) return 3;
    if (g_nlog != 2 || g_log[0] != 20 || g_log[1] != 10) return 4;

    // 2. Non-terminate nested CleanupPad chain + nested CatchPad inside outer CleanupPad.
    g_nlog = 0;
    if (test_nested_cleanup_in_cleanup(0) != 42 || g_nlog != 0) return 5;
    g_nlog = 0;
    if (test_nested_cleanup_in_cleanup(1) != 888) return 6;
    if (g_nlog != 2 || g_log[0] != 30 || g_log[1] != 40) return 7;
    g_nlog = 0;
    if (test_nested_cleanup_in_cleanup(3) != 888) return 8;
    if (g_nlog != 5 || g_log[0] != 11 || g_log[1] != 22 || g_log[2] != 25 ||
        g_log[3] != 30 || g_log[4] != 40) return 9;

    // 3. Nested CatchSwitch/CatchPad inside outer CatchPad.
    g_nlog = 0;
    if (test_nested_catch_in_catch(0) != 42 || g_nlog != 0) return 10;
    g_nlog = 0;
    if (test_nested_catch_in_catch(1) != 200 || g_nlog != 0) return 11;
    g_nlog = 0;
    if (test_nested_catch_in_catch(3) != 200) return 12;
    if (g_nlog != 1 || g_log[0] != 60) return 13;
    g_nlog = 0;
    int caught_outer_escape = 0;
    try {
        (void)test_nested_catch_in_catch(7);
    } catch (int code) {
        caught_outer_escape = code;
    }
    if (caught_outer_escape != 4) return 14;
    if (g_nlog != 2 || g_log[0] != 60 || g_log[1] != 50) return 15;

    // 4. Cross-scope Pair `(ptr, i64)` & `(i64, i1)` demotion (unsigned wrap + overflow=1).
    uint8_t buf[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    g_npair = 0;
    int64_t a = (int64_t)0xFFFFFFFFFFFFFFF0ULL;
    int64_t b = 32; // unsigned sum = 16, overflow = 1; slice len = a + 10
    int64_t pair_res = test_demote_pairs_live(buf, a, b, 1);
    int64_t expected_len = a + 10;
    int64_t expected_sum = 16;
    if (g_npair != 2) return 16;
    for (int i = 0; i < 2; i++) {
        if (g_pair_ptr[i] != buf) return 17;
        if (g_pair_len[i] != expected_len) return 18;
        if (g_pair_sum[i] != expected_sum) return 19;
        if (g_pair_flag[i] != 1) return 20;
    }
    if (pair_res != expected_len + expected_sum + 1 + 1) return 21;

    // 5. Cross-scope `f16`, `i128`, and `V128_I32` demotion.
    uint16_t f16_bits = 0x3E00; // 1.5 in IEEE-754 binary16
    int64_t lo = 0x1122334455667788LL;
    int64_t hi = 0x0102030405060708LL;
    int32_t v = 100; // lanes: 100, 110, 120, 130 -> sum = 460; l0 + l3 = 230
    g_ty_h = g_ty_lo = g_ty_hi = g_ty_vsum = 0;
    int64_t ty_res = test_demote_f16_i128_v128_live(f16_bits, lo, hi, v, 1);
    if (g_ty_h != (int64_t)f16_bits) return 22;
    if (g_ty_lo != lo) return 23;
    if (g_ty_hi != hi) return 24;
    if (g_ty_vsum != 460) return 25;
    if (ty_res != (int64_t)f16_bits + lo + hi + 230) return 26;

    return 0;
}
"#;
    std::fs::write(&cpp_path, cpp_src).expect("write h.cpp");

    let cl_out = Command::new("cl.exe")
        .args(["/nologo", "/c", "/EHs", "/O2", "/MT"])
        .arg(format!("/Fo:{}", cpp_obj.display()))
        .arg(&cpp_path)
        .output()
        .expect("run cl.exe");
    assert!(
        cl_out.status.success(),
        "cl.exe failed:\n{}\n{}",
        String::from_utf8_lossy(&cl_out.stdout),
        String::from_utf8_lossy(&cl_out.stderr)
    );

    let link_out = Command::new("link.exe")
        .args(["/NOLOGO", "/SUBSYSTEM:CONSOLE", "/INCREMENTAL:NO"])
        .arg(format!("/OUT:{}", exe_path.display()))
        .arg(&cpp_obj)
        .arg(&obj_path)
        .args(["libcmt.lib", "libvcruntime.lib", "libucrt.lib", "kernel32.lib"])
        .output()
        .expect("run link.exe");
    assert!(
        link_out.status.success(),
        "link.exe failed:\n{}\n{}",
        String::from_utf8_lossy(&link_out.stdout),
        String::from_utf8_lossy(&link_out.stderr)
    );

    let run_out = Command::new(&exe_path)
        .output()
        .expect("run seh_completeness_live.exe");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(
        run_out.status.code(),
        Some(0),
        "native Win64 SEH completeness live execution failed with exit code {:?}\nstderr:\n{}",
        run_out.status.code(),
        String::from_utf8_lossy(&run_out.stderr)
    );
}
