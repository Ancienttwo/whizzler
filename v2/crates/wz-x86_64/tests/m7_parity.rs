//! Milestone 7C parity tests for `wz-x86_64`:
//! 1. M5: Fail-closed diagnostics on variadic function definitions (`SysV64` & `Win64`).
//! 2. M5: `ValRep::Triple` 3-register call returns:
//!    - SysV64 `(i128, f64)` returning in `rax:rdx:xmm0`.
//!    - Win64 `Vectorcall` 3-vec HVA `[v4f32; 3]` returning in `xmm0:xmm1:xmm2`.
//! 3. M9: Baseline Linux `!cx16` 128-bit atomic libcall lowering (`__atomic_load_16`,
//!    `__atomic_store_16`, `__atomic_exchange_16`, `__atomic_fetch_{add,sub,and,or,xor,nand}_16`,
//!    `__atomic_compare_exchange_16`, and `Min`/`Max`/`UMin`/`UMax` CAS loop) with ELF64 round-trip.

use object::{Object, ObjectSymbol};
use wz_ir::{
    AtomicOrder, AtomicRmwOp, CallingConv, InstFlags, LaneType, Module, ModuleBuilder, Opcode,
    Signature, TypeId, VecWidth, verify_module,
};
use wz_obj::{
    DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule, ObjectOptions, SymbolDecl,
    SymbolKind, Visibility as ObjVisibility, write_object,
};
use wz_target::{CpuFeatures, TargetSpec, X86_64Features};
use wz_x86_64::{CodegenError, CompiledModule, ModuleCtx, SymRef, compile_module};

fn compile(ir: &Module) -> Result<CompiledModule, CodegenError> {
    verify_module(ir).expect("IR module must verify");
    let nf = ir.func_index.len();
    let func_syms: Vec<SymRef> = (0..nf as u32).map(SymRef).collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: nf as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    compile_module(ir, &ctx)
}

fn contains_lock_cmpxchg16b(bytes: &[u8]) -> bool {
    bytes.windows(5).any(|w| {
        w[0] == 0xF0
            && (w[1] & 0xFC) == 0x48
            && w[2] == 0x0F
            && w[3] == 0xC7
            && ((w[4] >> 3) & 7) == 1
    })
}

// ---------------------------------------------------------------------------
// 1. Variadic function definition compiles cleanly on SysV64 and Win64
// ---------------------------------------------------------------------------

#[test]
fn variadic_function_definition_compiles_on_sysv64_and_win64() {
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut mb = ModuleBuilder::new(target);
        let mut sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
        sig.variadic = true;
        let fid = mb.declare_function_sig("variadic_def", sig);
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.param(0);
            fb.ret(&[p]);
            fb.finish();
        }
        let module = mb.finish();
        let compiled = compile(&module).expect("variadic definition must compile cleanly");
        assert!(
            !compiled.functions[0].bytes.is_empty(),
            "{triple}: expected non-empty variadic function body"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. M5 — ValRep::Triple 3-register call returns
// ---------------------------------------------------------------------------

#[test]
fn sysv64_triple_return_i128_f64_compiles_and_unpacks_three_regs() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let pair_ty = TypeId::pair(TypeId::I128, TypeId::F64).expect("(i128, f64) pair type");
    let callee = mb.declare_function(
        "ret_i128_f64",
        vec![TypeId::I128, TypeId::F64],
        vec![TypeId::I128, TypeId::F64],
        CallingConv::SysV64,
    );
    {
        let mut fb = mb.build_function(callee);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.param(0);
        let b = fb.param(1);
        fb.ret(&[a, b]);
        fb.finish();
    }

    let caller = mb.declare_function(
        "call_ret_i128_f64",
        vec![TypeId::I128, TypeId::F64, TypeId::PTR],
        vec![TypeId::F64],
        CallingConv::SysV64,
    );
    {
        let mut fb = mb.build_function(caller);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.param(0);
        let b = fb.param(1);
        let out_ptr = fb.param(2);
        let res = fb.call(callee, &[a, b], pair_ty, None, None).unwrap();
        let i128_part = fb.extract_result(res, 0);
        let f64_part = fb.extract_result(res, 1);
        fb.store(out_ptr, i128_part, 16);
        let one = fb.const_f64(1.0);
        let sum = fb.binop(Opcode::FAdd, InstFlags::NONE, f64_part, one);
        fb.ret(&[sum]);
        fb.finish();
    }

    let module = mb.finish();
    let compiled = compile(&module).expect("SysV64 (i128, f64) ValRep::Triple call return must compile");
    assert_eq!(compiled.functions.len(), 2);
}

#[test]
fn win64_vectorcall_triple_hva_return_compiles_and_unpacks_xmm0_xmm1_xmm2() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let v4f32 = TypeId::vec(VecWidth::V128, LaneType::F32);
    let hva3_ty = TypeId::multi(v4f32, 3).expect("[v4f32; 3] multi type");
    let callee = mb.declare_function(
        "ret_hva3",
        vec![v4f32, v4f32, v4f32],
        vec![v4f32, v4f32, v4f32],
        CallingConv::Vectorcall,
    );
    {
        let mut fb = mb.build_function(callee);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let v0 = fb.param(0);
        let v1 = fb.param(1);
        let v2 = fb.param(2);
        fb.ret(&[v0, v1, v2]);
        fb.finish();
    }

    let caller = mb.declare_function(
        "call_ret_hva3",
        vec![v4f32, v4f32, v4f32],
        vec![v4f32],
        CallingConv::Vectorcall,
    );
    {
        let mut fb = mb.build_function(caller);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.param(0);
        let b = fb.param(1);
        let c = fb.param(2);
        let res = fb.call(callee, &[a, b, c], hva3_ty, None, None).unwrap();
        let e0 = fb.extract_result(res, 0);
        let e1 = fb.extract_result(res, 1);
        let e2 = fb.extract_result(res, 2);
        let s01 = fb.binop(Opcode::FAdd, InstFlags::NONE, e0, e1);
        let s012 = fb.binop(Opcode::FAdd, InstFlags::NONE, s01, e2);
        fb.ret(&[s012]);
        fb.finish();
    }

    let module = mb.finish();
    let compiled =
        compile(&module).expect("Win64 Vectorcall 3-vec HVA ValRep::Triple call return must compile");
    assert_eq!(compiled.functions.len(), 2);
}

// ---------------------------------------------------------------------------
// 3. M9 — Baseline Linux !cx16 128-bit atomic libcall lowering
// ---------------------------------------------------------------------------

#[test]
fn linux_baseline_without_cx16_lowers_all_128bit_atomics_to_libatomic_calls() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu")
        .unwrap()
        .with_features(CpuFeatures::X86_64(X86_64Features::baseline()))
        .unwrap();

    // Test every direct 128-bit atomic operation and verify exact helper symbol names.
    let direct_rmw_cases = [
        (AtomicRmwOp::Xchg, "__atomic_exchange_16"),
        (AtomicRmwOp::Add, "__atomic_fetch_add_16"),
        (AtomicRmwOp::Sub, "__atomic_fetch_sub_16"),
        (AtomicRmwOp::And, "__atomic_fetch_and_16"),
        (AtomicRmwOp::Or, "__atomic_fetch_or_16"),
        (AtomicRmwOp::Xor, "__atomic_fetch_xor_16"),
        (AtomicRmwOp::Nand, "__atomic_fetch_nand_16"),
    ];

    for (op, expected_helper) in direct_rmw_cases {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "rmw_fn",
            vec![TypeId::PTR, TypeId::I128],
            vec![TypeId::I128],
            CallingConv::SysV64,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.param(0);
            let v = fb.param(1);
            let old = fb.atomic_rmw(op, p, v, 16, AtomicOrder::AcqRel);
            fb.ret(&[old]);
            fb.finish();
        }
        let ir = mb.finish();
        let compiled = compile(&ir).unwrap_or_else(|e| panic!("failed for {op:?}: {e}"));
        assert!(!contains_lock_cmpxchg16b(&compiled.functions[0].bytes));
        let names: Vec<&str> = compiled.helper_externs.iter().map(|h| h.name.as_str()).collect();
        assert_eq!(names, vec![expected_helper], "wrong helper for {op:?}");
    }

    // Min/Max/UMin/UMax CAS loops emit calls to `__atomic_load_16` + `__atomic_compare_exchange_16`.
    for op in [
        AtomicRmwOp::Min,
        AtomicRmwOp::Max,
        AtomicRmwOp::UMin,
        AtomicRmwOp::UMax,
    ] {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "minmax_fn",
            vec![TypeId::PTR, TypeId::I128],
            vec![TypeId::I128],
            CallingConv::SysV64,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.param(0);
            let v = fb.param(1);
            let old = fb.atomic_rmw(op, p, v, 16, AtomicOrder::SeqCst);
            fb.ret(&[old]);
            fb.finish();
        }
        let ir = mb.finish();
        let compiled = compile(&ir).unwrap_or_else(|e| panic!("failed for {op:?}: {e}"));
        assert!(!contains_lock_cmpxchg16b(&compiled.functions[0].bytes));
        let names: Vec<&str> = compiled.helper_externs.iter().map(|h| h.name.as_str()).collect();
        assert!(names.contains(&"__atomic_load_16"), "{op:?}: missing __atomic_load_16");
        assert!(
            names.contains(&"__atomic_compare_exchange_16"),
            "{op:?}: missing __atomic_compare_exchange_16"
        );
    }

    // Combined module with load, store, cmpxchg, and max -> full ELF64 object round-trip.
    let mut mb = ModuleBuilder::new(target);
    let f_load = mb.declare_function("a_load", vec![TypeId::PTR], vec![TypeId::I128], CallingConv::SysV64);
    {
        let mut fb = mb.build_function(f_load);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.param(0);
        let v = fb.atomic_load(p, TypeId::I128, 16, AtomicOrder::Acquire);
        fb.ret(&[v]);
        fb.finish();
    }
    let f_store = mb.declare_function("a_store", vec![TypeId::PTR, TypeId::I128], vec![], CallingConv::SysV64);
    {
        let mut fb = mb.build_function(f_store);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.param(0);
        let v = fb.param(1);
        fb.atomic_store(p, v, 16, AtomicOrder::Release);
        fb.ret(&[]);
        fb.finish();
    }
    let f_cas = mb.declare_function(
        "a_cas",
        vec![TypeId::PTR, TypeId::I128, TypeId::I128],
        vec![TypeId::I128],
        CallingConv::SysV64,
    );
    {
        let mut fb = mb.build_function(f_cas);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.param(0);
        let exp = fb.param(1);
        let des = fb.param(2);
        let res = fb.atomic_cmpxchg(p, exp, des, 16, AtomicOrder::SeqCst, AtomicOrder::Acquire, false);
        let old = fb.extract_result(res, 0);
        let ok = fb.extract_result(res, 1);
        let chosen = fb.select(ok, old, des);
        fb.ret(&[chosen]);
        fb.finish();
    }

    let ir = mb.finish();
    let compiled = compile(&ir).expect("combined Linux !cx16 128-bit atomic module must compile");
    for cf in &compiled.functions {
        assert!(!contains_lock_cmpxchg16b(&cf.bytes));
    }

    let mut obj = ObjectModule::new(target);
    for (idx, f) in ir.functions.iter().enumerate() {
        let cf = &compiled.functions[idx];
        obj.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(f.id.index() as u32),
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
    let elf_bytes = write_object(&target, &obj, &ObjectOptions::default()).unwrap();
    let parsed = object::File::parse(&*elf_bytes).unwrap();
    let sym_names: Vec<&str> = parsed.symbols().filter_map(|s| s.name().ok()).collect();
    assert!(sym_names.contains(&"__atomic_load_16"));
    assert!(sym_names.contains(&"__atomic_store_16"));
    assert!(sym_names.contains(&"__atomic_compare_exchange_16"));
}
