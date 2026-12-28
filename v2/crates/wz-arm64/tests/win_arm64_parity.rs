//! Integration parity tests for Milestone 10A (Full Windows ARM64 Backend):
//! 1. `lse2` feature gating for `AtomicLoad128Lse2` on Linux AArch64 and Windows ARM64.
//! 2. WinArm64 `dllimport` IAT (`__imp_*`) calls, tail calls, and address-of-global.
//! 3. WinArm64 `x18` TEB Thread-Local Storage (`_tls_index` + `[x18, #0x58]` + `SecRel*`).
//! 4. WinArm64 variadic arguments (`f64`/`f32`/`f16`/`v128` in `x0..x7`/stack vs Linux & Apple).
//! 5. WinArm64 MSVC SEH (`__CxxFrameHandler3`) outlining for `CatchPad`, `CleanupPad`,
//!    nested pads, and cross-scope SSA demotion.
//! 6. WinArm64 GCC SEH (`aarch64-pc-windows-gnullvm`) emitting `UnwindRecord::CoffGccSeh`.
//! 7. WinArm64 `global_asm!` COFF directives (`.def`/`.endef`, `.rva`, `.seh_*`) and
//!    relocation modifiers (`:lo12:`, `:secrel_hi12:`, `:secrel_lo12:`, `:imgrel:`).

use rustc_hash::FxHashMap;
use wz_arm64::abi::{ArgLoc, plan_args_for_os};
use wz_arm64::enc::{A64Inst, Gpr, SymRef, encode};
use wz_arm64::regs::{ARG_FPRS, ARG_GPRS, px};
use wz_arm64::{
    CompiledModule, DllImportMap, ModuleCtx, compile_module, compile_module_with_dllimport,
};
use wz_ir::{
    AtomicOrder, DataSection, EhClause, GlobalRef, Module, ModuleBuilder, Signature, TypeId,
    verify_module,
};
use wz_obj::{
    CoffGccUnwindBase, DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule,
    ObjectOptions, RelocKind, SymbolDecl, SymbolKind, UnwindRecord, Visibility as ObjVisibility,
    WinArm64UnwindData, write_object,
};
use wz_target::{Arm64Features, CallingConv, CpuFeatures, OptLevel, Os, TargetSpec};

fn words(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "AArch64 code must be 4-byte aligned");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn default_ctx<'a>(
    func_syms: &'a [SymRef],
    data_syms: &'a [SymRef],
    extern_data: &'a [bool],
    first_free_sym: u32,
) -> ModuleCtx<'a> {
    ModuleCtx {
        func_syms,
        data_syms,
        extern_data,
        first_free_sym,
        pic: false,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    }
}

fn compile_simple(module: &Module, extern_data: &[bool]) -> CompiledModule {
    verify_module(module).expect("test IR must verify");
    let n_funcs = module.func_index.len();
    let n_data = module.data_objects.len();
    let func_syms: Vec<SymRef> = (0..n_funcs as u32).map(SymRef).collect();
    let data_syms: Vec<SymRef> = ((n_funcs as u32)..((n_funcs + n_data) as u32))
        .map(SymRef)
        .collect();
    let ctx = default_ctx(
        &func_syms,
        &data_syms,
        extern_data,
        (n_funcs + n_data) as u32,
    );
    compile_module(module, &ctx).expect("wz-arm64 compilation must succeed")
}

// ---------------------------------------------------------------------------
// 1. `lse2` feature gating for `AtomicLoad128Lse2`
// ---------------------------------------------------------------------------

fn compile_atomic_load_128(triple: &str, lse2: bool) -> Vec<u32> {
    let mut target = TargetSpec::parse(triple).expect("valid target triple");
    target.features = CpuFeatures::AArch64(Arm64Features {
        lse2,
        ..Arm64Features::baseline()
    });
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "load128",
        vec![TypeId::PTR],
        vec![TypeId::I128],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let p = fb.param(0);
        let v = fb.atomic_load(p, TypeId::I128, 16, AtomicOrder::Acquire);
        fb.ret(&[v]);
        fb.finish();
    }
    let compiled = compile_simple(mb.module(), &[]);
    words(&compiled.functions[0].bytes)
}

fn is_ldxp(w: u32) -> bool {
    // `ldxp`/`ldaxp`: 0xC87F_0000 / 0xC87F_8000 (bits [31:21] == 0b11001000011, [20:16] == 0b11111)
    (w & 0xFFFF_0000) == 0xC87F_0000
}

fn is_ldp_x_offset_zero(w: u32) -> bool {
    // `ldp Xt1, Xt2, [Xn, #0]` (signed offset, imm7 == 0): 0xA940_0000
    (w & 0xFFFF_8000) == 0xA940_0000
}

#[test]
fn lse2_gates_atomic_load_128_on_linux_and_windows() {
    for triple in ["aarch64-unknown-linux-gnu", "aarch64-pc-windows-msvc"] {
        let with_lse2 = compile_atomic_load_128(triple, true);
        let without_lse2 = compile_atomic_load_128(triple, false);

        assert!(
            with_lse2.iter().any(|&w| is_ldp_x_offset_zero(w)),
            "{triple} (+lse2) must emit single-copy atomic LDP: {with_lse2:#x?}"
        );
        assert!(
            !with_lse2.iter().any(|&w| is_ldxp(w)),
            "{triple} (+lse2) must not emit LDXP loop: {with_lse2:#x?}"
        );

        assert!(
            without_lse2.iter().any(|&w| is_ldxp(w)),
            "{triple} (-lse2) must fall back to LDXP/STXP loop: {without_lse2:#x?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. WinArm64 `dllimport` IAT indirection (`__imp_*`)
// ---------------------------------------------------------------------------

#[test]
fn win_arm64_dllimport_iat_call_tail_call_and_global_addr() {
    let target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let imp_fn = mb.declare_extern(
        "imp_fn",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
    );
    let imp_var = mb.add_data("imp_var", 8, DataSection::Data, Vec::new());

    let f_call = mb.declare_function(
        "call_imp",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(f_call);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let x = fb.param(0);
        let r = fb.call(imp_fn, &[x], TypeId::I64, None, None).unwrap();
        let one = fb.const_int(TypeId::I64, 1);
        let sum = fb.add(r, one);
        fb.ret(&[sum]);
        fb.finish();
    }

    let f_tail = mb.declare_function(
        "tail_imp",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(f_tail);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let x = fb.param(0);
        fb.tail_call(imp_fn, &[x], None);
        fb.finish();
    }

    let f_addr = mb.declare_function("addr_imp", vec![], vec![TypeId::PTR], CallingConv::C);
    {
        let mut fb = mb.build_function(f_addr);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let p = fb.addr_of_data(imp_var);
        fb.ret(&[p]);
        fb.finish();
    }

    let module = mb.module();
    verify_module(module).expect("dllimport IR must verify");

    let n_funcs = module.func_index.len();
    let n_data = module.data_objects.len();
    let func_syms: Vec<SymRef> = (0..n_funcs as u32).map(SymRef).collect();
    let data_syms: Vec<SymRef> = ((n_funcs as u32)..((n_funcs + n_data) as u32))
        .map(SymRef)
        .collect();
    let imp_fn_sym = SymRef((n_funcs + n_data) as u32);
    let imp_var_sym = SymRef((n_funcs + n_data + 1) as u32);
    let first_free_sym = (n_funcs + n_data + 2) as u32;

    let mut func_imp_syms = FxHashMap::default();
    func_imp_syms.insert(imp_fn, imp_fn_sym);
    let mut data_imp_syms = FxHashMap::default();
    data_imp_syms.insert(imp_var, imp_var_sym);

    let extern_data = [true];
    let ctx = default_ctx(&func_syms, &data_syms, &extern_data, first_free_sym);
    let compiled = compile_module_with_dllimport(
        module,
        &ctx,
        OptLevel::Default,
        Some(DllImportMap {
            func_imp_syms: &func_imp_syms,
            data_imp_syms: &data_imp_syms,
        }),
    )
    .expect("WinArm64 dllimport compilation must succeed");

    let blr_x16 = encode(&A64Inst::Blr { rn: Gpr::IP0 });
    let br_x16 = encode(&A64Inst::Br { rn: Gpr::IP0 });

    // Direct call to dllimport function: ADRP + LDR x16 + BLR x16 against `__imp_imp_fn`.
    let cf_call = &compiled.functions[0];
    assert!(
        cf_call
            .relocs
            .iter()
            .any(|r| r.symbol.0 == imp_fn_sym.0 && r.kind == RelocKind::CoffArm64PageBaseRel21)
    );
    assert!(
        cf_call
            .relocs
            .iter()
            .any(|r| r.symbol.0 == imp_fn_sym.0 && r.kind == RelocKind::CoffArm64PageOffset12L)
    );
    assert!(
        words(&cf_call.bytes).contains(&blr_x16),
        "dllimport direct call must emit `blr x16`"
    );

    // Sibling tail call to dllimport function: ADRP + LDR x16 + BR x16 against `__imp_imp_fn`.
    let cf_tail = &compiled.functions[1];
    assert!(
        cf_tail
            .relocs
            .iter()
            .any(|r| r.symbol.0 == imp_fn_sym.0 && r.kind == RelocKind::CoffArm64PageBaseRel21)
    );
    assert!(
        cf_tail
            .relocs
            .iter()
            .any(|r| r.symbol.0 == imp_fn_sym.0 && r.kind == RelocKind::CoffArm64PageOffset12L)
    );
    assert!(
        words(&cf_tail.bytes).contains(&br_x16),
        "dllimport tail call must emit `br x16`"
    );

    // Address-of dllimport global: ADRP + LDR against `__imp_imp_var`.
    let cf_addr = &compiled.functions[2];
    assert!(
        cf_addr
            .relocs
            .iter()
            .any(|r| r.symbol.0 == imp_var_sym.0 && r.kind == RelocKind::CoffArm64PageBaseRel21)
    );
    assert!(
        cf_addr
            .relocs
            .iter()
            .any(|r| r.symbol.0 == imp_var_sym.0 && r.kind == RelocKind::CoffArm64PageOffset12L)
    );
}

// ---------------------------------------------------------------------------
// 3. WinArm64 `x18` TEB Thread-Local Storage
// ---------------------------------------------------------------------------

#[test]
fn win_arm64_x18_teb_tls_lowering() {
    let target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let tls_did = mb.add_data("tls_counter", 8, DataSection::Tls, 0u64.to_le_bytes().to_vec());
    let fid = mb.declare_function("read_tls", vec![], vec![TypeId::I64], CallingConv::C);
    {
        let mut fb = mb.build_function(fid);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let p = fb.addr_of_data(tls_did);
        let v = fb.load(p, TypeId::I64, 8);
        fb.ret(&[v]);
        fb.finish();
    }

    let compiled = compile_simple(mb.module(), &[false]);
    let cf = &compiled.functions[0];
    let tls_idx_helper = compiled
        .helper_externs
        .iter()
        .find(|h| h.name == "_tls_index")
        .expect("WinArm64 TLS must reference `_tls_index` helper extern");
    let tls_sym_id = mb.module().func_index.len() as u32;

    assert!(cf.relocs.iter().any(|r| {
        r.symbol.0 == tls_idx_helper.sym.0 && r.kind == RelocKind::CoffArm64PageBaseRel21
    }));
    assert!(cf.relocs.iter().any(|r| {
        r.symbol.0 == tls_idx_helper.sym.0 && r.kind == RelocKind::CoffArm64PageOffset12L
    }));
    assert!(
        cf.relocs
            .iter()
            .any(|r| r.symbol.0 == tls_sym_id && r.kind == RelocKind::CoffArm64SecRelHigh12A)
    );
    assert!(
        cf.relocs
            .iter()
            .any(|r| r.symbol.0 == tls_sym_id && r.kind == RelocKind::CoffArm64SecRelLow12A)
    );

    // Check `ldr xD, [x18, #0x58]` appears in machine code (Rn == 18, scaled imm12 == 0x58 / 8 == 11).
    let code_words = words(&cf.bytes);
    let has_teb_ldr = code_words
        .iter()
        .any(|&w| (w & 0xFFFF_FFE0) == 0xF940_2E40);
    assert!(
        has_teb_ldr,
        "WinArm64 TLS must load ThreadLocalStoragePointer via `ldr xD, [x18, #0x58]`: {code_words:#x?}"
    );

    // Verify `x18` is reserved on Windows ARM64.
    let win_env = wz_arm64::regs::env_for_os(Os::Windows);
    let gpr_pool = &win_env.classes[wz_regalloc::RegClass::Gpr64.index()];
    assert!(
        win_env.reserved.contains(px(18))
            && !gpr_pool.preferred_caller_saved.contains(&px(18))
            && !gpr_pool.non_preferred_callee_saved.contains(&px(18))
            && !gpr_pool.scratch.contains(&px(18)),
        "x18 (TEB) must never be allocatable on Windows ARM64"
    );
}

// ---------------------------------------------------------------------------
// 4. WinArm64 Variadic Arguments (`f64`/`f32`/`f16`/`v128` in `x0..x7` / stack)
// ---------------------------------------------------------------------------

#[test]
fn win_arm64_variadic_args_use_gprs_contrasted_with_linux_and_apple() {
    let mut va_sig = Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::C);
    va_sig.variadic = true;
    let arg_tys = [TypeId::PTR, TypeId::F64, TypeId::F32, TypeId::V128_I64];

    // Windows ARM64: ALL variadic args go into GPRs `x0..=x7` (v128 in two consecutive GPRs).
    let win_plan = plan_args_for_os(Os::Windows, &va_sig, &arg_tys, 1).unwrap();
    assert_eq!(win_plan.args[0], vec![ArgLoc::Reg(ARG_GPRS[0])]);
    assert_eq!(win_plan.args[1], vec![ArgLoc::Reg(ARG_GPRS[1])]);
    assert_eq!(win_plan.args[2], vec![ArgLoc::Reg(ARG_GPRS[2])]);
    assert_eq!(
        win_plan.args[3],
        vec![ArgLoc::Reg(ARG_GPRS[3]), ArgLoc::Reg(ARG_GPRS[4])]
    );

    // Split `v128` across `x7` and `[sp, #0]` when 7 GPRs are already consumed.
    let split_tys = [
        TypeId::PTR,
        TypeId::I64,
        TypeId::I64,
        TypeId::I64,
        TypeId::I64,
        TypeId::I64,
        TypeId::I64,
        TypeId::V128_I64,
        TypeId::F64,
    ];
    let split_plan = plan_args_for_os(Os::Windows, &va_sig, &split_tys, 1).unwrap();
    assert_eq!(
        split_plan.args[7],
        vec![ArgLoc::Reg(ARG_GPRS[7]), ArgLoc::Stack { off: 0, size: 8 }]
    );
    assert_eq!(split_plan.args[8], vec![ArgLoc::Stack { off: 8, size: 8 }]);
    assert_eq!(split_plan.stack_size, 16);

    // Linux AAPCS64: variadic FP/SIMD args stay in `v0..=v7`.
    let linux_plan = plan_args_for_os(Os::Linux, &va_sig, &arg_tys, 1).unwrap();
    assert_eq!(linux_plan.args[1], vec![ArgLoc::Reg(ARG_FPRS[0])]);
    assert_eq!(linux_plan.args[2], vec![ArgLoc::Reg(ARG_FPRS[1])]);
    assert_eq!(linux_plan.args[3], vec![ArgLoc::Reg(ARG_FPRS[2])]);

    // Apple ARM64: all variadic args go on the stack.
    let apple_plan = plan_args_for_os(Os::MacOs, &va_sig, &arg_tys, 1).unwrap();
    assert!(matches!(apple_plan.args[1][0], ArgLoc::Stack { .. }));
    assert!(matches!(apple_plan.args[2][0], ArgLoc::Stack { .. }));
    assert!(matches!(apple_plan.args[3][0], ArgLoc::Stack { .. }));

    // Full end-to-end WinArm64 codegen for variadic call passing f64, f32, f16, and split v128.
    let target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let callee = mb.declare_extern("va_sink", va_sig);
    let caller = mb.declare_function(
        "call_va_win",
        vec![TypeId::PTR, TypeId::F64, TypeId::F32, TypeId::V128_I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(caller);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let p = fb.param(0);
        let d = fb.param(1);
        let s = fb.param(2);
        let v = fb.param(3);
        let z = fb.const_int(TypeId::I64, 7);
        let h = fb.const_zero(TypeId::F16);
        let r = fb
            .call(callee, &[p, d, s, h, z, z, z, v, d], TypeId::I64, Some(1), None)
            .unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let compiled = compile_simple(mb.module(), &[]);
    let code = words(&compiled.functions[0].bytes);
    // Must contain `fmov xD, dN` (0x9E66_0000) and `fmov xD, vN.d[1]` (0x9EAE_0000).
    assert!(
        code.iter().any(|&w| (w & 0xFFFF_FC00) == 0x9E66_0000),
        "WinArm64 variadic call must bit-move f64/v128-lo via `fmov xD, dN`: {code:#x?}"
    );
    assert!(
        code.iter().any(|&w| (w & 0xFFFF_FC00) == 0x9EAE_0000),
        "WinArm64 variadic call must bit-move v128-hi via `fmov xD, vN.d[1]`: {code:#x?}"
    );
}

// ---------------------------------------------------------------------------
// 5. WinArm64 MSVC SEH (`__CxxFrameHandler3`) Outlining & Nested Demotion
// ---------------------------------------------------------------------------

#[test]
fn win_arm64_msvc_seh_outlining_nested_and_demotion() {
    let target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let try_fn = mb.declare_extern(
        "may_throw",
        Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
    );
    let drop_fn = mb.declare_extern(
        "run_drop",
        Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::C),
    );
    let catch_fn = mb.declare_extern(
        "on_catch",
        Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::C),
    );
    let td_did = mb.add_data("rust_panic_rtti", 8, DataSection::Rodata, Vec::new());

    let fid = mb.declare_function(
        "seh_parent_arm64",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        let data = fb.param(0);
        let sentinel = fb.param(1);
        let exn_slot = fb.create_slot(8, 8);
        let res_slot = fb.create_slot(8, 8);

        let bb_entry = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_cleanup = fb.create_block();
        let bb_cs = fb.create_block();
        let bb_catch_typed = fb.create_block();
        let bb_catch_inner_ok = fb.create_block();
        let bb_catch_inner_cl = fb.create_block();
        let bb_catch_all = fb.create_block();
        let bb_caught = fb.create_block();
        let bb_merge = fb.create_block();

        fb.switch_to_block(bb_entry);
        let exn_ptr = fb.addr_of_slot(exn_slot);
        let res_ptr = fb.addr_of_slot(res_slot);
        let td_ptr = fb.addr_of_data(td_did);
        let adj8 = fb.const_int(TypeId::I32, 8);
        let adj64 = fb.const_int(TypeId::I32, 64);
        let null_ptr = fb.const_zero(TypeId::PTR);
        // Cross-scope SSA value computed in parent, consumed inside CleanupPad!
        let ten = fb.const_int(TypeId::I64, 10);
        let derived = fb.add(sentinel, ten);
        fb.invoke(try_fn, &[data], TypeId::VOID, bb_ok, bb_cleanup, None, None);

        fb.switch_to_block(bb_ok);
        let zero = fb.const_int(TypeId::I64, 0);
        fb.store(res_ptr, zero, 8);
        fb.jump(bb_merge);

        // Outer cleanup chaining into CatchSwitch, reading cross-scope `derived`.
        fb.switch_to_block(bb_cleanup);
        let (_, dtor_tok) = fb.cleanup_pad(None, &[]);
        fb.call(drop_fn, &[data, derived], TypeId::VOID, None, Some(dtor_tok));
        fb.cleanup_ret(dtor_tok, Some(bb_cs));

        // CatchSwitch with typed + catch-all handlers.
        fb.switch_to_block(bb_cs);
        let (_, cs_tok) = fb.catch_switch(None, vec![bb_catch_typed, bb_catch_all], None);

        // Typed CatchPad with nested CleanupPad inside it!
        fb.switch_to_block(bb_catch_typed);
        let (_, cp1) = fb.catch_pad(cs_tok, &[td_ptr, adj8, exn_ptr]);
        let exn_val = fb.load(exn_ptr, TypeId::PTR, 8);
        fb.invoke(
            catch_fn,
            &[data, exn_val],
            TypeId::VOID,
            bb_catch_inner_ok,
            bb_catch_inner_cl,
            None,
            Some(cp1),
        );

        fb.switch_to_block(bb_catch_inner_ok);
        fb.catch_ret(cp1, bb_caught);

        fb.switch_to_block(bb_catch_inner_cl);
        let (_, inner_dtor) = fb.cleanup_pad(Some(cp1), &[]);
        fb.call(drop_fn, &[data, sentinel], TypeId::VOID, None, Some(inner_dtor));
        fb.cleanup_ret(inner_dtor, None);

        // Catch-all handler.
        fb.switch_to_block(bb_catch_all);
        let (_, cp2) = fb.catch_pad(cs_tok, &[null_ptr, adj64, null_ptr]);
        fb.call(catch_fn, &[data, null_ptr], TypeId::VOID, None, Some(cp2));
        fb.catch_ret(cp2, bb_caught);

        // Post-catch continuation reads live-in parent `sentinel`.
        fb.switch_to_block(bb_caught);
        fb.store(res_ptr, sentinel, 8);
        fb.jump(bb_merge);

        fb.switch_to_block(bb_merge);
        let out = fb.load(res_ptr, TypeId::I64, 8);
        fb.ret(&[out]);
        fb.finish();
    }

    let module = mb.module();
    let compiled = compile_simple(module, &[true]);

    // Expect 4 outlined funclets: outer ?dtor, typed ?catch, catch-all ?catch, nested ?dtor.
    assert_eq!(compiled.outlined_functions.len(), 4);
    let catch_funclets: Vec<_> = compiled
        .outlined_functions
        .iter()
        .filter(|f| f.name.starts_with("?catch$"))
        .collect();
    let dtor_funclets: Vec<_> = compiled
        .outlined_functions
        .iter()
        .filter(|f| f.name.starts_with("?dtor$"))
        .collect();
    assert_eq!(catch_funclets.len(), 2);
    assert_eq!(dtor_funclets.len(), 2);

    let cxx_fh3 = compiled
        .helper_externs
        .iter()
        .find(|h| h.name == "__CxxFrameHandler3")
        .expect("SEH parent must reference `__CxxFrameHandler3`");

    let parent = &compiled.functions[0];
    let UnwindRecord::WinArm64Unwind {
        packed_or_xdata: WinArm64UnwindData::Extended { unwind_codes, .. },
        handler: Some(h_sym),
        seh_func_info: Some(seh),
    } = &parent.unwind
    else {
        panic!(
            "expected WinArm64Unwind Extended + MsvcSehFuncInfo on parent, got {:?}",
            parent.unwind
        );
    };
    assert_eq!(h_sym.0, cxx_fh3.sym.0);
    assert!(!unwind_codes.is_empty());
    assert!(seh.disp_unwind_help < 0, "disp_unwind_help must be negative FP offset");
    assert!(!seh.unwind_map.is_empty());
    assert_eq!(seh.try_blocks.len(), 1);
    assert_eq!(seh.try_blocks[0].handlers.len(), 2);
    assert!(seh.ip_to_state.len() >= 2);

    // Typed CatchPad funclet must carry its own nested `MsvcSehFuncInfo` and CatchRet relocs to parent.
    let parent_sym_id = fid.index() as u32;
    for cf in &catch_funclets {
        assert!(
            cf.relocs
                .iter()
                .any(|r| r.symbol.0 == parent_sym_id && r.kind == RelocKind::CoffArm64PageBaseRel21),
            "catch funclet `{}` missing PageBaseRel21 CatchRet reloc to parent",
            cf.name
        );
        assert!(
            cf.relocs
                .iter()
                .any(|r| r.symbol.0 == parent_sym_id && r.kind == RelocKind::CoffArm64PageOffset12A),
            "catch funclet `{}` missing PageOffset12A CatchRet reloc to parent",
            cf.name
        );
        assert!(
            matches!(
                cf.unwind,
                UnwindRecord::WinArm64Unwind {
                    handler: Some(_),
                    seh_func_info: Some(_),
                    ..
                }
            ),
            "catch funclet `{}` must attach MsvcSehFuncInfo",
            cf.name
        );
    }

    // Verify PE/COFF object emission succeeds cleanly with `wz_obj::write_object`.
    let mut obj = ObjectModule::new(target);
    for (idx, entry) in module.func_index.iter().enumerate() {
        if let wz_ir::FuncEntry::Extern(ei) = *entry {
            obj.extern_symbols.push(SymbolDecl {
                id: ObjSymbolId(idx as u32),
                name: module.extern_funcs[ei as usize].name.clone(),
                linkage: ObjLinkage::External,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            });
        }
    }
    obj.extern_symbols.push(SymbolDecl {
        id: ObjSymbolId(module.func_index.len() as u32),
        name: "rust_panic_rtti".to_owned(),
        linkage: ObjLinkage::External,
        visibility: ObjVisibility::Default,
        kind: SymbolKind::Data,
        weak_import: false,
        verbatim_name: false,
    });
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
    obj.functions.push(DefinedFunction {
        symbol: SymbolDecl {
            id: ObjSymbolId(parent_sym_id),
            name: "seh_parent_arm64".to_owned(),
            linkage: ObjLinkage::Global,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        },
        bytes: parent.bytes.clone(),
        align: parent.align,
        relocs: parent.relocs.clone(),
        unwind: Some(parent.unwind.clone()),
        cold: false,
        address_significant: true,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    });
    for of in &compiled.outlined_functions {
        obj.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(of.sym.0),
                name: of.name.clone(),
                linkage: ObjLinkage::Local,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: of.bytes.clone(),
            align: of.align,
            relocs: of.relocs.clone(),
            unwind: Some(of.unwind.clone()),
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
    }
    let coff_bytes = write_object(&obj.target, &obj, &ObjectOptions::default())
        .expect("WinArm64 MSVC SEH COFF object emission must succeed");
    object::File::parse(coff_bytes.as_slice()).expect("emitted WinArm64 SEH COFF must parse");
}

// ---------------------------------------------------------------------------
// 6. WinArm64 GCC SEH (`aarch64-pc-windows-gnullvm`) -> `UnwindRecord::CoffGccSeh`
// ---------------------------------------------------------------------------

#[test]
fn win_arm64_gcc_seh_emits_coff_gcc_seh_with_lsda() {
    let target = TargetSpec::parse("aarch64-pc-windows-gnullvm").unwrap();
    assert!(target.uses_gcc_seh());
    assert!(!target.uses_msvc_seh());

    let mut mb = ModuleBuilder::new(target);
    let personality = mb.declare_extern(
        "__gcc_personality_seh0",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let callee = mb.declare_extern(
        "may_unwind_gnu",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
    );
    let drop_fn = mb.declare_extern(
        "cleanup_gnu",
        Signature::new(vec![], vec![], CallingConv::C),
    );
    let catch_ty = mb.add_data("gnu_catch_type", 8, DataSection::Rodata, Vec::new());

    let fid = mb.declare_function(
        "gcc_seh_arm64_fn",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        let x = fb.param(0);
        let b0 = fb.create_block();
        let b_ok = fb.create_block();
        let b_lp = fb.create_block();

        fb.switch_to_block(b0);
        let (_, inv_res) = fb.invoke(callee, &[x], TypeId::I64, b_ok, b_lp, None, None);

        fb.switch_to_block(b_ok);
        fb.ret(&[inv_res.unwrap()]);

        fb.switch_to_block(b_lp);
        let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let (_, lp_val) = fb.landingpad(
            lp_ty,
            personality,
            true,
            vec![EhClause::Catch(GlobalRef::Data(catch_ty))],
        );
        let exn_ptr = fb.extract_result(lp_val, 0);
        fb.call(drop_fn, &[], TypeId::VOID, None, None);
        fb.resume(exn_ptr);
        fb.finish();
    }

    let compiled = compile_simple(mb.module(), &[true]);
    assert!(
        compiled
            .helper_externs
            .iter()
            .any(|h| h.name == "_Unwind_Resume"),
        "WinArm64 GCC SEH must reference `_Unwind_Resume`"
    );

    let cf = &compiled.functions[0];
    let UnwindRecord::CoffGccSeh {
        base: CoffGccUnwindBase::WinArm64(WinArm64UnwindData::Extended { unwind_codes, .. }),
        handler: Some(pers_sym),
        lsda: Some(lsda),
    } = &cf.unwind
    else {
        panic!(
            "expected UnwindRecord::CoffGccSeh(WinArm64) with LSDA, got {:?}",
            cf.unwind
        );
    };
    assert_eq!(pers_sym.0, personality.index() as u32);
    assert!(!unwind_codes.is_empty());
    assert!(
        lsda.call_sites.iter().any(|cs| cs.landing_pad > 0),
        "CoffGccSeh LSDA must have at least one landing-pad call site"
    );
    assert!(!lsda.type_table.is_empty());
}

// ---------------------------------------------------------------------------
// 7. WinArm64 `global_asm!` COFF directives & relocation modifiers
// ---------------------------------------------------------------------------

#[test]
fn win_arm64_global_asm_coff_directives_and_relocs() {
    let target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    mb.add_global_asm(
        r#"
        .section .text$win_asm,"xr",discard,win_asm_stub
        .def win_asm_stub
        .scl 2
        .type 32
        .endef
        .globl win_asm_stub
        .linkonce discard
        .p2align 2
        win_asm_stub:
        .seh_proc win_asm_stub
        .seh_save_fplr_x 16
        .seh_set_fp
        .seh_stackalloc 16
        .seh_endprologue
        .seh_handler __C_specific_handler, @except
        .seh_nop
            adrp x0, ext_target
            add  x0, x0, #:lo12:ext_target
            ldr  x1, [x0, #:lo12:ext_target]
            add  x2, x2, #:secrel_hi12:tls_target, lsl #12
            add  x2, x2, #:secrel_lo12:tls_target
            ldr  x3, [x2, #:secrel_lo12:tls_target]
            ret
        .seh_endproc

        .section .rdata$rva_tbl,"dr"
        .p2align 2
        win_rva_table:
            .rva win_asm_stub
            .4byte :imgrel:ext_target
        "#,
    );

    let compiled = compile_simple(mb.module(), &[]);
    assert_eq!(compiled.global_asm_functions.len(), 1);
    let gf = &compiled.global_asm_functions[0];
    assert_eq!(gf.name, "win_asm_stub");
    assert_eq!(gf.section_override.as_deref(), Some(".text$win_asm"));

    let reloc_kinds: Vec<RelocKind> = gf.relocs.iter().map(|r| r.kind).collect();
    assert_eq!(
        reloc_kinds,
        vec![
            RelocKind::CoffArm64PageBaseRel21,
            RelocKind::CoffArm64PageOffset12A,
            RelocKind::CoffArm64PageOffset12L,
            RelocKind::CoffArm64SecRelHigh12A,
            RelocKind::CoffArm64SecRelLow12A,
            RelocKind::CoffArm64SecRelLow12L,
        ]
    );

    assert_eq!(compiled.global_asm_data.len(), 1);
    let gd = &compiled.global_asm_data[0];
    assert_eq!(gd.name, "win_rva_table");
    assert_eq!(gd.section_override.as_deref(), Some(".rdata$rva_tbl"));
    assert_eq!(gd.bytes.len(), 8);
    assert_eq!(gd.relocs.len(), 2);
    assert_eq!(gd.relocs[0].kind, RelocKind::CoffAddr32Nb);
    assert_eq!(gd.relocs[0].offset, 0);
    assert_eq!(gd.relocs[1].kind, RelocKind::CoffAddr32Nb);
    assert_eq!(gd.relocs[1].offset, 4);
}
