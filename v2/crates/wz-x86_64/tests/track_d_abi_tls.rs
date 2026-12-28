//! Track D (`TS-1731`) tests for `wz-x86_64`:
//! - SysV64 and Win64 C-variadic prologue & `VaStart`
//! - Full scalar `f16` signatures, arithmetic, comparisons, and FMA (both SSE2 software & F16C)
//! - Soft-float `f128` SysV64 (`xmm0`/`xmm1` -> `xmm0`) vs Win64 (indirect pointers + `sret` in `rcx`)
//! - ELF64 General-Dynamic `TLSGD` 16-byte linker-relaxable sequence & `RelocKind::TlsGdX86`

use wz_ir::{
    CallingConv, DataSection, FCmpPred, InstFlags, Linkage, ModuleBuilder, Opcode, Signature,
    TypeId,
};
use wz_obj::RelocKind;
use wz_target::{ObjectFormat, TargetSpec, X86_64Features};

use wz_x86_64::abi::{AbiKind, ArgLoc, RetLoc, plan_call_abi, plan_func_abi};
use wz_x86_64::enc::{Assembler, Gpr, SymRef};
use wz_x86_64::frame::FrameLayout;
use wz_x86_64::isel::{LoweredFunc, ModuleInfo, lower_function};
use wz_x86_64::regs::{preg_gpr, preg_xmm};
use wz_x86_64::vcode::VariadicPrologueInfo;
use wz_x86_64::{ModuleCtx, compile_module, emit};

fn compile_single_fn(
    target_str: &str,
    mb: ModuleBuilder,
    tls_dynamic: bool,
) -> (Vec<u8>, Vec<wz_obj::Relocation>, LoweredFunc) {
    let mut m = mb.finish();
    let feats = X86_64Features::baseline();
    for func in &mut m.functions {
        func.meta.target_features = wz_target::CpuFeatures::X86_64(feats);
        wz_x86_64::vec_legalize::legalize_wide_vectors(func, feats).unwrap();
    }
    let func_syms: Vec<SymRef> = (0..m.func_index.len()).map(|i| SymRef(i as u32)).collect();
    let data_base = m.func_index.len() as u32;
    let data_syms: Vec<SymRef> = (0..m.data_objects.len())
        .map(|i| SymRef(data_base + i as u32))
        .collect();
    let extern_data: Vec<bool> = m
        .data_objects
        .iter()
        .map(|d| d.linkage == Linkage::External)
        .collect();
    let first_free = data_base + m.data_objects.len() as u32;
    let mi = ModuleInfo::new(&m, func_syms, data_syms, extern_data, first_free)
        .with_pic(true)
        .with_tls_dynamic(tls_dynamic);

    let func = m.functions.first().expect("defined function");
    let lowered = lower_function(&mi, func).expect("lower_function");
    let env = match lowered.abi {
        AbiKind::Win64 => wz_x86_64::regs::win64_env(lowered.features, lowered.force_fp),
        AbiKind::SysV64 => wz_x86_64::regs::sysv64_env(lowered.features, lowered.force_fp),
    };
    let alloc = wz_regalloc::allocate(&lowered.vcode, &env).expect("regalloc");
    let frame = FrameLayout::compute(
        lowered.abi,
        &func.slots,
        &alloc.spill_slots,
        alloc.clobbered_callee_saved,
        lowered.has_calls,
        lowered.max_out_stack,
        lowered.force_fp,
        false,
    );
    let target = TargetSpec::parse(target_str).unwrap();
    let cfg = emit::EmitConfig {
        format: target.object_format(),
        pic: true,
        features: lowered.features,
        patchable_min_prefix: 0,
        chkstk_sym: Some(mi.chkstk_sym()),
        returns_wide_avx: lowered.returns_wide_avx,
        emit_debug: false,
        opt_size: false,
        external_const_pool: false,
    };
    let emitted = emit::emit_function(&lowered.vcode, &alloc, &frame, &cfg).expect("emit");
    (emitted.bytes, emitted.relocs, lowered)
}

fn compile_mod(m: &wz_ir::Module) -> wz_x86_64::CompiledModule {
    let func_syms: Vec<SymRef> = (0..m.func_index.len()).map(|i| SymRef(i as u32)).collect();
    let data_base = m.func_index.len() as u32;
    let data_syms: Vec<SymRef> = (0..m.data_objects.len())
        .map(|i| SymRef(data_base + i as u32))
        .collect();
    let extern_data: Vec<bool> = m
        .data_objects
        .iter()
        .map(|d| d.linkage == Linkage::External)
        .collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data: &extern_data,
        first_free_sym: data_base + m.data_objects.len() as u32,
        pic: true,
        emit_debug: false,
        patchable_min_prefix: 0,
        verify_regalloc: true,
    };
    compile_module(m, &ctx).expect("compile_module must succeed")
}

#[test]
fn sysv64_and_win64_va_start_prologue_and_tag() {
    // 1. SysV64 variadic function with 2 fixed GP + 1 fixed XMM params.
    let mut sig = Signature::new(
        vec![TypeId::I64, TypeId::I64, TypeId::F64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    sig.variadic = true;
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function_sig("va_sysv", sig);
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let ap_slot = fb.create_slot(24, 8);
        let ap_ptr = fb.addr_of_slot(ap_slot);
        fb.va_start(ap_ptr);
        let gp_off = fb.load(ap_ptr, TypeId::I32, 4);
        let gp_off64 = fb.cast(Opcode::ZExt, gp_off, TypeId::I64);
        fb.ret(&[gp_off64]);
    }
    let (bytes, _, lowered) = compile_single_fn("x86_64-unknown-linux-gnu", mb, false);
    assert!(
        lowered.force_fp,
        "SysV64 variadic function must establish RBP frame pointer"
    );
    assert_eq!(
        lowered.vcode.variadic,
        Some(VariadicPrologueInfo::SysV64 {
            fixed_gp: 2,
            fixed_xmm: 1,
            fixed_stack_offset: 0,
        })
    );
    // Prologue must emit `test al, al` (`84 C0`) before conditional XMM register saves.
    assert!(
        bytes.windows(2).any(|w| w == [0x84, 0xC0]),
        "expected `test al, al` (84 C0) in SysV64 variadic prologue, got {:02x?}",
        bytes
    );

    // 2. Win64 variadic function with 1 fixed GP param (`rcx`).
    let mut win_sig = Signature::new(vec![TypeId::I64], vec![TypeId::PTR], CallingConv::C);
    win_sig.variadic = true;
    let win_target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb_win = ModuleBuilder::new(win_target);
    let wfid = mb_win.declare_function_sig("va_win64", win_sig);
    {
        let mut fb = mb_win.build_function(wfid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let ap_slot = fb.create_slot(8, 8);
        let ap_ptr = fb.addr_of_slot(ap_slot);
        fb.va_start(ap_ptr);
        let loaded = fb.load(ap_ptr, TypeId::PTR, 8);
        fb.ret(&[loaded]);
    }
    let (win_bytes, _, win_lowered) = compile_single_fn("x86_64-pc-windows-msvc", mb_win, false);
    assert!(
        win_lowered.force_fp,
        "Win64 variadic function must establish RBP frame pointer"
    );
    assert_eq!(
        win_lowered.vcode.variadic,
        Some(VariadicPrologueInfo::Win64 {
            fixed_slots: 1,
            fixed_stack_offset: 32,
        })
    );
    assert!(!win_bytes.is_empty());
}

#[test]
fn scalar_f16_signature_arith_cmp_and_fma_both_sse2_and_f16c() {
    for target_str in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
        let target = TargetSpec::parse(target_str).unwrap();
        for feats in [X86_64Features::baseline(), X86_64Features::x86_64_v3()] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "f16_math",
                vec![TypeId::F16, TypeId::F16, TypeId::F16],
                vec![TypeId::F16],
                CallingConv::C,
            );
            {
                let mut fb = mb.build_function(fid);
                let entry = fb.create_block();
                fb.switch_to_block(entry);
                let a = fb.param(0);
                let b = fb.param(1);
                let c = fb.param(2);
                let sum = fb.binop(Opcode::FAdd, InstFlags::NONE, a, b);
                let fma_v = fb.fma(sum, c, a);
                let is_lt = fb.fcmp(FCmpPred::Olt, fma_v, b);
                let chosen = fb.select(is_lt, fma_v, sum);
                fb.ret(&[chosen]);
            }
            let mut m = mb.finish();
            for df in &mut m.functions {
                df.meta.target_features = wz_target::CpuFeatures::X86_64(feats);
            }
            let compiled = compile_mod(&m);
            assert_eq!(compiled.functions.len(), 1);
            assert!(!compiled.functions[0].bytes.is_empty());
        }
    }
}

#[test]
fn f128_sysv64_vs_win64_abi_and_soft_float_lowering() {
    let sig = Signature::new(
        vec![TypeId::F128, TypeId::F128],
        vec![TypeId::F128],
        CallingConv::C,
    );

    // 1. SysV64 ABI: `f128` passes in `xmm0`, `xmm1` and returns in `xmm0`.
    let linux = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let sysv_abi = plan_func_abi(&linux, &sig).unwrap();
    assert_eq!(sysv_abi.params[0].locs, vec![ArgLoc::Reg(preg_xmm(0))]);
    assert_eq!(sysv_abi.params[1].locs, vec![ArgLoc::Reg(preg_xmm(1))]);
    assert_eq!(sysv_abi.ret, RetLoc::Regs(vec![preg_xmm(0)]));

    // 2. Win64 ABI (`__addtf3(sret rcx, *a rdx, *b r8)`): indirect pointer args + `sret` in `rcx` returned in `rax`!
    let win = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let win_abi = plan_func_abi(&win, &sig).unwrap();
    assert_eq!(
        win_abi.ret,
        RetLoc::Indirect {
            sret_param_index: usize::MAX,
            sret_in_reg: preg_gpr(Gpr::Rcx),
            sret_out_reg: preg_gpr(Gpr::Rax),
        }
    );
    assert_eq!(win_abi.params[0].locs, vec![ArgLoc::Indirect(preg_gpr(Gpr::Rdx))]);
    assert_eq!(win_abi.params[1].locs, vec![ArgLoc::Indirect(preg_gpr(Gpr::R8))]);

    let win_call = plan_call_abi(
        &win,
        &sig,
        &[TypeId::F128, TypeId::F128],
        None,
        X86_64Features::baseline(),
    )
    .unwrap();
    assert_eq!(win_call.args[0].locs, vec![ArgLoc::Indirect(preg_gpr(Gpr::Rdx))]);
    assert_eq!(win_call.args[1].locs, vec![ArgLoc::Indirect(preg_gpr(Gpr::R8))]);

    // 3. Full codegen of `f128` add + neg + cmp + select on BOTH SysV64 and Win64!
    for target_str in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
        let target = TargetSpec::parse(target_str).unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "f128_ops",
            vec![TypeId::F128, TypeId::F128],
            vec![TypeId::F128],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let a = fb.param(0);
            let b = fb.param(1);
            let s = fb.binop(Opcode::FAdd, InstFlags::NONE, a, b);
            let neg = fb.unop(Opcode::FNeg, InstFlags::NONE, s);
            let gt = fb.fcmp(FCmpPred::Ogt, s, a);
            let chosen = fb.select(gt, s, neg);
            fb.ret(&[chosen]);
        }
        let m = mb.finish();
        let compiled = compile_mod(&m);
        assert_eq!(compiled.functions.len(), 1);
        assert!(!compiled.functions[0].bytes.is_empty());
        assert!(
            compiled.functions[0]
                .relocs
                .iter()
                .any(|r| matches!(r.kind, RelocKind::CallRel32 | RelocKind::CoffRel32)),
            "expected TF soft-float helper call relocations for {target_str}"
        );
    }
}

#[test]
fn elf64_tls_gd_exact_16_byte_sequence_and_relocs() {
    // 1. Direct assembler test for exact 16-byte linker-relaxable TLSGD sequence.
    let mut asm = Assembler::new();
    let tls_sym = SymRef(10);
    let get_addr_sym = SymRef(11);
    asm.tls_gd_x86(tls_sym, get_addr_sym);
    let out = asm.finish(ObjectFormat::Elf).unwrap();
    assert_eq!(
        out.bytes,
        vec![
            0x66, 0x48, 0x8D, 0x3D, 0x00, 0x00, 0x00, 0x00, // data16 lea rdi, [rip + sym@TLSGD]
            0x66, 0x66, 0x48, 0xE8, 0x00, 0x00, 0x00, 0x00, // data16 data16 rex64 call __tls_get_addr@PLT
        ]
    );
    assert_eq!(out.relocs.len(), 2);
    assert_eq!(out.relocs[0].offset, 4);
    assert_eq!(out.relocs[0].kind, RelocKind::TlsGdX86);
    assert_eq!(out.relocs[0].addend, 0);
    assert_eq!(out.relocs[1].offset, 12);
    assert_eq!(out.relocs[1].kind, RelocKind::CallRel32);
    assert_eq!(out.relocs[1].addend, 0);

    // 2. End-to-end isel + emit with `tls_dynamic = true` emits `RelocKind::TlsGdX86` + `__tls_get_addr`.
    let linux = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(linux);
    let did = mb.add_data("my_tls_var", 8, DataSection::Tls, vec![0; 8]);
    let fid = mb.declare_function("get_tls", vec![], vec![TypeId::PTR], CallingConv::C);
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let p = fb.addr_of_data(did);
        fb.ret(&[p]);
    }
    let (bytes, relocs, _) = compile_single_fn("x86_64-unknown-linux-gnu", mb, true);
    assert!(
        bytes.windows(4).any(|w| w == [0x66, 0x48, 0x8D, 0x3D]),
        "expected TLSGD `66 48 8d 3d` prefix in emitted bytes"
    );
    assert!(
        relocs.iter().any(|r| r.kind == RelocKind::TlsGdX86),
        "expected RelocKind::TlsGdX86 in emitted relocs: {relocs:?}"
    );
    assert!(
        relocs.iter().any(|r| r.kind == RelocKind::CallRel32),
        "expected __tls_get_addr RelocKind::CallRel32 in emitted relocs: {relocs:?}"
    );
}

#[test]
fn win64_invoke_returning_f128_reloads_implicit_sret_slot() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let may_throw_f128 = mb.declare_extern(
        "may_throw_f128",
        Signature::new(vec![TypeId::F128], vec![TypeId::F128], CallingConv::Win64),
    );
    let fid_direct = mb.declare_function(
        "invoke_f128_direct",
        vec![TypeId::F128],
        vec![TypeId::F128],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fid_direct);
        let bb_entry = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_cs = fb.create_block();
        let bb_catch = fb.create_block();
        let bb_exit = fb.create_block();
        let x = fb.param(0);

        fb.switch_to_block(bb_entry);
        let null_ptr = fb.const_zero(TypeId::PTR);
        let adj64 = fb.const_int(TypeId::I32, 64);
        let (_, inv_opt) =
            fb.invoke(may_throw_f128, &[x], TypeId::F128, bb_ok, bb_cs, None, None);
        let inv_res = inv_opt.expect("invoke returning f128 must yield a value");

        fb.switch_to_block(bb_ok);
        let sum = fb.binop(Opcode::FAdd, InstFlags::NONE, inv_res, x);
        fb.ret(&[sum]);

        fb.switch_to_block(bb_cs);
        let (_, cs_tok) = fb.catch_switch(None, vec![bb_catch], None);

        fb.switch_to_block(bb_catch);
        let (_, cp_tok) = fb.catch_pad(cs_tok, &[null_ptr, adj64, null_ptr]);
        fb.catch_ret(cp_tok, bb_exit);

        fb.switch_to_block(bb_exit);
        fb.ret(&[x]);
        fb.finish();
    }

    let fid_phi = mb.declare_function(
        "invoke_f128_phi_merge",
        vec![TypeId::F128],
        vec![TypeId::F128],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fid_phi);
        let bb_entry = fb.create_block();
        let bb_cs = fb.create_block();
        let bb_catch = fb.create_block();
        let bb_merge = fb.create_block();
        let x = fb.param(0);

        fb.switch_to_block(bb_entry);
        let null_ptr = fb.const_zero(TypeId::PTR);
        let adj64 = fb.const_int(TypeId::I32, 64);
        let (_, inv_opt) =
            fb.invoke(may_throw_f128, &[x], TypeId::F128, bb_merge, bb_cs, None, None);
        let inv_res = inv_opt.expect("invoke returning f128 must yield a value");

        fb.switch_to_block(bb_cs);
        let (_, cs_tok) = fb.catch_switch(None, vec![bb_catch], None);

        fb.switch_to_block(bb_catch);
        let (_, cp_tok) = fb.catch_pad(cs_tok, &[null_ptr, adj64, null_ptr]);
        let fallback = fb.const_zero(TypeId::F128);
        fb.catch_ret(cp_tok, bb_merge);

        fb.switch_to_block(bb_merge);
        let (_, merged) = fb.phi(TypeId::F128, &[(bb_entry, inv_res), (bb_catch, fallback)]);
        let doubled = fb.binop(Opcode::FAdd, InstFlags::NONE, merged, x);
        fb.ret(&[doubled]);
        fb.finish();
    }

    let m = mb.finish();
    wz_ir::verify_module(&m).expect("Win64 f128 invoke module must verify");
    let compiled = compile_mod(&m);
    assert_eq!(compiled.functions.len(), 2);

    // Check `invoke_f128_direct` actually reloads the 16-byte implicit `sret` slot from `[rsp + disp]`
    // (`movdqu xmm, [rsp + disp]` = `f3 [rex] 0f 6f modrm 24 disp` or `movups xmm, [rsp + disp]` = `[rex] 0f 10 modrm 24 disp`).
    for cf in &compiled.functions {
        assert!(!cf.bytes.is_empty());
        let has_rsp_xmm_load = cf.bytes.windows(4).any(|w| {
            matches!(w, [0x0F, 0x10, m, 0x24] | [0x0F, 0x6F, m, 0x24] | [0x0F, 0x28, m, 0x24] if (*m & 0x07) == 0x04 && (*m & 0xC0) != 0xC0)
        });
        assert!(
            has_rsp_xmm_load,
            "expected 16-byte XMM reload from `[rsp + sret_off]` after Win64 f128 invoke in {:?}, bytes={:02x?}",
            cf.func, cf.bytes
        );
    }
}

#[test]
fn f128_fptoint_sat_emits_unord_bounds_and_fix_calls_and_verifies() {
    use wz_x86_64::vcode::MKind;

    let cases: &[(Opcode, TypeId, &str, usize)] = &[
        (Opcode::FPToSISat, TypeId::I1, "__fixtfsi", 3),
        (Opcode::FPToUISat, TypeId::I1, "__fixunstfsi", 3),
        (Opcode::FPToSISat, TypeId::I8, "__fixtfsi", 3),
        (Opcode::FPToUISat, TypeId::I8, "__fixunstfsi", 3),
        (Opcode::FPToSISat, TypeId::I16, "__fixtfsi", 3),
        (Opcode::FPToUISat, TypeId::I16, "__fixunstfsi", 3),
        (Opcode::FPToSISat, TypeId::I32, "__fixtfsi", 3),
        (Opcode::FPToUISat, TypeId::I32, "__fixunstfsi", 3),
        (Opcode::FPToSISat, TypeId::I64, "__fixtfdi", 3),
        (Opcode::FPToUISat, TypeId::I64, "__fixunstfdi", 3),
        (Opcode::FPToSISat, TypeId::I128, "__fixtfti", 6),
        (Opcode::FPToUISat, TypeId::I128, "__fixunstfti", 6),
    ];

    for target_str in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
        let target = TargetSpec::parse(target_str).unwrap();
        for &(op, dst_ty, expected_fix, min_cmovs) in cases {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "f128_sat_cast",
                vec![TypeId::F128],
                vec![dst_ty],
                CallingConv::C,
            );
            {
                let mut fb = mb.build_function(fid);
                let entry = fb.create_block();
                fb.switch_to_block(entry);
                let x = fb.param(0);
                let casted = fb.cast(op, x, dst_ty);
                fb.ret(&[casted]);
                fb.finish();
            }
            let m = mb.finish();
            wz_ir::verify_module(&m).expect("f128 sat cast module must verify");
            let func_syms: Vec<SymRef> =
                (0..m.func_index.len()).map(|i| SymRef(i as u32)).collect();
            let first_free = m.func_index.len() as u32;
            let mi = ModuleInfo::new(&m, func_syms, Vec::new(), Vec::new(), first_free);
            let helper_map: std::collections::HashMap<SymRef, &str> =
                mi.helpers().iter().map(|h| (h.sym, h.name)).collect();

            let func = m.functions.first().unwrap();
            let lowered = lower_function(&mi, func).expect("lower_function");
            let env = match lowered.abi {
                AbiKind::Win64 => wz_x86_64::regs::win64_env(lowered.features, lowered.force_fp),
                AbiKind::SysV64 => wz_x86_64::regs::sysv64_env(lowered.features, lowered.force_fp),
            };
            let alloc = wz_regalloc::allocate(&lowered.vcode, &env).expect("regalloc");
            wz_regalloc::verify(&lowered.vcode, &env, &alloc).expect("regalloc verify");

            let mut called = Vec::new();
            let mut cmovs = 0usize;
            for inst in &lowered.vcode.insts {
                match inst.kind {
                    MKind::CallDirect { sym, .. } => {
                        if let Some(&name) = helper_map.get(&sym) {
                            called.push(name);
                        }
                    }
                    MKind::CmovCc { .. } => cmovs += 1,
                    _ => {}
                }
            }
            assert!(
                called.contains(&expected_fix),
                "{target_str} {op:?} -> {dst_ty}: expected call to {expected_fix}, got {called:?}"
            );
            assert!(
                called.contains(&"__letf2"),
                "{target_str} {op:?} -> {dst_ty}: expected call to __letf2, got {called:?}"
            );
            assert!(
                called.contains(&"__getf2"),
                "{target_str} {op:?} -> {dst_ty}: expected call to __getf2, got {called:?}"
            );
            assert!(
                called.contains(&"__unordtf2"),
                "{target_str} {op:?} -> {dst_ty}: expected call to __unordtf2, got {called:?}"
            );
            assert!(
                cmovs >= min_cmovs,
                "{target_str} {op:?} -> {dst_ty}: expected >= {min_cmovs} CmovCc, got {cmovs}"
            );

            // Also verify full module emission succeeds.
            let compiled = compile_mod(&m);
            assert!(!compiled.functions[0].bytes.is_empty());
        }
    }

    // Sanity check: non-saturating FPToSI does not emit __unordtf2 / bounds calls.
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "f128_nonsat_cast",
        vec![TypeId::F128],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let casted = fb.cast(Opcode::FPToSI, x, TypeId::I64);
        fb.ret(&[casted]);
        fb.finish();
    }
    let m = mb.finish();
    let func_syms: Vec<SymRef> = (0..m.func_index.len()).map(|i| SymRef(i as u32)).collect();
    let mi = ModuleInfo::new(&m, func_syms, Vec::new(), Vec::new(), m.func_index.len() as u32);
    let helper_map: std::collections::HashMap<SymRef, &str> =
        mi.helpers().iter().map(|h| (h.sym, h.name)).collect();
    let lowered = lower_function(&mi, &m.functions[0]).expect("lower_function");
    let called: Vec<&str> = lowered
        .vcode
        .insts
        .iter()
        .filter_map(|inst| match inst.kind {
            MKind::CallDirect { sym, .. } => helper_map.get(&sym).copied(),
            _ => None,
        })
        .collect();
    assert_eq!(called, vec!["__fixtfdi"]);
}
