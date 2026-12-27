//! End-to-end tests for overlap-safe inline dynamic `Memmove` lowering in `wz-arm64`.

use wz_arm64::enc::SymRef;
use wz_arm64::{ModuleCtx, compile_module_with_opt};
use wz_ir::{ICmpPred, ModuleBuilder, TypeId};
use wz_target::{CallingConv, OptLevel, TargetSpec};

#[test]
fn dynamic_memmove_emits_inline_overlap_safe_path_with_memmove_fallback() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let func_syms = vec![SymRef(0)];
    let mk_ctx = || ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };

    // 1. Non-loop dynamic memmove at -O3 emits inline overlap-safe 0..=32 copy + memmove fallback.
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "o3_memmove",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.memmove(fb.param(0), fb.param(1), fb.param(2), 1, false);
        fb.ret(&[]);
        fb.finish();
    }
    let mut m = mb.finish();
    m.defined_func_mut(fid).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;

    let o3 = compile_module_with_opt(&m, &mk_ctx(), OptLevel::Aggressive).expect("o3");
    assert!(
        o3.functions[0].bytes.len() >= 120,
        "expected inline <=32B overlap-safe sequence at -O3, got {} bytes",
        o3.functions[0].bytes.len()
    );
    assert!(
        o3.helper_externs.iter().any(|h| h.name == "memmove"),
        "fallback must target memmove"
    );
    assert!(
        !o3.helper_externs.iter().any(|h| h.name == "memcpy"),
        "memmove must never fall back to memcpy"
    );
    assert!(
        !o3.outlined_functions
            .iter()
            .any(|o| o.name == "__wz_copy_dyn_32"),
        "memmove must never delegate to memcpy's __wz_copy_dyn_32 stub"
    );

    // 2. Non-loop dynamic memmove at -O2 stays compact (direct bl memmove).
    m.defined_func_mut(fid).unwrap().meta.opt_level = wz_ir::OptLevel::Default;
    let o2 = compile_module_with_opt(&m, &mk_ctx(), OptLevel::Default).expect("o2");
    assert!(
        o2.functions[0].bytes.len() < 80,
        "non-loop -O2 memmove should stay compact, got {} bytes",
        o2.functions[0].bytes.len()
    );

    // 3. Loop dynamic memmove at -O2 emits inline overlap-safe sequence + memmove fallback.
    let mut mb_lp = ModuleBuilder::new(target);
    let fid_lp = mb_lp.declare_function(
        "o2_loop_memmove",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb_lp.build_function(fid_lp);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let exit = fb.create_block();
        let (dst, src, n) = (fb.param(0), fb.param(1), fb.param(2));
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (phi, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
        fb.memmove(dst, src, n, 1, false);
        let ni = fb.add(i, c1);
        let cont = fb.icmp(ICmpPred::Ult, ni, n);
        fb.branch(cont, hdr, exit);
        fb.add_phi_incoming(phi, hdr, ni);
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }
    let mut m_lp = mb_lp.finish();
    m_lp.defined_func_mut(fid_lp).unwrap().meta.opt_level = wz_ir::OptLevel::Default;
    let o2_lp = compile_module_with_opt(&m_lp, &mk_ctx(), OptLevel::Default).expect("o2 loop");
    assert!(
        o2_lp.functions[0].bytes.len() >= 140,
        "loop -O2 memmove should inline overlap-safe fast path, got {} bytes",
        o2_lp.functions[0].bytes.len()
    );
    assert!(o2_lp.helper_externs.iter().any(|h| h.name == "memmove"));
    assert!(!o2_lp.helper_externs.iter().any(|h| h.name == "memcpy"));
}

#[test]
fn dynamic_memcpy_from_small_stack_slot_lowers_to_leaf_inline_copy_small() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let func_syms = vec![SymRef(0)];
    let mk_ctx = || ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };

    for slot_size in [24u32, 40u32] {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "small_slot_copy",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let slot = fb.create_slot(slot_size, 8);
            let src = fb.addr_of_slot(slot);
            fb.memcpy(fb.param(0), src, fb.param(1), 1, false);
            fb.ret(&[]);
            fb.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(fid).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;

        let out = compile_module_with_opt(&m, &mk_ctx(), OptLevel::Aggressive).expect("compile");
        assert!(
            !out.helper_externs.iter().any(|h| h.name == "memcpy"),
            "slot_size={slot_size}: leaf InlineCopySmall must not reference memcpy"
        );
        assert!(
            out.functions[0].relocs.is_empty(),
            "slot_size={slot_size}: leaf InlineCopySmall must emit zero relocations"
        );
        assert!(
            !out.outlined_functions
                .iter()
                .any(|o| o.name == "__wz_copy_dyn_32"),
            "slot_size={slot_size}: must not emit __wz_copy_dyn_32 helper"
        );
    }
}
