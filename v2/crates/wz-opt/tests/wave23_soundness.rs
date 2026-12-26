//! Negative soundness regression tests for Waves 2-3 passes (`X86VecExtPass`,
//! `BufferAppendBatchPass`, and `SlpVectorizePass` stack-slot interaction).

use wz_ir::{
    CallingConv, FunctionMeta, ICmpPred, InstFlags, ModuleBuilder, Opcode, Signature, TypeId,
    verify_module,
};
use wz_opt::passes::X86VecExtPass;
use wz_opt::pipeline::FunctionAnalysisCache;
use wz_opt::{FunctionPass, OptLevel, OptPipelineConfig, PreservedAnalyses};
use wz_target::{CpuFeatures, TargetSpec, X86_64Features};

#[test]
fn x86_vec_ext_rejects_wrapping_i32_index_at_0xffff_fff0() {
    let mut target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

    // Loop with `idx: I32` starting at `0xFFFF_FFF0` and `Ult` against `0xFFFF_FFFF`:
    // scaling `idx << 2` in 32-bit wraps modulo 2^32 and `PtrOffset` sign-extends `I32`.
    // `X86VecExtPass` must strictly reject `I32` induction variables.
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function_with_meta(
        "i32_wrap_ramp",
        Signature::new(vec![TypeId::PTR, TypeId::I32], vec![], CallingConv::C),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(entry);
        let dst = fb.param(0);
        let step = fb.param(1);
        let start = fb.const_int(TypeId::I32, 0xFFFF_FFF0);
        let end = fb.const_int(TypeId::I32, 0xFFFF_FFFF);
        let one = fb.const_int(TypeId::I32, 1);
        let sh2 = fb.const_int(TypeId::I32, 2);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (i_phi, i) = fb.phi(TypeId::I32, &[(entry, start)]);
        let (v_phi, v) = fb.phi(TypeId::I32, &[(entry, start)]);
        let cond = fb.icmp(ICmpPred::Ult, i, end);
        fb.branch(cond, body, exit);

        fb.switch_to_block(body);
        let off = fb.binop(Opcode::Shl, InstFlags::NONE, i, sh2);
        let p = fb.ptr_offset(dst, off);
        fb.store(p, v, 4);
        let i_next = fb.add(i, one);
        let v_next = fb.add(v, step);
        fb.add_phi_incoming(i_phi, body, i_next);
        fb.add_phi_incoming(v_phi, body, v_next);
        fb.jump(hdr);

        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }
    let mut module = mb.finish();
    verify_module(&module).unwrap();

    let mut fc = FunctionAnalysisCache::new();
    let pres = X86VecExtPass
        .run(&mut module.functions[0], None, &cfg, &mut fc)
        .unwrap();
    assert_eq!(
        pres,
        PreservedAnalyses::ALL,
        "X86VecExtPass must NOT vectorize loops with wrapping I32 index (e.g. 0xFFFF_FFF0)"
    );
    verify_module(&module).unwrap();
}

#[test]
fn x86_vec_ext_rejects_i32_direct_ptr_offset_u16_sum() {
    let mut target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function_with_meta(
        "i32_wrap_sum_u16",
        Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::C),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(entry);
        let src = fb.param(0);
        let start = fb.const_int(TypeId::I32, 0xFFFF_FFF0);
        let end = fb.const_int(TypeId::I32, 0xFFFF_FFFF);
        let one = fb.const_int(TypeId::I32, 1);
        let sh1 = fb.const_int(TypeId::I32, 1);
        let z64 = fb.const_int(TypeId::I64, 0);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (i_phi, i) = fb.phi(TypeId::I32, &[(entry, start)]);
        let (acc_phi, acc) = fb.phi(TypeId::I64, &[(entry, z64)]);
        let cond = fb.icmp(ICmpPred::Ult, i, end);
        fb.branch(cond, body, exit);

        fb.switch_to_block(body);
        let off = fb.binop(Opcode::Shl, InstFlags::NONE, i, sh1);
        let p = fb.ptr_offset(src, off);
        let elem = fb.load(p, TypeId::I16, 2);
        let ext = fb.cast(Opcode::ZExt, elem, TypeId::I64);
        let acc_next = fb.add(acc, ext);
        let i_next = fb.add(i, one);
        fb.add_phi_incoming(i_phi, body, i_next);
        fb.add_phi_incoming(acc_phi, body, acc_next);
        fb.jump(hdr);

        fb.switch_to_block(exit);
        fb.ret(&[acc]);
        fb.finish();
    }
    let mut module = mb.finish();
    verify_module(&module).unwrap();

    let mut fc = FunctionAnalysisCache::new();
    let pres = X86VecExtPass
        .run(&mut module.functions[0], None, &cfg, &mut fc)
        .unwrap();
    assert_eq!(
        pres,
        PreservedAnalyses::ALL,
        "X86VecExtPass must NOT vectorize U16BoundedSum with wrapping I32 index"
    );
    verify_module(&module).unwrap();
}
