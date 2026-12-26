use super::verify_module;
use crate::builder::ModuleBuilder;
use crate::inst::InstFlags;
use crate::types::TypeId;
use wz_target::{CallingConv, TargetSpec};

#[test]
fn vec_sdot_i16_v128_and_v256_verify_2op_and_3op() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let f128 = mb.declare_function(
        "sdot_i16_v128",
        vec![TypeId::V128_I16, TypeId::V128_I16, TypeId::V128_I32],
        vec![TypeId::V128_I32, TypeId::V128_I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f128);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.param(0);
        let b = fb.param(1);
        let acc = fb.param(2);
        let d2 = fb.vec_sdot(None, a, b);
        let d3 = fb.vec_sdot(Some(acc), a, b);
        fb.ret(&[d2, d3]);
        fb.finish();
    }

    let f256 = mb.declare_function(
        "sdot_i16_v256",
        vec![TypeId::V256_I16, TypeId::V256_I16, TypeId::V256_I32],
        vec![TypeId::V256_I32, TypeId::V256_I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f256);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.param(0);
        let b = fb.param(1);
        let acc = fb.param(2);
        let d2 = fb.vec_sdot(None, a, b);
        let d3 = fb.vec_sdot(Some(acc), a, b);
        fb.ret(&[d2, d3]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("V128/V256 I16 VecSDot (2-op and 3-op) must verify");
}

#[test]
fn vec_sdot_i16_mismatched_and_udot_i16_rejected() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();

    // 1. Mixed I8 and I16 inputs to VecSDot must be rejected.
    {
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function(
            "sdot_mixed_i8_i16",
            vec![TypeId::V128_I8, TypeId::V128_I16],
            vec![TypeId::V128_I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let b = fb.param(1);
            let d = fb.vec_sdot(None, a, b);
            fb.ret(&[d]);
            fb.finish();
        }
        let module = mb.finish();
        assert!(
            verify_module(&module).is_err(),
            "VecSDot with mismatched (V128_I8, V128_I16) inputs must be rejected"
        );
    }

    // 2. I16 inputs to VecUDot must be rejected.
    {
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function(
            "udot_i16",
            vec![TypeId::V128_I16, TypeId::V128_I16],
            vec![TypeId::V128_I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let b = fb.param(1);
            let d = fb.vec_udot(None, a, b);
            fb.ret(&[d]);
            fb.finish();
        }
        let module = mb.finish();
        assert!(
            verify_module(&module).is_err(),
            "VecUDot with V128_I16 inputs must be rejected"
        );
    }

    // 3. I32 inputs to VecSDot must be rejected.
    {
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function(
            "sdot_i32_invalid",
            vec![TypeId::V128_I32, TypeId::V128_I32],
            vec![TypeId::V128_I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let b = fb.param(1);
            let _ = InstFlags::NONE;
            let d = fb.vec_sdot(None, a, b);
            fb.ret(&[d]);
            fb.finish();
        }
        let module = mb.finish();
        assert!(
            verify_module(&module).is_err(),
            "VecSDot with V128_I32 inputs must be rejected"
        );
    }
}
