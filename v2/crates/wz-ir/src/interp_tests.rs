use super::{InterpConfig, InterpStatus, InterpValue, Interpreter};
use crate::builder::ModuleBuilder;
use crate::types::{LaneType, TypeId, VecWidth};
use crate::verify::verify_module;
use wz_target::{CallingConv, TargetSpec};

fn pack_i16_lanes<const N: usize>(lanes: &[i16]) -> [u8; N] {
    let mut out = [0u8; N];
    for (i, &v) in lanes.iter().enumerate() {
        out[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_i32_lanes<const N: usize>(lanes: &[i32]) -> [u8; N] {
    let mut out = [0u8; N];
    for (i, &v) in lanes.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

fn unpack_i32_lanes(val: &InterpValue, expected_width: VecWidth) -> Vec<i32> {
    let InterpValue::Vec { bytes, width, lane } = *val else {
        panic!("expected InterpValue::Vec, got {val:?}");
    };
    assert_eq!(width, expected_width);
    assert_eq!(lane, LaneType::I32);
    let n = (width.bytes() / 4) as usize;
    (0..n)
        .map(|k| {
            i32::from_le_bytes([
                bytes[4 * k],
                bytes[4 * k + 1],
                bytes[4 * k + 2],
                bytes[4 * k + 3],
            ])
        })
        .collect()
}

#[test]
fn vec_sdot_i16_v128_2op_3op_and_min_overflow_wrap() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "test_sdot_i16_v128",
        vec![],
        vec![TypeId::V128_I32, TypeId::V128_I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);

        // Lane pairs:
        //   0: (-32768, -32768) · (-32768, -32768) = (1<<30).wrapping_add(1<<30) == i32::MIN
        //   1: (32767, -32768) · (32767, 1) = 1_073_676_289 - 32768 = 1_073_643_521
        //   2: (-100, 250) · (30, -40) = -3000 - 10000 = -13000
        //   3: (0, 1234) · (999, -2) = -2468
        let a_bytes = pack_i16_lanes::<16>(&[
            i16::MIN,
            i16::MIN,
            i16::MAX,
            i16::MIN,
            -100,
            250,
            0,
            1234,
        ]);
        let b_bytes = pack_i16_lanes::<16>(&[
            i16::MIN,
            i16::MIN,
            i16::MAX,
            1,
            30,
            -40,
            999,
            -2,
        ]);
        let acc_bytes = pack_i32_lanes::<16>(&[5, -1, 13_000, i32::MIN]);
        let va = fb.const_vec(TypeId::V128_I16, &a_bytes);
        let vb = fb.const_vec(TypeId::V128_I16, &b_bytes);
        let vacc = fb.const_vec(TypeId::V128_I32, &acc_bytes);

        let d2 = fb.vec_sdot(None, va, vb);
        let d3 = fb.vec_sdot(Some(vacc), va, vb);
        fb.ret(&[d2, d3]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).expect("module must verify");

    let mut interp = Interpreter::new(&module, InterpConfig::default());
    let outcome = interp.run(fid, &[]).expect("interp must succeed");
    let InterpStatus::Returned(rets) = outcome.status else {
        panic!("expected Returned, got {:?}", outcome.status);
    };
    assert_eq!(rets.len(), 2);

    let expected_2op = vec![i32::MIN, 1_073_643_521, -13_000, -2_468];
    let expected_3op = vec![
        i32::MIN.wrapping_add(5),
        1_073_643_520,
        0,
        i32::MIN.wrapping_add(-2_468),
    ];
    assert_eq!(unpack_i32_lanes(&rets[0], VecWidth::V128), expected_2op);
    assert_eq!(unpack_i32_lanes(&rets[1], VecWidth::V128), expected_3op);
}

#[test]
fn vec_sdot_i16_v256_2op_and_3op() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "test_sdot_i16_v256",
        vec![],
        vec![TypeId::V256_I32, TypeId::V256_I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);

        let a_lanes: [i16; 16] = [
            1, 2, -3, 4, 5, -6, 7, 8, -9, -10, 11, 12, i16::MIN, i16::MIN, 300, -400,
        ];
        let b_lanes: [i16; 16] = [
            10, 20, 30, 40, -50, -60, 70, -80, 90, -100, 110, 120, i16::MIN, i16::MIN, -5, 6,
        ];
        let acc_lanes: [i32; 8] = [100, 200, 300, 400, -500, -600, 1, 10_000];
        let va = fb.const_vec(TypeId::V256_I16, &pack_i16_lanes::<32>(&a_lanes));
        let vb = fb.const_vec(TypeId::V256_I16, &pack_i16_lanes::<32>(&b_lanes));
        let vacc = fb.const_vec(TypeId::V256_I32, &pack_i32_lanes::<32>(&acc_lanes));

        let d2 = fb.vec_sdot(None, va, vb);
        let d3 = fb.vec_sdot(Some(vacc), va, vb);
        fb.ret(&[d2, d3]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).expect("module must verify");

    let mut interp = Interpreter::new(&module, InterpConfig::default());
    let outcome = interp.run(fid, &[]).expect("interp must succeed");
    let InterpStatus::Returned(rets) = outcome.status else {
        panic!("expected Returned, got {:?}", outcome.status);
    };
    assert_eq!(rets.len(), 2);

    let expected_2op = vec![
        50,       // 1*10 + 2*20
        70,       // -90 + 160
        110,      // -250 + 360
        -150,     // 490 - 640
        190,      // -810 + 1000
        2_650,    // 1210 + 1440
        i32::MIN, // (-32768)^2 + (-32768)^2 wraps to i32::MIN
        -3_900,   // -1500 - 2400
    ];
    let expected_3op = vec![
        150,
        270,
        410,
        250,
        -310,
        2_050,
        i32::MIN.wrapping_add(1),
        6_100,
    ];
    assert_eq!(unpack_i32_lanes(&rets[0], VecWidth::V256), expected_2op);
    assert_eq!(unpack_i32_lanes(&rets[1], VecWidth::V256), expected_3op);
}
