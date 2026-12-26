use wz_ir::{
    CallingConv, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, Opcode, TargetSpec,
    TypeId, verify_module,
};
use wz_target::OptLevel;

use super::*;
use crate::fuzz::diff_check_pipeline;
use crate::pipeline::{OptPipeline, OptPipelineConfig};

fn test_target() -> TargetSpec {
    TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap()
}

#[test]
fn switch_to_rodata_lut_and_dedup_across_functions() {
    let mut mb = ModuleBuilder::new(test_target());
    let build_switch_fn = |mb: &mut ModuleBuilder, name: &str| {
        let fid = mb.declare_function(name, vec![TypeId::I32], vec![TypeId::I32], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let k = fb.param(0);
            let entry = fb.create_block();
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let b3 = fb.create_block();
            let b4 = fb.create_block();
            let b5 = fb.create_block();
            let def = fb.create_block();
            let merge = fb.create_block();

            fb.switch_to_block(entry);
            fb.switch(
                k,
                def,
                vec![
                    (10, b0),
                    (11, b1),
                    (12, b2),
                    (13, b3),
                    (14, b4),
                    (15, b5),
                ],
            );

            let pairs = [
                (b0, 100u128),
                (b1, 200),
                (b2, 300),
                (b3, 400),
                (b4, 500),
                (b5, 600),
                (def, 999),
            ];
            let mut incs = Vec::new();
            for (bb, c) in pairs {
                fb.switch_to_block(bb);
                let v = fb.const_int(TypeId::I32, c);
                fb.jump(merge);
                incs.push((bb, v));
            }

            fb.switch_to_block(merge);
            let (_, res) = fb.phi(TypeId::I32, &incs);
            fb.ret(&[res]);
            fb.finish();
        }
        fid
    };

    let f1 = build_switch_fn(&mut mb, "f1");
    let _f2 = build_switch_fn(&mut mb, "f2");
    let module = mb.finish();
    verify_module(&module).unwrap();

    let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(SwitchLutPass);

    for probe in [0u128, 9, 10, 11, 12, 13, 14, 15, 16, 1000] {
        let after = diff_check_pipeline(
            &module,
            &pipe,
            f1,
            &[InterpValue::int(probe, 32)],
            InterpConfig::default(),
        )
        .unwrap();
        // Both f1 and f2 should share ONE deduplicated `.rodata` LUT object!
        assert_eq!(after.data_objects.len(), 1);
        assert_eq!(after.data_objects[0].section, DataSection::Rodata);
        assert_eq!(after.data_objects[0].linkage, Linkage::Internal);
        assert!(after.data_objects[0].name.starts_with("__wz_lut_"));

        let fn1 = after.defined_func(f1).unwrap();
        assert!(!fn1.blocks.iter().any(|b| {
            b.last_inst.is_valid() && fn1.insts[b.last_inst.index()].op == Opcode::Switch
        }));
    }
}

#[test]
fn bitset_packed_boolean_lut_emits_zero_rodata() {
    let mut mb = ModuleBuilder::new(test_target());
    let fid = mb.declare_function(
        "is_vowel",
        vec![TypeId::I8],
        vec![TypeId::I1],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let k = fb.param(0);
        let entry = fb.create_block();
        let b_a = fb.create_block();
        let b_e = fb.create_block();
        let b_i = fb.create_block();
        let b_o = fb.create_block();
        let b_u = fb.create_block();
        let def = fb.create_block();

        fb.switch_to_block(entry);
        fb.switch(
            k,
            def,
            vec![
                (b'a' as u128, b_a),
                (b'e' as u128, b_e),
                (b'i' as u128, b_i),
                (b'o' as u128, b_o),
                (b'u' as u128, b_u),
            ],
        );

        for bb in [b_a, b_e, b_i, b_o, b_u] {
            fb.switch_to_block(bb);
            let t = fb.const_int(TypeId::I1, 1);
            fb.ret(&[t]);
        }
        fb.switch_to_block(def);
        let f = fb.const_int(TypeId::I1, 0);
        fb.ret(&[f]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).unwrap();

    let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(SwitchLutPass);

    for ch in [0u8, b'a', b'b', b'e', b'i', b'o', b'u', b'z', 255] {
        let after = diff_check_pipeline(
            &module,
            &pipe,
            fid,
            &[InterpValue::int(u128::from(ch), 8)],
            InterpConfig::default(),
        )
        .unwrap();
        assert_eq!(after.data_objects.len(), 0, "bitset LUT must emit 0 .rodata");
        let fn_after = after.defined_func(fid).unwrap();
        assert!(fn_after.block_insts(BlockId::new(0)).any(|id| {
            fn_after.insts[id.index()].op == Opcode::LShr
        }));
    }
}

#[test]
fn bitset_boolean_lut_with_true_default_and_gaps() {
    let mut mb = ModuleBuilder::new(test_target());
    let fid = mb.declare_function(
        "is_not_excluded",
        vec![TypeId::I32],
        vec![TypeId::I1],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let k = fb.param(0);
        let entry = fb.create_block();
        let b0 = fb.create_block();
        let b1 = fb.create_block();
        let b2 = fb.create_block();
        let b3 = fb.create_block();
        let def = fb.create_block();

        fb.switch_to_block(entry);
        // Gaps at 11, 13, 14 should yield default `1` (true).
        fb.switch(k, def, vec![(10, b0), (12, b1), (15, b2), (16, b3)]);
        for (bb, val) in [(b0, 0u128), (b1, 0), (b2, 1), (b3, 0)] {
            fb.switch_to_block(bb);
            let c = fb.const_int(TypeId::I1, val);
            fb.ret(&[c]);
        }
        fb.switch_to_block(def);
        let t = fb.const_int(TypeId::I1, 1);
        fb.ret(&[t]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).unwrap();

    let mut cfg = OptPipelineConfig::for_level(OptLevel::MinSize, test_target());
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(SwitchLutPass);

    for probe in [0u128, 9, 10, 11, 12, 13, 14, 15, 16, 17, 1000] {
        let after = diff_check_pipeline(
            &module,
            &pipe,
            fid,
            &[InterpValue::int(probe, 32)],
            InterpConfig::default(),
        )
        .unwrap();
        assert_eq!(after.data_objects.len(), 0);
    }
}

#[test]
fn cascading_if_else_eq_chain_to_multi_phi_rodata_lut() {
    let mut mb = ModuleBuilder::new(test_target());
    let fid = mb.declare_function(
        "chain_pair",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let k = fb.param(0);
        let c0 = fb.create_block();
        let c1 = fb.create_block();
        let c2 = fb.create_block();
        let c3 = fb.create_block();
        let c4 = fb.create_block();
        let c5 = fb.create_block();
        let b0 = fb.create_block();
        let b1 = fb.create_block();
        let b2 = fb.create_block();
        let b3 = fb.create_block();
        let b4 = fb.create_block();
        let b5 = fb.create_block();
        let def = fb.create_block();
        let merge = fb.create_block();

        let chain = [
            (c0, 0u128, b0, c1),
            (c1, 1, b1, c2),
            (c2, 2, b2, c3),
            (c3, 3, b3, c4),
            (c4, 4, b4, c5),
            (c5, 5, b5, def),
        ];
        for (cb, key_c, match_b, next_b) in chain {
            fb.switch_to_block(cb);
            let kc = fb.const_int(TypeId::I32, key_c);
            let cmp = fb.icmp(ICmpPred::Eq, k, kc);
            fb.branch(cmp, match_b, next_b);
        }

        let arms = [
            (b0, 10u128, 1u128),
            (b1, 20, 2),
            (b2, 30, 3),
            (b3, 40, 4),
            (b4, 50, 5),
            (b5, 60, 6),
            (def, 100, 7),
        ];
        let mut inc_a = Vec::new();
        let mut inc_b = Vec::new();
        for (bb, va, vb) in arms {
            fb.switch_to_block(bb);
            let a = fb.const_int(TypeId::I32, va);
            let b = fb.const_int(TypeId::I8, vb);
            fb.jump(merge);
            inc_a.push((bb, a));
            inc_b.push((bb, b));
        }

        fb.switch_to_block(merge);
        let (_, pa) = fb.phi(TypeId::I32, &inc_a);
        let (_, pb) = fb.phi(TypeId::I8, &inc_b);
        let pb32 = fb.cast(Opcode::ZExt, pb, TypeId::I32);
        let sum = fb.add(pa, pb32);
        fb.ret(&[sum]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).unwrap();

    let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(SwitchLutPass);

    for probe in [0u128, 1, 2, 3, 4, 5, 6, 99] {
        let after = diff_check_pipeline(
            &module,
            &pipe,
            fid,
            &[InterpValue::int(probe, 32)],
            InterpConfig::default(),
        )
        .unwrap();
        // Two distinct `.rodata` tables (one I32, one I8).
        assert_eq!(after.data_objects.len(), 2);
    }
}

#[test]
fn trap_default_lowers_when_dense_but_not_when_gapped() {
    let build = |gapped: bool| {
        let mut mb = ModuleBuilder::new(test_target());
        let fid = mb.declare_function("f", vec![TypeId::I32], vec![TypeId::I8], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let k = fb.param(0);
            let entry = fb.create_block();
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let b3 = fb.create_block();
            let b4 = fb.create_block();
            let def = fb.create_block();

            fb.switch_to_block(entry);
            let keys = if gapped {
                vec![(0, b0), (1, b1), (3, b2), (4, b3), (5, b4)]
            } else {
                vec![(0, b0), (1, b1), (2, b2), (3, b3), (4, b4)]
            };
            fb.switch(k, def, keys);
            for (i, bb) in [b0, b1, b2, b3, b4].into_iter().enumerate() {
                fb.switch_to_block(bb);
                let v = fb.const_int(TypeId::I8, (i as u128 + 1) * 10);
                fb.ret(&[v]);
            }
            fb.switch_to_block(def);
            fb.trap(wz_ir::TrapCode::BoundsCheck);
            fb.finish();
        }
        (mb.finish(), fid)
    };

    let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(SwitchLutPass);

    // Dense + Trap default: lowers cleanly and traps identically on out-of-range.
    let (dense_mod, dense_f) = build(false);
    for probe in [0u128, 1, 2, 3, 4, 5, 99] {
        let after = diff_check_pipeline(
            &dense_mod,
            &pipe,
            dense_f,
            &[InterpValue::int(probe, 32)],
            InterpConfig::default(),
        )
        .unwrap();
        assert_eq!(after.data_objects.len(), 1);
    }

    // Gapped + Trap default: MUST NOT lower (gap key `2` must still trap!).
    let (gap_mod, gap_f) = build(true);
    for probe in [0u128, 1, 2, 3, 4, 5, 6] {
        let after = diff_check_pipeline(
            &gap_mod,
            &pipe,
            gap_f,
            &[InterpValue::int(probe, 32)],
            InterpConfig::default(),
        )
        .unwrap();
        assert_eq!(after.data_objects.len(), 0);
    }
}

#[test]
fn eq_chain_with_direct_edge_to_merge_bb_as_default() {
    let mut mb = ModuleBuilder::new(test_target());
    let fid = mb.declare_function(
        "direct_merge_default",
        vec![TypeId::I32],
        vec![TypeId::I16],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let k = fb.param(0);
        let c0 = fb.create_block();
        let c1 = fb.create_block();
        let c2 = fb.create_block();
        let c3 = fb.create_block();
        let b0 = fb.create_block();
        let b1 = fb.create_block();
        let b2 = fb.create_block();
        let b3 = fb.create_block();
        let merge = fb.create_block();

        fb.switch_to_block(c0);
        let k0 = fb.const_int(TypeId::I32, 0);
        let cmp0 = fb.icmp(ICmpPred::Eq, k, k0);
        fb.branch(cmp0, b0, c1);

        fb.switch_to_block(c1);
        let k1 = fb.const_int(TypeId::I32, 1);
        let cmp1 = fb.icmp(ICmpPred::Eq, k, k1);
        fb.branch(cmp1, b1, c2);

        fb.switch_to_block(c2);
        let k2 = fb.const_int(TypeId::I32, 2);
        let cmp2 = fb.icmp(ICmpPred::Eq, k, k2);
        fb.branch(cmp2, b2, c3);

        // Final chain block branches directly to `merge` with a chain-local default const.
        fb.switch_to_block(c3);
        let k3 = fb.const_int(TypeId::I32, 3);
        let def_v = fb.const_int(TypeId::I16, 777);
        let cmp3 = fb.icmp(ICmpPred::Eq, k, k3);
        fb.branch(cmp3, b3, merge);

        let mut incs = vec![(c3, def_v)];
        for (bb, val) in [(b0, 11u128), (b1, 22), (b2, 33), (b3, 44)] {
            fb.switch_to_block(bb);
            let v = fb.const_int(TypeId::I16, val);
            fb.jump(merge);
            incs.push((bb, v));
        }

        fb.switch_to_block(merge);
        let (_, res) = fb.phi(TypeId::I16, &incs);
        fb.ret(&[res]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).unwrap();

    let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(SwitchLutPass);

    for probe in [0u128, 1, 2, 3, 4, 999] {
        let after = diff_check_pipeline(
            &module,
            &pipe,
            fid,
            &[InterpValue::int(probe, 32)],
            InterpConfig::default(),
        )
        .unwrap();
        assert_eq!(after.data_objects.len(), 1);
    }
}

#[test]
fn switch_to_ptr_and_len_relro_lut_deduped() {
    let mut mb = ModuleBuilder::new(test_target());
    let pool = mb.add_data(
        "ERR_POOL",
        1,
        DataSection::Rodata,
        b"ok!badio!eofmaxnil".to_vec(),
    );
    let fallback_str = mb.add_data("ERR_UNK", 1, DataSection::Rodata, b"unknown".to_vec());

    let build_desc = |mb: &mut ModuleBuilder, name: &str| {
        let fid = mb.declare_function(
            name,
            vec![TypeId::I32],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let k = fb.param(0);
            let entry = fb.create_block();
            let def = fb.create_block();
            let merge = fb.create_block();
            let arms: &[(u128, u64, u128)] = &[
                (1, 0, 3),
                (2, 3, 3),
                (3, 6, 3),
                (4, 9, 3),
                (5, 12, 3),
                (6, 15, 3),
            ];
            let mut arm_bbs = Vec::new();
            let mut sw_cases = Vec::new();
            for &(key, _, _) in arms {
                let bb = fb.create_block();
                arm_bbs.push(bb);
                sw_cases.push((key, bb));
            }
            fb.switch_to_block(entry);
            fb.switch(k, def, sw_cases);

            let mut ptr_incs = Vec::new();
            let mut len_incs = Vec::new();
            for (&(_, off, len), &bb) in arms.iter().zip(&arm_bbs) {
                fb.switch_to_block(bb);
                let base = fb.addr_of_data(pool);
                let p = if off == 0 {
                    base
                } else {
                    let oc = fb.const_int(TypeId::I64, u128::from(off));
                    fb.ptr_offset(base, oc)
                };
                let l = fb.const_int(TypeId::I64, len);
                fb.jump(merge);
                ptr_incs.push((bb, p));
                len_incs.push((bb, l));
            }
            fb.switch_to_block(def);
            let fp = fb.addr_of_data(fallback_str);
            let fl = fb.const_int(TypeId::I64, 7);
            fb.jump(merge);
            ptr_incs.push((def, fp));
            len_incs.push((def, fl));

            fb.switch_to_block(merge);
            let (_, ptr_v) = fb.phi(TypeId::PTR, &ptr_incs);
            let (_, len_v) = fb.phi(TypeId::I64, &len_incs);
            let first_b = fb.load(ptr_v, TypeId::I8, 1);
            let fb64 = fb.cast(Opcode::ZExt, first_b, TypeId::I64);
            let out = fb.add(fb64, len_v);
            fb.ret(&[out]);
            fb.finish();
        }
        fid
    };

    let f1 = build_desc(&mut mb, "errno_desc_a");
    let _f2 = build_desc(&mut mb, "errno_desc_b");
    let module = mb.finish();
    verify_module(&module).unwrap();

    let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, test_target());
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(SwitchLutPass);

    for probe in [0u128, 1, 2, 3, 4, 5, 6, 7, 99] {
        let after = diff_check_pipeline(
            &module,
            &pipe,
            f1,
            &[InterpValue::int(probe, 32)],
            InterpConfig::default(),
        )
        .unwrap();
        // pool + fallback + 1 deduplicated relocation-free 32-bit offset LUT (24B, 0 relocs!)
        // + 1 deduplicated u8 len LUT (6B) = 4.
        assert_eq!(after.data_objects.len(), 4);
        let off_obj = after
            .data_objects
            .iter()
            .find(|d| {
                d.name.starts_with("__wz_lut_")
                    && !d.name.starts_with("__wz_lut_rel_")
                    && d.bytes.len() == 24
            })
            .expect("expected relocation-free 32-bit offset LUT (6 * 4B = 24B)");
        assert_eq!(off_obj.section, DataSection::Rodata);
        assert!(!off_obj.writable);
        assert!(
            off_obj.relocs.is_empty(),
            "same-base offset pool must emit zero dynamic relocations"
        );
        assert_eq!(i32::from_le_bytes(off_obj.bytes[4..8].try_into().unwrap()), 3);
        let len_obj = after
            .data_objects
            .iter()
            .find(|d| {
                d.name.starts_with("__wz_lut_")
                    && !d.name.starts_with("__wz_lut_rel_")
                    && d.bytes.len() == 6
            })
            .expect("expected compacted length LUT");
        assert_eq!(len_obj.bytes.len(), 6, "I64 lengths <= 255 must compact to 1B/entry");
    }
}

#[test]
fn switch_to_struct_field_offset_lut_is_relocation_free() {
    let mut mb = ModuleBuilder::new(test_target());
    let f = mb.declare_function(
        "field_lookup",
        vec![TypeId::PTR, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f);
        let base = fb.param(0);
        let idx = fb.param(1);
        let entry = fb.create_block();
        let def = fb.create_block();
        let merge = fb.create_block();
        let offs: &[(u128, u128)] = &[(0, 0), (1, 12), (2, 4), (3, 20), (4, 8)];
        let mut arm_bbs = Vec::new();
        let mut sw_cases = Vec::new();
        for &(k, _) in offs {
            let bb = fb.create_block();
            arm_bbs.push(bb);
            sw_cases.push((k, bb));
        }
        fb.switch_to_block(entry);
        fb.switch(idx, def, sw_cases);

        let mut incs = Vec::new();
        for (&(_, off), &bb) in offs.iter().zip(&arm_bbs) {
            fb.switch_to_block(bb);
            let p = if off == 0 {
                base
            } else {
                let c = fb.const_int(TypeId::I64, off);
                fb.ptr_offset(base, c)
            };
            fb.jump(merge);
            incs.push((bb, p));
        }
        fb.switch_to_block(def);
        fb.jump(merge);
        incs.push((def, base));

        fb.switch_to_block(merge);
        let (_, ptr_v) = fb.phi(TypeId::PTR, &incs);
        let loaded = fb.load(ptr_v, TypeId::I32, 4);
        fb.ret(&[loaded]);
        fb.finish();
    }
    let drv = mb.declare_function("drv", vec![TypeId::I32], vec![TypeId::I32], CallingConv::Rust);
    {
        let mut fb = mb.build_function(drv);
        let idx = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let s = fb.create_slot(24, 4);
        let p = fb.addr_of_slot(s);
        for i in 0..6u128 {
            let off = fb.const_int(TypeId::I64, i * 4);
            let pi = fb.ptr_offset(p, off);
            let val = fb.const_int(TypeId::I32, 100 + i * 11);
            fb.store(pi, val, 4);
        }
        let r = fb.call(f, &[p, idx], TypeId::I32, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).unwrap();
    let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, test_target());
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(SwitchLutPass);
    for probe in [0u128, 1, 2, 3, 4, 5, 99] {
        let after = diff_check_pipeline(
            &module,
            &pipe,
            drv,
            &[InterpValue::int(probe, 32)],
            InterpConfig::default(),
        )
        .unwrap();
        assert_eq!(after.data_objects.len(), 1);
        let lut = &after.data_objects[0];
        assert!(lut.relocs.is_empty(), "struct field-offset LUT must be relocation-free");
        assert_eq!(lut.bytes.len(), 20, "5 entries * 4B I32 offsets = 20B");
    }
}
