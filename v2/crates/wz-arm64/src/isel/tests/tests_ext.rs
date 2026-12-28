use super::*;

#[test]
fn brbit0_unwraps_trunc_i1_and_and_one_without_redundant_mask() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

    // 1. Direct `Branch(Trunc(x, i1))` skips `and wR, wS, #1`.
    let mut m1 = Module::new(target);
    let fid1 = m1.define_function(
        "br_trunc_i1",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64),
        Some(FunctionMeta::new(target.features)),
    );
    {
        let f = m1.defined_func_mut(fid1).unwrap();
        let [entry, t, e] = [f.create_block(), f.create_block(), f.create_block()];
        let x = f.params[0];
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(entry);
        let b = fb.cast(Opcode::Trunc, x, TypeId::I1);
        fb.branch(b, t, e);
        fb.switch_to_block(t);
        let c1 = fb.const_int(TypeId::I64, 10);
        fb.ret(&[c1]);
        fb.switch_to_block(e);
        let c2 = fb.const_int(TypeId::I64, 20);
        fb.ret(&[c2]);
    }
    let (_, ws1) = compile_and_lower(&m1);
    assert!(
        !ws1.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1200_0000),
        "expected no `and w, w, #1` before tbz/tbnz for Trunc(x, i1): {ws1:#x?}"
    );
    assert!(
        ws1.iter().any(|&w| (w & 0x7E00_0000) == 0x3600_0000),
        "expected tbz/tbnz bit-0 branch: {ws1:#x?}"
    );

    // 2. Direct `Branch(And(x, 1))` skips `and wR, wS, #1`.
    let mut m2 = Module::new(target);
    let fid2 = m2.define_function(
        "br_and_one",
        Signature::new(vec![TypeId::I32], vec![TypeId::I64], CallingConv::Aapcs64),
        Some(FunctionMeta::new(target.features)),
    );
    {
        let f = m2.defined_func_mut(fid2).unwrap();
        let [entry, t, e] = [f.create_block(), f.create_block(), f.create_block()];
        let x = f.params[0];
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(entry);
        let one = fb.const_int(TypeId::I32, 1);
        let masked = fb.binop(Opcode::And, InstFlags::NONE, x, one);
        let b = fb.cast(Opcode::Trunc, masked, TypeId::I1);
        fb.branch(b, t, e);
        fb.switch_to_block(t);
        let c1 = fb.const_int(TypeId::I64, 1);
        fb.ret(&[c1]);
        fb.switch_to_block(e);
        let c2 = fb.const_int(TypeId::I64, 2);
        fb.ret(&[c2]);
    }
    let (_, ws2) = compile_and_lower(&m2);
    assert!(
        !ws2.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1200_0000),
        "expected no `and w, w, #1` before tbz/tbnz for And(x, 1): {ws2:#x?}"
    );
    assert!(
        ws2.iter().any(|&w| (w & 0x7E00_0000) == 0x3600_0000),
        "expected tbz/tbnz bit-0 branch: {ws2:#x?}"
    );

    // 3. `ICmp(Eq, Trunc(x, i1), 0)` also branches directly on bit 0 of `x`.
    let mut m3 = Module::new(target);
    let fid3 = m3.define_function(
        "br_icmp_trunc_i1",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64),
        Some(FunctionMeta::new(target.features)),
    );
    {
        let f = m3.defined_func_mut(fid3).unwrap();
        let [entry, t, e] = [f.create_block(), f.create_block(), f.create_block()];
        let x = f.params[0];
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(entry);
        let b = fb.cast(Opcode::Trunc, x, TypeId::I1);
        let zero = fb.const_int(TypeId::I1, 0);
        let cmp = fb.icmp(ICmpPred::Eq, b, zero);
        fb.branch(cmp, t, e);
        fb.switch_to_block(t);
        let c1 = fb.const_int(TypeId::I64, 7);
        fb.ret(&[c1]);
        fb.switch_to_block(e);
        let c2 = fb.const_int(TypeId::I64, 9);
        fb.ret(&[c2]);
    }
    let (_, ws3) = compile_and_lower(&m3);
    assert!(
        !ws3.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1200_0000),
        "expected no `and w, w, #1` for ICmp(Eq, Trunc(x, i1), 0): {ws3:#x?}"
    );
    assert!(
        ws3.iter().any(|&w| (w & 0x7E00_0000) == 0x3600_0000),
        "expected tbz/tbnz bit-0 branch: {ws3:#x?}"
    );
}

#[test]
fn neon_shuffle_lowers_rev64_rev32_rev16_and_ext_without_tbl() {
    use crate::enc::{A64Inst, VArr, VReg as PhysVReg, VecUnOp, encode};

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let make_shuf = |name: &str, ty: TypeId, mask: &[u8]| {
        let mut m = Module::new(target);
        let fid = m.define_function(
            name,
            Signature::new(vec![ty, ty], vec![ty], CallingConv::AppleAapcs64),
            Some(FunctionMeta::new(target.features)),
        );
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (a, b) = (f.params[0], f.params[1]);
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(bb);
        let out = fb.vec_shuffle(a, b, mask);
        fb.ret(&[out]);
        m
    };

    let v0 = PhysVReg::new(0);
    let cases: &[(&str, TypeId, &[u8], u32)] = &[
        (
            "rev64_16b",
            TypeId::V128_I8,
            &[7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8],
            encode(&A64Inst::vec_un(VecUnOp::Rev64, VArr::B16, v0, v0)),
        ),
        (
            "rev32_16b",
            TypeId::V128_I8,
            &[3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12],
            encode(&A64Inst::vec_un(VecUnOp::Rev32, VArr::B16, v0, v0)),
        ),
        (
            "rev16_16b",
            TypeId::V128_I8,
            &[1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14],
            encode(&A64Inst::vec_un(VecUnOp::Rev16, VArr::B16, v0, v0)),
        ),
        (
            "rev64_8h",
            TypeId::V128_I16,
            &[3, 2, 1, 0, 7, 6, 5, 4],
            encode(&A64Inst::vec_un(VecUnOp::Rev64, VArr::H8, v0, v0)),
        ),
        (
            "rev32_8h",
            TypeId::V128_I16,
            &[1, 0, 3, 2, 5, 4, 7, 6],
            encode(&A64Inst::vec_un(VecUnOp::Rev32, VArr::H8, v0, v0)),
        ),
        (
            "rev64_4s",
            TypeId::V128_I32,
            &[1, 0, 3, 2],
            encode(&A64Inst::vec_un(VecUnOp::Rev64, VArr::S4, v0, v0)),
        ),
    ];

    for &(name, ty, mask, want_word) in cases {
        let m = make_shuf(name, ty, mask);
        let (_, ws) = compile_and_lower(&m);
        assert!(
            ws.iter().any(|&w| (w & 0xFFFF_FC00) == want_word),
            "{name}: expected {want_word:#010x} (ignoring rd/rn) in {ws:#x?}"
        );
        // Must not emit `tbl` (0x0E00_0000 / 0x4E00_0000 mask 0xBF20_8C00)
        assert!(
            !ws.iter().any(|&w| (w & 0xBF20_8C00) == 0x0E00_0000),
            "{name}: must not fall back to tbl: {ws:#x?}"
        );
    }

    // Full 128-bit reverse on V128_I32: rev64.4s + ext #8 (no tbl).
    let m_rev128 = make_shuf("rev128_4s", TypeId::V128_I32, &[3, 2, 1, 0]);
    let (_, ws_rev128) = compile_and_lower(&m_rev128);
    let rev64_4s = encode(&A64Inst::vec_un(VecUnOp::Rev64, VArr::S4, v0, v0));
    let ext_8 = encode(&A64Inst::VecExt {
        q: true,
        rd: v0,
        rn: v0,
        rm: v0,
        index: 8,
    });
    assert!(
        ws_rev128.iter().any(|&w| (w & 0xFFFF_FC00) == rev64_4s),
        "rev128_4s: expected rev64.4s: {ws_rev128:#x?}"
    );
    assert!(
        ws_rev128.iter().any(|&w| (w & 0xFFE0_FC00) == ext_8),
        "rev128_4s: expected ext.16b #8: {ws_rev128:#x?}"
    );

    // `dup` from `VecExtractLane` and `movi.4s` for splatted immediate avoid GPR bounce.
    let mut m_splat = Module::new(target);
    let fid_s = m_splat.define_function(
        "splat_extract_and_movi",
        Signature::new(vec![TypeId::V128_I32], vec![TypeId::V128_I32], CallingConv::AppleAapcs64),
        Some(FunctionMeta::new(target.features)),
    );
    {
        let f = m_splat.defined_func_mut(fid_s).unwrap();
        let bb = f.create_block();
        let v = f.params[0];
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(bb);
        let lane2 = fb.vec_extract_lane(v, 2);
        let d = fb.vec_splat(lane2, TypeId::V128_I32);
        let c100 = fb.const_int(TypeId::I32, 100);
        let k = fb.vec_splat(c100, TypeId::V128_I32);
        let sum = fb.add(d, k);
        fb.ret(&[sum]);
    }
    let (_, ws_splat) = compile_and_lower(&m_splat);
    // `dup v.4s, v.s[2]` has opcode 0x4E14_0400 (Q=1, imm5=0b10100 for S index 2).
    assert!(
        ws_splat.iter().any(|&w| (w & 0xFFFF_FC00) == 0x4E14_0400),
        "expected direct `dup v.4s, v.s[2]` without umov bounce: {ws_splat:#x?}"
    );
    // `movi v.4s, #100`
    assert!(
        ws_splat.iter().any(|&w| (w & 0xFFFF_FFE0) == encode(&A64Inst::VecMovi {
            arr: VArr::S4,
            rd: v0,
            imm8: 100,
            shift: 0,
            invert: false,
        })),
        "expected `movi v.4s, #100` without GPR bounce: {ws_splat:#x?}"
    );
}

#[test]
fn hoisted_vconsts_pin_loop_vec_splats_outside_loop() {
    use crate::enc::{VArr, encode};
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let fid = m.define_function(
        "memchr2_hoist_test",
        Signature::new(
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        ),
        Some(FunctionMeta::new(target.features)),
    );
    {
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let hdr = f.create_block();
        let exit = f.create_block();
        let (ptr, len) = (f.params[0], f.params[1]);
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (phi_i, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let p = fb.ptr_offset(ptr, i);
        let v = fb.load(p, TypeId::V128_I8, 1);
        let cq = fb.const_int(TypeId::I8, 0x22);
        let cb = fb.const_int(TypeId::I8, 0x5c);
        let vq = fb.vec_splat(cq, TypeId::V128_I8);
        let vb = fb.vec_splat(cb, TypeId::V128_I8);
        let eq1 = fb.icmp(wz_ir::ICmpPred::Eq, v, vq);
        let eq2 = fb.icmp(wz_ir::ICmpPred::Eq, v, vb);
        let any = fb.binop(Opcode::Or, wz_ir::InstFlags::NONE, eq1, eq2);
        let mm = fb.vec_movemask(any, TypeId::I16);
        let c16 = fb.const_int(TypeId::I64, 16);
        let c0_16 = fb.const_int(TypeId::I16, 0);
        let ni = fb.binop(Opcode::Add, wz_ir::InstFlags::NONE, i, c16);
        let mz = fb.icmp(wz_ir::ICmpPred::Ne, mm, c0_16);
        let oob = fb.icmp(wz_ir::ICmpPred::Uge, ni, len);
        let done = fb.binop(Opcode::Or, wz_ir::InstFlags::NONE, mz, oob);
        fb.branch(done, exit, hdr);
        fb.add_phi_incoming(phi_i, hdr, ni);

        fb.switch_to_block(exit);
        fb.ret(&[ni]);
    }
    let ctx = ModuleCtx {
        func_syms: &[SymRef(0)],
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
    let mi = ModuleInfo::new(&m, &ctx);
    let lowered = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default)
        .expect("lower memchr2_hoist_test");
    let entry_blk = &lowered.vcode.blocks[0];
    let hdr_blk = &lowered.vcode.blocks[1];
    let count_vconst = |blk: &crate::vcode::VBlock, byte: u8| {
        lowered.vcode.insts[blk.start as usize..blk.end as usize]
            .iter()
            .filter(|vi| {
                matches!(vi.kind, MKind::VConst { idx } if lowered.vcode.vconsts[idx as usize] == [byte; 16])
            })
            .count()
    };
    assert_eq!(count_vconst(entry_blk, 0x22), 1, "0x22 must be hoisted into entry");
    assert_eq!(count_vconst(entry_blk, 0x5c), 1, "0x5c must be hoisted into entry");
    assert_eq!(count_vconst(hdr_blk, 0x22), 0, "0x22 must not remain inside loop");
    assert_eq!(count_vconst(hdr_blk, 0x5c), 0, "0x5c must not remain inside loop");
    let compiled = crate::compile_module_with_opt(&m, &ctx, OptLevel::Default)
        .expect("compile memchr2_hoist_test");
    let ws: Vec<u32> = compiled.functions[0]
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let movi_22 = encode(&A64Inst::VecMovi {
        arr: VArr::B16,
        rd: crate::enc::VReg::new(0),
        imm8: 0x22,
        shift: 0,
        invert: false,
    });
    let movi_5c = encode(&A64Inst::VecMovi {
        arr: VArr::B16,
        rd: crate::enc::VReg::new(0),
        imm8: 0x5c,
        shift: 0,
        invert: false,
    });
    assert_eq!(
        ws.iter().filter(|&&w| (w & 0xFFFF_FFE0) == movi_22).count(),
        1,
        "movi.16b #0x22 must appear exactly once (not duplicated or rematted): {ws:#x?}"
    );
    assert_eq!(
        ws.iter().filter(|&&w| (w & 0xFFFF_FFE0) == movi_5c).count(),
        1,
        "movi.16b #0x5c must appear exactly once (not duplicated or rematted): {ws:#x?}"
    );
}

#[test]
fn hoisted_vconsts_hoist_call_free_inner_loop_inside_call_outer_loop() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let ext_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64);
    let ext_fn = m.declare_extern_func("parse_unicode_escape_stub", ext_sig.clone());
    let fid = m.define_function(
        "nested_vec_loop_with_outer_call",
        Signature::new(
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        ),
        Some(FunctionMeta::new(target.features)),
    );
    {
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let outer_hdr = f.create_block();
        let inner_pre = f.create_block();
        let inner_hdr = f.create_block();
        let inner_call_if = f.create_block();
        let outer_call = f.create_block();
        let exit = f.create_block();
        let (ptr, len) = (f.params[0], f.params[1]);
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c16 = fb.const_int(TypeId::I64, 16);
        let c0_16 = fb.const_int(TypeId::I16, 0);
        fb.jump(outer_hdr);

        fb.switch_to_block(outer_hdr);
        let (phi_o, oi) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let go_inner = fb.icmp(wz_ir::ICmpPred::Ult, oi, len);
        fb.branch(go_inner, inner_pre, exit);

        fb.switch_to_block(inner_pre);
        fb.jump(inner_hdr);

        // Call-free inner loop using 0x22 and 0x5c vector splats.
        fb.switch_to_block(inner_hdr);
        let (phi_i, i) = fb.phi(TypeId::I64, &[(inner_pre, oi)]);
        let p = fb.ptr_offset(ptr, i);
        let v = fb.load(p, TypeId::V128_I8, 1);
        let cq = fb.const_int(TypeId::I8, 0x22);
        let cb = fb.const_int(TypeId::I8, 0x5c);
        let vq = fb.vec_splat(cq, TypeId::V128_I8);
        let vb = fb.vec_splat(cb, TypeId::V128_I8);
        let eq1 = fb.icmp(wz_ir::ICmpPred::Eq, v, vq);
        let eq2 = fb.icmp(wz_ir::ICmpPred::Eq, v, vb);
        let any = fb.binop(Opcode::Or, wz_ir::InstFlags::NONE, eq1, eq2);
        let mm = fb.vec_movemask(any, TypeId::I16);
        let ni = fb.binop(Opcode::Add, wz_ir::InstFlags::NONE, i, c16);
        let mz = fb.icmp(wz_ir::ICmpPred::Ne, mm, c0_16);
        let oob = fb.icmp(wz_ir::ICmpPred::Uge, ni, len);
        let done_inner = fb.binop(Opcode::Or, wz_ir::InstFlags::NONE, mz, oob);
        fb.branch(done_inner, outer_call, inner_call_if);

        fb.switch_to_block(inner_call_if);
        fb.add_phi_incoming(phi_i, inner_call_if, ni);
        fb.jump(inner_hdr);

        // Outer-loop call (must NOT block hoisting out of the call-free inner loop!).
        fb.switch_to_block(outer_call);
        let esc_val = fb.call(ext_fn, &[ni], TypeId::I64, None, None).unwrap();
        fb.add_phi_incoming(phi_o, outer_call, esc_val);
        fb.jump(outer_hdr);

        fb.switch_to_block(exit);
        fb.ret(&[oi]);
    }
    let ctx = ModuleCtx {
        func_syms: &[SymRef(0), SymRef(1)],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 2,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let mi = ModuleInfo::new(&m, &ctx);
    let lowered = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default)
        .expect("lower nested_vec_loop_with_outer_call");
    let inner_hdr_m = lowered
        .vcode
        .blocks
        .iter()
        .position(|blk| {
            lowered.vcode.insts[blk.start as usize..blk.end as usize]
                .iter()
                .any(|vi| {
                    matches!(
                        vi.kind,
                        MKind::Real(A64Inst::VecBinary {
                            op: crate::enc::VecBinOp::Cmeq,
                            ..
                        })
                    )
                })
        })
        .expect("inner_hdr block");
    let inner_hdr_vconsts = lowered.vcode.insts[lowered.vcode.blocks[inner_hdr_m].start as usize
        ..lowered.vcode.blocks[inner_hdr_m].end as usize]
        .iter()
        .filter(|vi| {
            matches!(vi.kind, MKind::VConst { idx } if {
                let b = lowered.vcode.vconsts[idx as usize];
                b == [0x22; 16] || b == [0x5c; 16]
            })
        })
        .count();
    assert_eq!(
        inner_hdr_vconsts, 0,
        "0x22/0x5c must be hoisted out of the call-free inner loop despite the outer call"
    );
    let total_vconsts = lowered
        .vcode
        .insts
        .iter()
        .filter(|vi| {
            matches!(vi.kind, MKind::VConst { idx } if {
                let b = lowered.vcode.vconsts[idx as usize];
                b == [0x22; 16] || b == [0x5c; 16]
            })
        })
        .count();
    assert_eq!(total_vconsts, 2, "expected exactly 1 hoisted VConst each for 0x22 and 0x5c");

    // Negative guard: when a call sits INSIDE the inner loop itself (on a backedge path),
    // neither 0x22 nor 0x5c may be hoisted above the call (kept out of hoisted_vconsts_plan).
    let mut m_bad = Module::new(target);
    let ext_bad = m_bad.declare_extern_func("inner_call_stub", ext_sig);
    let fid_bad = m_bad.define_function(
        "inner_loop_with_call_backedge",
        Signature::new(
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        ),
        Some(FunctionMeta::new(target.features)),
    );
    {
        let f = m_bad.defined_func_mut(fid_bad).unwrap();
        let entry = f.create_block();
        let hdr = f.create_block();
        let call_arm = f.create_block();
        let exit = f.create_block();
        let (ptr, len) = (f.params[0], f.params[1]);
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c16 = fb.const_int(TypeId::I64, 16);
        let c0_16 = fb.const_int(TypeId::I16, 0);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (phi_i, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let p = fb.ptr_offset(ptr, i);
        let v = fb.load(p, TypeId::V128_I8, 1);
        let cq = fb.const_int(TypeId::I8, 0x22);
        let vq = fb.vec_splat(cq, TypeId::V128_I8);
        let eq1 = fb.icmp(wz_ir::ICmpPred::Eq, v, vq);
        let mm = fb.vec_movemask(eq1, TypeId::I16);
        let ni = fb.binop(Opcode::Add, wz_ir::InstFlags::NONE, i, c16);
        let mz = fb.icmp(wz_ir::ICmpPred::Ne, mm, c0_16);
        fb.branch(mz, call_arm, exit);
        fb.switch_to_block(call_arm);
        let rv = fb.call(ext_bad, &[ni], TypeId::I64, None, None).unwrap();
        fb.add_phi_incoming(phi_i, call_arm, rv);
        fb.jump(hdr);
        fb.switch_to_block(exit);
        fb.ret(&[ni]);
        let _ = len;
    }
    let mi_bad = ModuleInfo::new(&m_bad, &ctx);
    let l_bad = lower_function_with_opt(&mi_bad, &m_bad.functions[0], OptLevel::Default)
        .expect("lower inner_loop_with_call_backedge");
    let entry_bad = &l_bad.vcode.blocks[0];
    let hoisted_bad = l_bad.vcode.insts[entry_bad.start as usize..entry_bad.end as usize]
        .iter()
        .filter(|vi| {
            matches!(vi.kind, MKind::VConst { idx } if l_bad.vcode.vconsts[idx as usize] == [0x22; 16])
        })
        .count();
    assert_eq!(hoisted_bad, 0, "call on inner backedge must block VConst hoisting");
}

#[test]
fn hoisted_vconsts_allows_pure_inline_asm_and_blocks_impure_or_fixed_vec_asm() {
    use wz_ir::{AsmData, AsmOperandKind, AsmOptions};

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let build_loop =
        |template: &str, c_out: &str, c_in1: &str, c_in2: &str, clobbers: Vec<String>, options: AsmOptions| {
            let mut m = Module::new(target);
            let fid = m.define_function(
                "vec_asm_loop",
                Signature::new(
                    vec![TypeId::PTR, TypeId::I64],
                    vec![TypeId::I64],
                    CallingConv::Aapcs64,
                ),
                Some(FunctionMeta::new(target.features)),
            );
            {
                let f = m.defined_func_mut(fid).unwrap();
                let entry = f.create_block();
                let hdr = f.create_block();
                let exit = f.create_block();
                let (ptr, len) = (f.params[0], f.params[1]);
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(entry);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c16 = fb.const_int(TypeId::I64, 16);
                let c0_16 = fb.const_int(TypeId::I16, 0);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (phi_i, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
                let p = fb.ptr_offset(ptr, i);
                let v = fb.load(p, TypeId::V128_I8, 1);
                let cq = fb.const_int(TypeId::I8, 0x22);
                let vq = fb.vec_splat(cq, TypeId::V128_I8);
                let eq = fb.icmp(wz_ir::ICmpPred::Eq, v, vq);
                let reduced = fb
                    .inline_asm(
                        AsmData {
                            template: template.to_string(),
                            operands: vec![
                                AsmOperandKind::LateOut {
                                    constraint: c_out.to_string(),
                                    ty: TypeId::V128_I8,
                                },
                                AsmOperandKind::In {
                                    constraint: c_in1.to_string(),
                                    value: eq,
                                },
                                AsmOperandKind::In {
                                    constraint: c_in2.to_string(),
                                    value: v,
                                },
                            ],
                            clobbers,
                            options,
                        },
                        TypeId::V128_I8,
                    )
                    .expect("inline_asm output");
                let mm = fb.vec_movemask(reduced, TypeId::I16);
                let ni = fb.binop(Opcode::Add, InstFlags::NONE, i, c16);
                let done = fb.icmp(wz_ir::ICmpPred::Ne, mm, c0_16);
                let oob = fb.icmp(wz_ir::ICmpPred::Uge, ni, len);
                let stop = fb.binop(Opcode::Or, InstFlags::NONE, done, oob);
                fb.add_phi_incoming(phi_i, hdr, ni);
                fb.branch(stop, exit, hdr);

                fb.switch_to_block(exit);
                fb.ret(&[ni]);
            }
            let ctx = ModuleCtx {
                func_syms: &[SymRef(0)],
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
            let mi = ModuleInfo::new(&m, &ctx);
            lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default)
                .expect("lower vec_asm_loop")
        };
    let has_hoisted_vconst = |lowered: &Lowered, byte: u8| -> bool {
        let want = [byte; 16];
        lowered.vcode.blocks.iter().any(|blk| {
            blk.loop_depth == 0
                && lowered.vcode.insts[blk.start as usize..blk.end as usize]
                    .iter()
                    .any(|vi| {
                        matches!(vi.kind, MKind::VConst { idx } if lowered.vcode.vconsts[idx as usize] == want)
                    })
        })
    };
    let pure_opts = AsmOptions {
        pure_asm: true,
        nomem: true,
        nostack: true,
        ..AsmOptions::default()
    };

    // Pure `umaxp.16b` with `vreg` operands and empty clobbers MUST allow hoisting `0x22`.
    let ok = build_loop(
        "umaxp {0:v}.16b, {1:v}.16b, {2:v}.16b",
        "vreg",
        "vreg",
        "vreg",
        Vec::new(),
        pure_opts,
    );
    assert!(
        has_hoisted_vconst(&ok, 0x22),
        "pure nomem nostack vreg InlineAsm must not block VConst hoisting"
    );

    // Explicit vector clobber MUST block hoisting.
    let clob = build_loop(
        "umaxp {0:v}.16b, {1:v}.16b, {2:v}.16b",
        "vreg",
        "vreg",
        "vreg",
        vec!["v0".to_string()],
        pure_opts,
    );
    assert!(
        !has_hoisted_vconst(&clob, 0x22),
        "InlineAsm with explicit vector clobber must block VConst hoisting"
    );

    // Fixed physical vector register constraints MUST block hoisting.
    let fixed = build_loop(
        "umaxp {0:v}.16b, {1:v}.16b, {2:v}.16b",
        "v0",
        "v1",
        "v2",
        Vec::new(),
        pure_opts,
    );
    assert!(
        !has_hoisted_vconst(&fixed, 0x22),
        "InlineAsm with fixed physical vector register must block VConst hoisting"
    );
}

#[test]
fn hoisted_imms_per_loop_swar_masks_hoist_in_call_free_loop_only() {
    const MASK_20: u64 = 0x2020_2020_2020_2020;
    const MASK_01: u64 = 0x0101_0101_0101_0101;
    const MASK_5C: u64 = 0x5c5c_5c5c_5c5c_5c5c;
    const MASK_7F: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let ext_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64);
    let ext_fn = m.declare_extern_func("escape_helper", ext_sig);
    let fid = m.define_function(
        "per_loop_swar_hoist",
        Signature::new(
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        ),
        Some(FunctionMeta::new(target.features)),
    );
    {
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let call_pre = f.create_block();
        let call_hdr = f.create_block();
        let swar_pre = f.create_block();
        let swar_hdr = f.create_block();
        let exit = f.create_block();
        let (flag, n, x) = (f.params[0], f.params[1], f.params[2]);
        let mut fb = FunctionBuilder::new(f);

        fb.switch_to_block(entry);
        let z = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let is_call = fb.icmp(ICmpPred::Eq, flag, z);
        fb.branch(is_call, call_pre, swar_pre);

        fb.switch_to_block(call_pre);
        fb.jump(call_hdr);

        // Sibling loop WITH a call: must NOT block SWAR hoisting in `swar_hdr`, and must
        // NOT hoist its own `cost == 1` mask `MASK_7F`.
        fb.switch_to_block(call_hdr);
        let (p_ci, ci) = fb.phi(TypeId::I64, &[(call_pre, n)]);
        let (p_ca, ca) = fb.phi(TypeId::I64, &[(call_pre, x)]);
        let m7f = fb.const_int(TypeId::I64, u128::from(MASK_7F));
        let s_c = fb.sub(ca, m7f);
        let called = fb.call(ext_fn, &[s_c], TypeId::I64, None, None).unwrap();
        let ci_n = fb.sub(ci, c1);
        let ca_again = fb.icmp(ICmpPred::Ne, ci_n, z);
        fb.add_phi_incoming(p_ci, call_hdr, ci_n);
        fb.add_phi_incoming(p_ca, call_hdr, called);
        fb.branch(ca_again, call_hdr, exit);

        fb.switch_to_block(swar_pre);
        fb.jump(swar_hdr);

        // Call-free SWAR loop using `MASK_20`, `MASK_01`, `MASK_5C` (all MUST hoist to `swar_pre`).
        fb.switch_to_block(swar_hdr);
        let (p_si, si) = fb.phi(TypeId::I64, &[(swar_pre, n)]);
        let (p_sa, sa) = fb.phi(TypeId::I64, &[(swar_pre, x)]);
        let m20 = fb.const_int(TypeId::I64, u128::from(MASK_20));
        let m01 = fb.const_int(TypeId::I64, u128::from(MASK_01));
        let m5c = fb.const_int(TypeId::I64, u128::from(MASK_5C));
        let t1 = fb.sub(sa, m20);
        let t2 = fb.add(t1, m01);
        let t3 = fb.binop(Opcode::Xor, InstFlags::NONE, t2, m5c);
        let si_n = fb.sub(si, c1);
        let sw_again = fb.icmp(ICmpPred::Ne, si_n, z);
        fb.add_phi_incoming(p_si, swar_hdr, si_n);
        fb.add_phi_incoming(p_sa, swar_hdr, t3);
        fb.branch(sw_again, swar_hdr, exit);

        fb.switch_to_block(exit);
        let (_, ret_v) = fb.phi(TypeId::I64, &[(call_hdr, called), (swar_hdr, t3)]);
        fb.ret(&[ret_v]);
    }
    let ctx = ModuleCtx {
        func_syms: &[SymRef(0), SymRef(1)],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 2,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let mi = ModuleInfo::new(&m, &ctx);
    let lowered = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default)
        .expect("lower per_loop_swar_hoist");
    let block_consts = |blk: &crate::vcode::VBlock| -> Vec<u64> {
        lowered.vcode.insts[blk.start as usize..blk.end as usize]
            .iter()
            .filter_map(|vi| match vi.kind {
                MKind::Const { bits } => Some(bits),
                _ => None,
            })
            .collect()
    };
    let swar_hdr_consts: Vec<u64> = lowered
        .vcode
        .blocks
        .iter()
        .filter(|blk| {
            blk.loop_depth > 0
                && !lowered.vcode.insts[blk.start as usize..blk.end as usize]
                    .iter()
                    .any(|vi| matches!(vi.kind, MKind::Call { .. }))
        })
        .flat_map(block_consts)
        .collect();
    for mask in [MASK_20, MASK_01, MASK_5C] {
        assert!(
            !swar_hdr_consts.contains(&mask),
            "SWAR mask {mask:#x} must hoist out of call-free loop: {swar_hdr_consts:?}"
        );
    }
    let pre_consts: Vec<u64> = lowered
        .vcode
        .blocks
        .iter()
        .filter(|blk| blk.loop_depth == 0)
        .flat_map(block_consts)
        .collect();
    assert!(
        !pre_consts.contains(&MASK_7F),
        "cost-1 MASK_7F in call-containing loop must NOT hoist: {pre_consts:?}"
    );
}

#[test]
fn hoisted_vconsts_sibling_loops_and_intrablock_dedup() {
    use wz_ir::{AsmData, AsmOperandKind, AsmOptions};

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let ext_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64);
    let ext_fn = m.declare_extern_func("escape_vec_stub", ext_sig);
    let fid = m.define_function(
        "sibling_vec_loops_hoist",
        Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        ),
        Some(FunctionMeta::new(target.features)),
    );
    {
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let call_pre = f.create_block();
        let call_hdr = f.create_block();
        let fast_pre = f.create_block();
        let fast_hdr = f.create_block();
        let exit = f.create_block();
        let (ptr, len, flag) = (f.params[0], f.params[1], f.params[2]);
        let mut fb = FunctionBuilder::new(f);

        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c16 = fb.const_int(TypeId::I64, 16);
        let c32 = fb.const_int(TypeId::I64, 32);
        let c0_16 = fb.const_int(TypeId::I16, 0);
        let go_call = fb.icmp(ICmpPred::Eq, flag, c0);
        fb.branch(go_call, call_pre, fast_pre);

        // Sibling loop 1: WITH a call (must NOT hoist 0x22 or 0x5c into `call_pre`).
        fb.switch_to_block(call_pre);
        fb.jump(call_hdr);
        fb.switch_to_block(call_hdr);
        let (p_ci, ci) = fb.phi(TypeId::I64, &[(call_pre, c0)]);
        let cp = fb.ptr_offset(ptr, ci);
        let cv = fb.load(cp, TypeId::V128_I8, 1);
        let cq1 = fb.const_int(TypeId::I8, 0x22);
        let cvq1 = fb.vec_splat(cq1, TypeId::V128_I8);
        let ceq1 = fb.icmp(ICmpPred::Eq, cv, cvq1);
        let cmm1 = fb.vec_movemask(ceq1, TypeId::I16);
        let cmm64 = fb.cast(Opcode::ZExt, cmm1, TypeId::I64);
        let crv = fb.call(ext_fn, &[cmm64], TypeId::I64, None, None).unwrap();
        let cni = fb.add(ci, c16);
        let cdone = fb.icmp(ICmpPred::Uge, cni, len);
        fb.add_phi_incoming(p_ci, call_hdr, cni);
        fb.branch(cdone, exit, call_hdr);

        // Sibling loop 2: call-free 32B scan using 0x22 twice and 0x5c twice (BOTH must hoist
        // into `fast_pre` and leave 0 VConst instructions inside `fast_hdr`).
        fb.switch_to_block(fast_pre);
        fb.jump(fast_hdr);
        fb.switch_to_block(fast_hdr);
        let (p_fi, fi) = fb.phi(TypeId::I64, &[(fast_pre, c0)]);
        let fp0 = fb.ptr_offset(ptr, fi);
        let fp1 = fb.ptr_offset(fp0, c16);
        let fv0 = fb.load(fp0, TypeId::V128_I8, 1);
        let fv1 = fb.load(fp1, TypeId::V128_I8, 1);
        let q = fb.const_int(TypeId::I8, 0x22);
        let bs = fb.const_int(TypeId::I8, 0x5c);
        let vq_a = fb.vec_splat(q, TypeId::V128_I8);
        let vq_b = fb.vec_splat(q, TypeId::V128_I8);
        let vb_a = fb.vec_splat(bs, TypeId::V128_I8);
        let vb_b = fb.vec_splat(bs, TypeId::V128_I8);
        let eq0_q = fb.icmp(ICmpPred::Eq, fv0, vq_a);
        let eq0_b = fb.icmp(ICmpPred::Eq, fv0, vb_a);
        let m0 = fb.binop(Opcode::Or, InstFlags::NONE, eq0_q, eq0_b);
        let eq1_q = fb.icmp(ICmpPred::Eq, fv1, vq_b);
        let eq1_b = fb.icmp(ICmpPred::Eq, fv1, vb_b);
        let m1 = fb.binop(Opcode::Or, InstFlags::NONE, eq1_q, eq1_b);
        let both = fb.binop(Opcode::Or, InstFlags::NONE, m0, m1);
        let mm = fb.vec_movemask(both, TypeId::I16);
        let fni = fb.add(fi, c32);
        let hit = fb.icmp(ICmpPred::Ne, mm, c0_16);
        let oob = fb.icmp(ICmpPred::Uge, fni, len);
        let stop = fb.binop(Opcode::Or, InstFlags::NONE, hit, oob);
        fb.add_phi_incoming(p_fi, fast_hdr, fni);
        fb.branch(stop, exit, fast_hdr);

        fb.switch_to_block(exit);
        let (_, ret_v) = fb.phi(TypeId::I64, &[(call_hdr, crv), (fast_hdr, fni)]);
        fb.ret(&[ret_v]);
    }
    let ctx = ModuleCtx {
        func_syms: &[SymRef(0), SymRef(1)],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 2,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let mi = ModuleInfo::new(&m, &ctx);
    let lowered = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default)
        .expect("lower sibling_vec_loops_hoist");
    let count_blk = |blk: &crate::vcode::VBlock, byte: u8| {
        lowered.vcode.insts[blk.start as usize..blk.end as usize]
            .iter()
            .filter(|vi| {
                matches!(vi.kind, MKind::VConst { idx } if lowered.vcode.vconsts[idx as usize] == [byte; 16])
            })
            .count()
    };
    let fast_hdr_blk = lowered
        .vcode
        .blocks
        .iter()
        .find(|blk| {
            blk.loop_depth > 0
                && !lowered.vcode.insts[blk.start as usize..blk.end as usize]
                    .iter()
                    .any(|vi| matches!(vi.kind, MKind::Call { .. }))
        })
        .expect("fast_hdr block");
    assert_eq!(count_blk(fast_hdr_blk, 0x22), 0, "0x22 must hoist out of call-free sibling loop");
    assert_eq!(count_blk(fast_hdr_blk, 0x5c), 0, "0x5c must hoist out of call-free sibling loop");
    let call_hdr_blk = lowered
        .vcode
        .blocks
        .iter()
        .find(|blk| {
            blk.loop_depth > 0
                && lowered.vcode.insts[blk.start as usize..blk.end as usize]
                    .iter()
                    .any(|vi| matches!(vi.kind, MKind::Call { .. }))
        })
        .expect("call_hdr block");
    assert_eq!(count_blk(call_hdr_blk, 0x22), 1, "0x22 in call-containing sibling loop stays inside loop");

    // Intra-block dedup: 0x22 twice with pure asm between -> 1 VConst; with clobbering asm -> 2 VConsts.
    let build_dedup = |clobbers: Vec<String>| -> usize {
        let mut dm = Module::new(target);
        let dfid = dm.define_function(
            "vconst_asm_dedup",
            Signature::new(vec![TypeId::V128_I8], vec![TypeId::V128_I8], CallingConv::Aapcs64),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = dm.defined_func_mut(dfid).unwrap();
            let b0 = f.create_block();
            let v = f.params[0];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(b0);
            let pat = [0x22u8; 16];
            let k1 = fb.const_vec(TypeId::V128_I8, &pat);
            let t1 = fb.add(v, k1);
            let t2 = fb
                .inline_asm(
                    AsmData {
                        template: "umaxp ${0:v}.16b, ${1:v}.16b, ${1:v}.16b".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".to_owned(),
                                ty: TypeId::V128_I8,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: t1,
                            },
                        ],
                        clobbers,
                        options: AsmOptions {
                            pure_asm: true,
                            nomem: true,
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::V128_I8,
                )
                .unwrap();
            let k2 = fb.const_vec(TypeId::V128_I8, &pat);
            let out = fb.add(t2, k2);
            fb.ret(&[out]);
        }
        let dmi = ModuleInfo::new(&dm, &ModuleCtx {
            func_syms: &[SymRef(0)],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: false,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        });
        let dl = lower_function_with_opt(&dmi, &dm.functions[0], OptLevel::Default).unwrap();
        dl.vcode
            .insts
            .iter()
            .filter(|vi| {
                matches!(vi.kind, MKind::VConst { idx } if dl.vcode.vconsts[idx as usize] == [0x22u8; 16])
            })
            .count()
    };
    assert_eq!(build_dedup(Vec::new()), 1, "pure vreg asm must preserve intra-block VConst cache");
    assert_eq!(
        build_dedup(vec!["v0".to_owned()]),
        2,
        "vec-clobbering asm must invalidate intra-block VConst cache"
    );
}

#[test]
fn shared_landing_pad_preserves_phi_order_without_a_frame_slot() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cc = CallingConv::Aapcs64;

    // Keep both ABI inputs and a regular phi live across the same two edges.
    let mut m = Module::new(target);
    let pers = m.declare_extern_func(
        "rust_eh_personality",
        Signature::new(vec![], vec![TypeId::I32], cc),
    );
    let step_fn = m.declare_extern_func(
        "step_may_throw",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc),
    );
    let mut meta = FunctionMeta::new(target.features);
    meta.personality = Some(pers);
    let fid = m.define_function(
        "shared_lpad_phis",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc),
        Some(meta),
    );
    {
        let f = m.defined_func_mut(fid).unwrap();
        let [b0, b1, b2, lpad] = [
            f.create_block(),
            f.create_block(),
            f.create_block(),
            f.create_block(),
        ];
        let p0 = f.params[0];
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(b0);
        let c1 = fb.const_int(TypeId::I64, 10);
        let (_, r1) = fb.invoke(step_fn, &[p0], TypeId::I64, b1, lpad, None, None);
        let r1 = r1.unwrap();

        fb.switch_to_block(b1);
        let c2 = fb.const_int(TypeId::I64, 20);
        let (_, r2) = fb.invoke(step_fn, &[r1], TypeId::I64, b2, lpad, None, None);
        let r2 = r2.unwrap();

        fb.switch_to_block(b2);
        fb.ret(&[r2]);

        fb.switch_to_block(lpad);
        let (_, state_phi) = fb.phi(TypeId::I64, &[(b0, c1), (b1, c2)]);
        let (_, lp) = fb.landingpad(
            TypeId::pair(TypeId::PTR, TypeId::I32).unwrap(),
            pers,
            true,
            vec![wz_ir::EhClause::CatchAll],
        );
        let exn = fb.extract_result(lp, 0);
        let sel = fb.extract_result(lp, 1);
        let exn_i = fb.cast(Opcode::PtrToInt, exn, TypeId::I64);
        let sel_i = fb.cast(Opcode::ZExt, sel, TypeId::I64);
        let t = fb.add(state_phi, exn_i);
        let out = fb.add(t, sel_i);
        fb.ret(&[out]);
    }

    for opt_level in [OptLevel::Default, OptLevel::None] {
        let (lowered, _, _) = compile_and_lower_with_opt(&m, opt_level);
        assert!(
            lowered.frame_objs.is_empty(),
            "{opt_level:?}: shared landing pad must not allocate lp_objs frame slot"
        );
        assert!(
            !lowered.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Mem {
                    base: crate::vcode::MBase::Frame(_),
                    ..
                }
            )),
            "{opt_level:?}: shared landing pad must not emit frame stores/reloads"
        );
        assert_eq!(lowered.landing_pads.len(), 2);
        let pad_mb = lowered.vcode.blocks[lowered.landing_pads[0].0 as usize].succs[0].0 as usize;
        let pad_blk = &lowered.vcode.blocks[pad_mb];
        assert_eq!(
            pad_blk.phis.len(),
            3,
            "{opt_level:?}: expected [ordinary_phi, lp_exn, lp_sel] on pad"
        );
        for (pred_idx, &pred_b) in pad_blk.preds.iter().enumerate() {
            let split_blk = &lowered.vcode.blocks[pred_b.0 as usize];
            let first = split_blk.start as usize;
            assert!(matches!(lowered.vcode.insts[first].kind, MKind::FixedDefs));
            let ops = lowered.vcode.inst_ops(first);
            assert_eq!(ops.len(), 2);
            let Operand::Def(exn_v, Constraint::Fixed(px0)) = ops[0] else {
                panic!("{opt_level:?}: expected Fixed(x0) def, got {:?}", ops[0]);
            };
            let Operand::Def(sel_v, Constraint::Fixed(px1)) = ops[1] else {
                panic!("{opt_level:?}: expected Fixed(x1) def, got {:?}", ops[1]);
            };
            assert_eq!(px0, crate::regs::px(0));
            assert_eq!(px1, crate::regs::px(1));
            let ins = &pad_blk.phi_inputs[pred_idx];
            assert_eq!(ins.len(), 3);
            assert_ne!(ins[0], exn_v);
            assert_ne!(ins[0], sel_v);
            assert_eq!(ins[1], exn_v);
            assert_eq!(ins[2], sel_v);
        }
    }
}
