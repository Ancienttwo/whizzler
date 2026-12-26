use wz_ir::{
    CallingConv, DataSection, ICmpPred, InstFlags, InterpConfig, ModuleBuilder, Opcode,
    TargetSpec, TypeId,
};
use wz_target::OptLevel;

use super::*;
use crate::fuzz::diff_check_pass;

fn i16_bytes(vals: &[i16]) -> Vec<u8> {
    vals.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn tiny_const_loop_unroll_skips_outer_loop_in_large_function_or_heavy_body() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let k = mb.declare_function(
        "large_caller_outer_loop",
        vec![TypeId::I64, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k);
        let side0 = fb.param(0);
        let side1 = fb.param(1);
        let inner_n = fb.param(2);
        let ph = fb.create_block();
        let outer_hdr = fb.create_block();
        let outer_body = fb.create_block();
        let inner_hdr = fb.create_block();
        let inner_body = fb.create_block();
        let outer_latch = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(ph);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        // Pad enclosing function past the 550 non-cold inst cap.
        let mut pad = side0;
        for _ in 0..560 {
            pad = fb.binop(Opcode::Add, InstFlags::NONE, pad, c1);
        }
        fb.jump(outer_hdr);

        fb.switch_to_block(outer_hdr);
        let (i_id, i_val) = fb.phi(TypeId::I64, &[(ph, c0)]);
        let (sum_id, sum_val) = fb.phi(TypeId::I64, &[(ph, pad)]);
        let done = fb.icmp(ICmpPred::Uge, i_val, c2);
        fb.branch(done, exit, outer_body);

        fb.switch_to_block(outer_body);
        let is_zero = fb.icmp(ICmpPred::Eq, i_val, c0);
        let cur_side = fb.select(is_zero, side0, side1);
        fb.jump(inner_hdr);

        fb.switch_to_block(inner_hdr);
        let (j_id, j_val) = fb.phi(TypeId::I64, &[(outer_body, c0)]);
        let (isum_id, isum_val) = fb.phi(TypeId::I64, &[(outer_body, sum_val)]);
        let id_done = fb.icmp(ICmpPred::Uge, j_val, inner_n);
        fb.branch(id_done, outer_latch, inner_body);

        fb.switch_to_block(inner_body);
        let isum_next = fb.binop(Opcode::Add, InstFlags::NONE, isum_val, cur_side);
        let j_next = fb.binop(Opcode::Add, InstFlags::NONE, j_val, c1);
        fb.jump(inner_hdr);
        fb.add_phi_incoming(j_id, inner_body, j_next);
        fb.add_phi_incoming(isum_id, inner_body, isum_next);

        fb.switch_to_block(outer_latch);
        let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i_val, c1);
        fb.jump(outer_hdr);
        fb.add_phi_incoming(i_id, outer_latch, i_next);
        fb.add_phi_incoming(sum_id, outer_latch, isum_val);

        fb.switch_to_block(exit);
        fb.ret(&[sum_val]);
        fb.finish();
    }
    let mut m = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut analyses = FunctionAnalysisCache::new();
    let f = m.defined_func_mut(k).unwrap();
    let pres = TinyConstLoopUnrollPass
        .run(f, None, &cfg, &mut analyses)
        .unwrap();
    assert_eq!(
        pres,
        PreservedAnalyses::ALL,
        "outer loop with children must not peel inside an already-large (>550 non-cold inst) function"
    );
}

#[test]
fn tiny_const_loop_unroll_peels_170_inst_2_trip_outer_loop_in_medium_function() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let k = mb.declare_function(
        "medium_two_trip_outer",
        vec![TypeId::I64, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k);
        let side0 = fb.param(0);
        let side1 = fb.param(1);
        let inner_n = fb.param(2);
        let ph = fb.create_block();
        let outer_hdr = fb.create_block();
        let outer_body = fb.create_block();
        let inner_hdr = fb.create_block();
        let inner_body = fb.create_block();
        let outer_latch = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(ph);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        fb.jump(outer_hdr);

        fb.switch_to_block(outer_hdr);
        let (i_id, i_val) = fb.phi(TypeId::I64, &[(ph, c0)]);
        let (sum_id, sum_val) = fb.phi(TypeId::I64, &[(ph, c0)]);
        let done = fb.icmp(ICmpPred::Uge, i_val, c2);
        fb.branch(done, exit, outer_body);

        fb.switch_to_block(outer_body);
        let is_zero = fb.icmp(ICmpPred::Eq, i_val, c0);
        let mut cur = fb.select(is_zero, side0, side1);
        // ~155 insts inside the outer loop body (total loop ~170 insts: > 120, <= 240;
        // enclosing function < 450 non-cold insts).
        for _ in 0..155 {
            cur = fb.binop(Opcode::Xor, InstFlags::NONE, cur, c1);
        }
        fb.jump(inner_hdr);

        fb.switch_to_block(inner_hdr);
        let (j_id, j_val) = fb.phi(TypeId::I64, &[(outer_body, c0)]);
        let (isum_id, isum_val) = fb.phi(TypeId::I64, &[(outer_body, sum_val)]);
        let id_done = fb.icmp(ICmpPred::Uge, j_val, inner_n);
        fb.branch(id_done, outer_latch, inner_body);

        fb.switch_to_block(inner_body);
        let isum_next = fb.binop(Opcode::Add, InstFlags::NONE, isum_val, cur);
        let j_next = fb.binop(Opcode::Add, InstFlags::NONE, j_val, c1);
        fb.jump(inner_hdr);
        fb.add_phi_incoming(j_id, inner_body, j_next);
        fb.add_phi_incoming(isum_id, inner_body, isum_next);

        fb.switch_to_block(outer_latch);
        let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i_val, c1);
        fb.jump(outer_hdr);
        fb.add_phi_incoming(i_id, outer_latch, i_next);
        fb.add_phi_incoming(sum_id, outer_latch, isum_val);

        fb.switch_to_block(exit);
        fb.ret(&[sum_val]);
        fb.finish();
    }
    let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
    {
        let mut fb = mb.build_function(entry);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.const_int(TypeId::I64, 19);
        let b = fb.const_int(TypeId::I64, 71);
        let n = fb.const_int(TypeId::I64, 5);
        let r = fb.call(k, &[a, b, n], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let m = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut after = diff_check_pass(
        &m,
        &TinyConstLoopUnrollPass,
        entry,
        &[],
        cfg.clone(),
        InterpConfig::default(),
    )
    .expect("170-inst 2-trip outer loop must peel and match interpreter");
    let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
    pipe.add_function_pass(crate::passes::CfgSimplifyPass);
    pipe.add_function_pass(crate::passes::InstCombinePass);
    pipe.run_module(&mut after, None).unwrap();
    wz_ir::verify_module(&after).unwrap();
    let f = after.defined_func(k).unwrap();
    let mut cache = FunctionAnalysisCache::new();
    let lf = cache.loop_forest(f);
    assert!(
        lf.loops.iter().all(|lp| lp.children.is_empty()),
        "170-inst 2-trip outer loop in <450-inst function must fully unroll"
    );
    assert_eq!(lf.loops.len(), 2);
}

/// Helper building a kernel with adjacent `ElemMap` (`to[i] = from[i] + a[i] - s[i]`)
/// followed by `ChunkedWideReduce` (`CHUNK = 256`, `clamp(to[i], 0, 255)^2 * w[i]`)
/// with either 1 or 2 weight arrays and `PerElemSExtI64` remainder loop.
#[allow(clippy::too_many_arguments)]
fn build_adjacent_map_chunked_reduce_module(
    target: TargetSpec,
    from: &[i16],
    a: &[i16],
    s: &[i16],
    w0: &[i16],
    w1: Option<&[i16]>,
    len: usize,
    overlap_offset_elems: Option<usize>,
) -> (Module, wz_ir::FuncId, wz_ir::FuncId) {
    let two_out = w1.is_some();
    let mut mb = ModuleBuilder::new(target);
    let d_from = mb.add_data("from", 2, DataSection::Rodata, i16_bytes(from));
    let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(a));
    let d_s = mb.add_data("s", 2, DataSection::Rodata, i16_bytes(s));
    let d_w0 = mb.add_data("w0", 2, DataSection::Rodata, i16_bytes(w0));
    let d_w1 = w1.map(|w| mb.add_data("w1", 2, DataSection::Rodata, i16_bytes(w)));

    let mut params = vec![
        TypeId::PTR, // dst
        TypeId::PTR, // from
        TypeId::PTR, // a
        TypeId::PTR, // s
        TypeId::PTR, // w0
        TypeId::I64, // len
    ];
    if two_out {
        params.insert(5, TypeId::PTR); // w1
    }
    let rets = if two_out {
        vec![TypeId::I64, TypeId::I64]
    } else {
        vec![TypeId::I64]
    };
    let kernel = mb.declare_function("map_then_chunked_reduce", params, rets, CallingConv::Rust);
    {
        let mut fb = mb.build_function(kernel);
        let dst = fb.param(0);
        let p_from = fb.param(1);
        let p_a = fb.param(2);
        let p_s = fb.param(3);
        let p_w0 = fb.param(4);
        let (p_w1, n) = if two_out {
            (Some(fb.param(5)), fb.param(6))
        } else {
            (None, fb.param(5))
        };

        let ph = fb.create_block();
        let l1_hdr = fb.create_block();
        let l1_body = fb.create_block();
        let bridge = fb.create_block();
        let ch_hdr = fb.create_block();
        let ch_body = fb.create_block();
        let in_hdr = fb.create_block();
        let in_body = fb.create_block();
        let ch_latch = fb.create_block();
        let ch_exit = fb.create_block();
        let rem_hdr = fb.create_block();
        let rem_body = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(ph);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c8 = fb.const_int(TypeId::I64, 8);
        let c9 = fb.const_int(TypeId::I64, 9);
        let c255_64 = fb.const_int(TypeId::I64, 255);
        let c256 = fb.const_int(TypeId::I64, 256);
        let z32 = fb.const_int(TypeId::I32, 0);
        let lo16 = fb.const_int(TypeId::I16, 0);
        let hi16 = fb.const_int(TypeId::I16, 255);
        fb.jump(l1_hdr);

        // L1: ElemMap `dst[i] = from[i] + a[i] - s[i]`
        fb.switch_to_block(l1_hdr);
        let (iv1_id, iv1) = fb.phi(TypeId::I64, &[(ph, c0)]);
        let c1_ok = fb.icmp(ICmpPred::Ult, iv1, n);
        fb.branch(c1_ok, l1_body, bridge);

        fb.switch_to_block(l1_body);
        let off1 = fb.binop(Opcode::Shl, InstFlags::NONE, iv1, c1);
        let pf = fb.ptr_offset(p_from, off1);
        let vf = fb.load(pf, TypeId::I16, 2);
        let pa = fb.ptr_offset(p_a, off1);
        let va = fb.load(pa, TypeId::I16, 2);
        let ps = fb.ptr_offset(p_s, off1);
        let vs = fb.load(ps, TypeId::I16, 2);
        let t1 = fb.binop(Opcode::Add, InstFlags::NONE, vf, va);
        let t2 = fb.binop(Opcode::Sub, InstFlags::NONE, t1, vs);
        let pd = fb.ptr_offset(dst, off1);
        fb.store(pd, t2, 2);
        let iv1_next = fb.binop(Opcode::Add, InstFlags::NONE, iv1, c1);
        fb.jump(l1_hdr);
        fb.add_phi_incoming(iv1_id, l1_body, iv1_next);

        // Bridge: `chunks = n >> 8`, `rem = n & 255`
        fb.switch_to_block(bridge);
        let chunks = fb.binop(Opcode::LShr, InstFlags::NONE, n, c8);
        let rem_len = fb.binop(Opcode::And, InstFlags::NONE, n, c255_64);
        fb.jump(ch_hdr);

        // Outer chunk loop `0..chunks`
        fb.switch_to_block(ch_hdr);
        let (ci_id, ci) = fb.phi(TypeId::I64, &[(bridge, c0)]);
        let (s0_id, s0) = fb.phi(TypeId::I64, &[(bridge, c0)]);
        let s1_pair = if two_out {
            Some(fb.phi(TypeId::I64, &[(bridge, c0)]))
        } else {
            None
        };
        let ch_ok = fb.icmp(ICmpPred::Ult, ci, chunks);
        fb.branch(ch_ok, ch_body, ch_exit);

        fb.switch_to_block(ch_body);
        let ch_off = fb.binop(Opcode::Shl, InstFlags::NONE, ci, c9);
        let cd = fb.ptr_offset(dst, ch_off);
        let cw0 = fb.ptr_offset(p_w0, ch_off);
        let cw1 = p_w1.map(|w| fb.ptr_offset(w, ch_off));
        fb.jump(in_hdr);

        // Inner `0..256` WideReduce loop
        fb.switch_to_block(in_hdr);
        let (ji_id, ji) = fb.phi(TypeId::I64, &[(ch_body, c0)]);
        let (a0_id, a0) = fb.phi(TypeId::I32, &[(ch_body, z32)]);
        let a1_pair = if two_out {
            Some(fb.phi(TypeId::I32, &[(ch_body, z32)]))
        } else {
            None
        };
        let in_ok = fb.icmp(ICmpPred::Ult, ji, c256);
        fb.branch(in_ok, in_body, ch_latch);

        fb.switch_to_block(in_body);
        let joff = fb.binop(Opcode::Shl, InstFlags::NONE, ji, c1);
        let pdj = fb.ptr_offset(cd, joff);
        let vdj = fb.load(pdj, TypeId::I16, 2);
        let pw0j = fb.ptr_offset(cw0, joff);
        let vw0j = fb.load(pw0j, TypeId::I16, 2);
        let cmp_hi = fb.icmp(ICmpPred::Slt, vdj, hi16);
        let clamped_hi = fb.select(cmp_hi, vdj, hi16);
        let cmp_lo = fb.icmp(ICmpPred::Slt, vdj, lo16);
        let x = fb.select(cmp_lo, lo16, clamped_hi);
        let xw0 = fb.binop(Opcode::Mul, InstFlags::NONE, x, vw0j);
        let xw0_32 = fb.cast(Opcode::SExt, xw0, TypeId::I32);
        let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
        let p0 = fb.binop(Opcode::Mul, InstFlags::NONE, xw0_32, x32);
        let a0_next = fb.binop(Opcode::Add, InstFlags::NONE, a0, p0);
        if let (Some((a1_id, a1)), Some(cw1_v)) = (a1_pair, cw1) {
            let pw1j = fb.ptr_offset(cw1_v, joff);
            let vw1j = fb.load(pw1j, TypeId::I16, 2);
            let xw1 = fb.binop(Opcode::Mul, InstFlags::NONE, x, vw1j);
            let xw1_32 = fb.cast(Opcode::SExt, xw1, TypeId::I32);
            let p1 = fb.binop(Opcode::Mul, InstFlags::NONE, xw1_32, x32);
            let a1_next = fb.binop(Opcode::Add, InstFlags::NONE, a1, p1);
            fb.add_phi_incoming(a1_id, in_body, a1_next);
        }
        let ji_next = fb.binop(Opcode::Add, InstFlags::NONE, ji, c1);
        fb.jump(in_hdr);
        fb.add_phi_incoming(ji_id, in_body, ji_next);
        fb.add_phi_incoming(a0_id, in_body, a0_next);

        fb.switch_to_block(ch_latch);
        let a0_64 = fb.cast(Opcode::SExt, a0, TypeId::I64);
        let s0_next = fb.binop(Opcode::Add, InstFlags::NONE, s0, a0_64);
        fb.add_phi_incoming(s0_id, ch_latch, s0_next);
        if let (Some((s1_id, s1)), Some((_, a1))) = (s1_pair, a1_pair) {
            let a1_64 = fb.cast(Opcode::SExt, a1, TypeId::I64);
            let s1_next = fb.binop(Opcode::Add, InstFlags::NONE, s1, a1_64);
            fb.add_phi_incoming(s1_id, ch_latch, s1_next);
        }
        let ci_next = fb.binop(Opcode::Add, InstFlags::NONE, ci, c1);
        fb.jump(ch_hdr);
        fb.add_phi_incoming(ci_id, ch_latch, ci_next);

        // Remainder loop `0..rem_len` (`PerElemSExtI64`)
        fb.switch_to_block(ch_exit);
        let rest_off = fb.binop(Opcode::Shl, InstFlags::NONE, chunks, c9);
        let rd = fb.ptr_offset(dst, rest_off);
        let rw0 = fb.ptr_offset(p_w0, rest_off);
        let rw1 = p_w1.map(|w| fb.ptr_offset(w, rest_off));
        fb.jump(rem_hdr);

        fb.switch_to_block(rem_hdr);
        let (ri_id, ri) = fb.phi(TypeId::I64, &[(ch_exit, c0)]);
        let (rs0_id, rs0) = fb.phi(TypeId::I64, &[(ch_exit, s0)]);
        let rs1_pair = s1_pair.map(|(_, s1)| fb.phi(TypeId::I64, &[(ch_exit, s1)]));
        let rem_ok = fb.icmp(ICmpPred::Ult, ri, rem_len);
        fb.branch(rem_ok, rem_body, exit);

        fb.switch_to_block(rem_body);
        let roff = fb.binop(Opcode::Shl, InstFlags::NONE, ri, c1);
        let prd = fb.ptr_offset(rd, roff);
        let vrd = fb.load(prd, TypeId::I16, 2);
        let prw0 = fb.ptr_offset(rw0, roff);
        let vrw0 = fb.load(prw0, TypeId::I16, 2);
        let r_chi = fb.icmp(ICmpPred::Slt, vrd, hi16);
        let r_thi = fb.select(r_chi, vrd, hi16);
        let r_clo = fb.icmp(ICmpPred::Slt, vrd, lo16);
        let rx = fb.select(r_clo, lo16, r_thi);
        let rxw0 = fb.binop(Opcode::Mul, InstFlags::NONE, rx, vrw0);
        let rxw0_32 = fb.cast(Opcode::SExt, rxw0, TypeId::I32);
        let rx32 = fb.cast(Opcode::SExt, rx, TypeId::I32);
        let rp0 = fb.binop(Opcode::Mul, InstFlags::NONE, rxw0_32, rx32);
        let rp0_64 = fb.cast(Opcode::SExt, rp0, TypeId::I64);
        let rs0_next = fb.binop(Opcode::Add, InstFlags::NONE, rs0, rp0_64);
        fb.add_phi_incoming(rs0_id, rem_body, rs0_next);
        if let (Some((rs1_id, rs1)), Some(rw1_v)) = (rs1_pair, rw1) {
            let prw1 = fb.ptr_offset(rw1_v, roff);
            let vrw1 = fb.load(prw1, TypeId::I16, 2);
            let rxw1 = fb.binop(Opcode::Mul, InstFlags::NONE, rx, vrw1);
            let rxw1_32 = fb.cast(Opcode::SExt, rxw1, TypeId::I32);
            let rp1 = fb.binop(Opcode::Mul, InstFlags::NONE, rxw1_32, rx32);
            let rp1_64 = fb.cast(Opcode::SExt, rp1, TypeId::I64);
            let rs1_next = fb.binop(Opcode::Add, InstFlags::NONE, rs1, rp1_64);
            fb.add_phi_incoming(rs1_id, rem_body, rs1_next);
        }
        let ri_next = fb.binop(Opcode::Add, InstFlags::NONE, ri, c1);
        fb.jump(rem_hdr);
        fb.add_phi_incoming(ri_id, rem_body, ri_next);

        fb.switch_to_block(exit);
        if let Some((_, rs1)) = rs1_pair {
            fb.ret(&[rs0, rs1]);
        } else {
            fb.ret(&[rs0]);
        }
        fb.finish();
    }

    // `main`: allocates dst buffer, runs kernel, mixes checksum of `dst[0..len]` with sum(s)
    // so both write-through memory bytes AND `i64` sums are verified bit-identically!
    let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
    {
        let mut fb = mb.build_function(entry);
        let buf_elems = (len + overlap_offset_elems.unwrap_or(0)).max(16);
        let slot = fb.create_slot((buf_elems * 2) as u32, 2);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let buf = fb.addr_of_slot(slot);
        let pf_ro = fb.addr_of_data(d_from);
        let copy_bytes = fb.const_int(TypeId::I64, (buf_elems * 2) as u128);
        fb.memcpy(buf, pf_ro, copy_bytes, 2, false);
        let (dst_ptr, from_ptr) = if let Some(off_e) = overlap_offset_elems {
            let off_b = fb.const_int(TypeId::I64, (off_e * 2) as u128);
            let d_off = fb.ptr_offset(buf, off_b);
            (d_off, buf)
        } else {
            (buf, pf_ro)
        };
        let pa = fb.addr_of_data(d_a);
        let ps = fb.addr_of_data(d_s);
        let pw0 = fb.addr_of_data(d_w0);
        let cn = fb.const_int(TypeId::I64, len as u128);
        let sum_mix = if let Some(dw1) = d_w1 {
            let pw1 = fb.addr_of_data(dw1);
            let pair = fb
                .call(
                    kernel,
                    &[dst_ptr, from_ptr, pa, ps, pw0, pw1, cn],
                    TypeId::pair(TypeId::I64, TypeId::I64).unwrap(),
                    None,
                    None,
                )
                .unwrap();
            let s0 = fb.extract_result(pair, 0);
            let s1 = fb.extract_result(pair, 1);
            let c7 = fb.const_int(TypeId::I64, 7);
            let s1s = fb.binop(Opcode::Mul, InstFlags::NONE, s1, c7);
            fb.binop(Opcode::Xor, InstFlags::NONE, s0, s1s)
        } else {
            fb.call(
                kernel,
                &[dst_ptr, from_ptr, pa, ps, pw0, cn],
                TypeId::I64,
                None,
                None,
            )
            .unwrap()
        };
        // Checksum every written byte in `dst[0..len]` to prove write-through preservation!
        let mut mem_chk = fb.const_int(TypeId::I64, 0);
        let c31 = fb.const_int(TypeId::I64, 31);
        for i in 0..len {
            let off = fb.const_int(TypeId::I64, (i * 2) as u128);
            let p = fb.ptr_offset(dst_ptr, off);
            let v = fb.load(p, TypeId::I16, 2);
            let v64 = fb.cast(Opcode::SExt, v, TypeId::I64);
            let m = fb.binop(Opcode::Mul, InstFlags::NONE, mem_chk, c31);
            mem_chk = fb.binop(Opcode::Add, InstFlags::NONE, m, v64);
        }
        let out = fb.binop(Opcode::Xor, InstFlags::NONE, sum_mix, mem_chk);
        fb.ret(&[out]);
        fb.finish();
    }
    (mb.finish(), kernel, entry)
}

#[test]
fn fused_elem_map_plus_chunked_wide_reduce_1_output_and_overflow_safety() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    // Extreme values where 1024 * 255 * 255 * 127 = 8_453_760_000 > i32::MAX (2_147_483_647)!
    let from: Vec<i16> = (0..1024).map(|i| 200 + (i % 60) as i16).collect();
    let a: Vec<i16> = (0..1024).map(|i| 80 + (i % 17) as i16).collect();
    let s: Vec<i16> = (0..1024).map(|i| (i % 23) as i16).collect();
    let w0: Vec<i16> = (0..1024).map(|i| 120 + (i % 8) as i16).collect();

    for &len in &[0usize, 1, 7, 16, 255, 256, 257, 512, 1024] {
        let (m, kernel, entry) = build_adjacent_map_chunked_reduce_module(
            target,
            &from,
            &a,
            &s,
            &w0,
            None,
            len,
            None,
        );
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &m,
            &SimdLoopVecPass,
            entry,
            &[],
            cfg,
            InterpConfig {
                step_fuel: 5_000_000,
                ..InterpConfig::default()
            },
        )
        .unwrap_or_else(|e| panic!("1-output fused chunked reduce failed for len={len}: {e}"));

        if len == 1024 {
            // Verify fused SIMD loop emitted write-through vector stores + VecReduceAdd
            // AND did NOT reload `dst` inside the fused inner vector loop!
            let f = after.defined_func(kernel).unwrap();
            let mut vec_reduce_adds = 0usize;
            let mut fused_inner_blocks = 0usize;
            for bi in 0..f.blocks.len() {
                let bb = BlockId::from_usize(bi);
                let mut v_loads = 0usize;
                let mut v_stores = 0usize;
                for iid in f.block_insts(bb) {
                    let inst = f.insts[iid.index()];
                    if inst.op == Opcode::VecReduceAdd {
                        vec_reduce_adds += 1;
                    }
                    if inst.op == Opcode::Load
                        && f.value_type(inst.result).is_some_and(|t| t.is_vec())
                    {
                        v_loads += 1;
                    }
                    if inst.op == Opcode::Store {
                        let val = ValueId::new(f.inst_raw_operands(&inst)[1]);
                        if f.value_type(val).is_some_and(|t| t.is_vec()) {
                            v_stores += 1;
                        }
                    }
                }
                if v_stores >= 4 && v_loads >= 16 {
                    fused_inner_blocks += 1;
                    // 3 producer bases * 4 + 1 weight base * 4 = 16 vector loads (ZERO reload of `dst`!).
                    assert_eq!(
                        v_loads, 16,
                        "fused 1-output inner block must have exactly 16 vector loads (no dst reload!)"
                    );
                    assert_eq!(
                        v_stores, 4,
                        "fused 1-output inner block must emit 4 write-through vector stores"
                    );
                }
            }
            assert!(vec_reduce_adds >= 1, "expected VecReduceAdd in fused chunked loop");
            assert_eq!(fused_inner_blocks, 1, "expected 1 fused write-through SIMD inner block");
        }
    }
}

#[test]
fn fused_elem_map_plus_chunked_wide_reduce_2_outputs_bit_exact() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let from: Vec<i16> = (0..1024).map(|i| ((i * 29) % 500) as i16 - 150).collect();
    let a: Vec<i16> = (0..1024).map(|i| ((i * 11) % 90) as i16 - 30).collect();
    let s: Vec<i16> = (0..1024).map(|i| ((i * 7) % 80) as i16 - 40).collect();
    let w0: Vec<i16> = (0..1024).map(|i| ((i * 19) % 240) as i16 - 120).collect();
    let w1: Vec<i16> = (0..1024).map(|i| ((i * 23) % 240) as i16 - 115).collect();

    for &len in &[0usize, 1, 7, 16, 255, 256, 257, 512, 1024] {
        let (m, kernel, entry) = build_adjacent_map_chunked_reduce_module(
            target,
            &from,
            &a,
            &s,
            &w0,
            Some(&w1),
            len,
            None,
        );
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &m,
            &SimdLoopVecPass,
            entry,
            &[],
            cfg,
            InterpConfig {
                step_fuel: 5_000_000,
                ..InterpConfig::default()
            },
        )
        .unwrap_or_else(|e| panic!("2-output fused chunked reduce failed for len={len}: {e}"));

        if len == 1024 {
            let f = after.defined_func(kernel).unwrap();
            let mut found_fused = false;
            for bi in 0..f.blocks.len() {
                let bb = BlockId::from_usize(bi);
                let mut v_loads = 0usize;
                let mut v_stores = 0usize;
                for iid in f.block_insts(bb) {
                    let inst = f.insts[iid.index()];
                    if inst.op == Opcode::Load
                        && f.value_type(inst.result).is_some_and(|t| t.is_vec())
                    {
                        v_loads += 1;
                    }
                    if inst.op == Opcode::Store {
                        let val = ValueId::new(f.inst_raw_operands(&inst)[1]);
                        if f.value_type(val).is_some_and(|t| t.is_vec()) {
                            v_stores += 1;
                        }
                    }
                }
                if v_stores == 4 && v_loads > 0 {
                    // 3 producer bases * 4 + 2 weight bases * 4 = 20 vector loads (ZERO reload of `dst`!).
                    assert_eq!(v_loads, 20, "2-output fused block must not reload dst");
                    found_fused = true;
                }
            }
            assert!(found_fused, "expected 2-output fused SIMD block");
        }
    }
}

#[test]
fn fused_elem_map_plus_chunked_wide_reduce_aliasing_fallback() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let from: Vec<i16> = (0..520).map(|i| ((i * 17) % 400) as i16 - 100).collect();
    let a: Vec<i16> = (0..520).map(|i| ((i * 5) % 60) as i16 - 20).collect();
    let s: Vec<i16> = (0..520).map(|i| ((i * 3) % 50) as i16 - 25).collect();
    let w0: Vec<i16> = (0..520).map(|i| ((i * 13) % 200) as i16 - 100).collect();

    // Overlapping `dst = buf + 1` and `from = buf` MUST trigger the runtime alias guard
    // and fall back cleanly to the untouched sequential scalar loops!
    let (m, _, entry) = build_adjacent_map_chunked_reduce_module(
        target,
        &from,
        &a,
        &s,
        &w0,
        None,
        512,
        Some(1),
    );
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    diff_check_pass(
        &m,
        &SimdLoopVecPass,
        entry,
        &[],
        cfg,
        InterpConfig {
            step_fuel: 5_000_000,
            ..InterpConfig::default()
        },
    )
    .expect("overlapping dst/from must fall back cleanly and match interpreter");
}

#[test]
fn fused_single_prefused_loop_matches_interpreter() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let from: Vec<i16> = (0..100).map(|i| ((i * 31) % 400) as i16 - 120).collect();
    let a: Vec<i16> = (0..100).map(|i| ((i * 9) % 70) as i16 - 20).collect();
    let w0: Vec<i16> = (0..100).map(|i| ((i * 17) % 220) as i16 - 110).collect();

    for &len in &[0usize, 1, 7, 8, 9, 31, 32, 33, 100] {
        let mut mb = ModuleBuilder::new(target);
        let d_from = mb.add_data("from", 2, DataSection::Rodata, i16_bytes(&from));
        let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&a));
        let d_w0 = mb.add_data("w0", 2, DataSection::Rodata, i16_bytes(&w0));
        let k = mb.declare_function(
            "prefused_map_reduce",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let dst = fb.param(0);
            let pf = fb.param(1);
            let pa = fb.param(2);
            let pw = fb.param(3);
            let n = fb.param(4);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let z32 = fb.const_int(TypeId::I32, 0);
            let lo16 = fb.const_int(TypeId::I16, 0);
            let hi16 = fb.const_int(TypeId::I16, 255);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (acc_id, acc) = fb.phi(TypeId::I32, &[(ph, z32)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, n);
            fb.branch(cond, body, exit);

            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
            let p_f = fb.ptr_offset(pf, off);
            let vf = fb.load(p_f, TypeId::I16, 2);
            let p_a = fb.ptr_offset(pa, off);
            let va = fb.load(p_a, TypeId::I16, 2);
            let out = fb.binop(Opcode::Add, InstFlags::NONE, vf, va);
            let p_d = fb.ptr_offset(dst, off);
            fb.store(p_d, out, 2);
            let p_w = fb.ptr_offset(pw, off);
            let vw = fb.load(p_w, TypeId::I16, 2);
            let chi = fb.icmp(ICmpPred::Slt, out, hi16);
            let thi = fb.select(chi, out, hi16);
            let clo = fb.icmp(ICmpPred::Slt, out, lo16);
            let x = fb.select(clo, lo16, thi);
            let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, vw);
            let xw32 = fb.cast(Opcode::SExt, xw, TypeId::I32);
            let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, xw32, x32);
            let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc, prod);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(iv_id, body, iv_next);
            fb.add_phi_incoming(acc_id, body, acc_next);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let slot = fb.create_slot(200, 2);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let dst = fb.addr_of_slot(slot);
            let z8 = fb.const_int(TypeId::I8, 0);
            let c200 = fb.const_int(TypeId::I64, 200);
            fb.memset(dst, z8, c200, 2, false);
            let pf = fb.addr_of_data(d_from);
            let pa = fb.addr_of_data(d_a);
            let pw = fb.addr_of_data(d_w0);
            let cn = fb.const_int(TypeId::I64, len as u128);
            let mut res = fb
                .call(k, &[dst, pf, pa, pw, cn], TypeId::I32, None, None)
                .unwrap();
            for i in 0..len {
                let off = fb.const_int(TypeId::I64, (i * 2) as u128);
                let pd = fb.ptr_offset(dst, off);
                let v = fb.load(pd, TypeId::I16, 2);
                let v32 = fb.cast(Opcode::SExt, v, TypeId::I32);
                res = fb.binop(Opcode::Xor, InstFlags::NONE, res, v32);
            }
            fb.ret(&[res]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
            .unwrap_or_else(|e| panic!("Pattern B prefused loop failed for len={len}: {e}"));
    }
}

#[test]
fn bug3_match_chunks_of_len_rejects_max_and_preserves_nested_hoisted_lens() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "test_chunks",
        vec![TypeId::I64, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (v_max_ugt, v_max_ult_swapped, v_nested_min, v_masked_min, n0, n1, n2);
    {
        let mut fb = mb.build_function(fid);
        n0 = fb.param(0);
        n1 = fb.param(1);
        n2 = fb.param(2);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let c8 = fb.const_int(TypeId::I64, 8);
        let mask = fb.const_int(TypeId::I64, 0x007f_ffff_ffff_ffff);
        let q0 = fb.binop(Opcode::LShr, InstFlags::NONE, n0, c8);
        let q1 = fb.binop(Opcode::LShr, InstFlags::NONE, n1, c8);
        let q2 = fb.binop(Opcode::LShr, InstFlags::NONE, n2, c8);

        // (a) `max(q0, q1)` via `Ugt(q0, q1) ? q0 : q1` -> MUST be rejected!
        let c_ugt = fb.icmp(ICmpPred::Ugt, q0, q1);
        v_max_ugt = fb.select(c_ugt, q0, q1);

        // (b) `max(q0, q1)` via `Ult(q0, q1) ? q1 : q0` -> MUST be rejected!
        let c_ult = fb.icmp(ICmpPred::Ult, q0, q1);
        v_max_ult_swapped = fb.select(c_ult, q1, q0);

        // (c) Nested `min(min(q0, q1), q2)` -> MUST match AND keep all 3 lengths!
        let m01 = fb.select(c_ult, q0, q1);
        let c_m = fb.icmp(ICmpPred::Ule, m01, q2);
        v_nested_min = fb.select(c_m, m01, q2);

        // (d) Masked `And(min(q0, q1), 0x007f_ffff_ffff_ffff)` (Part B.2) -> MUST match!
        v_masked_min = fb.binop(Opcode::And, InstFlags::NONE, m01, mask);

        fb.ret(&[v_masked_min]);
        fb.finish();
    }
    let m = mb.finish();
    let f = m.defined_func(fid).unwrap();

    let mut hoisted = Vec::new();
    assert_eq!(
        match_chunks_of_len(f, v_max_ugt, 256, &mut hoisted),
        None,
        "Bug 3: `Select(Ugt(a, b), a, b)` is max, NOT min!"
    );
    hoisted.clear();
    assert_eq!(
        match_chunks_of_len(f, v_max_ult_swapped, 256, &mut hoisted),
        None,
        "Bug 3: `Select(Ult(a, b), b, a)` is max, NOT min!"
    );
    hoisted.clear();
    let res_nested = match_chunks_of_len(f, v_nested_min, 256, &mut hoisted);
    assert!(res_nested.is_some(), "nested min(min(q0, q1), q2) must match");
    let base_len = res_nested.unwrap();
    let mut all_lens = hoisted.clone();
    all_lens.push(base_len);
    assert!(all_lens.contains(&n0), "nested min must preserve n0");
    assert!(all_lens.contains(&n1), "nested min must preserve n1");
    assert!(all_lens.contains(&n2), "nested min must preserve n2 (must not drop tmp!)");

    hoisted.clear();
    let res_masked = match_chunks_of_len(f, v_masked_min, 256, &mut hoisted);
    assert!(res_masked.is_some(), "Part B.2: high-bit And mask on chunks must match");
}

#[test]
fn bug4_prefused_loop_prestore_load_dst_not_miscompiled() {
    // Pattern B soundness regression (Bug 4):
    // Loop computes `old = dst[i]; new = old + a[i]; dst[i] = new; acc += clamp(old) * w[i]`.
    // The reduction uses the PRE-STORE value `old = dst[i]`, NOT `new`!
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let init_dst: Vec<i16> = (0..100).map(|i| ((i * 23) % 200) as i16 + 10).collect();
    let a: Vec<i16> = (0..100).map(|i| ((i * 13) % 90) as i16 + 25).collect();
    let w: Vec<i16> = (0..100).map(|i| ((i * 17) % 150) as i16 - 70).collect();

    for &len in &[0usize, 1, 7, 8, 16, 33, 64] {
        let mut mb = ModuleBuilder::new(target);
        let d_init = mb.add_data("init_dst", 2, DataSection::Rodata, i16_bytes(&init_dst));
        let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&a));
        let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(&w));
        let k = mb.declare_function(
            "prestore_load_reduce",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let dst = fb.param(0);
            let pa = fb.param(1);
            let pw = fb.param(2);
            let n = fb.param(3);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let z32 = fb.const_int(TypeId::I32, 0);
            let lo16 = fb.const_int(TypeId::I16, 0);
            let hi16 = fb.const_int(TypeId::I16, 255);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (acc_id, acc) = fb.phi(TypeId::I32, &[(ph, z32)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, n);
            fb.branch(cond, body, exit);

            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
            let p_d = fb.ptr_offset(dst, off);
            let old_v = fb.load(p_d, TypeId::I16, 2);
            let p_a = fb.ptr_offset(pa, off);
            let va = fb.load(p_a, TypeId::I16, 2);
            let new_v = fb.binop(Opcode::Add, InstFlags::NONE, old_v, va);
            fb.store(p_d, new_v, 2);
            // Reduce `old_v` (PRE-STORE value!), NOT `new_v`!
            let p_w = fb.ptr_offset(pw, off);
            let vw = fb.load(p_w, TypeId::I16, 2);
            let chi = fb.icmp(ICmpPred::Slt, old_v, hi16);
            let thi = fb.select(chi, old_v, hi16);
            let clo = fb.icmp(ICmpPred::Slt, old_v, lo16);
            let x = fb.select(clo, lo16, thi);
            let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, vw);
            let xw32 = fb.cast(Opcode::SExt, xw, TypeId::I32);
            let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, xw32, x32);
            let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc, prod);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(iv_id, body, iv_next);
            fb.add_phi_incoming(acc_id, body, acc_next);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let slot = fb.create_slot(200, 2);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let dst = fb.addr_of_slot(slot);
            let pinit = fb.addr_of_data(d_init);
            let c200 = fb.const_int(TypeId::I64, 200);
            fb.memcpy(dst, pinit, c200, 2, false);
            let pa = fb.addr_of_data(d_a);
            let pw = fb.addr_of_data(d_w);
            let cn = fb.const_int(TypeId::I64, len as u128);
            let mut res = fb
                .call(k, &[dst, pa, pw, cn], TypeId::I32, None, None)
                .unwrap();
            for i in 0..len {
                let off = fb.const_int(TypeId::I64, (i * 2) as u128);
                let pd = fb.ptr_offset(dst, off);
                let v = fb.load(pd, TypeId::I16, 2);
                let v32 = fb.cast(Opcode::SExt, v, TypeId::I32);
                res = fb.binop(Opcode::Xor, InstFlags::NONE, res, v32);
            }
            fb.ret(&[res]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
            .unwrap_or_else(|e| panic!("Bug 4 pre-store dst load miscompiled for len={len}: {e}"));
    }
}

#[test]
fn bug5_fused_map_wide_reduce_bridge_defined_invariant_remapped() {
    // Bug 5 regression: `cons_nodes` contains a `LaneNode::Invariant(bias)` defined inside
    // the bridge block (`l1_exit`) between `L1` and `L2`. Without remapping invariants
    // through `bridge_vmap`, `fused_pre` / `fused_vec` references a value from the
    // fallback-only original bridge block (dominance violation!).
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let from: Vec<i16> = (0..128).map(|i| ((i * 19) % 300) as i16 - 100).collect();
    let a: Vec<i16> = (0..128).map(|i| ((i * 7) % 60) as i16 - 20).collect();
    let w: Vec<i16> = (0..128).map(|i| ((i * 11) % 140) as i16 - 70).collect();

    let mut mb = ModuleBuilder::new(target);
    let d_from = mb.add_data("from", 2, DataSection::Rodata, i16_bytes(&from));
    let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&a));
    let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(&w));
    let k = mb.declare_function(
        "bridge_inv_kernel",
        vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I16],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k);
        let dst = fb.param(0);
        let pf = fb.param(1);
        let pa = fb.param(2);
        let pw = fb.param(3);
        let n = fb.param(4);
        let raw_bias = fb.param(5);

        let entry = fb.create_block();
        let l1_hdr = fb.create_block();
        let l1_body = fb.create_block();
        let bridge = fb.create_block();
        let l2_hdr = fb.create_block();
        let l2_body = fb.create_block();
        let done = fb.create_block();

        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let z32 = fb.const_int(TypeId::I32, 0);
        let c3_16 = fb.const_int(TypeId::I16, 3);
        fb.jump(l1_hdr);

        fb.switch_to_block(l1_hdr);
        let (i1_id, i1) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let c1_ok = fb.icmp(ICmpPred::Ult, i1, n);
        fb.branch(c1_ok, l1_body, bridge);

        fb.switch_to_block(l1_body);
        let off1 = fb.binop(Opcode::Shl, InstFlags::NONE, i1, c1);
        let pf_i = fb.ptr_offset(pf, off1);
        let vf = fb.load(pf_i, TypeId::I16, 2);
        let pa_i = fb.ptr_offset(pa, off1);
        let va = fb.load(pa_i, TypeId::I16, 2);
        let out = fb.binop(Opcode::Add, InstFlags::NONE, vf, va);
        let pd_i = fb.ptr_offset(dst, off1);
        fb.store(pd_i, out, 2);
        let i1_n = fb.binop(Opcode::Add, InstFlags::NONE, i1, c1);
        fb.jump(l1_hdr);
        fb.add_phi_incoming(i1_id, l1_body, i1_n);

        // Bridge block defines `bias_adj = raw_bias + 3` used as a `LaneNode::Invariant` inside `L2`!
        fb.switch_to_block(bridge);
        let bias_adj = fb.binop(Opcode::Add, InstFlags::NONE, raw_bias, c3_16);
        fb.jump(l2_hdr);

        fb.switch_to_block(l2_hdr);
        let (i2_id, i2) = fb.phi(TypeId::I64, &[(bridge, c0)]);
        let (acc_id, acc) = fb.phi(TypeId::I32, &[(bridge, z32)]);
        let c2_ok = fb.icmp(ICmpPred::Ult, i2, n);
        fb.branch(c2_ok, l2_body, done);

        fb.switch_to_block(l2_body);
        let off2 = fb.binop(Opcode::Shl, InstFlags::NONE, i2, c1);
        let pd2 = fb.ptr_offset(dst, off2);
        let vd = fb.load(pd2, TypeId::I16, 2);
        let pw2 = fb.ptr_offset(pw, off2);
        let vw = fb.load(pw2, TypeId::I16, 2);
        let vd_b = fb.binop(Opcode::Add, InstFlags::NONE, vd, bias_adj);
        let vd32 = fb.cast(Opcode::SExt, vd_b, TypeId::I32);
        let vw32 = fb.cast(Opcode::SExt, vw, TypeId::I32);
        let prod = fb.binop(Opcode::Mul, InstFlags::NONE, vd32, vw32);
        let acc_n = fb.binop(Opcode::Add, InstFlags::NONE, acc, prod);
        let i2_n = fb.binop(Opcode::Add, InstFlags::NONE, i2, c1);
        fb.jump(l2_hdr);
        fb.add_phi_incoming(i2_id, l2_body, i2_n);
        fb.add_phi_incoming(acc_id, l2_body, acc_n);

        fb.switch_to_block(done);
        fb.ret(&[acc]);
        fb.finish();
    }
    let main_f = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(main_f);
        let slot = fb.create_slot(256, 2);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let dst = fb.addr_of_slot(slot);
        let pf = fb.addr_of_data(d_from);
        let pa = fb.addr_of_data(d_a);
        let pw = fb.addr_of_data(d_w);
        let cn = fb.const_int(TypeId::I64, 128);
        let bias = fb.const_int(TypeId::I16, 7);
        let r = fb
            .call(k, &[dst, pf, pa, pw, cn, bias], TypeId::I32, None, None)
            .unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let m = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let after = diff_check_pass(&m, &SimdLoopVecPass, main_f, &[], cfg, InterpConfig::default())
        .expect("Bug 5: bridge-defined invariant must remap cleanly and match interpreter");
    let f = after.defined_func(k).unwrap();
    let has_vec_store = f.insts.iter().any(|i| {
        i.op == Opcode::Store
            && f.value_type(ValueId::new(f.inst_raw_operands(i)[1]))
                .is_some_and(|t| t.is_vec())
    });
    assert!(has_vec_store, "expected fused vector loop to fire for bridge-defined invariant");
}

#[test]
fn bug6_guard_bridge_no_speculative_load_on_overlap() {
    // Bug 6 regression: bridge block loads `p = *(ptr_slot)` and then reads `*(p)`.
    // When `ptr_slot` overlaps `dst` and initially holds NULL (`0`), `L1` overwrites `dst`
    // (and thus `ptr_slot`) with non-null bytes? Even better: `dst` starts with `0` (NULL)
    // at `ptr_slot`, `L1` overwrites `dst[0..4]` with a valid pointer (from `from`),
    // and the bridge loads `p = *(ptr_slot)` and then loads `bias = *(p)`!
    // If `guard_bridge` executes `load(ptr_slot)` AND `load(p)` speculatively BEFORE
    // branching to fallback when `ptr_slot` overlaps `dst`, `load(p)` dereferences NULL
    // and immediately traps in `Interpreter`!
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let w: Vec<i16> = (0..64).map(|i| ((i * 11) % 100) as i16 - 50).collect();

    let mut mb = ModuleBuilder::new(target);
    let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(&w));
    let k = mb.declare_function(
        "spec_bridge_kernel",
        vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k);
        let dst = fb.param(0);
        let pf = fb.param(1);
        let ptr_slot = fb.param(2);
        let pw = fb.param(3);
        let n = fb.param(4);

        let entry = fb.create_block();
        let l1_hdr = fb.create_block();
        let l1_body = fb.create_block();
        let bridge = fb.create_block();
        let l2_hdr = fb.create_block();
        let l2_body = fb.create_block();
        let done = fb.create_block();

        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let z32 = fb.const_int(TypeId::I32, 0);
        fb.jump(l1_hdr);

        // L1: copy `from[i]` into `dst[i]` (`dst[0..4]` receives a valid pointer bytes!)
        fb.switch_to_block(l1_hdr);
        let (i1_id, i1) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let c1_ok = fb.icmp(ICmpPred::Ult, i1, n);
        fb.branch(c1_ok, l1_body, bridge);

        fb.switch_to_block(l1_body);
        let off1 = fb.binop(Opcode::Shl, InstFlags::NONE, i1, c1);
        let pf_i = fb.ptr_offset(pf, off1);
        let vf = fb.load(pf_i, TypeId::I16, 2);
        let pd_i = fb.ptr_offset(dst, off1);
        fb.store(pd_i, vf, 2);
        let i1_n = fb.binop(Opcode::Add, InstFlags::NONE, i1, c1);
        fb.jump(l1_hdr);
        fb.add_phi_incoming(i1_id, l1_body, i1_n);

        // Bridge: loads `p = *(ptr_slot)` (pointer!), then loads `bias = *(p)` (i16)!
        fb.switch_to_block(bridge);
        let loaded_p = fb.load(ptr_slot, TypeId::PTR, 8);
        let bias = fb.load(loaded_p, TypeId::I16, 2);
        fb.jump(l2_hdr);

        fb.switch_to_block(l2_hdr);
        let (i2_id, i2) = fb.phi(TypeId::I64, &[(bridge, c0)]);
        let (acc_id, acc) = fb.phi(TypeId::I32, &[(bridge, z32)]);
        let c2_ok = fb.icmp(ICmpPred::Ult, i2, n);
        fb.branch(c2_ok, l2_body, done);

        fb.switch_to_block(l2_body);
        let off2 = fb.binop(Opcode::Shl, InstFlags::NONE, i2, c1);
        let pd2 = fb.ptr_offset(dst, off2);
        let vd = fb.load(pd2, TypeId::I16, 2);
        let pw2 = fb.ptr_offset(pw, off2);
        let vw = fb.load(pw2, TypeId::I16, 2);
        let vd_b = fb.binop(Opcode::Add, InstFlags::NONE, vd, bias);
        let vd32 = fb.cast(Opcode::SExt, vd_b, TypeId::I32);
        let vw32 = fb.cast(Opcode::SExt, vw, TypeId::I32);
        let prod = fb.binop(Opcode::Mul, InstFlags::NONE, vd32, vw32);
        let acc_n = fb.binop(Opcode::Add, InstFlags::NONE, acc, prod);
        let i2_n = fb.binop(Opcode::Add, InstFlags::NONE, i2, c1);
        fb.jump(l2_hdr);
        fb.add_phi_incoming(i2_id, l2_body, i2_n);
        fb.add_phi_incoming(acc_id, l2_body, acc_n);

        fb.switch_to_block(done);
        fb.ret(&[acc]);
        fb.finish();
    }
    let main_f = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(main_f);
        let dst_slot = fb.create_slot(128, 8);
        let from_slot = fb.create_slot(128, 8);
        let bias_slot = fb.create_slot(8, 8);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let dst = fb.addr_of_slot(dst_slot);
        let from = fb.addr_of_slot(from_slot);
        let bptr = fb.addr_of_slot(bias_slot);
        let z8 = fb.const_int(TypeId::I8, 0);
        let c128 = fb.const_int(TypeId::I64, 128);
        // Zero `dst` (so `*(dst)` is NULL before L1!) and zero `from`, then store valid `bptr`
        // into `from[0..8]` and `17` into `*bptr`.
        fb.memset(dst, z8, c128, 8, false);
        fb.memset(from, z8, c128, 8, false);
        let c17 = fb.const_int(TypeId::I16, 17);
        fb.store(bptr, c17, 2);
        fb.store(from, bptr, 8);
        let pw = fb.addr_of_data(d_w);
        let cn = fb.const_int(TypeId::I64, 64);
        // Pass `ptr_slot == dst` (aliasing `dst` and initially NULL!):
        let r = fb
            .call(k, &[dst, from, dst, pw, cn], TypeId::I32, None, None)
            .unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let m = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    diff_check_pass(&m, &SimdLoopVecPass, main_f, &[], cfg, InterpConfig::default())
        .expect("Bug 6: guard_bridge must branch to fallback BEFORE speculative bridge Load");
}

