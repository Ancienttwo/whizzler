//! Short (`4..15`-byte) overlapping `V16I8` SIMD fast-skip tail for
//! [`ScanUnrollPass`](super::scan_unroll::ScanUnrollPass).
//!
//! Real-world byte-scan workloads such as `serde_json::ser::format_escaped_str_contents`
//! scan mostly short strings (`4..15` bytes, e.g. JSON object keys) that miss the 16-byte
//! main SIMD loop and otherwise fall through to a byte-at-a-time scalar loop.
//!
//! For `4 <= rem < 16` on `V16I8` plans, this helper emits two strictly in-bounds
//! overlapping loads packed into a single `V16I8` vector:
//! - `8 <= rem < 16`: `[0..8)` and `[rem-8..rem)` via two `I64` loads + `VecSplat`/`VecInsertLane`
//! - `4 <= rem < 8`:  `[0..4)` and `[rem-4..rem)` via two `I32` loads + `Or`/`Shl`/`VecSplat`
//!
//! Every lane of the resulting `V16I8` holds an actual byte from `[cur, cur + rem)`, and
//! every byte in `[cur, cur + rem)` appears in at least one lane. Because `BytePred` is
//! purely lane-independent, a zero `VecMovemask` proves the entire `4..15`-byte slice is
//! match-free (advancing directly to `cur + rem`), while any non-zero mask falls back to
//! `scalar_hdr` at `cur` to locate the exact first matching byte.

use wz_ir::{BlockId, ICmpPred, InstFlags, Opcode, TypeId, ValueFlags, ValueId};

use super::scan_unroll::{
    AddrIndexExt, BlockEmitter, BytePred, PredSplatEnv, emit_pred_vec, extend_idx,
};

/// Emits `neon_tail_check`, `short_check`, `short_8`, `short_4`, `short_eval`,
/// `short_hit`, `short_clear`, and populates `neon_done`'s `done_off` Phi for `V16I8`
/// fast-skip subloops, returning `done_off`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_short_v16_tail_and_done(
    em: &mut BlockEmitter<'_>,
    iv_ty: TypeId,
    addr_ext: AddrIndexExt,
    pred: &BytePred,
    env: &PredSplatEnv,
    movemask_ty: TypeId,
    neon_wide: BlockId,
    post_vec4_check: BlockId,
    cleanup1w_latch: BlockId,
    neon_tail_check: BlockId,
    short_check: BlockId,
    neon_done: BlockId,
    vec_iv_start: ValueId,
    rem: ValueId,
    base_ptr: ValueId,
    zero_mask: ValueId,
    v4_idx_next: ValueId,
    v4_rem_next: ValueId,
    v1_idx_next: ValueId,
    v1_rem_next: ValueId,
) -> ValueId {
    let short_8 = em.func.create_block();
    let short_4 = em.func.create_block();
    let short_eval = em.func.create_block();
    let short_hit = em.func.create_block();
    em.func.blocks[short_hit.index()].cold = true;
    let short_clear = em.func.create_block();

    // `neon_tail_check`: merges `< 16`-byte remainders from `post_vec4_check` and
    // `cleanup1w_latch`; routes `4..15` bytes to `short_check` and `0..3` to `neon_done`.
    em.bb = neon_tail_check;
    let (_, tail_idx) = em.phi(
        iv_ty,
        &[(post_vec4_check, v4_idx_next), (cleanup1w_latch, v1_idx_next)],
    );
    let (_, tail_rem) = em.phi(
        iv_ty,
        &[(post_vec4_check, v4_rem_next), (cleanup1w_latch, v1_rem_next)],
    );
    let c4_iv = em.const_int(iv_ty, 4);
    let tail_ge_4 = em.icmp(ICmpPred::Uge, tail_rem, c4_iv, TypeId::I1);
    em.branch(tail_ge_4, short_check, neon_done);

    // `short_check`: entered with `4 <= s_rem < 16` from `neon_wide` or `neon_tail_check`.
    em.bb = short_check;
    let (_, s_idx) = em.phi(
        iv_ty,
        &[(neon_wide, vec_iv_start), (neon_tail_check, tail_idx)],
    );
    let (_, s_rem) = em.phi(iv_ty, &[(neon_wide, rem), (neon_tail_check, tail_rem)]);
    let s_idx_ptr = extend_idx(em, s_idx, addr_ext);
    let p_cur = em.ptr_offset(base_ptr, s_idx_ptr);
    let s_rem_64 = if iv_ty == TypeId::I64 {
        s_rem
    } else {
        em.cast(Opcode::ZExt, s_rem, TypeId::I64)
    };
    let c8_iv = em.const_int(iv_ty, 8);
    let ge_8 = em.icmp(ICmpPred::Uge, s_rem, c8_iv, TypeId::I1);
    em.branch(ge_8, short_8, short_4);

    // `short_8`: `8 <= s_rem < 16` -> pack `[0..8)` and `[s_rem-8..s_rem)` into `V16I8`.
    em.bb = short_8;
    let lo8 = em.load(p_cur, TypeId::I64, 1);
    let c8_64 = em.const_int(TypeId::I64, 8);
    let off8 = em.binop(Opcode::Sub, InstFlags::NONE, s_rem_64, c8_64);
    let p_hi8 = em.ptr_offset(p_cur, off8);
    let hi8 = em.load(p_hi8, TypeId::I64, 1);
    let v_lo8 = em.vec_splat(lo8, TypeId::V128_I64);
    let v_pair8 = em
        .emit_val(
            Opcode::VecInsertLane,
            InstFlags::NONE,
            TypeId::V128_I64,
            ValueFlags::NONE,
            &[v_lo8.raw(), hi8.raw()],
            1,
        )
        .1;
    let v16_8 = em.cast(Opcode::Bitcast, v_pair8, TypeId::V128_I8);
    em.jump(short_eval);

    // `short_4`: `4 <= s_rem < 8` -> pack `[0..4)` and `[s_rem-4..s_rem)` into `V128_I8`.
    em.bb = short_4;
    let w0 = em.load(p_cur, TypeId::I32, 1);
    let c4_64 = em.const_int(TypeId::I64, 4);
    let off4 = em.binop(Opcode::Sub, InstFlags::NONE, s_rem_64, c4_64);
    let p_hi4 = em.ptr_offset(p_cur, off4);
    let w1 = em.load(p_hi4, TypeId::I32, 1);
    let z0 = em.cast(Opcode::ZExt, w0, TypeId::I64);
    let z1 = em.cast(Opcode::ZExt, w1, TypeId::I64);
    let c32_64 = em.const_int(TypeId::I64, 32);
    let hi32 = em.binop(Opcode::Shl, InstFlags::NONE, z1, c32_64);
    let packed4 = em.binop(Opcode::Or, InstFlags::NONE, z0, hi32);
    let v_pair4 = em.vec_splat(packed4, TypeId::V128_I64);
    let v16_4 = em.cast(Opcode::Bitcast, v_pair4, TypeId::V128_I8);
    em.jump(short_eval);

    // `short_eval`: evaluate elementwise predicate across all 16 lanes.
    em.bb = short_eval;
    let (_, v_short) = em.phi(TypeId::V128_I8, &[(short_8, v16_8), (short_4, v16_4)]);
    let m_short = emit_pred_vec(em, pred, v_short, env);
    let k_short = em.vec_movemask(m_short, movemask_ty);
    let hit = em.icmp(ICmpPred::Ne, k_short, zero_mask, TypeId::I1);
    em.branch(hit, short_hit, short_clear);
    em.func.set_branch_weight(short_eval, 1, 1000);

    // `short_hit`: fall back to `scalar_hdr` at `s_idx` for exact first-match index.
    em.bb = short_hit;
    em.jump(neon_done);

    // `short_clear`: entire `4..15`-byte slice is match-free; advance to `s_idx + s_rem`.
    em.bb = short_clear;
    let end_off = em.binop(Opcode::Add, InstFlags::NONE, s_idx, s_rem);
    em.jump(neon_done);

    // `neon_done`: merge final offset before reconstructing `scalar_hdr` IV.
    em.bb = neon_done;
    let (_, done_off) = em.phi(
        iv_ty,
        &[
            (neon_tail_check, tail_idx),
            (short_hit, s_idx),
            (short_clear, end_off),
        ],
    );
    done_off
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, DataSection, FunctionMeta, ICmpPred, InstFlags, InterpConfig, InterpValue,
        Linkage, ModuleBuilder, Opcode, TypeId, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::ScanUnrollPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    fn json_escape_lut() -> Vec<u8> {
        let mut lut = vec![0u8; 256];
        for b in 0..32u8 {
            lut[b as usize] = b'u';
        }
        lut[b'"' as usize] = b'"';
        lut[b'\\' as usize] = b'\\';
        lut
    }

    #[test]
    fn short_v16_fast_skip_is_bit_exact_across_lengths_0_to_36_and_escape_positions() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cases: Vec<Vec<u8>> = Vec::new();
        for len in 0..=36usize {
            cases.push(vec![b'a'; len]);
            for pos in [0usize, len / 2, len.saturating_sub(1)] {
                if pos < len {
                    let mut buf = vec![b'x'; len];
                    buf[pos] = if pos % 3 == 0 { b'"' } else if pos % 3 == 1 { b'\\' } else { 0x0a };
                    cases.push(buf);
                }
            }
            if len >= 2 {
                let mut buf = vec![b'z'; len];
                buf[0] = b'"';
                buf[len - 1] = b'\\';
                cases.push(buf);
            }
        }

        let mut checked_insert = false;
        for (ci, buf) in cases.iter().enumerate() {
            let len = buf.len();
            let mut mb = ModuleBuilder::new(target);
            let lut_id = mb.add_data("SHORT_ESCAPE_LUT", 1, DataSection::Rodata, json_escape_lut());
            let data_id = mb.add_data(format!("CASE_{ci}"), 1, DataSection::Rodata, buf.clone());
            let mut meta = FunctionMeta::new(target.features);
            meta.linkage = Linkage::Internal;
            let fid = mb.declare_function_with_meta(
                "escape_hash",
                wz_ir::Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
                meta,
            );
            {
                let mut fb = mb.build_function(fid);
                let entry = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let slow = fb.create_block();
                let common_latch = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(entry);
                let p = fb.param(0);
                let l = fb.param(1);
                let lut = fb.addr_of_data(lut_id);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c31 = fb.const_int(TypeId::I64, 31);
                let c0_8 = fb.const_int(TypeId::I8, 0);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
                let (acc_phi, acc) = fb.phi(TypeId::I64, &[(entry, c0)]);
                let in_bounds = fb.icmp(ICmpPred::Ult, i, l);
                fb.branch(in_bounds, body, exit);

                fb.switch_to_block(body);
                let bp = fb.ptr_offset(p, i);
                let b = fb.load(bp, TypeId::I8, 1);
                let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
                let ep = fb.ptr_offset(lut, b64);
                let esc = fb.load(ep, TypeId::I8, 1);
                let is_esc = fb.icmp(ICmpPred::Ne, esc, c0_8);
                fb.branch(is_esc, slow, common_latch);

                fb.switch_to_block(slow);
                let esc64 = fb.cast(Opcode::ZExt, esc, TypeId::I64);
                let acc_mul = fb.binop(Opcode::Mul, InstFlags::NONE, acc, c31);
                let acc_i = fb.binop(Opcode::Add, InstFlags::NONE, acc_mul, i);
                let acc_slow = fb.binop(Opcode::Xor, InstFlags::NONE, acc_i, esc64);
                fb.jump(common_latch);

                fb.switch_to_block(common_latch);
                let (_, acc_next) = fb.phi(TypeId::I64, &[(body, acc), (slow, acc_slow)]);
                let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i, c1);
                fb.jump(hdr);
                fb.add_phi_incoming(i_phi, common_latch, i_next);
                fb.add_phi_incoming(acc_phi, common_latch, acc_next);

                fb.switch_to_block(exit);
                let final_acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, i);
                fb.ret(&[final_acc]);
                fb.finish();
            }
            let drv = mb.declare_function("drv", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
            {
                let mut fb = mb.build_function(drv);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let l = fb.param(0);
                let base = fb.addr_of_data(data_id);
                let r = fb.call(fid, &[base, l], TypeId::I64, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            let module = mb.finish();
            verify_module(&module).unwrap();
            let mut pipe = OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(ScanUnrollPass);
            let after = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                drv,
                &[InterpValue::i64(len as i64)],
                InterpConfig::default(),
            )
            .unwrap_or_else(|e| panic!("mismatch at len={len}, buf={buf:?}: {e}"));
            if !checked_insert {
                let f = after.defined_func(fid).unwrap();
                assert!(f.insts.iter().any(|i| i.op == Opcode::VecInsertLane));
                assert!(f.insts.iter().any(|i| i.op == Opcode::VecSplat));
                checked_insert = true;
            }
        }
    }
}
