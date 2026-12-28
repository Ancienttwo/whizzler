//! Extended portable `simd_*` intrinsic lowering (`simd_carryless_mul`,
//! `simd_funnel_shl`, `simd_funnel_shr`) split out from `simd.rs` so the
//! legacy `simd.rs` stays under its line budget.

use rustc_abi::{Align, Size};
use rustc_codegen_ssa::diagnostics::InvalidMonomorphization;
use rustc_codegen_ssa::mir::IntrinsicResult;
use rustc_codegen_ssa::mir::operand::OperandRef;
use rustc_codegen_ssa::traits::{BuilderMethods, ConstCodegenMethods};
use rustc_middle::ty::layout::{HasTyCtxt, TyAndLayout};
use rustc_span::{Span, Symbol};
use wz_ir::{ICmpPred, InstFlags, Opcode, TypeId, ValueId};

use crate::builder::WzBuilder;
use crate::repr::{WzType, WzValue};
use crate::simd::{
    SimdShape, finish_simd_result, is_int_or_uint, pack_lanes, read_simd_val, simd_err,
    unpack_lanes,
};

/// Minimal IR emission sink shared between [`WzBuilder`] lowering and pure
/// `wz-ir` unit tests (verified via `wz_ir::verify_module` and evaluated via
/// `wz_ir::Interpreter`).
trait CarrylessIrSink {
    fn const_one(&mut self, ty: TypeId) -> ValueId;
    fn binop(&mut self, op: Opcode, ty: TypeId, lhs: ValueId, rhs: ValueId) -> ValueId;
    fn unop(&mut self, op: Opcode, ty: TypeId, val: ValueId) -> ValueId;
}

impl CarrylessIrSink for WzBuilder<'_, '_> {
    fn const_one(&mut self, ty: TypeId) -> ValueId {
        if let Some((_, lane, _)) = ty.vec_info() {
            let one_s = self.hoist_const_int(lane.scalar_type(), 1);
            self.emit_inst(Opcode::VecSplat, ty, &[one_s.raw()], 0, InstFlags::NONE)
        } else {
            self.hoist_const_int(ty, 1)
        }
    }

    fn binop(&mut self, op: Opcode, ty: TypeId, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.emit_inst(op, ty, &[lhs.raw(), rhs.raw()], 0, InstFlags::NONE)
    }

    fn unop(&mut self, op: Opcode, ty: TypeId, val: ValueId) -> ValueId {
        self.emit_inst(op, ty, &[val.raw()], 0, InstFlags::NONE)
    }
}

/// Emits branchless GF(2) carryless multiplication across all lanes of an
/// integer scalar or native SIMD vector (`V128`/`V256`/`V512`):
///
/// ```text
/// acc = a & -(b & 1)
/// for _ in 1..lane_bits {
///     a <<= 1;
///     b >>= 1; // logical
///     acc ^= a & -(b & 1);
/// }
/// ```
///
/// Using iterative shift-by-1 requires only a single splat constant (`1`),
/// executes completely branchlessly across every lane in parallel on x86-64,
/// AArch64, and Wasm32, and constant-folds cleanly in `wz-opt`.
fn emit_carryless_mul_unrolled<S: CarrylessIrSink>(
    sink: &mut S,
    ty: TypeId,
    lane_bits: u32,
    a: ValueId,
    b: ValueId,
) -> ValueId {
    let one = sink.const_one(ty);
    let mut cur_a = a;
    let mut cur_b = b;

    let bit0 = sink.binop(Opcode::And, ty, cur_b, one);
    let mask0 = sink.unop(Opcode::Neg, ty, bit0);
    let mut acc = sink.binop(Opcode::And, ty, cur_a, mask0);

    for _ in 1..lane_bits {
        cur_a = sink.binop(Opcode::Shl, ty, cur_a, one);
        cur_b = sink.binop(Opcode::LShr, ty, cur_b, one);
        let bit = sink.binop(Opcode::And, ty, cur_b, one);
        let mask = sink.unop(Opcode::Neg, ty, bit);
        let term = sink.binop(Opcode::And, ty, cur_a, mask);
        acc = sink.binop(Opcode::Xor, ty, acc, term);
    }
    acc
}

/// Emits a compact 128-iteration loop for `i128`/`u128` scalar lanes so wide
/// `Simd<u128, N>` vectors stay compact in IR while remaining 100% portable.
fn emit_scalar_i128_carryless_mul(bx: &mut WzBuilder<'_, '_>, a: ValueId, b: ValueId) -> ValueId {
    let a_slot = bx.alloca(Size::from_bytes(16), Align::from_bytes(16).unwrap());
    let b_slot = bx.alloca(Size::from_bytes(16), Align::from_bytes(16).unwrap());
    let acc_slot = bx.alloca(Size::from_bytes(16), Align::from_bytes(16).unwrap());
    let i_slot = bx.alloca(Size::from_bytes(4), crate::rustc_compat::ALIGN_4);

    let zero128 = bx.hoist_const_i128(0);
    let one128 = bx.hoist_const_i128(1);
    bx.store(bx.ssa(a, TypeId::I128), a_slot, Align::from_bytes(16).unwrap());
    bx.store(bx.ssa(b, TypeId::I128), b_slot, Align::from_bytes(16).unwrap());
    bx.store(bx.ssa(zero128, TypeId::I128), acc_slot, Align::from_bytes(16).unwrap());
    let cnt0 = bx.const_i32(128);
    bx.store(cnt0, i_slot, crate::rustc_compat::ALIGN_4);

    let hdr_bb = bx.append_sibling_block("clmul128_hdr");
    let body_bb = bx.append_sibling_block("clmul128_body");
    let done_bb = bx.append_sibling_block("clmul128_done");
    bx.br(hdr_bb);

    bx.switch_to_block(hdr_bb);
    let cur_i_w = bx.load(WzType::Ir(TypeId::I32), i_slot, crate::rustc_compat::ALIGN_4);
    let cur_i = bx.ensure_scalar(cur_i_w, TypeId::I32);
    let zero32 = bx.hoist_const_int(TypeId::I32, 0);
    let cont = bx.emit_inst(
        Opcode::ICmp,
        TypeId::I1,
        &[cur_i.raw(), zero32.raw()],
        ICmpPred::Ne as u16,
        InstFlags::NONE,
    );
    bx.cond_br(bx.ssa(cont, TypeId::I1), body_bb, done_bb);

    bx.switch_to_block(body_bb);
    let cur_a_w = bx.load(WzType::Ir(TypeId::I128), a_slot, Align::from_bytes(16).unwrap());
    let cur_b_w = bx.load(WzType::Ir(TypeId::I128), b_slot, Align::from_bytes(16).unwrap());
    let cur_acc_w = bx.load(WzType::Ir(TypeId::I128), acc_slot, Align::from_bytes(16).unwrap());
    let cur_a = bx.ensure_scalar(cur_a_w, TypeId::I128);
    let cur_b = bx.ensure_scalar(cur_b_w, TypeId::I128);
    let cur_acc = bx.ensure_scalar(cur_acc_w, TypeId::I128);

    let bit = bx.emit_inst(Opcode::And, TypeId::I128, &[cur_b.raw(), one128.raw()], 0, InstFlags::NONE);
    let mask = bx.emit_inst(Opcode::Neg, TypeId::I128, &[bit.raw()], 0, InstFlags::NONE);
    let term = bx.emit_inst(Opcode::And, TypeId::I128, &[cur_a.raw(), mask.raw()], 0, InstFlags::NONE);
    let next_acc = bx.emit_inst(Opcode::Xor, TypeId::I128, &[cur_acc.raw(), term.raw()], 0, InstFlags::NONE);
    let next_a = bx.emit_inst(Opcode::Shl, TypeId::I128, &[cur_a.raw(), one128.raw()], 0, InstFlags::NONE);
    let next_b = bx.emit_inst(Opcode::LShr, TypeId::I128, &[cur_b.raw(), one128.raw()], 0, InstFlags::NONE);
    let one32 = bx.hoist_const_int(TypeId::I32, 1);
    let next_i = bx.emit_inst(Opcode::Sub, TypeId::I32, &[cur_i.raw(), one32.raw()], 0, InstFlags::NONE);

    bx.store(bx.ssa(next_a, TypeId::I128), a_slot, Align::from_bytes(16).unwrap());
    bx.store(bx.ssa(next_b, TypeId::I128), b_slot, Align::from_bytes(16).unwrap());
    bx.store(bx.ssa(next_acc, TypeId::I128), acc_slot, Align::from_bytes(16).unwrap());
    bx.store(bx.ssa(next_i, TypeId::I32), i_slot, crate::rustc_compat::ALIGN_4);
    bx.br(hdr_bb);

    bx.switch_to_block(done_bb);
    let res_w = bx.load(WzType::Ir(TypeId::I128), acc_slot, Align::from_bytes(16).unwrap());
    bx.ensure_scalar(res_w, TypeId::I128)
}

/// Lowers `core::intrinsics::simd::simd_carryless_mul<T>(a: T, b: T) -> T`
/// for all integer SIMD lane widths (`u8`/`i8`, `u16`/`i16`, `u32`/`i32`,
/// `u64`/`i64`, `u128`/`i128`, `usize`/`isize`) and all vector lengths.
pub(crate) fn codegen_simd_carryless_mul<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    name: Symbol,
    args: &[OperandRef<'tcx, WzValue>],
    result_layout: TyAndLayout<'tcx>,
    span: Span,
) -> Option<IntrinsicResult<'tcx, WzValue>> {
    let in_ty = args[0].layout.ty;
    let (_, in_elem) = in_ty.simd_size_and_type(bx.tcx());
    if !is_int_or_uint(in_elem) {
        return simd_err(
            bx,
            InvalidMonomorphization::UnsupportedOperation {
                span,
                name,
                in_ty,
                in_elem,
            },
            result_layout,
        );
    }

    let shape = SimdShape::from_layout(bx, args[0].layout)?;
    let lhs_raw = read_simd_val(bx, args[0], shape);
    let rhs_raw = read_simd_val(bx, args[1], shape);
    let lane_bits = u32::from(shape.elem_ir.int_bits().unwrap_or(32));

    let res = if let Some(vty) = shape.native_vec_ty()
        && vty.is_int_vec()
    {
        let va = bx.ensure_scalar(lhs_raw, vty);
        let vb = bx.ensure_scalar(rhs_raw, vty);
        let prod = emit_carryless_mul_unrolled(bx, vty, lane_bits, va, vb);
        bx.ssa(prod, vty)
    } else {
        let la = unpack_lanes(bx, lhs_raw, shape);
        let lb = unpack_lanes(bx, rhs_raw, shape);
        let mut out = Vec::with_capacity(la.len());
        for (a_lane, b_lane) in la.into_iter().zip(lb) {
            let prod = if shape.elem_ir == TypeId::I128 {
                emit_scalar_i128_carryless_mul(bx, a_lane, b_lane)
            } else {
                emit_carryless_mul_unrolled(bx, shape.elem_ir, lane_bits, a_lane, b_lane)
            };
            out.push(prod);
        }
        pack_lanes(bx, &out, shape)
    };

    Some(finish_simd_result(bx, res, result_layout))
}

/// Lowers `simd_funnel_shl` / `simd_funnel_shr` (moved from `simd.rs`).
pub(crate) fn codegen_simd_funnel_shift<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    name: Symbol,
    is_left: bool,
    args: &[OperandRef<'tcx, WzValue>],
    result_layout: TyAndLayout<'tcx>,
    span: Span,
) -> Option<IntrinsicResult<'tcx, WzValue>> {
    let in_ty = args[0].layout.ty;
    let (_, in_elem) = in_ty.simd_size_and_type(bx.tcx());
    if !is_int_or_uint(in_elem) {
        return simd_err(
            bx,
            InvalidMonomorphization::UnsupportedOperation {
                span,
                name,
                in_ty,
                in_elem,
            },
            result_layout,
        );
    }
    let shape = SimdShape::from_layout(bx, args[0].layout)?;
    let va_raw = read_simd_val(bx, args[0], shape);
    let vb_raw = read_simd_val(bx, args[1], shape);
    let vs_raw = read_simd_val(bx, args[2], shape);
    let a = unpack_lanes(bx, va_raw, shape);
    let b = unpack_lanes(bx, vb_raw, shape);
    let sh = unpack_lanes(bx, vs_raw, shape);
    let bits = u64::from(shape.elem_ir.int_bits().unwrap_or(32));
    let mask_c = bx.hoist_const_int(shape.elem_ir, bits - 1);
    let one_c = bx.hoist_const_int(shape.elem_ir, 1);
    let mut out = Vec::with_capacity(a.len());
    for ((va, vb), vs) in a.into_iter().zip(b).zip(sh) {
        // `k` is in `0..bits`, so `(bits - 1) - k` is strictly in `0..bits`.
        // Splitting the complementary shift into a shift by 1 followed by a shift
        // by `(bits - 1) - k` never shifts by `bits` (avoiding Poison when `k == 0`)
        // and naturally produces 0 for the complementary half at `k == 0`.
        let k = bx.emit_inst(Opcode::And, shape.elem_ir, &[vs.raw(), mask_c.raw()], 0, InstFlags::NONE);
        let inv_k_m1 = bx.emit_inst(
            Opcode::Sub,
            shape.elem_ir,
            &[mask_c.raw(), k.raw()],
            0,
            InstFlags::NONE,
        );
        let shifted = if is_left {
            let hi = bx.emit_inst(Opcode::Shl, shape.elem_ir, &[va.raw(), k.raw()], 0, InstFlags::NONE);
            let vb_s1 = bx.emit_inst(
                Opcode::LShr,
                shape.elem_ir,
                &[vb.raw(), one_c.raw()],
                0,
                InstFlags::NONE,
            );
            let lo = bx.emit_inst(
                Opcode::LShr,
                shape.elem_ir,
                &[vb_s1.raw(), inv_k_m1.raw()],
                0,
                InstFlags::NONE,
            );
            bx.emit_inst(Opcode::Or, shape.elem_ir, &[hi.raw(), lo.raw()], 0, InstFlags::NONE)
        } else {
            let lo = bx.emit_inst(Opcode::LShr, shape.elem_ir, &[vb.raw(), k.raw()], 0, InstFlags::NONE);
            let va_s1 = bx.emit_inst(
                Opcode::Shl,
                shape.elem_ir,
                &[va.raw(), one_c.raw()],
                0,
                InstFlags::NONE,
            );
            let hi = bx.emit_inst(
                Opcode::Shl,
                shape.elem_ir,
                &[va_s1.raw(), inv_k_m1.raw()],
                0,
                InstFlags::NONE,
            );
            bx.emit_inst(Opcode::Or, shape.elem_ir, &[hi.raw(), lo.raw()], 0, InstFlags::NONE)
        };
        out.push(shifted);
    }
    let res = pack_lanes(bx, &out, shape);
    Some(finish_simd_result(bx, res, result_layout))
}

#[cfg(test)]
mod tests {
    use super::{CarrylessIrSink, emit_carryless_mul_unrolled};
    use wz_ir::{
        CallingConv, FunctionBuilder, InstFlags, InterpConfig, InterpStatus, InterpValue,
        Interpreter, LaneType, ModuleBuilder, Opcode, TargetSpec, TypeId, ValueId, VecWidth,
        verify_module,
    };

    impl CarrylessIrSink for FunctionBuilder<'_> {
        fn const_one(&mut self, ty: TypeId) -> ValueId {
            if let Some((_, lane, _)) = ty.vec_info() {
                let s = self.const_int(lane.scalar_type(), 1);
                self.vec_splat(s, ty)
            } else {
                self.const_int(ty, 1)
            }
        }

        fn binop(&mut self, op: Opcode, _ty: TypeId, lhs: ValueId, rhs: ValueId) -> ValueId {
            FunctionBuilder::binop(self, op, InstFlags::NONE, lhs, rhs)
        }

        fn unop(&mut self, op: Opcode, _ty: TypeId, val: ValueId) -> ValueId {
            FunctionBuilder::unop(self, op, InstFlags::NONE, val)
        }
    }

    fn ref_clmul(a: u64, b: u64, bits: u32) -> u64 {
        let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let mut acc = 0u64;
        for bit in 0..bits {
            if ((b >> bit) & 1) != 0 {
                acc ^= (a.wrapping_shl(bit)) & mask;
            }
        }
        acc & mask
    }

    fn eval_vec_clmul(vty: TypeId, a_bytes: &[u8], b_bytes: &[u8]) -> [u8; 64] {
        let (_, lane, _) = vty.vec_info().expect("vector type");
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("clmul_test", vec![], vec![vty], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let va = fb.const_vec(vty, a_bytes);
            let vb = fb.const_vec(vty, b_bytes);
            let res = emit_carryless_mul_unrolled(&mut fb, vty, lane.bits(), va, vb);
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).expect("carryless mul IR must verify");
        let mut interp = Interpreter::new(&module, InterpConfig::default());
        let out = interp.run(fid, &[]).expect("interpreter must succeed");
        let InterpStatus::Returned(vals) = out.status else {
            panic!("expected Returned, got {:?}", out.status);
        };
        let InterpValue::Vec { bytes, .. } = vals[0] else {
            panic!("expected InterpValue::Vec, got {:?}", vals[0]);
        };
        bytes
    }

    #[test]
    fn carryless_mul_vector_ir_matches_gf2_polynomial_product_all_widths() {
        // u8x16 (`V128_I8`): includes (x+1)*(x+1) = x^2+1, overflow truncation, 0, 0xFF.
        let a8: [u8; 16] = [
            0x03, 0x05, 0x80, 0xFF, 0x00, 0x01, 0x57, 0x13,
            0xA5, 0x5A, 0x0F, 0xF0, 0x11, 0x22, 0x33, 0x44,
        ];
        let b8: [u8; 16] = [
            0x03, 0x03, 0x02, 0xFF, 0xAB, 0xCD, 0x83, 0x07,
            0x3C, 0xC3, 0x0F, 0x11, 0x01, 0x02, 0x04, 0x08,
        ];
        let got8 = eval_vec_clmul(TypeId::V128_I8, &a8, &b8);
        for i in 0..16 {
            let exp = ref_clmul(u64::from(a8[i]), u64::from(b8[i]), 8) as u8;
            assert_eq!(got8[i], exp, "V128_I8 lane {i}");
        }

        // u16x8 (`V128_I16`)
        let a16: [u16; 8] = [0x0003, 0x0123, 0x8000, 0xFFFF, 0x0000, 0x1357, 0xCAFE, 0xBEEF];
        let b16: [u16; 8] = [0x0003, 0x0456, 0x0002, 0x0001, 0xDEAD, 0x2468, 0x00FF, 0x1021];
        let mut a16_b = [0u8; 16];
        let mut b16_b = [0u8; 16];
        for i in 0..8 {
            a16_b[2 * i..2 * i + 2].copy_from_slice(&a16[i].to_le_bytes());
            b16_b[2 * i..2 * i + 2].copy_from_slice(&b16[i].to_le_bytes());
        }
        let got16 = eval_vec_clmul(TypeId::V128_I16, &a16_b, &b16_b);
        for i in 0..8 {
            let lane = u16::from_le_bytes([got16[2 * i], got16[2 * i + 1]]);
            let exp = ref_clmul(u64::from(a16[i]), u64::from(b16[i]), 16) as u16;
            assert_eq!(lane, exp, "V128_I16 lane {i}");
        }

        // u32x8 (`V256_I32`)
        let a32: [u32; 8] = [
            0x0000_0003,
            0xDEAD_BEEF,
            0x8000_0000,
            0xFFFF_FFFF,
            0x0123_4567,
            0x0000_0000,
            0x04C1_1DB7,
            0x1EDC_6F41,
        ];
        let b32: [u32; 8] = [
            0x0000_0003,
            0xCAFE_BABE,
            0x0000_0002,
            0x0000_0001,
            0x89AB_CDEF,
            0x1234_5678,
            0x0000_001D,
            0x0001_0001,
        ];
        let mut a32_b = [0u8; 32];
        let mut b32_b = [0u8; 32];
        for i in 0..8 {
            a32_b[4 * i..4 * i + 4].copy_from_slice(&a32[i].to_le_bytes());
            b32_b[4 * i..4 * i + 4].copy_from_slice(&b32[i].to_le_bytes());
        }
        let got32 = eval_vec_clmul(TypeId::vec(VecWidth::V256, LaneType::I32), &a32_b, &b32_b);
        for i in 0..8 {
            let lane = u32::from_le_bytes(got32[4 * i..4 * i + 4].try_into().unwrap());
            let exp = ref_clmul(u64::from(a32[i]), u64::from(b32[i]), 32) as u32;
            assert_eq!(lane, exp, "V256_I32 lane {i}");
        }

        // u64x2 (`V128_I64`)
        let a64: [u64; 2] = [0x0123_4567_89AB_CDEF, 0x8000_0000_0000_0001];
        let b64: [u64; 2] = [0xFEDC_BA98_7654_3210, 0x0000_0000_0000_0003];
        let mut a64_b = [0u8; 16];
        let mut b64_b = [0u8; 16];
        for i in 0..2 {
            a64_b[8 * i..8 * i + 8].copy_from_slice(&a64[i].to_le_bytes());
            b64_b[8 * i..8 * i + 8].copy_from_slice(&b64[i].to_le_bytes());
        }
        let got64 = eval_vec_clmul(TypeId::V128_I64, &a64_b, &b64_b);
        for i in 0..2 {
            let lane = u64::from_le_bytes(got64[8 * i..8 * i + 8].try_into().unwrap());
            let exp = ref_clmul(a64[i], b64[i], 64);
            assert_eq!(lane, exp, "V128_I64 lane {i}");
        }
    }
}
