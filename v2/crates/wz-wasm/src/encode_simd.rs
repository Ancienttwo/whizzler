//! Binary encoder for WebAssembly fixed-width SIMD128 (`0xFD`), Relaxed SIMD
//! (`0xFD 0x100..=0x113`), and Threads / Atomics (`0xFE`) instructions.

use crate::encode::MemArg;
use crate::leb128::write_uleb128_u32;

/// WebAssembly `0xFD` SIMD128 and Relaxed-SIMD instructions.
#[derive(Clone, Debug, PartialEq)]
pub enum SimdOp {
    // --- Memory loads & stores ---
    V128Load(MemArg),
    V128Load8x8S(MemArg),
    V128Load8x8U(MemArg),
    V128Load16x4S(MemArg),
    V128Load16x4U(MemArg),
    V128Load32x2S(MemArg),
    V128Load32x2U(MemArg),
    V128Load8Splat(MemArg),
    V128Load16Splat(MemArg),
    V128Load32Splat(MemArg),
    V128Load64Splat(MemArg),
    V128Load32Zero(MemArg),
    V128Load64Zero(MemArg),
    V128Store(MemArg),
    V128Load8Lane(MemArg, u8),
    V128Load16Lane(MemArg, u8),
    V128Load32Lane(MemArg, u8),
    V128Load64Lane(MemArg, u8),
    V128Store8Lane(MemArg, u8),
    V128Store16Lane(MemArg, u8),
    V128Store32Lane(MemArg, u8),
    V128Store64Lane(MemArg, u8),

    // --- Const / Shuffle / Swizzle / Splat / Extract / Replace ---
    V128Const([u8; 16]),
    I8x16Shuffle([u8; 16]),
    I8x16Swizzle,
    I8x16Splat,
    I16x8Splat,
    I32x4Splat,
    I64x2Splat,
    F32x4Splat,
    F64x2Splat,
    I8x16ExtractLaneS(u8),
    I8x16ExtractLaneU(u8),
    I8x16ReplaceLane(u8),
    I16x8ExtractLaneS(u8),
    I16x8ExtractLaneU(u8),
    I16x8ReplaceLane(u8),
    I32x4ExtractLane(u8),
    I32x4ReplaceLane(u8),
    I64x2ExtractLane(u8),
    I64x2ReplaceLane(u8),
    F32x4ExtractLane(u8),
    F32x4ReplaceLane(u8),
    F64x2ExtractLane(u8),
    F64x2ReplaceLane(u8),

    // --- Comparisons ---
    I8x16Eq,
    I8x16Ne,
    I8x16LtS,
    I8x16LtU,
    I8x16GtS,
    I8x16GtU,
    I8x16LeS,
    I8x16LeU,
    I8x16GeS,
    I8x16GeU,
    I16x8Eq,
    I16x8Ne,
    I16x8LtS,
    I16x8LtU,
    I16x8GtS,
    I16x8GtU,
    I16x8LeS,
    I16x8LeU,
    I16x8GeS,
    I16x8GeU,
    I32x4Eq,
    I32x4Ne,
    I32x4LtS,
    I32x4LtU,
    I32x4GtS,
    I32x4GtU,
    I32x4LeS,
    I32x4LeU,
    I32x4GeS,
    I32x4GeU,
    I64x2Eq,
    I64x2Ne,
    I64x2LtS,
    I64x2GtS,
    I64x2LeS,
    I64x2GeS,
    F32x4Eq,
    F32x4Ne,
    F32x4Lt,
    F32x4Gt,
    F32x4Le,
    F32x4Ge,
    F64x2Eq,
    F64x2Ne,
    F64x2Lt,
    F64x2Gt,
    F64x2Le,
    F64x2Ge,

    // --- Bitwise & Test ---
    V128Not,
    V128And,
    V128Andnot,
    V128Or,
    V128Xor,
    V128Bitselect,
    V128AnyTrue,

    // --- Float demote / promote ---
    F32x4DemoteF64x2Zero,
    F64x2PromoteLowF32x4,

    // --- i8x16 ---
    I8x16Abs,
    I8x16Neg,
    I8x16Popcnt,
    I8x16AllTrue,
    I8x16Bitmask,
    I8x16NarrowI16x8S,
    I8x16NarrowI16x8U,
    I8x16Shl,
    I8x16ShrS,
    I8x16ShrU,
    I8x16Add,
    I8x16AddSatS,
    I8x16AddSatU,
    I8x16Sub,
    I8x16SubSatS,
    I8x16SubSatU,
    I8x16MinS,
    I8x16MinU,
    I8x16MaxS,
    I8x16MaxU,
    I8x16AvgrU,

    // --- Pairwise extadd ---
    I16x8ExtaddPairwiseI8x16S,
    I16x8ExtaddPairwiseI8x16U,
    I32x4ExtaddPairwiseI16x8S,
    I32x4ExtaddPairwiseI16x8U,

    // --- i16x8 ---
    I16x8Abs,
    I16x8Neg,
    I16x8Q15mulrSatS,
    I16x8AllTrue,
    I16x8Bitmask,
    I16x8NarrowI32x4S,
    I16x8NarrowI32x4U,
    I16x8ExtendLowI8x16S,
    I16x8ExtendHighI8x16S,
    I16x8ExtendLowI8x16U,
    I16x8ExtendHighI8x16U,
    I16x8Shl,
    I16x8ShrS,
    I16x8ShrU,
    I16x8Add,
    I16x8AddSatS,
    I16x8AddSatU,
    I16x8Sub,
    I16x8SubSatS,
    I16x8SubSatU,
    I16x8Mul,
    I16x8MinS,
    I16x8MinU,
    I16x8MaxS,
    I16x8MaxU,
    I16x8AvgrU,
    I16x8ExtmulLowI8x16S,
    I16x8ExtmulHighI8x16S,
    I16x8ExtmulLowI8x16U,
    I16x8ExtmulHighI8x16U,

    // --- i32x4 ---
    I32x4Abs,
    I32x4Neg,
    I32x4AllTrue,
    I32x4Bitmask,
    I32x4ExtendLowI16x8S,
    I32x4ExtendHighI16x8S,
    I32x4ExtendLowI16x8U,
    I32x4ExtendHighI16x8U,
    I32x4Shl,
    I32x4ShrS,
    I32x4ShrU,
    I32x4Add,
    I32x4Sub,
    I32x4Mul,
    I32x4MinS,
    I32x4MinU,
    I32x4MaxS,
    I32x4MaxU,
    I32x4DotI16x8S,
    I32x4ExtmulLowI16x8S,
    I32x4ExtmulHighI16x8S,
    I32x4ExtmulLowI16x8U,
    I32x4ExtmulHighI16x8U,

    // --- i64x2 ---
    I64x2Abs,
    I64x2Neg,
    I64x2AllTrue,
    I64x2Bitmask,
    I64x2ExtendLowI32x4S,
    I64x2ExtendHighI32x4S,
    I64x2ExtendLowI32x4U,
    I64x2ExtendHighI32x4U,
    I64x2Shl,
    I64x2ShrS,
    I64x2ShrU,
    I64x2Add,
    I64x2Sub,
    I64x2Mul,
    I64x2ExtmulLowI32x4S,
    I64x2ExtmulHighI32x4S,
    I64x2ExtmulLowI32x4U,
    I64x2ExtmulHighI32x4U,

    // --- f32x4 ---
    F32x4Ceil,
    F32x4Floor,
    F32x4Trunc,
    F32x4Nearest,
    F32x4Abs,
    F32x4Neg,
    F32x4Sqrt,
    F32x4Add,
    F32x4Sub,
    F32x4Mul,
    F32x4Div,
    F32x4Min,
    F32x4Max,
    F32x4Pmin,
    F32x4Pmax,

    // --- f64x2 ---
    F64x2Ceil,
    F64x2Floor,
    F64x2Trunc,
    F64x2Nearest,
    F64x2Abs,
    F64x2Neg,
    F64x2Sqrt,
    F64x2Add,
    F64x2Sub,
    F64x2Mul,
    F64x2Div,
    F64x2Min,
    F64x2Max,
    F64x2Pmin,
    F64x2Pmax,

    // --- Float/Int conversions ---
    I32x4TruncSatF32x4S,
    I32x4TruncSatF32x4U,
    F32x4ConvertI32x4S,
    F32x4ConvertI32x4U,
    I32x4TruncSatF64x2SZero,
    I32x4TruncSatF64x2UZero,
    F64x2ConvertLowI32x4S,
    F64x2ConvertLowI32x4U,

    // --- Relaxed SIMD (0xFD 0x100..=0x113) ---
    I8x16RelaxedSwizzle,
    I32x4RelaxedTruncF32x4S,
    I32x4RelaxedTruncF32x4U,
    I32x4RelaxedTruncF64x2SZero,
    I32x4RelaxedTruncF64x2UZero,
    F32x4RelaxedMadd,
    F32x4RelaxedNmadd,
    F64x2RelaxedMadd,
    F64x2RelaxedNmadd,
    I8x16RelaxedLaneselect,
    I16x8RelaxedLaneselect,
    I32x4RelaxedLaneselect,
    I64x2RelaxedLaneselect,
    F32x4RelaxedMin,
    F32x4RelaxedMax,
    F64x2RelaxedMin,
    F64x2RelaxedMax,
    I16x8RelaxedQ15mulrS,
    I16x8RelaxedDotI8x16I7x16S,
    I32x4RelaxedDotI8x16I7x16AddS,
}

/// WebAssembly `0xFE` Threads / Atomics instructions.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AtomicOp {
    MemoryAtomicNotify(MemArg),
    MemoryAtomicWait32(MemArg),
    MemoryAtomicWait64(MemArg),
    AtomicFence,

    // Atomic loads (0x10..=0x16)
    I32AtomicLoad(MemArg),
    I64AtomicLoad(MemArg),
    I32AtomicLoad8U(MemArg),
    I32AtomicLoad16U(MemArg),
    I64AtomicLoad8U(MemArg),
    I64AtomicLoad16U(MemArg),
    I64AtomicLoad32U(MemArg),

    // Atomic stores (0x17..=0x1D)
    I32AtomicStore(MemArg),
    I64AtomicStore(MemArg),
    I32AtomicStore8(MemArg),
    I32AtomicStore16(MemArg),
    I64AtomicStore8(MemArg),
    I64AtomicStore16(MemArg),
    I64AtomicStore32(MemArg),

    // Atomic RMW Add (0x1E..=0x24)
    I32AtomicRmwAdd(MemArg),
    I64AtomicRmwAdd(MemArg),
    I32AtomicRmw8AddU(MemArg),
    I32AtomicRmw16AddU(MemArg),
    I64AtomicRmw8AddU(MemArg),
    I64AtomicRmw16AddU(MemArg),
    I64AtomicRmw32AddU(MemArg),

    // Atomic RMW Sub (0x25..=0x2B)
    I32AtomicRmwSub(MemArg),
    I64AtomicRmwSub(MemArg),
    I32AtomicRmw8SubU(MemArg),
    I32AtomicRmw16SubU(MemArg),
    I64AtomicRmw8SubU(MemArg),
    I64AtomicRmw16SubU(MemArg),
    I64AtomicRmw32SubU(MemArg),

    // Atomic RMW And (0x2C..=0x32)
    I32AtomicRmwAnd(MemArg),
    I64AtomicRmwAnd(MemArg),
    I32AtomicRmw8AndU(MemArg),
    I32AtomicRmw16AndU(MemArg),
    I64AtomicRmw8AndU(MemArg),
    I64AtomicRmw16AndU(MemArg),
    I64AtomicRmw32AndU(MemArg),

    // Atomic RMW Or (0x33..=0x39)
    I32AtomicRmwOr(MemArg),
    I64AtomicRmwOr(MemArg),
    I32AtomicRmw8OrU(MemArg),
    I32AtomicRmw16OrU(MemArg),
    I64AtomicRmw8OrU(MemArg),
    I64AtomicRmw16OrU(MemArg),
    I64AtomicRmw32OrU(MemArg),

    // Atomic RMW Xor (0x3A..=0x40)
    I32AtomicRmwXor(MemArg),
    I64AtomicRmwXor(MemArg),
    I32AtomicRmw8XorU(MemArg),
    I32AtomicRmw16XorU(MemArg),
    I64AtomicRmw8XorU(MemArg),
    I64AtomicRmw16XorU(MemArg),
    I64AtomicRmw32XorU(MemArg),

    // Atomic RMW Xchg (0x41..=0x47)
    I32AtomicRmwXchg(MemArg),
    I64AtomicRmwXchg(MemArg),
    I32AtomicRmw8XchgU(MemArg),
    I32AtomicRmw16XchgU(MemArg),
    I64AtomicRmw8XchgU(MemArg),
    I64AtomicRmw16XchgU(MemArg),
    I64AtomicRmw32XchgU(MemArg),

    // Atomic RMW CmpXchg (0x48..=0x4E)
    I32AtomicRmwCmpxchg(MemArg),
    I64AtomicRmwCmpxchg(MemArg),
    I32AtomicRmw8CmpxchgU(MemArg),
    I32AtomicRmw16CmpxchgU(MemArg),
    I64AtomicRmw8CmpxchgU(MemArg),
    I64AtomicRmw16CmpxchgU(MemArg),
    I64AtomicRmw32CmpxchgU(MemArg),
}

#[inline]
fn push_fd(out: &mut Vec<u8>, sub: u32) {
    out.push(0xFD);
    write_uleb128_u32(out, sub);
}

#[inline]
fn push_memarg(out: &mut Vec<u8>, arg: MemArg) {
    write_uleb128_u32(out, arg.align_log2);
    write_uleb128_u32(out, arg.offset);
}

/// Encodes a single `0xFD` SIMD128 or Relaxed-SIMD instruction into `out`.
pub fn encode_simd_op(op: &SimdOp, out: &mut Vec<u8>) {
    match *op {
        // Memory ops
        SimdOp::V128Load(m) => {
            push_fd(out, 0x00);
            push_memarg(out, m);
        }
        SimdOp::V128Load8x8S(m) => {
            push_fd(out, 0x01);
            push_memarg(out, m);
        }
        SimdOp::V128Load8x8U(m) => {
            push_fd(out, 0x02);
            push_memarg(out, m);
        }
        SimdOp::V128Load16x4S(m) => {
            push_fd(out, 0x03);
            push_memarg(out, m);
        }
        SimdOp::V128Load16x4U(m) => {
            push_fd(out, 0x04);
            push_memarg(out, m);
        }
        SimdOp::V128Load32x2S(m) => {
            push_fd(out, 0x05);
            push_memarg(out, m);
        }
        SimdOp::V128Load32x2U(m) => {
            push_fd(out, 0x06);
            push_memarg(out, m);
        }
        SimdOp::V128Load8Splat(m) => {
            push_fd(out, 0x07);
            push_memarg(out, m);
        }
        SimdOp::V128Load16Splat(m) => {
            push_fd(out, 0x08);
            push_memarg(out, m);
        }
        SimdOp::V128Load32Splat(m) => {
            push_fd(out, 0x09);
            push_memarg(out, m);
        }
        SimdOp::V128Load64Splat(m) => {
            push_fd(out, 0x0A);
            push_memarg(out, m);
        }
        SimdOp::V128Store(m) => {
            push_fd(out, 0x0B);
            push_memarg(out, m);
        }
        SimdOp::V128Load8Lane(m, lane) => {
            push_fd(out, 0x54);
            push_memarg(out, m);
            out.push(lane);
        }
        SimdOp::V128Load16Lane(m, lane) => {
            push_fd(out, 0x55);
            push_memarg(out, m);
            out.push(lane);
        }
        SimdOp::V128Load32Lane(m, lane) => {
            push_fd(out, 0x56);
            push_memarg(out, m);
            out.push(lane);
        }
        SimdOp::V128Load64Lane(m, lane) => {
            push_fd(out, 0x57);
            push_memarg(out, m);
            out.push(lane);
        }
        SimdOp::V128Store8Lane(m, lane) => {
            push_fd(out, 0x58);
            push_memarg(out, m);
            out.push(lane);
        }
        SimdOp::V128Store16Lane(m, lane) => {
            push_fd(out, 0x59);
            push_memarg(out, m);
            out.push(lane);
        }
        SimdOp::V128Store32Lane(m, lane) => {
            push_fd(out, 0x5A);
            push_memarg(out, m);
            out.push(lane);
        }
        SimdOp::V128Store64Lane(m, lane) => {
            push_fd(out, 0x5B);
            push_memarg(out, m);
            out.push(lane);
        }
        SimdOp::V128Load32Zero(m) => {
            push_fd(out, 0x5C);
            push_memarg(out, m);
        }
        SimdOp::V128Load64Zero(m) => {
            push_fd(out, 0x5D);
            push_memarg(out, m);
        }

        // Const / Shuffle / Swizzle / Splat / Extract / Replace
        SimdOp::V128Const(bytes) => {
            push_fd(out, 0x0C);
            out.extend_from_slice(&bytes);
        }
        SimdOp::I8x16Shuffle(lanes) => {
            push_fd(out, 0x0D);
            out.extend_from_slice(&lanes);
        }
        SimdOp::I8x16Swizzle => push_fd(out, 0x0E),
        SimdOp::I8x16Splat => push_fd(out, 0x0F),
        SimdOp::I16x8Splat => push_fd(out, 0x10),
        SimdOp::I32x4Splat => push_fd(out, 0x11),
        SimdOp::I64x2Splat => push_fd(out, 0x12),
        SimdOp::F32x4Splat => push_fd(out, 0x13),
        SimdOp::F64x2Splat => push_fd(out, 0x14),
        SimdOp::I8x16ExtractLaneS(l) => {
            push_fd(out, 0x15);
            out.push(l);
        }
        SimdOp::I8x16ExtractLaneU(l) => {
            push_fd(out, 0x16);
            out.push(l);
        }
        SimdOp::I8x16ReplaceLane(l) => {
            push_fd(out, 0x17);
            out.push(l);
        }
        SimdOp::I16x8ExtractLaneS(l) => {
            push_fd(out, 0x18);
            out.push(l);
        }
        SimdOp::I16x8ExtractLaneU(l) => {
            push_fd(out, 0x19);
            out.push(l);
        }
        SimdOp::I16x8ReplaceLane(l) => {
            push_fd(out, 0x1A);
            out.push(l);
        }
        SimdOp::I32x4ExtractLane(l) => {
            push_fd(out, 0x1B);
            out.push(l);
        }
        SimdOp::I32x4ReplaceLane(l) => {
            push_fd(out, 0x1C);
            out.push(l);
        }
        SimdOp::I64x2ExtractLane(l) => {
            push_fd(out, 0x1D);
            out.push(l);
        }
        SimdOp::I64x2ReplaceLane(l) => {
            push_fd(out, 0x1E);
            out.push(l);
        }
        SimdOp::F32x4ExtractLane(l) => {
            push_fd(out, 0x1F);
            out.push(l);
        }
        SimdOp::F32x4ReplaceLane(l) => {
            push_fd(out, 0x20);
            out.push(l);
        }
        SimdOp::F64x2ExtractLane(l) => {
            push_fd(out, 0x21);
            out.push(l);
        }
        SimdOp::F64x2ReplaceLane(l) => {
            push_fd(out, 0x22);
            out.push(l);
        }

        // Comparisons
        SimdOp::I8x16Eq => push_fd(out, 0x23),
        SimdOp::I8x16Ne => push_fd(out, 0x24),
        SimdOp::I8x16LtS => push_fd(out, 0x25),
        SimdOp::I8x16LtU => push_fd(out, 0x26),
        SimdOp::I8x16GtS => push_fd(out, 0x27),
        SimdOp::I8x16GtU => push_fd(out, 0x28),
        SimdOp::I8x16LeS => push_fd(out, 0x29),
        SimdOp::I8x16LeU => push_fd(out, 0x2A),
        SimdOp::I8x16GeS => push_fd(out, 0x2B),
        SimdOp::I8x16GeU => push_fd(out, 0x2C),
        SimdOp::I16x8Eq => push_fd(out, 0x2D),
        SimdOp::I16x8Ne => push_fd(out, 0x2E),
        SimdOp::I16x8LtS => push_fd(out, 0x2F),
        SimdOp::I16x8LtU => push_fd(out, 0x30),
        SimdOp::I16x8GtS => push_fd(out, 0x31),
        SimdOp::I16x8GtU => push_fd(out, 0x32),
        SimdOp::I16x8LeS => push_fd(out, 0x33),
        SimdOp::I16x8LeU => push_fd(out, 0x34),
        SimdOp::I16x8GeS => push_fd(out, 0x35),
        SimdOp::I16x8GeU => push_fd(out, 0x36),
        SimdOp::I32x4Eq => push_fd(out, 0x37),
        SimdOp::I32x4Ne => push_fd(out, 0x38),
        SimdOp::I32x4LtS => push_fd(out, 0x39),
        SimdOp::I32x4LtU => push_fd(out, 0x3A),
        SimdOp::I32x4GtS => push_fd(out, 0x3B),
        SimdOp::I32x4GtU => push_fd(out, 0x3C),
        SimdOp::I32x4LeS => push_fd(out, 0x3D),
        SimdOp::I32x4LeU => push_fd(out, 0x3E),
        SimdOp::I32x4GeS => push_fd(out, 0x3F),
        SimdOp::I32x4GeU => push_fd(out, 0x40),
        SimdOp::F32x4Eq => push_fd(out, 0x41),
        SimdOp::F32x4Ne => push_fd(out, 0x42),
        SimdOp::F32x4Lt => push_fd(out, 0x43),
        SimdOp::F32x4Gt => push_fd(out, 0x44),
        SimdOp::F32x4Le => push_fd(out, 0x45),
        SimdOp::F32x4Ge => push_fd(out, 0x46),
        SimdOp::F64x2Eq => push_fd(out, 0x47),
        SimdOp::F64x2Ne => push_fd(out, 0x48),
        SimdOp::F64x2Lt => push_fd(out, 0x49),
        SimdOp::F64x2Gt => push_fd(out, 0x4A),
        SimdOp::F64x2Le => push_fd(out, 0x4B),
        SimdOp::F64x2Ge => push_fd(out, 0x4C),

        // Bitwise & Test
        SimdOp::V128Not => push_fd(out, 0x4D),
        SimdOp::V128And => push_fd(out, 0x4E),
        SimdOp::V128Andnot => push_fd(out, 0x4F),
        SimdOp::V128Or => push_fd(out, 0x50),
        SimdOp::V128Xor => push_fd(out, 0x51),
        SimdOp::V128Bitselect => push_fd(out, 0x52),
        SimdOp::V128AnyTrue => push_fd(out, 0x53),

        // Demote / promote
        SimdOp::F32x4DemoteF64x2Zero => push_fd(out, 0x5E),
        SimdOp::F64x2PromoteLowF32x4 => push_fd(out, 0x5F),

        // i8x16 + interleaved f32x4/f64x2 rounding
        SimdOp::I8x16Abs => push_fd(out, 0x60),
        SimdOp::I8x16Neg => push_fd(out, 0x61),
        SimdOp::I8x16Popcnt => push_fd(out, 0x62),
        SimdOp::I8x16AllTrue => push_fd(out, 0x63),
        SimdOp::I8x16Bitmask => push_fd(out, 0x64),
        SimdOp::I8x16NarrowI16x8S => push_fd(out, 0x65),
        SimdOp::I8x16NarrowI16x8U => push_fd(out, 0x66),
        SimdOp::F32x4Ceil => push_fd(out, 0x67),
        SimdOp::F32x4Floor => push_fd(out, 0x68),
        SimdOp::F32x4Trunc => push_fd(out, 0x69),
        SimdOp::F32x4Nearest => push_fd(out, 0x6A),
        SimdOp::I8x16Shl => push_fd(out, 0x6B),
        SimdOp::I8x16ShrS => push_fd(out, 0x6C),
        SimdOp::I8x16ShrU => push_fd(out, 0x6D),
        SimdOp::I8x16Add => push_fd(out, 0x6E),
        SimdOp::I8x16AddSatS => push_fd(out, 0x6F),
        SimdOp::I8x16AddSatU => push_fd(out, 0x70),
        SimdOp::I8x16Sub => push_fd(out, 0x71),
        SimdOp::I8x16SubSatS => push_fd(out, 0x72),
        SimdOp::I8x16SubSatU => push_fd(out, 0x73),
        SimdOp::F64x2Ceil => push_fd(out, 0x74),
        SimdOp::F64x2Floor => push_fd(out, 0x75),
        SimdOp::I8x16MinS => push_fd(out, 0x76),
        SimdOp::I8x16MinU => push_fd(out, 0x77),
        SimdOp::I8x16MaxS => push_fd(out, 0x78),
        SimdOp::I8x16MaxU => push_fd(out, 0x79),
        SimdOp::F64x2Trunc => push_fd(out, 0x7A),
        SimdOp::I8x16AvgrU => push_fd(out, 0x7B),

        // Pairwise extadd
        SimdOp::I16x8ExtaddPairwiseI8x16S => push_fd(out, 0x7C),
        SimdOp::I16x8ExtaddPairwiseI8x16U => push_fd(out, 0x7D),
        SimdOp::I32x4ExtaddPairwiseI16x8S => push_fd(out, 0x7E),
        SimdOp::I32x4ExtaddPairwiseI16x8U => push_fd(out, 0x7F),

        // i16x8
        SimdOp::I16x8Abs => push_fd(out, 0x80),
        SimdOp::I16x8Neg => push_fd(out, 0x81),
        SimdOp::I16x8Q15mulrSatS => push_fd(out, 0x82),
        SimdOp::I16x8AllTrue => push_fd(out, 0x83),
        SimdOp::I16x8Bitmask => push_fd(out, 0x84),
        SimdOp::I16x8NarrowI32x4S => push_fd(out, 0x85),
        SimdOp::I16x8NarrowI32x4U => push_fd(out, 0x86),
        SimdOp::I16x8ExtendLowI8x16S => push_fd(out, 0x87),
        SimdOp::I16x8ExtendHighI8x16S => push_fd(out, 0x88),
        SimdOp::I16x8ExtendLowI8x16U => push_fd(out, 0x89),
        SimdOp::I16x8ExtendHighI8x16U => push_fd(out, 0x8A),
        SimdOp::I16x8Shl => push_fd(out, 0x8B),
        SimdOp::I16x8ShrS => push_fd(out, 0x8C),
        SimdOp::I16x8ShrU => push_fd(out, 0x8D),
        SimdOp::I16x8Add => push_fd(out, 0x8E),
        SimdOp::I16x8AddSatS => push_fd(out, 0x8F),
        SimdOp::I16x8AddSatU => push_fd(out, 0x90),
        SimdOp::I16x8Sub => push_fd(out, 0x91),
        SimdOp::I16x8SubSatS => push_fd(out, 0x92),
        SimdOp::I16x8SubSatU => push_fd(out, 0x93),
        SimdOp::F64x2Nearest => push_fd(out, 0x94),
        SimdOp::I16x8Mul => push_fd(out, 0x95),
        SimdOp::I16x8MinS => push_fd(out, 0x96),
        SimdOp::I16x8MinU => push_fd(out, 0x97),
        SimdOp::I16x8MaxS => push_fd(out, 0x98),
        SimdOp::I16x8MaxU => push_fd(out, 0x99),
        SimdOp::I16x8AvgrU => push_fd(out, 0x9B),
        SimdOp::I16x8ExtmulLowI8x16S => push_fd(out, 0x9C),
        SimdOp::I16x8ExtmulHighI8x16S => push_fd(out, 0x9D),
        SimdOp::I16x8ExtmulLowI8x16U => push_fd(out, 0x9E),
        SimdOp::I16x8ExtmulHighI8x16U => push_fd(out, 0x9F),

        // i32x4
        SimdOp::I32x4Abs => push_fd(out, 0xA0),
        SimdOp::I32x4Neg => push_fd(out, 0xA1),
        SimdOp::I32x4AllTrue => push_fd(out, 0xA3),
        SimdOp::I32x4Bitmask => push_fd(out, 0xA4),
        SimdOp::I32x4ExtendLowI16x8S => push_fd(out, 0xA7),
        SimdOp::I32x4ExtendHighI16x8S => push_fd(out, 0xA8),
        SimdOp::I32x4ExtendLowI16x8U => push_fd(out, 0xA9),
        SimdOp::I32x4ExtendHighI16x8U => push_fd(out, 0xAA),
        SimdOp::I32x4Shl => push_fd(out, 0xAB),
        SimdOp::I32x4ShrS => push_fd(out, 0xAC),
        SimdOp::I32x4ShrU => push_fd(out, 0xAD),
        SimdOp::I32x4Add => push_fd(out, 0xAE),
        SimdOp::I32x4Sub => push_fd(out, 0xB1),
        SimdOp::I32x4Mul => push_fd(out, 0xB5),
        SimdOp::I32x4MinS => push_fd(out, 0xB6),
        SimdOp::I32x4MinU => push_fd(out, 0xB7),
        SimdOp::I32x4MaxS => push_fd(out, 0xB8),
        SimdOp::I32x4MaxU => push_fd(out, 0xB9),
        SimdOp::I32x4DotI16x8S => push_fd(out, 0xBA),
        SimdOp::I32x4ExtmulLowI16x8S => push_fd(out, 0xBC),
        SimdOp::I32x4ExtmulHighI16x8S => push_fd(out, 0xBD),
        SimdOp::I32x4ExtmulLowI16x8U => push_fd(out, 0xBE),
        SimdOp::I32x4ExtmulHighI16x8U => push_fd(out, 0xBF),

        // i64x2
        SimdOp::I64x2Abs => push_fd(out, 0xC0),
        SimdOp::I64x2Neg => push_fd(out, 0xC1),
        SimdOp::I64x2AllTrue => push_fd(out, 0xC3),
        SimdOp::I64x2Bitmask => push_fd(out, 0xC4),
        SimdOp::I64x2ExtendLowI32x4S => push_fd(out, 0xC7),
        SimdOp::I64x2ExtendHighI32x4S => push_fd(out, 0xC8),
        SimdOp::I64x2ExtendLowI32x4U => push_fd(out, 0xC9),
        SimdOp::I64x2ExtendHighI32x4U => push_fd(out, 0xCA),
        SimdOp::I64x2Shl => push_fd(out, 0xCB),
        SimdOp::I64x2ShrS => push_fd(out, 0xCC),
        SimdOp::I64x2ShrU => push_fd(out, 0xCD),
        SimdOp::I64x2Add => push_fd(out, 0xCE),
        SimdOp::I64x2Sub => push_fd(out, 0xD1),
        SimdOp::I64x2Mul => push_fd(out, 0xD5),
        SimdOp::I64x2Eq => push_fd(out, 0xD6),
        SimdOp::I64x2Ne => push_fd(out, 0xD7),
        SimdOp::I64x2LtS => push_fd(out, 0xD8),
        SimdOp::I64x2GtS => push_fd(out, 0xD9),
        SimdOp::I64x2LeS => push_fd(out, 0xDA),
        SimdOp::I64x2GeS => push_fd(out, 0xDB),
        SimdOp::I64x2ExtmulLowI32x4S => push_fd(out, 0xDC),
        SimdOp::I64x2ExtmulHighI32x4S => push_fd(out, 0xDD),
        SimdOp::I64x2ExtmulLowI32x4U => push_fd(out, 0xDE),
        SimdOp::I64x2ExtmulHighI32x4U => push_fd(out, 0xDF),

        // f32x4
        SimdOp::F32x4Abs => push_fd(out, 0xE0),
        SimdOp::F32x4Neg => push_fd(out, 0xE1),
        SimdOp::F32x4Sqrt => push_fd(out, 0xE3),
        SimdOp::F32x4Add => push_fd(out, 0xE4),
        SimdOp::F32x4Sub => push_fd(out, 0xE5),
        SimdOp::F32x4Mul => push_fd(out, 0xE6),
        SimdOp::F32x4Div => push_fd(out, 0xE7),
        SimdOp::F32x4Min => push_fd(out, 0xE8),
        SimdOp::F32x4Max => push_fd(out, 0xE9),
        SimdOp::F32x4Pmin => push_fd(out, 0xEA),
        SimdOp::F32x4Pmax => push_fd(out, 0xEB),

        // f64x2
        SimdOp::F64x2Abs => push_fd(out, 0xEC),
        SimdOp::F64x2Neg => push_fd(out, 0xED),
        SimdOp::F64x2Sqrt => push_fd(out, 0xEF),
        SimdOp::F64x2Add => push_fd(out, 0xF0),
        SimdOp::F64x2Sub => push_fd(out, 0xF1),
        SimdOp::F64x2Mul => push_fd(out, 0xF2),
        SimdOp::F64x2Div => push_fd(out, 0xF3),
        SimdOp::F64x2Min => push_fd(out, 0xF4),
        SimdOp::F64x2Max => push_fd(out, 0xF5),
        SimdOp::F64x2Pmin => push_fd(out, 0xF6),
        SimdOp::F64x2Pmax => push_fd(out, 0xF7),

        // Conversions
        SimdOp::I32x4TruncSatF32x4S => push_fd(out, 0xF8),
        SimdOp::I32x4TruncSatF32x4U => push_fd(out, 0xF9),
        SimdOp::F32x4ConvertI32x4S => push_fd(out, 0xFA),
        SimdOp::F32x4ConvertI32x4U => push_fd(out, 0xFB),
        SimdOp::I32x4TruncSatF64x2SZero => push_fd(out, 0xFC),
        SimdOp::I32x4TruncSatF64x2UZero => push_fd(out, 0xFD),
        SimdOp::F64x2ConvertLowI32x4S => push_fd(out, 0xFE),
        SimdOp::F64x2ConvertLowI32x4U => push_fd(out, 0xFF),

        // Relaxed SIMD (ULEB128 sub-opcodes 0x100..=0x113)
        SimdOp::I8x16RelaxedSwizzle => push_fd(out, 0x100),
        SimdOp::I32x4RelaxedTruncF32x4S => push_fd(out, 0x101),
        SimdOp::I32x4RelaxedTruncF32x4U => push_fd(out, 0x102),
        SimdOp::I32x4RelaxedTruncF64x2SZero => push_fd(out, 0x103),
        SimdOp::I32x4RelaxedTruncF64x2UZero => push_fd(out, 0x104),
        SimdOp::F32x4RelaxedMadd => push_fd(out, 0x105),
        SimdOp::F32x4RelaxedNmadd => push_fd(out, 0x106),
        SimdOp::F64x2RelaxedMadd => push_fd(out, 0x107),
        SimdOp::F64x2RelaxedNmadd => push_fd(out, 0x108),
        SimdOp::I8x16RelaxedLaneselect => push_fd(out, 0x109),
        SimdOp::I16x8RelaxedLaneselect => push_fd(out, 0x10A),
        SimdOp::I32x4RelaxedLaneselect => push_fd(out, 0x10B),
        SimdOp::I64x2RelaxedLaneselect => push_fd(out, 0x10C),
        SimdOp::F32x4RelaxedMin => push_fd(out, 0x10D),
        SimdOp::F32x4RelaxedMax => push_fd(out, 0x10E),
        SimdOp::F64x2RelaxedMin => push_fd(out, 0x10F),
        SimdOp::F64x2RelaxedMax => push_fd(out, 0x110),
        SimdOp::I16x8RelaxedQ15mulrS => push_fd(out, 0x111),
        SimdOp::I16x8RelaxedDotI8x16I7x16S => push_fd(out, 0x112),
        SimdOp::I32x4RelaxedDotI8x16I7x16AddS => push_fd(out, 0x113),
    }
}

/// Encodes a single `0xFE` Threads / Atomics instruction into `out`.
pub fn encode_atomic_op(op: &AtomicOp, out: &mut Vec<u8>) {
    let (sub, memarg): (u8, Option<MemArg>) = match *op {
        AtomicOp::MemoryAtomicNotify(m) => (0x00, Some(m)),
        AtomicOp::MemoryAtomicWait32(m) => (0x01, Some(m)),
        AtomicOp::MemoryAtomicWait64(m) => (0x02, Some(m)),
        AtomicOp::AtomicFence => {
            out.extend_from_slice(&[0xFE, 0x03, 0x00]);
            return;
        }

        AtomicOp::I32AtomicLoad(m) => (0x10, Some(m)),
        AtomicOp::I64AtomicLoad(m) => (0x11, Some(m)),
        AtomicOp::I32AtomicLoad8U(m) => (0x12, Some(m)),
        AtomicOp::I32AtomicLoad16U(m) => (0x13, Some(m)),
        AtomicOp::I64AtomicLoad8U(m) => (0x14, Some(m)),
        AtomicOp::I64AtomicLoad16U(m) => (0x15, Some(m)),
        AtomicOp::I64AtomicLoad32U(m) => (0x16, Some(m)),

        AtomicOp::I32AtomicStore(m) => (0x17, Some(m)),
        AtomicOp::I64AtomicStore(m) => (0x18, Some(m)),
        AtomicOp::I32AtomicStore8(m) => (0x19, Some(m)),
        AtomicOp::I32AtomicStore16(m) => (0x1A, Some(m)),
        AtomicOp::I64AtomicStore8(m) => (0x1B, Some(m)),
        AtomicOp::I64AtomicStore16(m) => (0x1C, Some(m)),
        AtomicOp::I64AtomicStore32(m) => (0x1D, Some(m)),

        AtomicOp::I32AtomicRmwAdd(m) => (0x1E, Some(m)),
        AtomicOp::I64AtomicRmwAdd(m) => (0x1F, Some(m)),
        AtomicOp::I32AtomicRmw8AddU(m) => (0x20, Some(m)),
        AtomicOp::I32AtomicRmw16AddU(m) => (0x21, Some(m)),
        AtomicOp::I64AtomicRmw8AddU(m) => (0x22, Some(m)),
        AtomicOp::I64AtomicRmw16AddU(m) => (0x23, Some(m)),
        AtomicOp::I64AtomicRmw32AddU(m) => (0x24, Some(m)),

        AtomicOp::I32AtomicRmwSub(m) => (0x25, Some(m)),
        AtomicOp::I64AtomicRmwSub(m) => (0x26, Some(m)),
        AtomicOp::I32AtomicRmw8SubU(m) => (0x27, Some(m)),
        AtomicOp::I32AtomicRmw16SubU(m) => (0x28, Some(m)),
        AtomicOp::I64AtomicRmw8SubU(m) => (0x29, Some(m)),
        AtomicOp::I64AtomicRmw16SubU(m) => (0x2A, Some(m)),
        AtomicOp::I64AtomicRmw32SubU(m) => (0x2B, Some(m)),

        AtomicOp::I32AtomicRmwAnd(m) => (0x2C, Some(m)),
        AtomicOp::I64AtomicRmwAnd(m) => (0x2D, Some(m)),
        AtomicOp::I32AtomicRmw8AndU(m) => (0x2E, Some(m)),
        AtomicOp::I32AtomicRmw16AndU(m) => (0x2F, Some(m)),
        AtomicOp::I64AtomicRmw8AndU(m) => (0x30, Some(m)),
        AtomicOp::I64AtomicRmw16AndU(m) => (0x31, Some(m)),
        AtomicOp::I64AtomicRmw32AndU(m) => (0x32, Some(m)),

        AtomicOp::I32AtomicRmwOr(m) => (0x33, Some(m)),
        AtomicOp::I64AtomicRmwOr(m) => (0x34, Some(m)),
        AtomicOp::I32AtomicRmw8OrU(m) => (0x35, Some(m)),
        AtomicOp::I32AtomicRmw16OrU(m) => (0x36, Some(m)),
        AtomicOp::I64AtomicRmw8OrU(m) => (0x37, Some(m)),
        AtomicOp::I64AtomicRmw16OrU(m) => (0x38, Some(m)),
        AtomicOp::I64AtomicRmw32OrU(m) => (0x39, Some(m)),

        AtomicOp::I32AtomicRmwXor(m) => (0x3A, Some(m)),
        AtomicOp::I64AtomicRmwXor(m) => (0x3B, Some(m)),
        AtomicOp::I32AtomicRmw8XorU(m) => (0x3C, Some(m)),
        AtomicOp::I32AtomicRmw16XorU(m) => (0x3D, Some(m)),
        AtomicOp::I64AtomicRmw8XorU(m) => (0x3E, Some(m)),
        AtomicOp::I64AtomicRmw16XorU(m) => (0x3F, Some(m)),
        AtomicOp::I64AtomicRmw32XorU(m) => (0x40, Some(m)),

        AtomicOp::I32AtomicRmwXchg(m) => (0x41, Some(m)),
        AtomicOp::I64AtomicRmwXchg(m) => (0x42, Some(m)),
        AtomicOp::I32AtomicRmw8XchgU(m) => (0x43, Some(m)),
        AtomicOp::I32AtomicRmw16XchgU(m) => (0x44, Some(m)),
        AtomicOp::I64AtomicRmw8XchgU(m) => (0x45, Some(m)),
        AtomicOp::I64AtomicRmw16XchgU(m) => (0x46, Some(m)),
        AtomicOp::I64AtomicRmw32XchgU(m) => (0x47, Some(m)),

        AtomicOp::I32AtomicRmwCmpxchg(m) => (0x48, Some(m)),
        AtomicOp::I64AtomicRmwCmpxchg(m) => (0x49, Some(m)),
        AtomicOp::I32AtomicRmw8CmpxchgU(m) => (0x4A, Some(m)),
        AtomicOp::I32AtomicRmw16CmpxchgU(m) => (0x4B, Some(m)),
        AtomicOp::I64AtomicRmw8CmpxchgU(m) => (0x4C, Some(m)),
        AtomicOp::I64AtomicRmw16CmpxchgU(m) => (0x4D, Some(m)),
        AtomicOp::I64AtomicRmw32CmpxchgU(m) => (0x4E, Some(m)),
    };
    out.push(0xFE);
    out.push(sub);
    if let Some(m) = memarg {
        push_memarg(out, m);
    }
}
