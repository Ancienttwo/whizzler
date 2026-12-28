// Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
//! Clean-room generated x86-64 ISA encoding tables (`tools/isa_gen/gen_isa.py`).
//!
//! Zero `unsafe` code, zero `libLLVM` dependency. All shards are sorted by
//! mnemonic so [`lookup_x86_forms`] runs in `O(log N)` via binary search.

use crate::enc::regs::TupleType;

pub mod avx512_amx;
pub mod gp_sys;
pub mod sse_avx;
pub mod x87;

/// EVEX feature flags stored in [`PrefixKind::Evex::evex_flags`].
pub const EVEX_ALLOW_MASK: u8 = 1 << 0;
pub const EVEX_ALLOW_ZERO: u8 = 1 << 1;
pub const EVEX_ALLOW_BCST: u8 = 1 << 2;
pub const EVEX_ALLOW_ROUND: u8 = 1 << 3;
pub const EVEX_ALLOW_SAE: u8 = 1 << 4;

/// Compact EVEX compressed `disp8*N` tuple tag (maps directly to [`TupleType`]).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum EvexTuple {
    Full1,
    Full2,
    Full4,
    Full8,
    Half2,
    Half4,
    Half8,
    FullMem,
    HalfMem,
    QuarterMem,
    EighthMem,
    Tuple1Scalar1,
    Tuple1Scalar2,
    Tuple1Scalar4,
    Tuple1Scalar8,
    Tuple1Fixed4,
    Tuple1Fixed8,
    Tuple2_4,
    Tuple2_8,
    Tuple4_4,
    Tuple4_8,
    Tuple8_4,
    Mem128,
    Movddup,
}

impl EvexTuple {
    #[inline]
    pub const fn to_tuple_type(self) -> TupleType {
        match self {
            Self::Full1 => TupleType::Full { elem_bytes: 1 },
            Self::Full2 => TupleType::Full { elem_bytes: 2 },
            Self::Full4 => TupleType::Full { elem_bytes: 4 },
            Self::Full8 => TupleType::Full { elem_bytes: 8 },
            Self::Half2 => TupleType::Half { elem_bytes: 2 },
            Self::Half4 => TupleType::Half { elem_bytes: 4 },
            Self::Half8 => TupleType::Half { elem_bytes: 8 },
            Self::FullMem => TupleType::FullMem,
            Self::HalfMem => TupleType::HalfMem,
            Self::QuarterMem => TupleType::QuarterMem,
            Self::EighthMem => TupleType::EighthMem,
            Self::Tuple1Scalar1 => TupleType::Tuple1Scalar { elem_bytes: 1 },
            Self::Tuple1Scalar2 => TupleType::Tuple1Scalar { elem_bytes: 2 },
            Self::Tuple1Scalar4 => TupleType::Tuple1Scalar { elem_bytes: 4 },
            Self::Tuple1Scalar8 => TupleType::Tuple1Scalar { elem_bytes: 8 },
            Self::Tuple1Fixed4 => TupleType::Tuple1Fixed { bytes: 4 },
            Self::Tuple1Fixed8 => TupleType::Tuple1Fixed { bytes: 8 },
            Self::Tuple2_4 => TupleType::Tuple2 { elem_bytes: 4 },
            Self::Tuple2_8 => TupleType::Tuple2 { elem_bytes: 8 },
            Self::Tuple4_4 => TupleType::Tuple4 { elem_bytes: 4 },
            Self::Tuple4_8 => TupleType::Tuple4 { elem_bytes: 8 },
            Self::Tuple8_4 => TupleType::Tuple8 { elem_bytes: 4 },
            Self::Mem128 => TupleType::Mem128,
            Self::Movddup => TupleType::Movddup,
        }
    }
}

/// Prefix encoding family for an [`X86EncForm`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PrefixKind {
    Legacy,
    Legacy66,
    LegacyF2,
    LegacyF3,
    RexW,
    Legacy66RexW,
    LegacyF2RexW,
    LegacyF3RexW,
    Vex {
        pp: u8,
        l: u8,
        w: u8,
    },
    Evex {
        pp: u8,
        /// `0 = 128`, `1 = 256`, `2 = 512`, `3 = scalar/LIG`.
        ll: u8,
        w: u8,
        tuple: EvexTuple,
        evex_flags: u8,
    },
}

/// x86-64 opcode escape map.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum OpMap {
    Legacy1 = 0,
    M0F = 1,
    M0F38 = 2,
    M0F3A = 3,
    Map5 = 5,
    Map6 = 6,
}

/// How the ModRM byte (or opcode register extension) is encoded.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ModRmMode {
    None,
    Reg,
    Ext(u8),
    Fixed(u8),
    PlusReg,
    RegFixedRm(u8),
}

/// Operand kind matched against parsed assembly operands.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum OpKind {
    None = 0,
    R8,
    R16,
    R32,
    R64,
    Rm8,
    Rm16,
    Rm32,
    Rm64,
    M,
    M8,
    M16,
    M32,
    M64,
    M80,
    M128,
    M256,
    M512,
    SibMem,
    Xmm,
    Ymm,
    Zmm,
    XmmM16,
    XmmM32,
    XmmM64,
    XmmM128,
    YmmM256,
    ZmmM512,
    XmmM128Bcst,
    YmmM256Bcst,
    ZmmM512Bcst,
    K,
    KEven,
    KM8,
    KM16,
    KM32,
    KM64,
    Tmm,
    St,
    St0,
    Imm8,
    Imm16,
    Imm32,
    Imm64,
    Imm1,
    Cl,
    Al,
    Ax,
    Eax,
    Rax,
    Dx,
    Xmm0,
}

/// Hardware encoding role for one operand slot.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum OpRole {
    None = 0,
    Reg,
    Rm,
    Vvvv,
    OpcodeReg,
    Imm8,
    Imm16,
    Imm32,
    Imm64,
    Is4,
    Implicit,
}

/// Specification for one operand slot in an [`X86EncForm`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct OperandSpec {
    pub kind: OpKind,
    pub role: OpRole,
}

impl OperandSpec {
    #[inline]
    pub const fn new(kind: OpKind, role: OpRole) -> Self {
        Self { kind, role }
    }
}

/// Trailing immediate format tag.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum DispImmSpec {
    None = 0,
    Imm8,
    Imm16,
    Imm32,
    Imm64,
    Is4,
}

/// One clean-room x86-64 instruction encoding form.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct X86EncForm {
    pub mnemonic: &'static str,
    pub prefix: PrefixKind,
    pub map: OpMap,
    pub opcode: u8,
    pub modrm: ModRmMode,
    pub ops: [OperandSpec; 4],
    pub op_count: u8,
    pub disp_imm: DispImmSpec,
}

/// All generated x86-64 shards in priority order (VEX/SSE before EVEX so
/// unmasked low-register 128/256-bit forms naturally pick compact VEX unless
/// EVEX features, `zmm`, or `xmm16..31`/`ymm16..31` are required).
pub const ALL_X86_SHARDS: [&[X86EncForm]; 4] = [
    gp_sys::X86_GP_SYS_FORMS,
    sse_avx::X86_SSE_AVX_FORMS,
    avx512_amx::X86_AVX512_AMX_FORMS,
    x87::X86_X87_FORMS,
];

/// Binary-searches one sorted shard for all contiguous forms matching `mnemonic`.
#[inline]
pub fn lookup_in_shard<'a>(shard: &'a [X86EncForm], mnemonic: &str) -> &'a [X86EncForm] {
    let start = shard.partition_point(|f| f.mnemonic < mnemonic);
    if start >= shard.len() || shard[start].mnemonic != mnemonic {
        return &[];
    }
    let mut end = start + 1;
    while end < shard.len() && shard[end].mnemonic == mnemonic {
        end += 1;
    }
    &shard[start..end]
}

/// Returns all [`X86EncForm`] slices matching `mnemonic` across all shards
/// (`gp_sys`, `sse_avx`, `avx512_amx`, `x87`) using `O(log N)` binary search.
pub fn lookup_x86_forms(mnemonic: &str) -> [&'static [X86EncForm]; 4] {
    [
        lookup_in_shard(gp_sys::X86_GP_SYS_FORMS, mnemonic),
        lookup_in_shard(sse_avx::X86_SSE_AVX_FORMS, mnemonic),
        lookup_in_shard(avx512_amx::X86_AVX512_AMX_FORMS, mnemonic),
        lookup_in_shard(x87::X86_X87_FORMS, mnemonic),
    ]
}

/// Total number of generated x86-64 ISA encoding forms across all shards.
pub const fn total_x86_form_count() -> usize {
    gp_sys::X86_GP_SYS_FORMS.len()
        + sse_avx::X86_SSE_AVX_FORMS.len()
        + avx512_amx::X86_AVX512_AMX_FORMS.len()
        + x87::X86_X87_FORMS.len()
}
