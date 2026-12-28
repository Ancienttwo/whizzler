//! Auxiliary descriptors for WebAssembly SIMD / Relaxed SIMD (`WasmSimdOp`)
//! and AArch64 Scalable Vector Extension (`SveData`) instructions.

use core::fmt;

/// WebAssembly fixed-width & relaxed SIMD sub-operations encoded in `Inst::aux`
/// for [`crate::Opcode::WasmSimd`].
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum WasmSimdOp {
    /// `i8x16.swizzle`
    Swizzle = 0,
    /// `v128.any_true`
    AnyTrue = 1,
    /// `i*x*.all_true`
    AllTrue = 2,
    /// `i*x*.bitmask`
    Bitmask = 3,
    /// `i16x8.extadd_pairwise_i8x16_s` / `i32x4.extadd_pairwise_i16x8_s`
    ExtAddPairwiseS = 4,
    /// `i16x8.extadd_pairwise_i8x16_u` / `i32x4.extadd_pairwise_i16x8_u`
    ExtAddPairwiseU = 5,
    /// `i32x4.dot_i16x8_s`
    DotI32I16 = 6,
    /// `i16x8.q15mulr_sat_s`
    Q15MulrSatS = 7,
    /// `i*x*.extmul_low_*_s`
    ExtMulLowS = 8,
    /// `i*x*.extmul_high_*_s`
    ExtMulHighS = 9,
    /// `i*x*.extmul_low_*_u`
    ExtMulLowU = 10,
    /// `i*x*.extmul_high_*_u`
    ExtMulHighU = 11,
    /// `i8x16.relaxed_swizzle`
    RelaxedSwizzle = 12,
    /// `i32x4.relaxed_trunc_f32x4_s` / `i32x4.relaxed_trunc_f64x2_s_zero`
    RelaxedTruncS = 13,
    /// `i32x4.relaxed_trunc_f32x4_u` / `i32x4.relaxed_trunc_f64x2_u_zero`
    RelaxedTruncU = 14,
    /// `f32x4.relaxed_madd` / `f64x2.relaxed_madd`
    RelaxedMadd = 15,
    /// `f32x4.relaxed_nmadd` / `f64x2.relaxed_nmadd`
    RelaxedNmadd = 16,
    /// `i*x*.relaxed_laneselect`
    RelaxedLaneselect = 17,
    /// `f32x4.relaxed_min` / `f64x2.relaxed_min`
    RelaxedMin = 18,
    /// `f32x4.relaxed_max` / `f64x2.relaxed_max`
    RelaxedMax = 19,
    /// `i16x8.relaxed_q15mulr_s`
    RelaxedQ15MulrS = 20,
    /// `i16x8.relaxed_dot_i8x16_i7x16_s` / `i32x4.relaxed_dot_i8x16_i7x16_add_s`
    RelaxedDot = 21,
}

impl WasmSimdOp {
    /// Decodes a `WasmSimdOp` from its `u16` wire discriminant.
    #[inline]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            0 => Some(Self::Swizzle),
            1 => Some(Self::AnyTrue),
            2 => Some(Self::AllTrue),
            3 => Some(Self::Bitmask),
            4 => Some(Self::ExtAddPairwiseS),
            5 => Some(Self::ExtAddPairwiseU),
            6 => Some(Self::DotI32I16),
            7 => Some(Self::Q15MulrSatS),
            8 => Some(Self::ExtMulLowS),
            9 => Some(Self::ExtMulHighS),
            10 => Some(Self::ExtMulLowU),
            11 => Some(Self::ExtMulHighU),
            12 => Some(Self::RelaxedSwizzle),
            13 => Some(Self::RelaxedTruncS),
            14 => Some(Self::RelaxedTruncU),
            15 => Some(Self::RelaxedMadd),
            16 => Some(Self::RelaxedNmadd),
            17 => Some(Self::RelaxedLaneselect),
            18 => Some(Self::RelaxedMin),
            19 => Some(Self::RelaxedMax),
            20 => Some(Self::RelaxedQ15MulrS),
            21 => Some(Self::RelaxedDot),
            _ => None,
        }
    }

    /// Returns the canonical lowercase textual name for this operation.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Swizzle => "swizzle",
            Self::AnyTrue => "any_true",
            Self::AllTrue => "all_true",
            Self::Bitmask => "bitmask",
            Self::ExtAddPairwiseS => "ext_add_pairwise_s",
            Self::ExtAddPairwiseU => "ext_add_pairwise_u",
            Self::DotI32I16 => "dot_i32_i16",
            Self::Q15MulrSatS => "q15_mulr_sat_s",
            Self::ExtMulLowS => "ext_mul_low_s",
            Self::ExtMulHighS => "ext_mul_high_s",
            Self::ExtMulLowU => "ext_mul_low_u",
            Self::ExtMulHighU => "ext_mul_high_u",
            Self::RelaxedSwizzle => "relaxed_swizzle",
            Self::RelaxedTruncS => "relaxed_trunc_s",
            Self::RelaxedTruncU => "relaxed_trunc_u",
            Self::RelaxedMadd => "relaxed_madd",
            Self::RelaxedNmadd => "relaxed_nmadd",
            Self::RelaxedLaneselect => "relaxed_laneselect",
            Self::RelaxedMin => "relaxed_min",
            Self::RelaxedMax => "relaxed_max",
            Self::RelaxedQ15MulrS => "relaxed_q15_mulr_s",
            Self::RelaxedDot => "relaxed_dot",
        }
    }

    /// Parses a `WasmSimdOp` from its canonical lowercase textual name.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "swizzle" => Some(Self::Swizzle),
            "any_true" => Some(Self::AnyTrue),
            "all_true" => Some(Self::AllTrue),
            "bitmask" => Some(Self::Bitmask),
            "ext_add_pairwise_s" => Some(Self::ExtAddPairwiseS),
            "ext_add_pairwise_u" => Some(Self::ExtAddPairwiseU),
            "dot_i32_i16" => Some(Self::DotI32I16),
            "q15_mulr_sat_s" => Some(Self::Q15MulrSatS),
            "ext_mul_low_s" => Some(Self::ExtMulLowS),
            "ext_mul_high_s" => Some(Self::ExtMulHighS),
            "ext_mul_low_u" => Some(Self::ExtMulLowU),
            "ext_mul_high_u" => Some(Self::ExtMulHighU),
            "relaxed_swizzle" => Some(Self::RelaxedSwizzle),
            "relaxed_trunc_s" => Some(Self::RelaxedTruncS),
            "relaxed_trunc_u" => Some(Self::RelaxedTruncU),
            "relaxed_madd" => Some(Self::RelaxedMadd),
            "relaxed_nmadd" => Some(Self::RelaxedNmadd),
            "relaxed_laneselect" => Some(Self::RelaxedLaneselect),
            "relaxed_min" => Some(Self::RelaxedMin),
            "relaxed_max" => Some(Self::RelaxedMax),
            "relaxed_q15_mulr_s" => Some(Self::RelaxedQ15MulrS),
            "relaxed_dot" => Some(Self::RelaxedDot),
            _ => None,
        }
    }

    /// Returns the valid `(min_args, max_args)` SSA operand arity for this sub-operation.
    #[inline]
    pub const fn arg_arity(self) -> (usize, usize) {
        match self {
            Self::AnyTrue
            | Self::AllTrue
            | Self::Bitmask
            | Self::ExtAddPairwiseS
            | Self::ExtAddPairwiseU
            | Self::RelaxedTruncS
            | Self::RelaxedTruncU => (1, 1),
            Self::Swizzle
            | Self::DotI32I16
            | Self::Q15MulrSatS
            | Self::ExtMulLowS
            | Self::ExtMulHighS
            | Self::ExtMulLowU
            | Self::ExtMulHighU
            | Self::RelaxedSwizzle
            | Self::RelaxedMin
            | Self::RelaxedMax
            | Self::RelaxedQ15MulrS => (2, 2),
            Self::RelaxedDot => (2, 3),
            Self::RelaxedMadd | Self::RelaxedNmadd | Self::RelaxedLaneselect => (3, 3),
        }
    }
}

impl fmt::Display for WasmSimdOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Unpredicated SVE operation.
pub const PRED_NONE: u8 = 0;
/// Merging predication (`/m`): inactive lanes preserve destination register value.
pub const PRED_MERGING: u8 = 1;
/// Zeroing predication (`/z`): inactive lanes are set to zero.
pub const PRED_ZEROING: u8 = 2;
/// Don't-care / undef inactive lanes predication.
pub const PRED_DONTCARE: u8 = 3;

/// `SveData::flags` bit: operation treats integer lanes as signed (clear = unsigned).
pub const SVE_FLAG_SIGNED: u8 = 1 << 0;
/// `SveData::flags` bit: operation is saturating.
pub const SVE_FLAG_SATURATING: u8 = 1 << 1;
/// `SveData::flags` bit: operation applies rounding (e.g. `raddhnb`, `srshr`, `sqrshl`).
pub const SVE_FLAG_ROUNDING: u8 = 1 << 2;
/// `SveData::flags` bit: SVE2 top-lane variant (`*t`) vs bottom-lane (`*b`).
pub const SVE_FLAG_TOP: u8 = 1 << 3;
/// `SveData::flags` bit: wide-element variant (`.wide`, e.g. `asr.wide`, `cmpeq.wide`).
pub const SVE_FLAG_WIDE: u8 = 1 << 4;
/// `SveData::flags` bit: indexed-lane variant (`.lane`, lane index in `imm`).
pub const SVE_FLAG_LANE: u8 = 1 << 5;
/// `SveData::flags` bit: reversed operand order (`subr`, `fdivr`, `sqsubr`, etc.).
pub const SVE_FLAG_REVERSED: u8 = 1 << 6;
/// `SveData::flags` bit: scalar/immediate RHS or scalar result form (`.n`, `.n32`, `.n64`).
pub const SVE_FLAG_SCALAR: u8 = 1 << 7;

/// Canonical AArch64 SVE & SVE2 sub-opcode stored in [`SveData::op`] for
/// [`crate::Opcode::SveOp`].
///
/// Covers all 1,734 `rustc 1.101.0` `stdarch` ARM64 SVE/SVE2 intrinsics plus
/// `sve_tuple_{create2..4,get,set}` when combined with [`SveData::pred_mode`],
/// [`SveData::flags`], [`SveData::imm`], and the SSA operand/result [`crate::TypeId`]s.
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SveOpCode {
    // --- Predicates, FFR, VL & Saturation Count/Inc/Dec (0..=49) ---
    Ptrue = 0,
    Pfalse = 1,
    PtestAny = 2,
    PtestFirst = 3,
    PtestLast = 4,
    Cntp = 5,
    PAnd = 6,
    POrr = 7,
    PEor = 8,
    PBic = 9,
    PNand = 10,
    PNor = 11,
    POrn = 12,
    Brka = 13,
    Brkb = 14,
    Brkn = 15,
    Brkpa = 16,
    Brkpb = 17,
    Pfirst = 18,
    Pnext = 19,
    Punpklo = 20,
    Punpkhi = 21,
    PRev = 22,
    PTrn1 = 23,
    PTrn2 = 24,
    PUzp1 = 25,
    PUzp2 = 26,
    PZip1 = 27,
    PZip2 = 28,
    Rdffr = 29,
    Setffr = 30,
    Wrffr = 31,
    ConvertFromSvbool = 32,
    ConvertToSvbool = 33,
    Whilelt = 34,
    Whilele = 35,
    Whilelo = 36,
    Whilels = 37,
    Whilege = 38,
    Whilegt = 39,
    Whilehi = 40,
    Whilehs = 41,
    Whilerw = 42,
    Whilewr = 43,
    Cntb = 44,
    Cnth = 45,
    Cntw = 46,
    Cntd = 47,
    Sqinc = 48,
    Sqdec = 49,
    Uqinc = 50,
    Uqdec = 51,
    Sqincp = 52,
    Sqdecp = 53,
    Uqincp = 54,
    Uqdecp = 55,

    // --- Memory & Prefetch (60..=104) ---
    Ld1 = 60,
    Ld1Gather = 61,
    Ld1GatherIndex = 62,
    Ld1GatherScalarOffset = 63,
    Ld1GatherSxtw = 64,
    Ld1GatherSxtwIndex = 65,
    Ld1GatherUxtw = 66,
    Ld1GatherUxtwIndex = 67,
    Ld1rq = 68,
    Ld1ro = 69,
    Ldff1 = 70,
    Ldff1Gather = 71,
    Ldff1GatherIndex = 72,
    Ldff1GatherScalarOffset = 73,
    Ldff1GatherSxtw = 74,
    Ldff1GatherSxtwIndex = 75,
    Ldff1GatherUxtw = 76,
    Ldff1GatherUxtwIndex = 77,
    Ldnf1 = 78,
    Ldnt1 = 79,
    Ldnt1Gather = 80,
    Ldnt1GatherIndex = 81,
    Ldnt1GatherScalarOffset = 82,
    Ldnt1GatherUxtw = 83,
    Ld2 = 84,
    Ld3 = 85,
    Ld4 = 86,
    St1 = 87,
    St1Scatter = 88,
    St1ScatterIndex = 89,
    St1ScatterScalarOffset = 90,
    St1ScatterSxtw = 91,
    St1ScatterSxtwIndex = 92,
    St1ScatterUxtw = 93,
    St1ScatterUxtwIndex = 94,
    Stnt1 = 95,
    Stnt1Scatter = 96,
    Stnt1ScatterIndex = 97,
    Stnt1ScatterScalarOffset = 98,
    Stnt1ScatterUxtw = 99,
    St2 = 100,
    St3 = 101,
    St4 = 102,
    Prf = 103,
    PrfGatherIndex = 104,
    PrfGatherScalarOffset = 105,
    PrfGatherSxtwIndex = 106,
    PrfGatherUxtwIndex = 107,

    // --- SVE1 Integer Arithmetic, Logic, Shift, Compare, Reduce, Dot/MM (110..=179) ---
    Add = 110,
    Sub = 111,
    Mul = 112,
    Mulh = 113,
    Mla = 114,
    Mls = 115,
    Mad = 116,
    Msb = 117,
    Div = 118,
    Abs = 119,
    Neg = 120,
    Not = 121,
    Cnot = 122,
    Cls = 123,
    Clz = 124,
    Cnt = 125,
    Rbit = 126,
    And = 127,
    Orr = 128,
    Eor = 129,
    Bic = 130,
    Min = 131,
    Max = 132,
    Abd = 133,
    Lsl = 134,
    Lsr = 135,
    Asr = 136,
    Asrd = 137,
    Sqadd = 138,
    Uqadd = 139,
    Sqsub = 140,
    Uqsub = 141,
    Suqadd = 142,
    Usqadd = 143,
    Sxtb = 144,
    Sxth = 145,
    Sxtw = 146,
    Uxtb = 147,
    Uxth = 148,
    Uxtw = 149,
    Cmpeq = 150,
    Cmpne = 151,
    Cmpgt = 152,
    Cmpge = 153,
    Cmplt = 154,
    Cmple = 155,
    Cmphi = 156,
    Cmphs = 157,
    Cmplo = 158,
    Cmpls = 159,
    Addv = 160,
    Minv = 161,
    Maxv = 162,
    Andv = 163,
    Orv = 164,
    Eorv = 165,
    Sdot = 166,
    Udot = 167,
    Usdot = 168,
    Sudot = 169,
    Smmla = 170,
    Ummla = 171,
    Usmmla = 172,
    Adr = 173,
    Index = 174,
    Dup = 175,
    DupX = 176,
    DupqLane = 177,

    // --- Floating-Point Arithmetic, FMA, Compare, Reduce, Convert, Complex/MM (180..=249) ---
    Fadd = 180,
    Fsub = 181,
    Fmul = 182,
    Fmulx = 183,
    Fdiv = 184,
    Fmin = 185,
    Fmax = 186,
    Fminnm = 187,
    Fmaxnm = 188,
    Fabd = 189,
    Fscale = 190,
    Fabs = 191,
    Fneg = 192,
    Fsqrt = 193,
    Frecpe = 194,
    Frecps = 195,
    Frecpx = 196,
    Frsqrte = 197,
    Frsqrts = 198,
    Fexpa = 199,
    Ftmad = 200,
    Ftsmul = 201,
    Ftssel = 202,
    Fmla = 203,
    Fmls = 204,
    Fnmla = 205,
    Fnmls = 206,
    Fmad = 207,
    Fmsb = 208,
    Fnmad = 209,
    Fnmsb = 210,
    Fcmpeq = 211,
    Fcmpne = 212,
    Fcmpgt = 213,
    Fcmpge = 214,
    Fcmpuo = 215,
    Facge = 216,
    Facgt = 217,
    Fadda = 218,
    Faddv = 219,
    Fminv = 220,
    Fmaxv = 221,
    Fminnmv = 222,
    Fmaxnmv = 223,
    Frinta = 224,
    Frinti = 225,
    Frintm = 226,
    Frintn = 227,
    Frintp = 228,
    Frintx = 229,
    Frintz = 230,
    Fcvt = 231,
    Fcvtzs = 232,
    Fcvtzu = 233,
    Scvtf = 234,
    Ucvtf = 235,
    Fcvtlt = 236,
    Fcvtnt = 237,
    Fcvtx = 238,
    Fcvtxnt = 239,
    Flogb = 240,
    Fcadd = 241,
    Fcmla = 242,
    Fmmla = 243,
    Bfdot = 244,
    Bfmmla = 245,
    Bfmlalb = 246,
    Bfmlalt = 247,

    // --- Permutes, Unpack, Generic Scalable Vector & Tuples (250..=294) ---
    Sel = 250,
    Ext = 251,
    Tbl = 252,
    Tbl2 = 253,
    Tbx = 254,
    Trn1 = 255,
    Trn2 = 256,
    Uzp1 = 257,
    Uzp2 = 258,
    Zip1 = 259,
    Zip2 = 260,
    Trn1q = 261,
    Trn2q = 262,
    Uzp1q = 263,
    Uzp2q = 264,
    Zip1q = 265,
    Zip2q = 266,
    Rev = 267,
    Revb = 268,
    Revh = 269,
    Revw = 270,
    Compact = 271,
    Splice = 272,
    Clasta = 273,
    Clastb = 274,
    Lasta = 275,
    Lastb = 276,
    Insr = 277,
    Sunpklo = 278,
    Sunpkhi = 279,
    Uunpklo = 280,
    Uunpkhi = 281,
    VectorInsert = 282,
    VectorReverse = 283,
    TupleCreate2 = 284,
    TupleCreate3 = 285,
    TupleCreate4 = 286,
    TupleGet = 287,
    TupleSet = 288,

    // --- SVE2 & SVE2 Extensions (300..=389) ---
    Addhn = 300,
    Subhn = 301,
    Adcl = 302,
    Sbcl = 303,
    Addp = 304,
    Minp = 305,
    Maxp = 306,
    Faddp = 307,
    Fminp = 308,
    Fmaxp = 309,
    Fminnmp = 310,
    Fmaxnmp = 311,
    Aba = 312,
    Abal = 313,
    Abdl = 314,
    Adalp = 315,
    Addl = 316,
    Saddlbt = 317,
    Addw = 318,
    Subl = 319,
    Ssublbt = 320,
    Ssubltb = 321,
    Subw = 322,
    Hadd = 323,
    Hsub = 324,
    Mlal = 325,
    Mlsl = 326,
    Mull = 327,
    Sqdmlal = 328,
    Sqdmlalbt = 329,
    Sqdmlsl = 330,
    Sqdmlslbt = 331,
    Sqdmulh = 332,
    Sqrdmulh = 333,
    Sqrdmlah = 334,
    Sqrdmlsh = 335,
    Sqdmull = 336,
    Sqabs = 337,
    Sqneg = 338,
    Qshl = 339,
    Sqshlu = 340,
    Rshl = 341,
    Rshr = 342,
    Sra = 343,
    Shll = 344,
    Sli = 345,
    Sri = 346,
    Shrn = 347,
    Qshrn = 348,
    Sqshrun = 349,
    Qxtn = 350,
    Sqxtun = 351,
    Urecpe = 352,
    Ursqrte = 353,
    Bsl = 354,
    Bsl1n = 355,
    Bsl2n = 356,
    Nbsl = 357,
    Eor3 = 358,
    Bcax = 359,
    Xar = 360,
    Eorbt = 361,
    Eortb = 362,
    Bdep = 363,
    Bext = 364,
    Bgrp = 365,
    Cadd = 366,
    Sqcadd = 367,
    Cdot = 368,
    Cmla = 369,
    Sqrdcmlah = 370,
    Histcnt = 371,
    Histseg = 372,
    Match = 373,
    Nmatch = 374,
    Pmul = 375,
    PmullPair = 376,
    Aesd = 377,
    Aese = 378,
    Aesimc = 379,
    Aesmc = 380,
    Sm4e = 381,
    Sm4ekey = 382,
    Rax1 = 383,
}

impl SveOpCode {
    /// Returns the raw `u16` wire discriminant stored in [`SveData::op`].
    #[inline]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    /// Decodes a [`SveOpCode`] from its `u16` wire discriminant.
    #[inline]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        Some(match raw {
            0 => Self::Ptrue,
            1 => Self::Pfalse,
            2 => Self::PtestAny,
            3 => Self::PtestFirst,
            4 => Self::PtestLast,
            5 => Self::Cntp,
            6 => Self::PAnd,
            7 => Self::POrr,
            8 => Self::PEor,
            9 => Self::PBic,
            10 => Self::PNand,
            11 => Self::PNor,
            12 => Self::POrn,
            13 => Self::Brka,
            14 => Self::Brkb,
            15 => Self::Brkn,
            16 => Self::Brkpa,
            17 => Self::Brkpb,
            18 => Self::Pfirst,
            19 => Self::Pnext,
            20 => Self::Punpklo,
            21 => Self::Punpkhi,
            22 => Self::PRev,
            23 => Self::PTrn1,
            24 => Self::PTrn2,
            25 => Self::PUzp1,
            26 => Self::PUzp2,
            27 => Self::PZip1,
            28 => Self::PZip2,
            29 => Self::Rdffr,
            30 => Self::Setffr,
            31 => Self::Wrffr,
            32 => Self::ConvertFromSvbool,
            33 => Self::ConvertToSvbool,
            34 => Self::Whilelt,
            35 => Self::Whilele,
            36 => Self::Whilelo,
            37 => Self::Whilels,
            38 => Self::Whilege,
            39 => Self::Whilegt,
            40 => Self::Whilehi,
            41 => Self::Whilehs,
            42 => Self::Whilerw,
            43 => Self::Whilewr,
            44 => Self::Cntb,
            45 => Self::Cnth,
            46 => Self::Cntw,
            47 => Self::Cntd,
            48 => Self::Sqinc,
            49 => Self::Sqdec,
            50 => Self::Uqinc,
            51 => Self::Uqdec,
            52 => Self::Sqincp,
            53 => Self::Sqdecp,
            54 => Self::Uqincp,
            55 => Self::Uqdecp,
            60 => Self::Ld1,
            61 => Self::Ld1Gather,
            62 => Self::Ld1GatherIndex,
            63 => Self::Ld1GatherScalarOffset,
            64 => Self::Ld1GatherSxtw,
            65 => Self::Ld1GatherSxtwIndex,
            66 => Self::Ld1GatherUxtw,
            67 => Self::Ld1GatherUxtwIndex,
            68 => Self::Ld1rq,
            69 => Self::Ld1ro,
            70 => Self::Ldff1,
            71 => Self::Ldff1Gather,
            72 => Self::Ldff1GatherIndex,
            73 => Self::Ldff1GatherScalarOffset,
            74 => Self::Ldff1GatherSxtw,
            75 => Self::Ldff1GatherSxtwIndex,
            76 => Self::Ldff1GatherUxtw,
            77 => Self::Ldff1GatherUxtwIndex,
            78 => Self::Ldnf1,
            79 => Self::Ldnt1,
            80 => Self::Ldnt1Gather,
            81 => Self::Ldnt1GatherIndex,
            82 => Self::Ldnt1GatherScalarOffset,
            83 => Self::Ldnt1GatherUxtw,
            84 => Self::Ld2,
            85 => Self::Ld3,
            86 => Self::Ld4,
            87 => Self::St1,
            88 => Self::St1Scatter,
            89 => Self::St1ScatterIndex,
            90 => Self::St1ScatterScalarOffset,
            91 => Self::St1ScatterSxtw,
            92 => Self::St1ScatterSxtwIndex,
            93 => Self::St1ScatterUxtw,
            94 => Self::St1ScatterUxtwIndex,
            95 => Self::Stnt1,
            96 => Self::Stnt1Scatter,
            97 => Self::Stnt1ScatterIndex,
            98 => Self::Stnt1ScatterScalarOffset,
            99 => Self::Stnt1ScatterUxtw,
            100 => Self::St2,
            101 => Self::St3,
            102 => Self::St4,
            103 => Self::Prf,
            104 => Self::PrfGatherIndex,
            105 => Self::PrfGatherScalarOffset,
            106 => Self::PrfGatherSxtwIndex,
            107 => Self::PrfGatherUxtwIndex,
            110 => Self::Add,
            111 => Self::Sub,
            112 => Self::Mul,
            113 => Self::Mulh,
            114 => Self::Mla,
            115 => Self::Mls,
            116 => Self::Mad,
            117 => Self::Msb,
            118 => Self::Div,
            119 => Self::Abs,
            120 => Self::Neg,
            121 => Self::Not,
            122 => Self::Cnot,
            123 => Self::Cls,
            124 => Self::Clz,
            125 => Self::Cnt,
            126 => Self::Rbit,
            127 => Self::And,
            128 => Self::Orr,
            129 => Self::Eor,
            130 => Self::Bic,
            131 => Self::Min,
            132 => Self::Max,
            133 => Self::Abd,
            134 => Self::Lsl,
            135 => Self::Lsr,
            136 => Self::Asr,
            137 => Self::Asrd,
            138 => Self::Sqadd,
            139 => Self::Uqadd,
            140 => Self::Sqsub,
            141 => Self::Uqsub,
            142 => Self::Suqadd,
            143 => Self::Usqadd,
            144 => Self::Sxtb,
            145 => Self::Sxth,
            146 => Self::Sxtw,
            147 => Self::Uxtb,
            148 => Self::Uxth,
            149 => Self::Uxtw,
            150 => Self::Cmpeq,
            151 => Self::Cmpne,
            152 => Self::Cmpgt,
            153 => Self::Cmpge,
            154 => Self::Cmplt,
            155 => Self::Cmple,
            156 => Self::Cmphi,
            157 => Self::Cmphs,
            158 => Self::Cmplo,
            159 => Self::Cmpls,
            160 => Self::Addv,
            161 => Self::Minv,
            162 => Self::Maxv,
            163 => Self::Andv,
            164 => Self::Orv,
            165 => Self::Eorv,
            166 => Self::Sdot,
            167 => Self::Udot,
            168 => Self::Usdot,
            169 => Self::Sudot,
            170 => Self::Smmla,
            171 => Self::Ummla,
            172 => Self::Usmmla,
            173 => Self::Adr,
            174 => Self::Index,
            175 => Self::Dup,
            176 => Self::DupX,
            177 => Self::DupqLane,
            180 => Self::Fadd,
            181 => Self::Fsub,
            182 => Self::Fmul,
            183 => Self::Fmulx,
            184 => Self::Fdiv,
            185 => Self::Fmin,
            186 => Self::Fmax,
            187 => Self::Fminnm,
            188 => Self::Fmaxnm,
            189 => Self::Fabd,
            190 => Self::Fscale,
            191 => Self::Fabs,
            192 => Self::Fneg,
            193 => Self::Fsqrt,
            194 => Self::Frecpe,
            195 => Self::Frecps,
            196 => Self::Frecpx,
            197 => Self::Frsqrte,
            198 => Self::Frsqrts,
            199 => Self::Fexpa,
            200 => Self::Ftmad,
            201 => Self::Ftsmul,
            202 => Self::Ftssel,
            203 => Self::Fmla,
            204 => Self::Fmls,
            205 => Self::Fnmla,
            206 => Self::Fnmls,
            207 => Self::Fmad,
            208 => Self::Fmsb,
            209 => Self::Fnmad,
            210 => Self::Fnmsb,
            211 => Self::Fcmpeq,
            212 => Self::Fcmpne,
            213 => Self::Fcmpgt,
            214 => Self::Fcmpge,
            215 => Self::Fcmpuo,
            216 => Self::Facge,
            217 => Self::Facgt,
            218 => Self::Fadda,
            219 => Self::Faddv,
            220 => Self::Fminv,
            221 => Self::Fmaxv,
            222 => Self::Fminnmv,
            223 => Self::Fmaxnmv,
            224 => Self::Frinta,
            225 => Self::Frinti,
            226 => Self::Frintm,
            227 => Self::Frintn,
            228 => Self::Frintp,
            229 => Self::Frintx,
            230 => Self::Frintz,
            231 => Self::Fcvt,
            232 => Self::Fcvtzs,
            233 => Self::Fcvtzu,
            234 => Self::Scvtf,
            235 => Self::Ucvtf,
            236 => Self::Fcvtlt,
            237 => Self::Fcvtnt,
            238 => Self::Fcvtx,
            239 => Self::Fcvtxnt,
            240 => Self::Flogb,
            241 => Self::Fcadd,
            242 => Self::Fcmla,
            243 => Self::Fmmla,
            244 => Self::Bfdot,
            245 => Self::Bfmmla,
            246 => Self::Bfmlalb,
            247 => Self::Bfmlalt,
            250 => Self::Sel,
            251 => Self::Ext,
            252 => Self::Tbl,
            253 => Self::Tbl2,
            254 => Self::Tbx,
            255 => Self::Trn1,
            256 => Self::Trn2,
            257 => Self::Uzp1,
            258 => Self::Uzp2,
            259 => Self::Zip1,
            260 => Self::Zip2,
            261 => Self::Trn1q,
            262 => Self::Trn2q,
            263 => Self::Uzp1q,
            264 => Self::Uzp2q,
            265 => Self::Zip1q,
            266 => Self::Zip2q,
            267 => Self::Rev,
            268 => Self::Revb,
            269 => Self::Revh,
            270 => Self::Revw,
            271 => Self::Compact,
            272 => Self::Splice,
            273 => Self::Clasta,
            274 => Self::Clastb,
            275 => Self::Lasta,
            276 => Self::Lastb,
            277 => Self::Insr,
            278 => Self::Sunpklo,
            279 => Self::Sunpkhi,
            280 => Self::Uunpklo,
            281 => Self::Uunpkhi,
            282 => Self::VectorInsert,
            283 => Self::VectorReverse,
            284 => Self::TupleCreate2,
            285 => Self::TupleCreate3,
            286 => Self::TupleCreate4,
            287 => Self::TupleGet,
            288 => Self::TupleSet,
            300 => Self::Addhn,
            301 => Self::Subhn,
            302 => Self::Adcl,
            303 => Self::Sbcl,
            304 => Self::Addp,
            305 => Self::Minp,
            306 => Self::Maxp,
            307 => Self::Faddp,
            308 => Self::Fminp,
            309 => Self::Fmaxp,
            310 => Self::Fminnmp,
            311 => Self::Fmaxnmp,
            312 => Self::Aba,
            313 => Self::Abal,
            314 => Self::Abdl,
            315 => Self::Adalp,
            316 => Self::Addl,
            317 => Self::Saddlbt,
            318 => Self::Addw,
            319 => Self::Subl,
            320 => Self::Ssublbt,
            321 => Self::Ssubltb,
            322 => Self::Subw,
            323 => Self::Hadd,
            324 => Self::Hsub,
            325 => Self::Mlal,
            326 => Self::Mlsl,
            327 => Self::Mull,
            328 => Self::Sqdmlal,
            329 => Self::Sqdmlalbt,
            330 => Self::Sqdmlsl,
            331 => Self::Sqdmlslbt,
            332 => Self::Sqdmulh,
            333 => Self::Sqrdmulh,
            334 => Self::Sqrdmlah,
            335 => Self::Sqrdmlsh,
            336 => Self::Sqdmull,
            337 => Self::Sqabs,
            338 => Self::Sqneg,
            339 => Self::Qshl,
            340 => Self::Sqshlu,
            341 => Self::Rshl,
            342 => Self::Rshr,
            343 => Self::Sra,
            344 => Self::Shll,
            345 => Self::Sli,
            346 => Self::Sri,
            347 => Self::Shrn,
            348 => Self::Qshrn,
            349 => Self::Sqshrun,
            350 => Self::Qxtn,
            351 => Self::Sqxtun,
            352 => Self::Urecpe,
            353 => Self::Ursqrte,
            354 => Self::Bsl,
            355 => Self::Bsl1n,
            356 => Self::Bsl2n,
            357 => Self::Nbsl,
            358 => Self::Eor3,
            359 => Self::Bcax,
            360 => Self::Xar,
            361 => Self::Eorbt,
            362 => Self::Eortb,
            363 => Self::Bdep,
            364 => Self::Bext,
            365 => Self::Bgrp,
            366 => Self::Cadd,
            367 => Self::Sqcadd,
            368 => Self::Cdot,
            369 => Self::Cmla,
            370 => Self::Sqrdcmlah,
            371 => Self::Histcnt,
            372 => Self::Histseg,
            373 => Self::Match,
            374 => Self::Nmatch,
            375 => Self::Pmul,
            376 => Self::PmullPair,
            377 => Self::Aesd,
            378 => Self::Aese,
            379 => Self::Aesimc,
            380 => Self::Aesmc,
            381 => Self::Sm4e,
            382 => Self::Sm4ekey,
            383 => Self::Rax1,
            _ => return None,
        })
    }

    /// Returns `true` if this operation reads from memory.
    #[inline]
    pub const fn reads_mem(self) -> bool {
        let raw = self as u16;
        (raw >= 60 && raw <= 86) || (raw >= 103 && raw <= 107)
    }

    /// Returns `true` if this operation writes to memory.
    #[inline]
    pub const fn writes_mem(self) -> bool {
        let raw = self as u16;
        raw >= 87 && raw <= 102
    }

    /// Returns `true` if this operation accesses memory (load, store, or prefetch).
    #[inline]
    pub const fn is_memory(self) -> bool {
        self.reads_mem() || self.writes_mem()
    }

    /// Returns `true` if this operation reads or writes the First-Fault Register (`FFR`).
    #[inline]
    pub const fn touches_ffr(self) -> bool {
        matches!(
            self,
            Self::Rdffr
                | Self::Setffr
                | Self::Wrffr
                | Self::Ldff1
                | Self::Ldff1Gather
                | Self::Ldff1GatherIndex
                | Self::Ldff1GatherScalarOffset
                | Self::Ldff1GatherSxtw
                | Self::Ldff1GatherSxtwIndex
                | Self::Ldff1GatherUxtw
                | Self::Ldff1GatherUxtwIndex
                | Self::Ldnf1
        )
    }

    /// Returns `true` if this operation requires SVE2 (or an SVE2 sub-extension).
    #[inline]
    pub const fn is_sve2(self) -> bool {
        let raw = self as u16;
        raw >= 300
            || matches!(
                self,
                Self::Whilege
                    | Self::Whilegt
                    | Self::Whilehi
                    | Self::Whilehs
                    | Self::Whilerw
                    | Self::Whilewr
                    | Self::Ldnt1Gather
                    | Self::Ldnt1GatherIndex
                    | Self::Ldnt1GatherScalarOffset
                    | Self::Ldnt1GatherUxtw
                    | Self::Stnt1Scatter
                    | Self::Stnt1ScatterIndex
                    | Self::Stnt1ScatterScalarOffset
                    | Self::Stnt1ScatterUxtw
                    | Self::Fcvtlt
                    | Self::Fcvtnt
                    | Self::Fcvtx
                    | Self::Fcvtxnt
                    | Self::Flogb
                    | Self::Tbl2
                    | Self::Tbx
            )
    }
}

/// Auxiliary descriptor for [`crate::Opcode::SveOp`] stored in `Function::aux_sve`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SveData {
    /// Target-defined SVE operation sub-opcode (see [`SveOpCode`]).
    pub op: u16,
    /// Predication mode (`PRED_NONE`, `PRED_MERGING`, `PRED_ZEROING`, or `PRED_DONTCARE`).
    pub pred_mode: u8,
    /// Operation-specific flags (`SVE_FLAG_*` bits).
    pub flags: u8,
    /// Operation-specific signed immediate (e.g., pattern, index, shift, or scaling offset).
    pub imm: i32,
}

impl SveData {
    /// Unpredicated SVE operation.
    pub const PRED_NONE: u8 = PRED_NONE;
    /// Merging predication (`/m`).
    pub const PRED_MERGING: u8 = PRED_MERGING;
    /// Zeroing predication (`/z`).
    pub const PRED_ZEROING: u8 = PRED_ZEROING;
    /// Don't-care inactive lanes predication.
    pub const PRED_DONTCARE: u8 = PRED_DONTCARE;

    /// Constructs a new [`SveData`] record.
    #[inline]
    pub const fn new(op: u16, pred_mode: u8, flags: u8, imm: i32) -> Self {
        Self {
            op,
            pred_mode,
            flags,
            imm,
        }
    }

    /// Constructs a new [`SveData`] record from a typed [`SveOpCode`].
    #[inline]
    pub const fn from_op(op: SveOpCode, pred_mode: u8, flags: u8, imm: i32) -> Self {
        Self {
            op: op as u16,
            pred_mode,
            flags,
            imm,
        }
    }

    /// Decodes [`Self::op`] as a canonical [`SveOpCode`].
    #[inline]
    pub const fn opcode(&self) -> Option<SveOpCode> {
        SveOpCode::from_u16(self.op)
    }

    /// Returns the textual predication mode name if `pred_mode` is valid (`0..=3`).
    #[inline]
    pub const fn pred_mode_str(pred_mode: u8) -> Option<&'static str> {
        match pred_mode {
            PRED_NONE => Some("none"),
            PRED_MERGING => Some("merging"),
            PRED_ZEROING => Some("zeroing"),
            PRED_DONTCARE => Some("dontcare"),
            _ => None,
        }
    }

    /// Parses a predication mode name into its `u8` constant.
    pub fn parse_pred_mode(s: &str) -> Option<u8> {
        match s {
            "none" => Some(PRED_NONE),
            "merging" => Some(PRED_MERGING),
            "zeroing" => Some(PRED_ZEROING),
            "dontcare" => Some(PRED_DONTCARE),
            _ => None,
        }
    }
}
