//! Clean-room AArch64 SVE & SVE2 binary instruction encoder.
//!
//! All instruction bit layouts are authored clean-room from the public AArch64
//! ISA specification and verified bit-for-bit against `llvm-mc`.

pub mod fp_perm;
pub mod int;
pub mod mem;
pub mod pred;
pub mod sve2;

use core::fmt;

use wz_ir::TypeId;

/// Scalable vector register `z0..=z31`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ZReg(u8);

impl ZReg {
    /// Creates `z<n>` for `n` in `0..=31`.
    #[inline]
    pub const fn new(n: u8) -> Self {
        assert!(n <= 31, "SVE Z register number must be in 0..=31");
        Self(n)
    }

    /// Returns the 5-bit hardware register encoding (`0..=31`).
    #[inline]
    pub const fn hw(self) -> u32 {
        self.0 as u32
    }

    /// Returns the 4-bit low register encoding (`z0..=z15`) required by indexed-lane ops.
    #[inline]
    pub const fn hw4(self) -> u32 {
        assert!(self.0 <= 15, "indexed SVE Z register must be in z0..=z15");
        self.0 as u32
    }

    /// Returns the 3-bit low register encoding (`z0..=z7`) required by halfword indexed ops.
    #[inline]
    pub const fn hw3(self) -> u32 {
        assert!(self.0 <= 7, "halfword indexed SVE Z register must be in z0..=z7");
        self.0 as u32
    }

    /// Returns the logical register index (`0..=31`).
    #[inline]
    pub const fn index(self) -> u8 {
        self.0
    }

    /// Returns `(self + n) % 32` for multi-vector structure/table register lists.
    #[inline]
    pub const fn offset(self, n: u8) -> Self {
        Self((self.0 + n) % 32)
    }
}

impl fmt::Debug for ZReg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "z{}", self.0)
    }
}

/// Shorthand for [`ZReg::new`].
#[inline]
pub const fn z(n: u8) -> ZReg {
    ZReg::new(n)
}

/// Scalable predicate register `p0..=p15`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PRegSve(u8);

impl PRegSve {
    /// Creates `p<n>` for `n` in `0..=15`.
    #[inline]
    pub const fn new(n: u8) -> Self {
        assert!(n <= 15, "SVE predicate register number must be in 0..=15");
        Self(n)
    }

    /// Returns the 4-bit hardware predicate register encoding (`0..=15`).
    #[inline]
    pub const fn hw(self) -> u32 {
        self.0 as u32
    }

    /// Returns the 3-bit governing predicate encoding (`p0..=p7`).
    #[inline]
    pub const fn hw3(self) -> u32 {
        assert!(self.0 <= 7, "SVE governing predicate must be in p0..=p7");
        self.0 as u32
    }

    /// Returns the logical register index (`0..=15`).
    #[inline]
    pub const fn index(self) -> u8 {
        self.0
    }
}

impl fmt::Debug for PRegSve {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "p{}", self.0)
    }
}

/// Shorthand for [`PRegSve::new`].
#[inline]
pub const fn p(n: u8) -> PRegSve {
    PRegSve::new(n)
}

/// SVE element size field (`size` in bits `[23:22]`).
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum SveSize {
    /// 8-bit element (`.b`).
    B = 0,
    /// 16-bit element (`.h`).
    H = 1,
    /// 32-bit element (`.s`).
    S = 2,
    /// 64-bit element (`.d`).
    D = 3,
}

impl SveSize {
    /// Returns the 2-bit `size` encoding (`0..=3`).
    #[inline]
    pub const fn enc(self) -> u32 {
        self as u32
    }

    /// Returns the element size in bytes (`1`, `2`, `4`, or `8`).
    #[inline]
    pub const fn bytes(self) -> u32 {
        1 << (self as u32)
    }

    /// Returns the element size in bits (`8`, `16`, `32`, or `64`).
    #[inline]
    pub const fn bits(self) -> u32 {
        8 << (self as u32)
    }

    /// Decodes from a 2-bit tag (`0=B, 1=H, 2=S, 3=D`).
    #[inline]
    pub const fn from_enc(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::B),
            1 => Some(Self::H),
            2 => Some(Self::S),
            3 => Some(Self::D),
            _ => None,
        }
    }

    /// Derives the SVE element size from a `wz-ir` scalable vector, predicate, or scalar type.
    #[inline]
    pub const fn from_type(ty: TypeId) -> Option<Self> {
        match ty {
            TypeId::NXV16_I8 | TypeId::NXV16_I1 | TypeId::I8 => Some(Self::B),
            TypeId::NXV8_I16 | TypeId::NXV8_F16 | TypeId::NXV8_I1 | TypeId::NXV8_I8
            | TypeId::I16 | TypeId::F16 => Some(Self::H),
            TypeId::NXV4_I32 | TypeId::NXV4_F32 | TypeId::NXV4_I1 | TypeId::NXV4_I8
            | TypeId::NXV4_I16 | TypeId::I32 | TypeId::F32 => Some(Self::S),
            TypeId::NXV2_I64 | TypeId::NXV2_F64 | TypeId::NXV2_I1 | TypeId::NXV2_I8
            | TypeId::NXV2_I16 | TypeId::NXV2_I32 | TypeId::I64 | TypeId::F64
            | TypeId::PTR => Some(Self::D),
            _ => None,
        }
    }
}

/// Predicate pattern specifier (`svpattern`) for `ptrue`, `cnt*`, `inc*`, `dec*`.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PredPattern {
    Pow2 = 0,
    Vl1 = 1,
    Vl2 = 2,
    Vl3 = 3,
    Vl4 = 4,
    Vl5 = 5,
    Vl6 = 6,
    Vl7 = 7,
    Vl8 = 8,
    Vl16 = 9,
    Vl32 = 10,
    Vl64 = 11,
    Vl128 = 12,
    Vl256 = 13,
    Mul4 = 29,
    Mul3 = 30,
    All = 31,
}

impl PredPattern {
    /// Returns the 5-bit pattern encoding.
    #[inline]
    pub const fn enc(self) -> u32 {
        self as u32
    }

    /// Converts a raw 5-bit pattern integer into a [`PredPattern`] (defaults unknown reserved
    /// patterns cleanly via `from_raw_u8` returning `u32`).
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::Pow2,
            1 => Self::Vl1,
            2 => Self::Vl2,
            3 => Self::Vl3,
            4 => Self::Vl4,
            5 => Self::Vl5,
            6 => Self::Vl6,
            7 => Self::Vl7,
            8 => Self::Vl8,
            9 => Self::Vl16,
            10 => Self::Vl32,
            11 => Self::Vl64,
            12 => Self::Vl128,
            13 => Self::Vl256,
            29 => Self::Mul4,
            30 => Self::Mul3,
            31 => Self::All,
            _ => return None,
        })
    }
}

/// SVE predication mode for instructions supporting `/m` (merging) vs `/z` (zeroing).
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SvePredMode {
    /// Merging predication (`/m`).
    Merging = 0,
    /// Zeroing predication (`/z`).
    Zeroing = 1,
}

/// SVE prefetch operation (`svprfop`, 4-bit `prfop` field).
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SvePrfOp {
    Pldl1Keep = 0,
    Pldl1Strm = 1,
    Pldl2Keep = 2,
    Pldl2Strm = 3,
    Pldl3Keep = 4,
    Pldl3Strm = 5,
    Pstl1Keep = 8,
    Pstl1Strm = 9,
    Pstl2Keep = 10,
    Pstl2Strm = 11,
    Pstl3Keep = 12,
    Pstl3Strm = 13,
}

impl SvePrfOp {
    /// Returns the 4-bit hardware `prfop` encoding.
    #[inline]
    pub const fn enc(self) -> u32 {
        self as u32
    }
}

/// Lightweight streaming SVE/SVE2 instruction word buffer.
#[derive(Clone, Debug, Default)]
pub struct SveAsm {
    words: Vec<u32>,
}

impl SveAsm {
    /// Creates an empty SVE instruction buffer.
    #[inline]
    pub fn new() -> Self {
        Self { words: Vec::new() }
    }

    /// Appends one encoded 32-bit A64 SVE/SVE2 instruction word.
    #[inline]
    pub fn emit(&mut self, word: u32) {
        self.words.push(word);
    }

    /// Returns the encoded 32-bit instruction words.
    #[inline]
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// Serializes all emitted instruction words to little-endian A64 machine code bytes.
    pub fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

pub use fp_perm::*;
pub use int::*;
pub use mem::*;
pub use pred::*;
pub use sve2::*;
