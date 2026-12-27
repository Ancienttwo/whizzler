//! Cooperative scalar dispatch boundary for `whizzler_live::hot!`.

use wz_ir::InterpValue;

const _: () = assert!(core::mem::size_of::<usize>() <= 8 && core::mem::size_of::<isize>() <= 8);

mod sealed {
    pub trait Sealed {}
}

/// Sealed trait for primitive scalar types that can cross the `whizzler_live::hot!`
/// cooperative live-reload boundary via [`InterpValue`].
pub trait Scalar: sealed::Sealed + Copy {
    /// Encodes this scalar into an exact-width [`InterpValue`].
    fn to_interp(self) -> InterpValue;

    /// Decodes this scalar from an [`InterpValue`], returning `None` if the
    /// variant, bit width, or canonical bit range does not match exactly.
    fn from_interp(value: &InterpValue) -> Option<Self>;
}

macro_rules! integers {
    ($( $ty:ty => $unsigned:ty ),+ $(,)?) => {$(
        impl sealed::Sealed for $ty {}
        impl Scalar for $ty {
            fn to_interp(self) -> InterpValue {
                InterpValue::int(self as u128, Self::BITS as u8)
            }

            fn from_interp(value: &InterpValue) -> Option<Self> {
                match *value {
                    InterpValue::Int { bits, width } if width == Self::BITS as u8 =>
                        <$unsigned>::try_from(bits).ok().map(|raw| raw as Self),
                    _ => None,
                }
            }
        }
    )+};
}

integers!(i8 => u8, i16 => u16, i32 => u32, i64 => u64, isize => usize,
          u8 => u8, u16 => u16, u32 => u32, u64 => u64, usize => usize);

impl sealed::Sealed for f32 {}

impl Scalar for f32 {
    #[inline]
    fn to_interp(self) -> InterpValue {
        InterpValue::f32(self)
    }

    #[inline]
    fn from_interp(value: &InterpValue) -> Option<Self> {
        match *value {
            InterpValue::Float { bits, width: 32 } => u32::try_from(bits).ok().map(Self::from_bits),
            _ => None,
        }
    }
}

impl sealed::Sealed for f64 {}

impl Scalar for f64 {
    #[inline]
    fn to_interp(self) -> InterpValue {
        InterpValue::f64(self)
    }

    #[inline]
    fn from_interp(value: &InterpValue) -> Option<Self> {
        match *value {
            InterpValue::Float { bits, width: 64 } => u64::try_from(bits).ok().map(Self::from_bits),
            _ => None,
        }
    }
}

impl sealed::Sealed for bool {}

impl Scalar for bool {
    #[inline]
    fn to_interp(self) -> InterpValue {
        InterpValue::bool_val(self)
    }

    #[inline]
    fn from_interp(value: &InterpValue) -> Option<Self> {
        match *value {
            InterpValue::Int { bits: 0, width: 1 } => Some(false),
            InterpValue::Int { bits: 1, width: 1 } => Some(true),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{InterpValue, Pointer, TypeId};

    use super::Scalar;

    #[test]
    fn scalar_integer_roundtrips() {
        for v in [i8::MIN, -1, 0, 1, i8::MAX] {
            let iv = v.to_interp();
            assert_eq!(
                iv,
                InterpValue::Int {
                    bits: u128::from(v as u8),
                    width: 8,
                }
            );
            assert_eq!(i8::from_interp(&iv), Some(v));
        }
        for v in [i16::MIN, -1, 0, 1, i16::MAX] {
            let iv = v.to_interp();
            assert_eq!(
                iv,
                InterpValue::Int {
                    bits: u128::from(v as u16),
                    width: 16,
                }
            );
            assert_eq!(i16::from_interp(&iv), Some(v));
        }
        for v in [i32::MIN, -1, 0, 1, i32::MAX] {
            let iv = v.to_interp();
            assert_eq!(iv, InterpValue::i32(v));
            assert_eq!(i32::from_interp(&iv), Some(v));
        }
        for v in [i64::MIN, -1, 0, 1, i64::MAX] {
            let iv = v.to_interp();
            assert_eq!(iv, InterpValue::i64(v));
            assert_eq!(i64::from_interp(&iv), Some(v));
        }
        for v in [isize::MIN, -1, 0, 1, isize::MAX] {
            let iv = v.to_interp();
            assert_eq!(
                iv,
                InterpValue::Int {
                    bits: (v as usize) as u128,
                    width: isize::BITS as u8,
                }
            );
            assert_eq!(isize::from_interp(&iv), Some(v));
        }
        for v in [0_u8, 1, u8::MAX] {
            let iv = v.to_interp();
            assert_eq!(
                iv,
                InterpValue::Int {
                    bits: u128::from(v),
                    width: 8,
                }
            );
            assert_eq!(u8::from_interp(&iv), Some(v));
        }
        for v in [0_u16, 1, u16::MAX] {
            let iv = v.to_interp();
            assert_eq!(
                iv,
                InterpValue::Int {
                    bits: u128::from(v),
                    width: 16,
                }
            );
            assert_eq!(u16::from_interp(&iv), Some(v));
        }
        for v in [0_u32, 1, u32::MAX] {
            let iv = v.to_interp();
            assert_eq!(
                iv,
                InterpValue::Int {
                    bits: u128::from(v),
                    width: 32,
                }
            );
            assert_eq!(u32::from_interp(&iv), Some(v));
        }
        for v in [0_u64, 1, u64::MAX] {
            let iv = v.to_interp();
            assert_eq!(
                iv,
                InterpValue::Int {
                    bits: u128::from(v),
                    width: 64,
                }
            );
            assert_eq!(u64::from_interp(&iv), Some(v));
        }
        for v in [0_usize, 1, usize::MAX] {
            let iv = v.to_interp();
            assert_eq!(
                iv,
                InterpValue::Int {
                    bits: v as u128,
                    width: usize::BITS as u8,
                }
            );
            assert_eq!(usize::from_interp(&iv), Some(v));
        }
    }

    #[test]
    fn scalar_float_and_bool_roundtrips() {
        let f32_nan = f32::from_bits(0x7fc0_1234);
        for v in [
            -0.0_f32,
            0.0_f32,
            1.5_f32,
            f32::MIN_POSITIVE,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32_nan,
        ] {
            let iv = v.to_interp();
            assert_eq!(iv, InterpValue::f32(v));
            assert_eq!(f32::from_interp(&iv).map(f32::to_bits), Some(v.to_bits()));
        }

        let f64_nan = f64::from_bits(0x7ff8_0000_0000_1234);
        for v in [
            -0.0_f64,
            0.0_f64,
            1.5_f64,
            f64::MIN_POSITIVE,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64_nan,
        ] {
            let iv = v.to_interp();
            assert_eq!(iv, InterpValue::f64(v));
            assert_eq!(f64::from_interp(&iv).map(f64::to_bits), Some(v.to_bits()));
        }

        assert_eq!(false.to_interp(), InterpValue::Int { bits: 0, width: 1 });
        assert_eq!(true.to_interp(), InterpValue::Int { bits: 1, width: 1 });
        assert_eq!(bool::from_interp(&false.to_interp()), Some(false));
        assert_eq!(bool::from_interp(&true.to_interp()), Some(true));
    }

    #[test]
    fn scalar_rejects_mismatched_widths_and_variants() {
        assert_eq!(
            i8::from_interp(&InterpValue::Int { bits: 0, width: 16 }),
            None
        );
        assert_eq!(
            i8::from_interp(&InterpValue::Int {
                bits: 0x100,
                width: 8,
            }),
            None
        );
        assert_eq!(
            u32::from_interp(&InterpValue::Int { bits: 0, width: 64 }),
            None
        );
        assert_eq!(
            u32::from_interp(&InterpValue::Int {
                bits: u128::from(u32::MAX) + 1,
                width: 32,
            }),
            None
        );
        assert_eq!(
            i64::from_interp(&InterpValue::Int { bits: 0, width: 32 }),
            None
        );
        assert_eq!(
            i64::from_interp(&InterpValue::Int {
                bits: 0,
                width: 128,
            }),
            None
        );
        assert_eq!(
            i64::from_interp(&InterpValue::Int {
                bits: 1_u128 << 64,
                width: 64,
            }),
            None
        );
        assert_eq!(
            usize::from_interp(&InterpValue::Int { bits: 0, width: 16 }),
            None
        );
        assert_eq!(
            isize::from_interp(&InterpValue::Int {
                bits: 1_u128 << isize::BITS,
                width: isize::BITS as u8,
            }),
            None
        );
        assert_eq!(f32::from_interp(&InterpValue::f64(1.0)), None);
        assert_eq!(f32::from_interp(&InterpValue::i32(0)), None);
        assert_eq!(
            f32::from_interp(&InterpValue::Float {
                bits: u128::from(u32::MAX) + 1,
                width: 32,
            }),
            None
        );
        assert_eq!(f64::from_interp(&InterpValue::f32(1.0)), None);
        assert_eq!(f64::from_interp(&InterpValue::i64(0)), None);
        assert_eq!(
            f64::from_interp(&InterpValue::Float {
                bits: 1_u128 << 64,
                width: 64,
            }),
            None
        );
        assert_eq!(
            bool::from_interp(&InterpValue::Int { bits: 2, width: 1 }),
            None
        );
        assert_eq!(
            bool::from_interp(&InterpValue::Int { bits: 1, width: 8 }),
            None
        );
        assert_eq!(
            bool::from_interp(&InterpValue::Int { bits: 0, width: 8 }),
            None
        );
        assert_eq!(i64::from_interp(&InterpValue::Ptr(Pointer::NULL)), None);
        assert_eq!(i64::from_interp(&InterpValue::Undef(TypeId::I64)), None);
        assert_eq!(i64::from_interp(&InterpValue::Poison(TypeId::I64)), None);
    }
}
