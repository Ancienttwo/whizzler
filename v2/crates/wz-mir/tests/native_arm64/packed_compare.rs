use std::arch::aarch64::*;
use std::hint::black_box;

#[inline(never)]
fn masks(bytes: &[u8; 9], tag: u8) -> [u64; 6] {
    // The unaligned load ends exactly at the end of the input.
    unsafe {
        let a = vld1_u8(bytes.as_ptr().add(1));
        let b = vdup_n_u8(tag);
        let x = vreinterpretq_u16_u8(vcombine_u8(a, b));
        let lo = vget_low_u16(x);
        let hi = vget_high_u16(x);
        let p = vreinterpret_s32_u8(a);
        let q = vreinterpret_s32_u8(b);
        [
            vget_lane_u64::<0>(vreinterpret_u64_u8(vceq_u8(a, b))),
            vget_lane_u64::<0>(vreinterpret_u64_u8(vclt_s8(
                vreinterpret_s8_u8(a),
                vreinterpret_s8_u8(b),
            ))),
            vget_lane_u64::<0>(vreinterpret_u64_u16(vcgt_u16(lo, hi))),
            vget_lane_u64::<0>(vreinterpret_u64_u16(vcle_s16(
                vreinterpret_s16_u16(lo),
                vreinterpret_s16_u16(hi),
            ))),
            vget_lane_u64::<0>(vreinterpret_u64_u32(vcge_s32(p, q))),
            vget_lane_u64::<0>(vreinterpret_u64_u32(vclt_u32(
                vreinterpret_u32_s32(p),
                vreinterpret_u32_s32(q),
            ))),
        ]
    }
}

fn main() {
    let bytes = black_box([42, 0, 127, 128, 255, 1, 200, 127, 254]);
    for tag in 0..=255 {
        println!("{:?}", masks(&bytes, tag));
    }
    for x in [1u64, 0xdeadbeef01234567, u64::MAX] {
        let x = black_box(x);
        let y = black_box(0x9876543210123456u64);
        println!(
            "{} {} {} {}",
            y ^ x.rotate_left(13),
            x.rotate_right(39) & y,
            y.wrapping_add(x.rotate_left(9)),
            (y as u32) | (x as u32).rotate_left(7)
        );
    }
}
