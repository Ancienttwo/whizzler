//! Only these hand-written, bounded probes run on hardware. Never run corpus input.
use std::arch::{asm, global_asm, naked_asm};

global_asm!(
    ".text",
    ".globl _wz_global_add",
    "_wz_global_add:",
    "tbz x0, #0, 2f",
    "add x0, x0, #-2",
    "movz x10, #7",
    "add x0, x0, x10, lsl #0",
    "ret",
    "2:",
    "add x0, x0, #5",
    "ret",
);

unsafe extern "C" {
    fn wz_global_add(value: u64) -> u64;
    fn wz_external(value: u64) -> u64;
}

#[unsafe(naked)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wz_tail(value: u64) -> u64 {
    naked_asm!("b {}", sym wz_external);
}

#[inline(never)]
fn operands(mut value: u64, step: u64) -> u32 {
    let result: u32;
    unsafe {
        asm!(
            "add {val:x}, {val:x}, {step:x}",
            "cbnz {val:x}, 2f",
            "add {val:x}, {val:x}, #{bias}",
            "2:",
            "mov {result:w}, {val:w}",
            val = inout(reg) value, step = in(reg) step, bias = const 7,
            result = lateout(reg) result, options(nostack, nomem),
        );
    }
    assert_eq!(value as u32, result);
    result
}

fn main() {
    assert_eq!(operands(0, 0), 7);
    assert_eq!(operands(40, 2), 42);
    unsafe {
        let mut n = 41_u64;
        asm!("add x9, x9, #1", inout("x9") n, options(nostack, nomem));
        assert_eq!(n, 42);
        assert_eq!(wz_global_add(37), 42);
        assert_eq!(wz_global_add(38), 43);
        assert_eq!(wz_tail(33), 42);
        let src = [0x55_u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0xaa];
        let mut dst = [0_u8; 16];
        asm!(
            "ld1 {{v0.16b}}, [{src}]",
            "st1 {{v0.16b}}, [{dst}]",
            src = in(reg) src.as_ptr(), dst = in(reg) dst.as_mut_ptr(),
            out("v0") _, options(nostack),
        );
        assert_eq!(src, dst);

        // A narrow self-move clears the high half. The lane move must then
        // replace just bytes 4..8 with the original bytes 8..12.
        asm!(
            "ld1 {{v0.16b}}, [{src}]",
            "mov v1.16b, v0.16b",
            "mov v0.8b, v0.8b",
            "mov v0.s[1], v1.s[2]",
            "st1 {{v0.16b}}, [{dst}]",
            src = in(reg) src.as_ptr(), dst = in(reg) dst.as_mut_ptr(),
            out("v0") _, out("v1") _, options(nostack),
        );
        assert_eq!(dst, [0x55, 1, 2, 3, 8, 9, 10, 11, 0, 0, 0, 0, 0, 0, 0, 0]);

        // Each vector access is in bounds. Only compare the one-past pointers.
        let mut src_end = src.as_ptr();
        let mut copy = [0_u8; 16];
        let mut dst_end = copy.as_mut_ptr();
        asm!(
            "ld1 {{v1.16b}}, [x9], x11",
            "st1 {{v1.16b}}, [x10], #16",
            inout("x9") src_end, inout("x10") dst_end, in("x11") 16_usize,
            out("v1") _, options(nostack),
        );
        assert_eq!(copy, src);
        assert_eq!(src_end, src.as_ptr().add(16));
        assert_eq!(dst_end, copy.as_mut_ptr().add(16));
    }
    println!("wz-asm-ok");
}
