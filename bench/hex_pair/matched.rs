//! The same two slice operations as matched.blood, called by the same native driver.

// The common host owns all I/O, storage and allocation. No Rust runtime services
// are needed. A panic cannot cross this C boundary.
#![no_std]

use core::slice;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    unsafe extern "C" {
        fn abort() -> !;
    }
    // SAFETY: libc abort has no preconditions and never returns.
    unsafe { abort() }
}

/// # Safety
/// The driver supplies disjoint, non-null, aligned buffers of the stated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn paired_pcm(
    samples: *const i16,
    len: usize,
    out: *mut f32,
    cap: usize,
) -> usize {
    if len != cap {
        return 0;
    }
    let samples = unsafe { slice::from_raw_parts(samples, len) };
    let out = unsafe { slice::from_raw_parts_mut(out, cap) };
    for i in 0..len {
        out[i] = f32::from(samples[i]) / 32768.0;
    }
    len
}

/// # Safety
/// The driver supplies disjoint, non-null buffers of the stated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn paired_terms(
    query: *const u8,
    len: usize,
    out: *mut u8,
    cap: usize,
) -> usize {
    if len > cap / 5 {
        return 0;
    }
    let query = unsafe { slice::from_raw_parts(query, len) };
    let out = unsafe { slice::from_raw_parts_mut(out, cap) };
    let mut n = 0;
    let mut active = false;
    for &c in query {
        if c >= 128 || c == b'_' || c.is_ascii_alphanumeric() {
            if !active {
                if n != 0 {
                    out[n] = b' ';
                    n += 1;
                }
                out[n] = b'"';
                n += 1;
                active = true;
            }
            out[n] = c;
            n += 1;
        } else if active {
            out[n] = b'"';
            out[n + 1] = b'*';
            n += 2;
            active = false;
        }
    }
    if active {
        out[n] = b'"';
        out[n + 1] = b'*';
        n += 2;
    }
    n
}
