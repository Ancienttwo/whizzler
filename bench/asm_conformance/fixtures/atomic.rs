#![no_std]
use portable_atomic::{AtomicU128, Ordering};

#[unsafe(no_mangle)]
pub fn wz_compare_exchange(a: &AtomicU128, old: u128, value: u128) -> bool {
    a.compare_exchange(old, value, Ordering::SeqCst, Ordering::SeqCst)
        .is_ok()
}
