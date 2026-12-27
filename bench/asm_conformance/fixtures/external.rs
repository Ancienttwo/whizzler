#![no_std]

#[unsafe(no_mangle)]
pub extern "C" fn wz_external(value: u64) -> u64 {
    value.wrapping_add(9)
}
