#![no_std]
mod aarch64;

#[unsafe(no_mangle)]
pub fn wz_math(x: f64, y: f64, z: f64) -> f64 {
    aarch64::sqrt(aarch64::rint(aarch64::fma(x, y, z)))
}

#[unsafe(no_mangle)]
pub fn wz_math32(x: f32, y: f32, z: f32) -> f32 {
    aarch64::sqrtf(aarch64::rintf(aarch64::fmaf(x, y, z)))
}
