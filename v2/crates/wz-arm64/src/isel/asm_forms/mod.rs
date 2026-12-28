//! Additional register-concrete forms, shared by inline and global assembly.
use super::{A64Inst, AsmStep, Size, parse_cond_code, parse_fixed_gpr, parse_imm};
mod atomic;
mod memory;
pub(crate) mod relative;
mod scalable;
mod scalar;
mod simd;
mod sysreg;
mod system;
pub(crate) use sysreg::sysreg;

fn reg(s: &str) -> Option<(u32, u32)> {
    let (r, size) = parse_fixed_gpr(s).ok()?;
    (!r.is_sp()).then_some((r.hw(), u32::from(size == Size::X)))
}
fn base(s: &str) -> Option<u32> {
    let (r, size) = parse_fixed_gpr(s).ok()?;
    (size == Size::X && !r.is_zr()).then_some(r.hw())
}
fn xreg(s: &str) -> Option<u32> {
    let (r, sf) = reg(s)?;
    (sf == 1).then_some(r)
}
fn imm(s: &str) -> Option<i64> {
    parse_imm(s, &[]).ok()?.try_into().ok()
}
fn uint(s: &str, max: u32) -> Option<u32> {
    let n = u32::try_from(imm(s)?).ok()?;
    (n <= max).then_some(n)
}
fn signed(n: i64, bits: u32) -> Option<u32> {
    let lim = 1i64 << (bits - 1);
    (-lim..lim)
        .contains(&n)
        .then_some(n as u32 & ((1 << bits) - 1))
}
fn cond(s: &str) -> Option<u32> {
    Some(parse_cond_code(s)?.enc())
}
pub(crate) fn step(m: &str, ops: &[&str]) -> Option<AsmStep> {
    if ops.iter().any(|s| s.contains('$')) {
        return None;
    }
    let lower: Vec<_> = ops.iter().map(|s| s.to_ascii_lowercase()).collect();
    let a: Vec<_> = lower.iter().map(String::as_str).collect();
    let word = atomic::encode(m, &a)
        .or_else(|| relative::immediate(m, &a))
        .or_else(|| scalar::encode(m, &a))
        .or_else(|| system::encode(m, &a))
        .or_else(|| memory::encode(m, &a))
        .or_else(|| simd::encode(m, &a))
        .or_else(|| scalable::encode(m, &a))
        .or_else(|| crate::enc::isa_tables::encode_arm64_table_inst(m, &a))?;
    Some(AsmStep::Raw(A64Inst::RawWord(word)))
}
