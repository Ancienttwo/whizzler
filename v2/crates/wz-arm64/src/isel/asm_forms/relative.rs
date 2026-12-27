//! PC-relative instructions with a constant displacement or local label.
use super::{A64Inst, Size, imm, memory::fp, parse_cond_code, parse_fixed_gpr, reg, uint, xreg};
use crate::enc::{Gpr, try_encode};

pub(crate) fn test_bit(r: &str, b: &str) -> Option<(Gpr, u8)> {
    let (rt, size) = parse_fixed_gpr(r).ok()?;
    let bit = uint(b, if size == Size::W { 31 } else { 63 })?;
    (!rt.is_sp()).then_some((rt, bit as u8))
}

fn prefetch(s: &str) -> Option<u32> {
    if let Some(n) = uint(s, 31) {
        return Some(n);
    }
    let kind = match s.get(..3)? {
        "pld" => 0,
        "pli" => 1,
        "pst" => 2,
        _ => return None,
    };
    let level = match s.get(3..5)? {
        "l1" => 0,
        "l2" => 1,
        "l3" => 2,
        _ => return None,
    };
    let policy = match s.get(5..)? {
        "keep" => 0,
        "strm" => 1,
        _ => return None,
    };
    Some(kind << 3 | level << 1 | policy)
}
pub(crate) fn literal(m: &str, r: &str) -> Option<u32> {
    let r = r.to_ascii_lowercase();
    let r = r.as_str();
    match m {
        "ldr" => {
            if let Some((rt, sf)) = reg(r) {
                Some(0x18000000 | sf << 30 | rt)
            } else {
                let (rt, sz) = fp(r)?;
                Some(0x1c000000 | sz.checked_sub(2)? << 30 | rt)
            }
        }
        "ldrsw" => Some(0x98000000 | xreg(r)?),
        "prfm" => Some(0xd8000000 | prefetch(r)?),
        _ => None,
    }
}

pub(crate) fn immediate(m: &str, a: &[&str]) -> Option<u32> {
    use A64Inst::*;
    if !(m.starts_with('b')
        || matches!(
            m,
            "cbz" | "cbnz" | "tbz" | "tbnz" | "adr" | "adrp" | "ldr" | "ldrsw" | "prfm"
        ))
    {
        return None;
    }
    let (s, args) = a.split_last()?;
    let offset = imm(s)?;
    if m == "adrp" {
        let [d] = args else { return None };
        let (rd, Size::X) = parse_fixed_gpr(d).ok()? else {
            return None;
        };
        if offset % 4096 != 0 {
            return None;
        }
        return try_encode(&Adrp {
            rd,
            pages: (offset / 4096).try_into().ok()?,
        })
        .ok();
    }
    let offset = i32::try_from(offset).ok()?;
    let inst = match (m, args) {
        ("b", []) => B { offset },
        ("bl", []) => Bl { offset },
        (_, []) => BCond {
            cond: parse_cond_code(m.strip_prefix("b.").or_else(|| m.strip_prefix('b'))?)?,
            offset,
        },
        ("cbz" | "cbnz", [r]) => {
            let (rt, size) = parse_fixed_gpr(r).ok()?;
            Cbz {
                rt,
                size,
                nonzero: m == "cbnz",
                offset,
            }
        }
        ("tbz" | "tbnz", [r, b]) => {
            let (rt, bit) = test_bit(r, b)?;
            Tbz {
                rt,
                bit,
                nonzero: m == "tbnz",
                offset,
            }
        }
        ("adr", [r]) => {
            let (rd, Size::X) = parse_fixed_gpr(r).ok()? else {
                return None;
            };
            Adr { rd, offset }
        }
        ("ldr" | "ldrsw" | "prfm", [r]) if offset % 4 == 0 => {
            return Some(literal(m, r)? | super::signed(i64::from(offset / 4), 19)? << 5);
        }
        _ => return None,
    };
    try_encode(&inst).ok()
}
