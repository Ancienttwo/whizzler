//! SVE integer operands and SME streaming-mode and tile operations.
use super::{base, imm, signed, uint, xreg};

fn number(s: &str, prefix: &str, max: u32) -> Option<u32> {
    let n = s.strip_prefix(prefix)?.parse::<u32>().ok()?;
    (n <= max).then_some(n)
}
fn typed(s: &str, prefix: &str, max: u32) -> Option<(u32, u32)> {
    let (r, sz) = s.split_once('.')?;
    let size = match sz {
        "b" => 0,
        "h" => 1,
        "s" => 2,
        "d" => 3,
        _ => return None,
    };
    Some((number(r, prefix, max)?, size))
}
fn vector(s: &str) -> Option<(u32, u32)> {
    typed(s, "z", 31)
}
fn pred(s: &str, suffix: &str) -> Option<u32> {
    number(s.strip_suffix(suffix)?, "p", 7)
}

fn pattern(s: &str) -> Option<u32> {
    Some(match s {
        "pow2" => 0,
        "vl1" => 1,
        "vl2" => 2,
        "vl3" => 3,
        "vl4" => 4,
        "vl5" => 5,
        "vl6" => 6,
        "vl7" => 7,
        "vl8" => 8,
        "vl16" => 9,
        "vl32" => 10,
        "vl64" => 11,
        "vl128" => 12,
        "vl256" => 13,
        "mul4" => 29,
        "mul3" => 30,
        "all" => 31,
        _ => uint(s, 31)?,
    })
}

fn tile_mask(a: &[&str]) -> Option<u32> {
    let list = a.join(",");
    let list = list.strip_prefix('{')?.strip_suffix('}')?.trim();
    if list.is_empty() {
        return Some(0);
    }
    if list == "za" {
        return Some(255);
    }
    let mut mask = 0;
    let mut size = None;
    for t in list.split(',') {
        let (idx, sz) = typed(t.trim(), "za", 7)?;
        if idx >= 1 << sz || size.replace(sz).is_some_and(|prev| prev != sz) {
            return None;
        }
        for i in (idx..8).step_by(1 << sz) {
            mask |= 1 << i
        }
    }
    Some(mask)
}

fn add(a: &[&str]) -> Option<u32> {
    let [d, n, m, tail @ ..] = a else { return None };
    let (rd, sz) = vector(d)?;
    let word = sz << 22 | rd;
    if let Some(pg) = pred(n, "/m") {
        let [r] = tail else { return None };
        let (rm, w) = vector(r)?;
        return (vector(m)? == (rd, sz) && w == sz)
            .then_some(0x04000000 | word | pg << 10 | rm << 5);
    }
    let (rn, w) = vector(n)?;
    if w != sz {
        return None;
    }
    if let Some((rm, v)) = vector(m) {
        return (v == sz && tail.is_empty()).then_some(0x04200000 | word | rm << 16 | rn << 5);
    }
    if rd != rn {
        return None;
    }
    let mut value = uint(m, 65535)?;
    let sh = match tail {
        [] if sz != 0 && value > 255 && value % 256 == 0 => {
            value >>= 8;
            1
        }
        [] | ["lsl #0"] => 0,
        ["lsl #8"] if sz != 0 => 1,
        _ => return None,
    };
    (value <= 255).then_some(0x2520c000 | word | sh << 13 | value << 5)
}
fn ld1b(z: &str, p: &str, addr: &str) -> Option<u32> {
    let z = if let Some(z) = z.strip_prefix('{') {
        z.strip_suffix('}')?.trim()
    } else {
        z
    };
    let (rt, sz) = vector(z)?;
    let pg = pred(p, "/z")?;
    let a: Vec<_> = addr
        .strip_prefix('[')?
        .strip_suffix(']')?
        .split(',')
        .map(str::trim)
        .collect();
    let rn = base(a.first()?)?;
    let mode = match a.as_slice() {
        [_] => 0xa400a000,
        [_, n, "mul vl"] => 0xa400a000 | signed(imm(n)?, 4)? << 16,
        [_, r] | [_, r, "lsl #0"] => {
            let rm = xreg(r)?;
            if rm == 31 {
                return None;
            }
            0xa4004000 | rm << 16
        }
        _ => return None,
    };
    Some(mode | sz << 21 | pg << 10 | rn << 5 | rt)
}
pub(super) fn encode(m: &str, a: &[&str]) -> Option<u32> {
    match (m, a) {
        ("smstart" | "smstop", _) => {
            let field = match a {
                [] => 6,
                ["sm"] => 2,
                ["za"] => 4,
                _ => return None,
            };
            Some(0xd503407f | field << 8 | u32::from(m == "smstart") << 8)
        }
        ("zero", _) => Some(0xc0080000 | tile_mask(a)?),
        ("ptrue", [d, tail @ ..]) => {
            let (pd, sz) = typed(d, "p", 15)?;
            let pat = match tail {
                [] => 31,
                [s] => pattern(s)?,
                _ => return None,
            };
            Some(0x2518e000 | sz << 22 | pat << 5 | pd)
        }
        ("add", _) => add(a),
        ("ld1b", [z, p, addr]) => ld1b(z, p, addr),
        ("movprfx", [d, s]) => Some(0x0420bc00 | number(s, "z", 31)? << 5 | number(d, "z", 31)?),
        ("movprfx", [d, p, s]) => {
            let (rd, sz) = vector(d)?;
            let (rn, w) = vector(s)?;
            let (pg, m_bit) = if let Some(pg) = pred(p, "/z") {
                (pg, 0u32)
            } else {
                (pred(p, "/m")?, 1u32 << 16)
            };
            (sz == w).then_some(0x04102000 | sz << 22 | m_bit | pg << 10 | rn << 5 | rd)
        }
        _ => None,
    }
}
