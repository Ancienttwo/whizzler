//! Single-register addressing modes and non-temporal pairs.
use super::{base, imm, reg, signed, uint};

pub(super) fn fp(s: &str) -> Option<(u32, u32)> {
    let size = "bhsdq".find(s.chars().next()?)? as u32;
    let n = s[1..].parse::<u32>().ok()?;
    (n < 32).then_some((n, size))
}
fn transfer(s: &str) -> Option<(u32, u32, u32)> {
    if let Some((rt, sf)) = reg(s) {
        Some((rt, 2 + sf, 0))
    } else {
        fp(s).map(|(rt, w)| (rt, w, 1))
    }
}

fn pair(m: &str, a: &[&str]) -> Option<u32> {
    let [t, u, addr] = a else { return None };
    let (rt, size, v) = transfer(t)?;
    let (rt2, size2, v2) = transfer(u)?;
    if size < 2 || (size, v) != (size2, v2) || (m == "ldnp" && rt == rt2) {
        return None;
    }
    let mut parts = addr
        .strip_prefix('[')?
        .strip_suffix(']')?
        .split(',')
        .map(str::trim);
    let rn = base(parts.next()?)?;
    let off = match parts.next() {
        None => 0,
        Some(s) => imm(s)?,
    };
    if parts.next().is_some() || off % (1 << size) != 0 {
        return None;
    }
    let opc = if v == 1 { size - 2 } else { (size - 2) * 2 };
    Some(
        0x28000000
            | opc << 30
            | v << 26
            | u32::from(m == "ldnp") << 22
            | signed(off >> size, 7)? << 15
            | rt2 << 10
            | rn << 5
            | rt,
    )
}

fn index(r: &str, tail: &[&str], scale: u32) -> Option<u32> {
    let (rm, sf) = reg(r)?;
    let (opt, s) = match tail {
        [] if sf == 1 => (3, 0),
        [ext] => {
            let mut parts = ext.split_whitespace();
            let name = parts.next()?;
            let amount = parts.next();
            let opt = match (name, sf) {
                ("uxtw", 0) => 2,
                ("lsl", 1) if amount.is_some() => 3,
                ("sxtw", 0) => 6,
                ("sxtx", 1) => 7,
                _ => return None,
            };
            let s = match amount {
                None => 0,
                Some(s) => match uint(s, scale)? {
                    n if n == scale => 1,
                    0 => 0,
                    _ => return None,
                },
            };
            if parts.next().is_some() {
                return None;
            }
            (opt, s)
        }
        _ => return None,
    };
    Some(0x00200800 | rm << 16 | opt << 13 | s << 12)
}

pub(super) fn encode(m: &str, a: &[&str]) -> Option<u32> {
    if matches!(m, "ldnp" | "stnp") {
        return pair(m, a);
    }
    let [t, addr, post @ ..] = a else { return None };
    let (load, rest) = if let Some(rest) = m.strip_prefix("ld") {
        (true, rest)
    } else {
        (false, m.strip_prefix("st")?)
    };
    let (mode, suffix) = if let Some(s) = rest.strip_prefix("ur") {
        (1, s)
    } else if let Some(s) = rest.strip_prefix("tr") {
        (2, s)
    } else {
        (0, rest.strip_prefix('r')?)
    };
    let (rt, size, v) = transfer(t)?;
    if v == 1 && mode == 2 {
        return None;
    }
    let (scale, opc) = match suffix {
        "" => (size, u32::from(load) + 2 * u32::from(size == 4)),
        "b" | "h" if v == 0 && size == 2 => (u32::from(suffix == "h"), u32::from(load)),
        "sb" | "sh" if load && v == 0 => (u32::from(suffix == "sh"), 5 - size),
        "sw" if load && v == 0 && size == 3 => (2, 2),
        _ => return None,
    };
    let pre = addr.ends_with('!');
    let addr = addr
        .strip_suffix('!')
        .unwrap_or(addr)
        .strip_prefix('[')?
        .strip_suffix(']')?;
    let parts: Vec<_> = addr.split(',').map(str::trim).collect();
    let (first, tail) = parts.split_first()?;
    let rn = base(first)?;
    let word = 0x38000000 | (scale & 3) << 30 | v << 26 | opc << 22 | rn << 5 | rt;
    if pre || !post.is_empty() {
        if mode != 0 || (v == 0 && rn == rt && rn != 31) {
            return None;
        }
        let (off, kind) = match (pre, tail, post) {
            (true, [s], []) => (imm(s)?, 3),
            (false, [], [s]) => (imm(s)?, 1),
            _ => return None,
        };
        return Some(word | signed(off, 9)? << 12 | kind << 10);
    }
    let off = match tail {
        [] => 0,
        [s] if imm(s).is_some() => imm(s)?,
        [r, ext @ ..] if mode == 0 => return Some(word | index(r, ext, scale)?),
        _ => return None,
    };
    if mode == 0 && off >= 0 && off % (1 << scale) == 0 && (off >> scale) <= 4095 {
        Some(word | 1 << 24 | ((off >> scale) as u32) << 10)
    } else {
        Some(word | signed(off, 9)? << 12 | u32::from(mode == 2) << 11)
    }
}
