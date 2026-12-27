//! Integer register, shifted, extended and immediate operands.
use super::{Size, imm, parse_fixed_gpr, reg, uint};

// Assemblers accept constant differences such as #(63-5).
fn shift_amount(s: &str) -> Option<u32> {
    let value = s.strip_prefix('#').unwrap_or(s);
    if let Some(expr) = value.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
        let (a, b) = expr.split_once('-')?;
        let diff = imm(a)?.checked_sub(imm(b)?)?;
        return (0..64).contains(&diff).then_some(diff as u32);
    }
    uint(s, 63)
}

fn modifier<'a>(args: &[&'a str]) -> Option<(&'a str, u32)> {
    match args {
        [] => Some(("lsl", 0)),
        [op] => {
            let mut p = op.split_whitespace();
            let name = p.next()?;
            let n = match p.next() {
                Some(s) => shift_amount(s)?,
                None if name.ends_with("xtb")
                    || name.ends_with("xth")
                    || name.ends_with("xtw")
                    || name.ends_with("xtx") =>
                {
                    0
                }
                _ => return None,
            };
            p.next().is_none().then_some((name, n))
        }
        _ => None,
    }
}
fn shifted(args: &[&str], sf: u32, rotate: bool) -> Option<u32> {
    let (name, n) = modifier(args)?;
    let kind = match name {
        "lsl" => 0,
        "lsr" => 1,
        "asr" => 2,
        "ror" if rotate => 3,
        _ => return None,
    };
    (n < 32 << sf).then_some(kind << 22 | n << 10)
}
fn arithmetic(m: &str, a: &[&str]) -> Option<u32> {
    let flags = matches!(m, "adds" | "subs" | "cmp" | "cmn" | "negs");
    let mut sub = u32::from(matches!(m, "sub" | "subs" | "cmp" | "neg" | "negs"));
    let (d, n, r, tail) = match (m, a) {
        ("cmp" | "cmn", [n, r, tail @ ..]) => (None, Some(*n), *r, tail),
        ("neg" | "negs", [d, r, tail @ ..]) => (Some(*d), None, *r, tail),
        ("add" | "adds" | "sub" | "subs", [d, n, r, tail @ ..]) => (Some(*d), Some(*n), *r, tail),
        _ => return None,
    };
    let size = parse_fixed_gpr(d.or(n)?).ok()?.1;
    let sf = u32::from(size == Size::X);
    let parse = |s: Option<&str>| match s {
        None => Some(super::super::Gpr::ZR),
        Some(s) => {
            let (r, w) = parse_fixed_gpr(s).ok()?;
            (size == w).then_some(r)
        }
    };
    let rd = parse(d)?;
    let rn = parse(n)?;
    let bits = sf << 31 | u32::from(flags) << 29 | rn.hw() << 5 | rd.hw();
    let sp_ok = !rn.is_zr() && (if flags { !rd.is_sp() } else { !rd.is_zr() });
    if let Some(v) = imm(r) {
        if !sp_ok {
            return None;
        }
        let mut val = v.unsigned_abs();
        sub ^= u32::from(v < 0);
        let shift = match modifier(tail)? {
            ("lsl", 0) if tail.is_empty() && val > 4095 && val & 4095 == 0 => {
                val >>= 12;
                1
            }
            ("lsl", 0) => 0,
            ("lsl", 12) => 1,
            _ => return None,
        };
        return (val <= 4095)
            .then_some(0x11000000 | bits | sub << 30 | shift << 22 | (val as u32) << 10);
    }
    let (rm, width) = reg(r)?;
    let word = 0x0b000000 | bits | sub << 30 | rm << 16;
    let (name, amount) = modifier(tail)?;
    let opt = match name {
        "uxtb" => 0,
        "uxth" => 1,
        "uxtw" => 2,
        "uxtx" => 3,
        "sxtb" => 4,
        "sxth" => 5,
        "sxtw" => 6,
        "sxtx" => 7,
        "lsl" if rn.is_sp() || rd.is_sp() => 2 + sf,
        _ if !rn.is_sp() && !rd.is_sp() && width == sf => {
            return Some(word | shifted(tail, sf, false)?);
        }
        _ => return None,
    };
    (sp_ok
        && amount <= 4
        && (width == u32::from(sf == 1 && opt & 3 == 3)
            || (flags && width == 0 && matches!(name, "uxtx" | "sxtx"))))
    .then_some(word | 1 << 21 | opt << 13 | amount << 10)
}

fn logic(m: &str, a: &[&str]) -> Option<u32> {
    let (opc, invert) = match m {
        "and" => (0, 0),
        "bic" => (0, 1),
        "orr" => (1, 0),
        "orn" | "mvn" => (1, 1),
        "eor" => (2, 0),
        "eon" => (2, 1),
        "ands" | "tst" => (3, 0),
        "bics" => (3, 1),
        _ => return None,
    };
    let ((rd, sf), (rn, w), r, tail) = match (m, a) {
        ("tst", [n, r, tail @ ..]) => {
            let src = reg(n)?;
            ((31, src.1), src, r, tail)
        }
        ("mvn", [d, r, tail @ ..]) => {
            let dst = reg(d)?;
            (dst, (31, dst.1), r, tail)
        }
        ("tst" | "mvn", _) => return None,
        (_, [d, n, r, tail @ ..]) => (reg(d)?, reg(n)?, r, tail),
        _ => return None,
    };
    let (rm, v) = reg(r)?;
    if sf != v || sf != w {
        return None;
    }
    Some(
        0x0a000000
            | sf << 31
            | opc << 29
            | shifted(tail, sf, true)?
            | invert << 21
            | rm << 16
            | rn << 5
            | rd,
    )
}
fn bitfield(m: &str, a: &[&str]) -> Option<u32> {
    let opc = match m {
        "sbfm" | "sbfiz" | "sbfx" | "sxtb" | "sxth" | "sxtw" => 0,
        "bfm" | "bfi" | "bfc" | "bfxil" => 1,
        "ubfm" | "ubfiz" | "ubfx" | "uxtb" | "uxth" | "uxtw" => 2,
        _ => return None,
    };
    let (rd, mut sf) = reg(a.first()?)?;
    let bits = 32 << sf;
    let (rn, r, s) = match (m, a) {
        ("sxtb" | "sxth" | "sxtw" | "uxtb" | "uxth" | "uxtw", [_, n]) => {
            let (rn, 0) = reg(n)? else { return None };
            let s = match m {
                "sxtw" | "uxtw" if sf == 1 => 31,
                "sxtb" | "uxtb" => 7,
                "sxth" | "uxth" => 15,
                _ => return None,
            };
            if opc == 2 && s != 31 {
                sf = 0
            }
            (rn, 0, s)
        }
        ("sbfm" | "bfm" | "ubfm", [_, n, r, s]) => {
            let (rn, w) = reg(n)?;
            if w != sf {
                return None;
            }
            (rn, uint(r, bits - 1)?, uint(s, bits - 1)?)
        }
        _ => {
            let (rn, l, w) = match (m, a) {
                ("bfc", [_, l, w]) => (31, l, w),
                ("bfi" | "sbfiz" | "ubfiz" | "bfxil" | "sbfx" | "ubfx", [_, n, l, w]) => {
                    let (rn, v) = reg(n)?;
                    if v != sf {
                        return None;
                    }
                    (rn, l, w)
                }
                _ => return None,
            };
            let lsb = uint(l, bits - 1)?;
            let width = uint(w, bits - lsb)?.checked_sub(1)?;
            if matches!(m, "bfi" | "bfc" | "sbfiz" | "ubfiz") {
                (rn, (bits - lsb) % bits, width)
            } else {
                (rn, lsb, lsb + width)
            }
        }
    };
    Some(0x13000000 | sf << 31 | opc << 29 | sf << 22 | r << 16 | s << 10 | rn << 5 | rd)
}
fn wide(m: &str, a: &[&str]) -> Option<u32> {
    let [d, v, tail @ ..] = a else { return None };
    let (rd, sf) = reg(d)?;
    let (op, shift, value) = match m {
        "mov" if tail.is_empty() => {
            let size = if sf == 1 { Size::X } else { Size::W };
            let n = super::super::check_imm_for_size(super::parse_imm(v, &[]).ok()?, size).ok()?;
            let mask = if sf == 1 {
                u64::MAX
            } else {
                u64::from(u32::MAX)
            };
            let mut parts = None;
            for (op, x) in [(2, n & mask), (0, !n & mask)] {
                if let Some(shift) = (0..(32 << sf))
                    .step_by(16)
                    .find(|s| x & !(0xffffu64 << s) == 0)
                {
                    parts = Some((op, shift, (x >> shift) as u32));
                    break;
                }
            }
            parts?
        }
        "movz" | "movn" | "movk" => {
            let ("lsl", shift) = modifier(tail)? else {
                return None;
            };
            if shift % 16 != 0 || shift >= 32 << sf {
                return None;
            }
            (
                match m {
                    "movn" => 0,
                    "movz" => 2,
                    _ => 3,
                },
                shift,
                uint(v, 65535)?,
            )
        }
        _ => return None,
    };
    Some(0x12800000 | sf << 31 | op << 29 | (shift / 16) << 21 | value << 5 | rd)
}

pub(super) fn encode(m: &str, a: &[&str]) -> Option<u32> {
    match (m, a) {
        ("add" | "sub" | "adds" | "subs" | "cmn" | "cmp" | "neg" | "negs", _) => arithmetic(m, a),
        ("mov" | "movk" | "movn" | "movz", _) => wide(m, a),
        ("cls" | "rev64", [d, n]) => {
            let (rd, sf) = reg(d)?;
            let (rn, w) = reg(n)?;
            if sf != w || m == "rev64" && sf != 1 {
                return None;
            }
            Some(if m == "cls" { 0x5ac01400 } else { 0x5ac00c00 } | sf << 31 | rn << 5 | rd)
        }
        ("extr" | "udiv" | "sdiv" | "lslv" | "lsrv" | "asrv" | "rorv", [d, n, r, tail @ ..]) => {
            let (rd, sf) = reg(d)?;
            let (rn, w) = reg(n)?;
            let (rm, t) = reg(r)?;
            if sf != w || sf != t {
                return None;
            }
            let base = match (m, tail) {
                ("extr", [s]) => 0x13800000 | sf << 22 | uint(s, (32 << sf) - 1)? << 10,
                (_, []) => {
                    0x1ac00000
                        | match m {
                            "udiv" => 2,
                            "sdiv" => 3,
                            "lslv" => 8,
                            "lsrv" => 9,
                            "asrv" => 10,
                            "rorv" => 11,
                            _ => return None,
                        } << 10
                }
                _ => return None,
            };
            Some(base | sf << 31 | rm << 16 | rn << 5 | rd)
        }
        _ => logic(m, a).or_else(|| bitfield(m, a)),
    }
}
