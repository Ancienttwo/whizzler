//! FEAT_LSE atomic read/modify/write and store-only aliases.
use super::{base, reg};

pub(super) fn encode(m: &str, ops: &[&str]) -> Option<u32> {
    let (op, order, store) = if let Some(order) = m.strip_prefix("swp") {
        (8, order, false)
    } else {
        let (rest, store) = if let Some(r) = m.strip_prefix("st") {
            (r, true)
        } else {
            (m.strip_prefix("ld")?, false)
        };
        let names = ["add", "clr", "eor", "set", "smax", "smin", "umax", "umin"];
        let op = names.iter().position(|name| rest.starts_with(name))?;
        (op as u32, rest.strip_prefix(names[op])?, store)
    };
    let (rs, sf) = reg(ops.first()?)?;
    let (rt, mem) = match (store, ops) {
        (true, [_, mem]) => (31, *mem),
        (false, [_, dest, mem]) => {
            let (rt, width) = reg(dest)?;
            if width != sf {
                return None;
            }
            (rt, *mem)
        }
        _ => return None,
    };
    let rn = base(mem.strip_prefix('[')?.strip_suffix(']')?.trim())?;
    let (size, order) = match order.as_bytes().last() {
        Some(b'b') if sf == 0 => (0, &order[..order.len() - 1]),
        Some(b'h') if sf == 0 => (1, &order[..order.len() - 1]),
        _ => (2 + sf, order),
    };
    let ar = match order {
        "" => 0,
        "l" => 1,
        "a" if !store => 2,
        "al" if !store => 3,
        _ => return None,
    };
    Some(0x38200000 | size << 30 | ar << 22 | rs << 16 | op << 12 | rn << 5 | rt)
}
