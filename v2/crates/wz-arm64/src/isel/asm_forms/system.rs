//! System instructions and architected aliases.
use super::{uint, xreg};

fn cr(s: &str) -> Option<u32> {
    let n = s.strip_prefix('c')?.parse::<u32>().ok()?;
    (n < 16).then_some(n)
}

fn maintenance(m: &str, a: &[&str]) -> Option<u32> {
    let name = *a.first()?;
    let (op1, n, crm, op2, has_rt) = match m {
        "ic" => match name {
            "iallu" => (0, 7, 5, 0, false),
            "ialluis" => (0, 7, 1, 0, false),
            "ivau" => (3, 7, 5, 1, true),
            _ => return None,
        },
        "dc" => match name {
            "isw" => (0, 7, 6, 2, true),
            "csw" => (0, 7, 10, 2, true),
            "cisw" => (0, 7, 14, 2, true),
            _ => return None,
        },
        "at" => {
            let (op1, op2) = match name {
                "s1e1r" => (0, 0),
                "s1e1w" => (0, 1),
                "s1e0r" => (0, 2),
                "s1e0w" => (0, 3),
                "s1e2r" => (4, 0),
                "s1e2w" => (4, 1),
                "s12e1r" => (4, 4),
                "s12e1w" => (4, 5),
                "s12e0r" => (4, 6),
                "s12e0w" => (4, 7),
                "s1e3r" => (6, 0),
                "s1e3w" => (6, 1),
                _ => return None,
            };
            (op1, 7, 8, op2, true)
        }
        "tlbi" => {
            let (stem, crm) = name.strip_suffix("is").map_or((name, 7), |s| (s, 3));
            let (op1, op2, rt) = match stem {
                "vmalle1" => (0, 0, false),
                "alle2" => (4, 0, false),
                "alle3" => (6, 0, false),
                "vae1" => (0, 1, true),
                "vae2" => (4, 1, true),
                "vae3" => (6, 1, true),
                "aside1" => (0, 2, true),
                "vaae1" => (0, 3, true),
                "alle1" => (4, 4, false),
                "vale1" => (0, 5, true),
                "vale2" => (4, 5, true),
                "vale3" => (6, 5, true),
                "vmalls12e1" => (4, 6, false),
                "vaale1" => (0, 7, true),
                "ipas2e1" => (4, 1, true),
                "ipas2le1" => (4, 5, true),
                _ => return None,
            };
            (
                op1,
                8,
                if stem.starts_with("ipas") {
                    crm - 3
                } else {
                    crm
                },
                op2,
                rt,
            )
        }
        _ => return None,
    };
    let rt = match (has_rt, a) {
        (true, [_, r]) => xreg(r)?,
        (false, [_]) => 31,
        _ => return None,
    };
    Some(0xd5080000 | op1 << 16 | n << 12 | crm << 8 | op2 << 5 | rt)
}

pub(super) fn encode(m: &str, a: &[&str]) -> Option<u32> {
    match (m, a) {
        ("sys", [op1, n, crm, op2, tail @ ..]) => {
            let r = match tail {
                [] => 31,
                [r] => xreg(r)?,
                _ => return None,
            };
            Some(
                0xd5080000
                    | uint(op1, 7)? << 16
                    | cr(n)? << 12
                    | cr(crm)? << 8
                    | uint(op2, 7)? << 5
                    | r,
            )
        }
        ("sysl", [r, op1, n, crm, op2]) => Some(
            0xd5280000
                | uint(op1, 7)? << 16
                | cr(n)? << 12
                | cr(crm)? << 8
                | uint(op2, 7)? << 5
                | xreg(r)?,
        ),
        ("msr", [field, value]) => {
            let base = match *field {
                "spsel" => 0xd50040bf,
                "daifset" => 0xd50340df,
                "daifclr" => 0xd50340ff,
                _ => return None,
            };
            Some(base | uint(value, 15)? << 8)
        }
        ("clrex" | "dmb" | "dsb" | "isb", [opt]) => {
            let op = match m {
                "clrex" => 2,
                "dsb" => 4,
                "dmb" => 5,
                _ => 6,
            };
            let domain = match (m, *opt) {
                ("dmb" | "dsb", "oshld") => 1,
                ("dmb" | "dsb", "oshst") => 2,
                ("dmb" | "dsb", "nshld") => 5,
                ("dmb" | "dsb", "nshst") => 6,
                _ => uint(opt, 15)?,
            };
            Some(0xd503301f | domain << 8 | op << 5)
        }
        ("eret", []) => Some(0xd69f03e0),
        ("drps", []) => Some(0xd6bf03e0),
        ("hvc" | "smc" | "hlt", [n]) => Some(
            match m {
                "hvc" => 0xd4000002,
                "smc" => 0xd4000003,
                _ => 0xd4400000,
            } | uint(n, 65535)? << 5,
        ),
        ("dcps1" | "dcps2" | "dcps3", []) => Some(0xd4a00000 | m[4..].parse::<u32>().ok()?),
        ("dcps1" | "dcps2" | "dcps3", [n]) => Some(encode(m, &[])? | uint(n, 65535)? << 5),
        _ => maintenance(m, a),
    }
}
