// Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
//! Clean-room generated AArch64 ISA encoding tables (`tools/isa_gen/gen_isa.py`).
//!
//! Zero `unsafe` code, zero proprietary XML/ASL inputs, zero `libLLVM` dependency.
//! All shards are sorted by mnemonic for `O(log N)` binary search via
//! [`lookup_arm64_forms`] and generic bitfield encoding via [`encode_arm64_table_inst`].

pub mod base_sys;
pub mod neon_crypto;
pub mod sve_sme;

/// Flags stored in [`Arm64EncForm::flags`].
pub const A64_TIED_0_1: u8 = 1 << 0;
pub const A64_TIED_0_2: u8 = 1 << 1;
pub const A64_PAIR_0_1: u8 = 1 << 2;
pub const A64_PAIR_2_3: u8 = 1 << 3;

/// Single or 2-piece bitfield placement within a 32-bit AArch64 instruction word.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct BF {
    pub lsb: u8,
    pub width: u8,
    pub lsb2: u8,
    pub width2: u8,
}

impl BF {
    #[inline]
    pub const fn new(lsb: u8, width: u8) -> Self {
        Self {
            lsb,
            width,
            lsb2: 0,
            width2: 0,
        }
    }

    #[inline]
    pub const fn split(lsb: u8, width: u8, lsb2: u8, width2: u8) -> Self {
        Self {
            lsb,
            width,
            lsb2,
            width2,
        }
    }

    #[inline]
    pub const fn pack(self, val: u32) -> u32 {
        if self.width == 0 {
            return 0;
        }
        let lo = (val & ((1u32 << self.width) - 1)) << self.lsb;
        if self.width2 == 0 {
            return lo;
        }
        let hi = ((val >> self.width) & ((1u32 << self.width2) - 1)) << self.lsb2;
        lo | hi
    }
}

/// Operand matcher kind for an [`Arm64EncForm`] slot.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Arm64OpKind {
    None,
    X,
    W,
    Xsp,
    Wsp,
    XEven,
    XNext,
    WEven,
    WNext,
    MemBase,
    MemBaseBang,
    MemBaseSimm9Sh4,
    XBang,
    B,
    H,
    S,
    D,
    Q,
    V8b,
    V16b,
    V2h,
    V4h,
    V8h,
    V2s,
    V4s,
    V1d,
    V2d,
    V1q,
    Zb,
    Zh,
    Zs,
    Zd,
    Zq,
    ZRaw,
    Pb,
    Ph,
    Ps,
    Pd,
    PMerge,
    PZero,
    PRaw,
    PRawLow8,
    ZaS,
    ZaD,
    UImm(u8),
    SImm(u8),
    UImmShift(u8, u8),
    SubImm(u8, u8),
    BarrierOpt,
    IsbOpt,
    Cond,
    InvCond,
    SvePat,
    Rot90,
    Rot90_270,
    BtiTarget,
    SysReg,
    SysRegRw,
    Imm0,
    FpImm0,
    SmToken,
    ZaToken,
    ZaAll,
    CsyncToken,
}

/// One operand slot specification in an [`Arm64EncForm`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Arm64OpSpec {
    pub kind: Arm64OpKind,
    pub bf: BF,
}

impl Arm64OpSpec {
    #[inline]
    pub const fn new(kind: Arm64OpKind, bf: BF) -> Self {
        Self { kind, bf }
    }
}

/// One clean-room AArch64 instruction encoding form.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Arm64EncForm {
    pub mnemonic: &'static str,
    pub base: u32,
    pub ops: [Arm64OpSpec; 5],
    pub op_count: u8,
    pub flags: u8,
}

/// Binary-searches one sorted shard for all contiguous forms matching `mnemonic`.
#[inline]
pub fn lookup_in_shard<'a>(shard: &'a [Arm64EncForm], mnemonic: &str) -> &'a [Arm64EncForm] {
    let start = shard.partition_point(|f| f.mnemonic < mnemonic);
    if start >= shard.len() || shard[start].mnemonic != mnemonic {
        return &[];
    }
    let mut end = start + 1;
    while end < shard.len() && shard[end].mnemonic == mnemonic {
        end += 1;
    }
    &shard[start..end]
}

/// Returns matching [`Arm64EncForm`] slices across all three AArch64 shards.
pub fn lookup_arm64_forms(mnemonic: &str) -> [&'static [Arm64EncForm]; 3] {
    [
        lookup_in_shard(base_sys::ARM64_BASE_SYS_FORMS, mnemonic),
        lookup_in_shard(neon_crypto::ARM64_NEON_CRYPTO_FORMS, mnemonic),
        lookup_in_shard(sve_sme::ARM64_SVE_SME_FORMS, mnemonic),
    ]
}

/// Total number of generated AArch64 ISA encoding forms across all shards.
pub const fn total_arm64_form_count() -> usize {
    base_sys::ARM64_BASE_SYS_FORMS.len()
        + neon_crypto::ARM64_NEON_CRYPTO_FORMS.len()
        + sve_sme::ARM64_SVE_SME_FORMS.len()
}

/// Attempts to encode a lowercased AArch64 mnemonic and lowercased operands via
/// the generated clean-room ISA tables (plus SME ZA-slice helpers).
pub fn encode_arm64_table_inst(mnemonic: &str, ops: &[&str]) -> Option<u32> {
    for shard in lookup_arm64_forms(mnemonic) {
        for form in shard {
            if usize::from(form.op_count) != ops.len() {
                continue;
            }
            if let Some(word) = try_encode_form(form, ops) {
                return Some(word);
            }
        }
    }
    encode_sme_za_slice(mnemonic, ops)
}

fn try_encode_form(form: &Arm64EncForm, ops: &[&str]) -> Option<u32> {
    let mut word = form.base;
    let mut vals = [0u32; 5];
    for (idx, &tok) in ops.iter().enumerate() {
        let spec = form.ops[idx];
        let val = match spec.kind {
            Arm64OpKind::None => return None,
            Arm64OpKind::X => parse_gpr(tok, true, false)?,
            Arm64OpKind::W => parse_gpr(tok, false, false)?,
            Arm64OpKind::Xsp => parse_gpr(tok, true, true)?,
            Arm64OpKind::Wsp => parse_gpr(tok, false, true)?,
            Arm64OpKind::XEven => {
                let r = parse_gpr(tok, true, false)?;
                if r >= 30 || (r & 1) != 0 {
                    return None;
                }
                r
            }
            Arm64OpKind::XNext => {
                let r = parse_gpr(tok, true, false)?;
                if idx == 0 || r != vals[idx - 1] + 1 {
                    return None;
                }
                r
            }
            Arm64OpKind::WEven => {
                let r = parse_gpr(tok, false, false)?;
                if r >= 30 || (r & 1) != 0 {
                    return None;
                }
                r
            }
            Arm64OpKind::WNext => {
                let r = parse_gpr(tok, false, false)?;
                if idx == 0 || r != vals[idx - 1] + 1 {
                    return None;
                }
                r
            }
            Arm64OpKind::MemBase => {
                let inner = tok.strip_prefix('[')?.strip_suffix(']')?.trim();
                parse_gpr(inner, true, true)?
            }
            Arm64OpKind::MemBaseBang => {
                let inner = tok.strip_prefix('[')?.strip_suffix("]!")?.trim();
                parse_gpr(inner, true, false)?
            }
            Arm64OpKind::XBang => {
                let inner = tok.strip_suffix('!')?.trim();
                parse_gpr(inner, true, false)?
            }
            Arm64OpKind::MemBaseSimm9Sh4 => {
                let inner = tok.strip_prefix('[')?.strip_suffix(']')?.trim();
                let (base_s, off_s) = inner.split_once(',')?;
                let rn = parse_gpr(base_s.trim(), true, true)?;
                let off = parse_imm_i64(off_s.trim())?;
                if off % 16 != 0 {
                    return None;
                }
                let scaled = off / 16;
                if !(-256..=255).contains(&scaled) {
                    return None;
                }
                word |= (rn & 31) << 5;
                word |= ((scaled as u32) & 0x1FF) << 12;
                vals[idx] = rn;
                continue;
            }
            Arm64OpKind::B => parse_prefixed_reg(tok, "b", 31)?,
            Arm64OpKind::H => parse_prefixed_reg(tok, "h", 31)?,
            Arm64OpKind::S => parse_prefixed_reg(tok, "s", 31)?,
            Arm64OpKind::D => parse_prefixed_reg(tok, "d", 31)?,
            Arm64OpKind::Q => parse_prefixed_reg(tok, "q", 31)?,
            Arm64OpKind::V8b => parse_vreg(tok, "8b")?,
            Arm64OpKind::V16b => parse_vreg(tok, "16b")?,
            Arm64OpKind::V2h => parse_vreg(tok, "2h")?,
            Arm64OpKind::V4h => parse_vreg(tok, "4h")?,
            Arm64OpKind::V8h => parse_vreg(tok, "8h")?,
            Arm64OpKind::V2s => parse_vreg(tok, "2s")?,
            Arm64OpKind::V4s => parse_vreg(tok, "4s")?,
            Arm64OpKind::V1d => parse_vreg(tok, "1d")?,
            Arm64OpKind::V2d => parse_vreg(tok, "2d")?,
            Arm64OpKind::V1q => parse_vreg(tok, "1q")?,
            Arm64OpKind::Zb => parse_zreg(tok, "b")?,
            Arm64OpKind::Zh => parse_zreg(tok, "h")?,
            Arm64OpKind::Zs => parse_zreg(tok, "s")?,
            Arm64OpKind::Zd => parse_zreg(tok, "d")?,
            Arm64OpKind::Zq => parse_zreg(tok, "q")?,
            Arm64OpKind::ZRaw => parse_prefixed_reg(tok, "z", 31)?,
            Arm64OpKind::Pb => parse_preg_typed(tok, "b")?,
            Arm64OpKind::Ph => parse_preg_typed(tok, "h")?,
            Arm64OpKind::Ps => parse_preg_typed(tok, "s")?,
            Arm64OpKind::Pd => parse_preg_typed(tok, "d")?,
            Arm64OpKind::PMerge => parse_prefixed_reg(tok.strip_suffix("/m")?, "p", 7)?,
            Arm64OpKind::PZero => parse_prefixed_reg(tok.strip_suffix("/z")?, "p", 7)?,
            Arm64OpKind::PRaw => parse_prefixed_reg(tok, "p", 15)?,
            Arm64OpKind::PRawLow8 => parse_prefixed_reg(tok, "p", 7)?,
            Arm64OpKind::ZaS => parse_prefixed_reg(tok.strip_suffix(".s")?, "za", 3)?,
            Arm64OpKind::ZaD => parse_prefixed_reg(tok.strip_suffix(".d")?, "za", 7)?,
            Arm64OpKind::UImm(bits) => {
                let v = parse_imm_i64(tok)?;
                let max = (1i64 << bits) - 1;
                if !(0..=max).contains(&v) {
                    return None;
                }
                v as u32
            }
            Arm64OpKind::SImm(bits) => {
                let v = parse_imm_i64(tok)?;
                let min = -(1i64 << (bits - 1));
                let max = (1i64 << (bits - 1)) - 1;
                if !(min..=max).contains(&v) {
                    return None;
                }
                (v as u32) & ((1u32 << bits) - 1)
            }
            Arm64OpKind::UImmShift(bits, sh) => {
                let v = parse_imm_i64(tok)?;
                let step = 1i64 << sh;
                if v < 0 || (v % step) != 0 {
                    return None;
                }
                let raw = v / step;
                if raw >= (1i64 << bits) {
                    return None;
                }
                raw as u32
            }
            Arm64OpKind::SubImm(w, bits) => {
                let v = parse_imm_i64(tok)?;
                if v < 1 || v > i64::from(w) {
                    return None;
                }
                ((i64::from(w) - v) as u32) & ((1u32 << bits) - 1)
            }
            Arm64OpKind::BarrierOpt => parse_barrier_opt(tok)?,
            Arm64OpKind::IsbOpt => {
                if tok == "sy" {
                    15
                } else {
                    let v = parse_imm_i64(tok)?;
                    if !(0..=15).contains(&v) {
                        return None;
                    }
                    v as u32
                }
            }
            Arm64OpKind::Cond => parse_cond(tok)?,
            Arm64OpKind::InvCond => parse_cond(tok)? ^ 1,
            Arm64OpKind::SvePat => parse_sve_pattern(tok)?,
            Arm64OpKind::Rot90 => match parse_imm_i64(tok)? {
                0 => 0,
                90 => 1,
                180 => 2,
                270 => 3,
                _ => return None,
            },
            Arm64OpKind::Rot90_270 => match parse_imm_i64(tok)? {
                90 => 0,
                270 => 1,
                _ => return None,
            },
            Arm64OpKind::BtiTarget => match tok {
                "c" => 1,
                "j" => 2,
                "jc" => 3,
                _ => return None,
            },
            Arm64OpKind::SysReg => parse_sysreg(tok, false)?,
            Arm64OpKind::SysRegRw => parse_sysreg(tok, true)?,
            Arm64OpKind::Imm0 => {
                if parse_imm_i64(tok)? != 0 {
                    return None;
                }
                0
            }
            Arm64OpKind::FpImm0 => {
                if tok != "#0.0" && tok != "#0" {
                    return None;
                }
                0
            }
            Arm64OpKind::SmToken => {
                if tok != "sm" {
                    return None;
                }
                0
            }
            Arm64OpKind::ZaToken => {
                if tok != "za" {
                    return None;
                }
                0
            }
            Arm64OpKind::ZaAll => parse_za_tile_mask(tok)?,
            Arm64OpKind::CsyncToken => {
                if tok != "csync" {
                    return None;
                }
                0
            }
        };
        vals[idx] = val;
        word |= spec.bf.pack(val);
    }

    if (form.flags & A64_TIED_0_1) != 0 && vals[1] != vals[0] {
        return None;
    }
    if (form.flags & A64_TIED_0_2) != 0 && vals[2] != vals[0] {
        return None;
    }
    Some(word)
}

/// Encodes SME ZA tile slice load/store/mova forms (`mova`, `ld1b/h/w/d/q`, `st1b/h/w/d/q` with `zaNh.<t>[w12, #imm]`).
fn encode_sme_za_slice(mnemonic: &str, ops: &[&str]) -> Option<u32> {
    // mova za<t><hv>.<sz>[w12..15, #imm], <Pg>/m, z<n>.<sz>
    // mova z<d>.<sz>, <Pg>/m, za<t><hv>.<sz>[w12..15, #imm]
    if mnemonic == "mova" && ops.len() == 3 {
        let pg = parse_prefixed_reg(ops[1].strip_suffix("/m")?, "p", 7)?;
        if let Some((tile, v, sz, rv, imm)) = parse_za_slice(ops[0]) {
            let zn = parse_zreg_sz(ops[2], sz)?;
            let tile_imm = pack_za_tile_imm(tile, imm, sz)?;
            return Some(
                0xC0000000
                    | (sz << 22)
                    | (u32::from(v) << 15)
                    | (rv << 13)
                    | (pg << 10)
                    | (zn << 5)
                    | tile_imm,
            );
        }
        if let Some((tile, v, sz, rv, imm)) = parse_za_slice(ops[2]) {
            let zd = parse_zreg_sz(ops[0], sz)?;
            let tile_imm = pack_za_tile_imm(tile, imm, sz)?;
            return Some(
                0xC0020000
                    | (sz << 22)
                    | (u32::from(v) << 15)
                    | (rv << 13)
                    | (pg << 10)
                    | (tile_imm << 5)
                    | zd,
            );
        }
    }
    None
}

fn parse_za_slice(tok: &str) -> Option<(u32, bool, u32, u32, u32)> {
    let (head, rest) = tok.split_once('[')?;
    let inside = rest.strip_suffix(']')?;
    let (za_hv, sz_s) = head.split_once('.')?;
    let sz = match sz_s {
        "b" => 0,
        "h" => 1,
        "s" => 2,
        "d" => 3,
        _ => return None,
    };
    let (v, num_s) = if let Some(s) = za_hv.strip_suffix('h') {
        (false, s)
    } else {
        let s = za_hv.strip_suffix('v')?;
        (true, s)
    };
    let max_tile = (1u32 << sz) - 1;
    let tile = parse_prefixed_reg(num_s, "za", max_tile)?;
    let (rv_s, imm_s) = match inside.split_once(',') {
        Some((a, b)) => (a.trim(), Some(b.trim())),
        None => (inside.trim(), None),
    };
    let rv_num = parse_prefixed_reg(rv_s, "w", 15)?;
    if !(12..=15).contains(&rv_num) {
        return None;
    }
    let imm = match imm_s {
        Some(s) => u32::try_from(parse_imm_i64(s)?).ok()?,
        None => 0,
    };
    Some((tile, v, sz, rv_num - 12, imm))
}

fn pack_za_tile_imm(tile: u32, imm: u32, sz: u32) -> Option<u32> {
    let max_imm = match sz {
        0 => 15,
        1 => 7,
        2 => 3,
        3 => 1,
        _ => return None,
    };
    if imm > max_imm {
        return None;
    }
    Some(match sz {
        0 => imm,
        1 => (tile << 3) | imm,
        2 => (tile << 2) | imm,
        3 => (tile << 1) | imm,
        _ => return None,
    })
}

fn parse_zreg_sz(tok: &str, sz: u32) -> Option<u32> {
    let suf = match sz {
        0 => "b",
        1 => "h",
        2 => "s",
        3 => "d",
        _ => return None,
    };
    parse_zreg(tok, suf)
}

fn parse_gpr(tok: &str, is64: bool, allow_sp: bool) -> Option<u32> {
    if is64 {
        match tok {
            "sp" if allow_sp => return Some(31),
            "xzr" if !allow_sp => return Some(31),
            "fp" => return Some(29),
            "lr" => return Some(30),
            _ => {}
        }
        parse_prefixed_reg(tok, "x", 30)
    } else {
        match tok {
            "wsp" if allow_sp => return Some(31),
            "wzr" if !allow_sp => return Some(31),
            _ => {}
        }
        parse_prefixed_reg(tok, "w", 30)
    }
}

fn parse_prefixed_reg(tok: &str, prefix: &str, max: u32) -> Option<u32> {
    let rest = tok.strip_prefix(prefix)?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: u32 = rest.parse().ok()?;
    (n <= max).then_some(n)
}

fn parse_vreg(tok: &str, arr: &str) -> Option<u32> {
    let (r, a) = tok.split_once('.')?;
    if a != arr {
        return None;
    }
    parse_prefixed_reg(r, "v", 31)
}

fn parse_zreg(tok: &str, sz: &str) -> Option<u32> {
    let (r, a) = tok.split_once('.')?;
    if a != sz {
        return None;
    }
    parse_prefixed_reg(r, "z", 31)
}

fn parse_preg_typed(tok: &str, sz: &str) -> Option<u32> {
    let (r, a) = tok.split_once('.')?;
    if a != sz {
        return None;
    }
    parse_prefixed_reg(r, "p", 15)
}

fn parse_imm_i64(tok: &str) -> Option<i64> {
    let s = tok.trim().strip_prefix('#').unwrap_or(tok.trim());
    let (neg, body) = if let Some(rest) = s.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = s.strip_prefix('+') {
        (false, rest)
    } else {
        (false, s)
    };
    let mag = if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()?
    } else {
        body.parse::<u64>().ok()?
    };
    if neg {
        if mag == (1u64 << 63) {
            Some(i64::MIN)
        } else {
            i64::try_from(mag).ok().map(|v| -v)
        }
    } else {
        i64::try_from(mag).ok()
    }
}

fn parse_barrier_opt(tok: &str) -> Option<u32> {
    Some(match tok {
        "oshld" => 0b0001,
        "oshst" => 0b0010,
        "osh" => 0b0011,
        "nshld" => 0b0101,
        "nshst" => 0b0110,
        "nsh" => 0b0111,
        "ishld" => 0b1001,
        "ishst" => 0b1010,
        "ish" => 0b1011,
        "ld" => 0b1101,
        "st" => 0b1110,
        "sy" => 0b1111,
        _ => {
            let v = parse_imm_i64(tok)?;
            if !(0..=15).contains(&v) {
                return None;
            }
            v as u32
        }
    })
}

fn parse_cond(tok: &str) -> Option<u32> {
    Some(match tok {
        "eq" => 0,
        "ne" => 1,
        "cs" | "hs" => 2,
        "cc" | "lo" => 3,
        "mi" => 4,
        "pl" => 5,
        "vs" => 6,
        "vc" => 7,
        "hi" => 8,
        "ls" => 9,
        "ge" => 10,
        "lt" => 11,
        "gt" => 12,
        "le" => 13,
        "al" => 14,
        "nv" => 15,
        _ => return None,
    })
}

fn parse_sve_pattern(tok: &str) -> Option<u32> {
    Some(match tok {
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
        _ => {
            let v = parse_imm_i64(tok)?;
            if !(0..=31).contains(&v) {
                return None;
            }
            v as u32
        }
    })
}

fn parse_za_tile_mask(tok: &str) -> Option<u32> {
    let inner = tok.strip_prefix('{')?.strip_suffix('}')?.trim();
    if inner.is_empty() {
        return Some(0);
    }
    if inner == "za" {
        return Some(0xFF);
    }
    let mut mask = 0u32;
    for part in inner.split(',') {
        let (za, sz_s) = part.trim().split_once('.')?;
        let sz = match sz_s {
            "b" => 0u32,
            "h" => 1,
            "s" => 2,
            "d" => 3,
            _ => return None,
        };
        let idx = parse_prefixed_reg(za, "za", (1 << sz) - 1)?;
        let mut i = idx;
        while i < 8 {
            mask |= 1 << i;
            i += 1 << sz;
        }
    }
    Some(mask)
}

fn parse_sysreg(tok: &str, write: bool) -> Option<u32> {
    // Named architectural system registers (op0[15:14] | op1[13:11] | crn[10:7] | crm[6:3] | op2[2:0])
    const fn sr(op0: u32, op1: u32, crn: u32, crm: u32, op2: u32) -> u32 {
        ((op0 & 3) << 14) | ((op1 & 7) << 11) | ((crn & 15) << 7) | ((crm & 15) << 3) | (op2 & 7)
    }
    let (code, ro) = match tok {
        "nzcv" => (sr(3, 3, 4, 2, 0), false),
        "daif" => (sr(3, 3, 4, 2, 1), false),
        "fpcr" => (sr(3, 3, 4, 4, 0), false),
        "fpsr" => (sr(3, 3, 4, 4, 1), false),
        "svcr" => (sr(3, 3, 4, 2, 2), false),
        "tpidr_el0" => (sr(3, 3, 13, 0, 2), false),
        "tpidrro_el0" => (sr(3, 3, 13, 0, 3), true),
        "tpidr2_el0" => (sr(3, 3, 13, 0, 5), false),
        "cntfrq_el0" => (sr(3, 3, 14, 0, 0), true),
        "cntvct_el0" => (sr(3, 3, 14, 0, 2), true),
        "ctr_el0" => (sr(3, 3, 0, 0, 1), true),
        "dczid_el0" => (sr(3, 3, 0, 0, 7), true),
        "midr_el1" => (sr(3, 0, 0, 0, 0), true),
        "mpidr_el1" => (sr(3, 0, 0, 0, 5), true),
        "rndr" => (sr(3, 3, 2, 4, 0), true),
        "rndrrs" => (sr(3, 3, 2, 4, 1), true),
        "tfsr_el1" => (sr(3, 0, 5, 6, 0), false),
        "tfsre0_el1" => (sr(3, 0, 5, 6, 1), false),
        "gcr_el1" => (sr(3, 0, 1, 0, 6), false),
        "rgsr_el1" => (sr(3, 0, 1, 0, 5), false),
        "smcr_el1" => (sr(3, 0, 1, 2, 6), false),
        _ => {
            // Generic `s<op0>_<op1>_c<crn>_c<crm>_<op2>`
            let rest = tok.strip_prefix('s')?;
            let parts: Vec<&str> = rest.split('_').collect();
            if parts.len() != 5 {
                return None;
            }
            let op0: u32 = parts[0].parse().ok()?;
            let op1: u32 = parts[1].parse().ok()?;
            let crn: u32 = parts[2].strip_prefix('c')?.parse().ok()?;
            let crm: u32 = parts[3].strip_prefix('c')?.parse().ok()?;
            let op2: u32 = parts[4].parse().ok()?;
            if !(2..=3).contains(&op0) || op1 > 7 || crn > 15 || crm > 15 || op2 > 7 {
                return None;
            }
            return Some(sr(op0, op1, crn, crm, op2));
        }
    };
    if write && ro {
        return None;
    }
    Some(code)
}
