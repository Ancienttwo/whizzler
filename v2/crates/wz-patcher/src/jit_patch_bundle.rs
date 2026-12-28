//! `WJ1` / `WJ2` JIT hotpatch bundle: a self-contained, little-endian serialization of
//! patched functions, the read-only data they reference, and the external
//! symbols they bind to, loaded by the in-process hotpatch runtime and verified
//! fail-closed by [`crate::verify_patchable_bundle`].
//!
//! Inputs are plain data so the bundle format stays independent of the program
//! model and code generator; callers convert their compiled functions first.
//!
//! Layout:
//! - header: `b"WJ1\0"` (or `b"WJ2\0"` when any data relocation uses a non-`Absolute64` kind),
//!   function count, data count, external symbol count (`u32` each)
//! - external symbols: length-prefixed UTF-8 names, in first-reference order
//!   (function relocations in function order, then data relocations in data order)
//! - data entries: alignment, byte length, bytes, relocation count, then per
//!   relocation `offset: u32`, `[WJ2 only: kind: u8]`, target kind `u8`, target index `u32`, addend `i64`
//! - function entries: length-prefixed name, export flag `u8`, code length, code,
//!   relocation count, then per relocation `offset: u32`, relocation kind `u8`,
//!   target kind `u8`, target index `u32`, addend `i64`
//!
//! Target kinds are `0` (bundle function index), `1` (bundle data index), and
//! `2` (external symbol index).

use std::collections::HashMap;

use rustc_hash::FxHashSet;

use crate::PatchError;

/// Wire magic identifying a `WJ1\0` JIT hotpatch bundle (implicit `Absolute64` data relocations).
pub const WJ1_MAGIC: &[u8; 4] = b"WJ1\0";

/// Wire magic identifying a `WJ2\0` JIT hotpatch bundle (explicit typed data relocations).
pub const WJ2_MAGIC: &[u8; 4] = b"WJ2\0";

/// Relocation kinds representable in a `WJ1`/`WJ2` bundle.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JitRelocationKind {
    /// `BL`/`B` 26-bit PC-relative branch.
    Arm64Call26,
    /// `ADRP` 21-bit page-relative address.
    Arm64Page21,
    /// 12-bit page offset (`ADD`/`LDR` immediate).
    Arm64PageOff12,
    /// `ADRP` of a GOT entry.
    Arm64GotPage21,
    /// 12-bit page offset of a GOT entry.
    Arm64GotPageOff12,
    /// Absolute 64-bit address.
    Absolute64,
    /// x86-64 32-bit PC-relative displacement (`R_X86_64_PC32` / COFF `REL32`).
    X86_64Pc32,
    /// x86-64 32-bit PLT-relative branch (`R_X86_64_PLT32`).
    X86_64Plt32,
    /// x86-64 32-bit GOT-relative displacement (`R_X86_64_GOTPCREL*`).
    X86_64GotPcRel,
    /// PE/COFF x86-64 32-bit RIP-relative displacement (`IMAGE_REL_AMD64_REL32`).
    CoffRel32,
    /// PE/COFF 32-bit image-base-relative RVA (`IMAGE_REL_*_ADDR32NB`).
    CoffAddr32Nb,
    /// PE/COFF 32-bit section-relative offset (`IMAGE_REL_*_SECREL`).
    CoffSecRel,
    /// PE/COFF 16-bit 1-based section index (`IMAGE_REL_*_SECTION`).
    CoffSection,
    /// Explicit x86-64 32-bit PC-relative displacement (`PcRel32`).
    X86_64PcRel32,
    /// x86-64 Local-Exec TLS offset (`R_X86_64_TPOFF32`).
    X86_64TlsLe,
    /// x86-64 Initial-Exec TLS GOT offset (`R_X86_64_GOTTPOFF`).
    X86_64TlsIe,
    /// x86-64 General-Dynamic TLS GOT offset (`R_X86_64_TLSGD`).
    X86_64TlsGd,
    /// AArch64 Local-Exec TLS upper 12-bit offset (`R_AARCH64_TLSLE_ADD_TPREL_HI12`).
    Arm64TlsLeHi12,
    /// AArch64 Local-Exec TLS lower 12-bit offset (`R_AARCH64_TLSLE_ADD_TPREL_LO12_NC`).
    Arm64TlsLeLo12,
    /// AArch64 Initial-Exec TLS GOT page (`R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21`).
    Arm64TlsIePage21,
    /// AArch64 Initial-Exec TLS GOT page offset (`R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC`).
    Arm64TlsIePageOff12,
    /// AArch64 General-Dynamic TLS GOT page (`R_AARCH64_TLSDESC_ADR_PAGE21` / `TLSGD`).
    Arm64TlsGdPage21,
    /// AArch64 General-Dynamic TLS GOT page offset (`R_AARCH64_TLSDESC_LD64_LO12` / `TLSGD`).
    Arm64TlsGdPageOff12,
    /// PE/COFF ARM64 low 12-bit section-relative `ADD` (`IMAGE_REL_ARM64_SECREL_LOW12A`).
    CoffArm64SecRelLow12A,
    /// PE/COFF ARM64 high 12-bit section-relative `ADD` (`IMAGE_REL_ARM64_SECREL_HIGH12A`).
    CoffArm64SecRelHigh12A,
    /// PE/COFF ARM64 low 12-bit section-relative `LDR`/`STR` (`IMAGE_REL_ARM64_SECREL_LOW12L`).
    CoffArm64SecRelLow12L,
    /// Mach-O 64-bit subtractor relocation (`X86_64_RELOC_SUBTRACTOR` / `ARM64_RELOC_SUBTRACTOR`).
    MachoSubtractor64,
}

impl JitRelocationKind {
    /// Stable wire code for this relocation kind (`1..=9` for `WJ1`, `10..=27` for extended COFF/TLS/Mach-O).
    pub const fn code(self) -> u8 {
        match self {
            Self::Arm64Call26 => 1,
            Self::Arm64Page21 => 2,
            Self::Arm64PageOff12 => 3,
            Self::Arm64GotPage21 => 4,
            Self::Arm64GotPageOff12 => 5,
            Self::Absolute64 => 6,
            Self::X86_64Pc32 => 7,
            Self::X86_64Plt32 => 8,
            Self::X86_64GotPcRel => 9,
            Self::CoffRel32 => 10,
            Self::CoffAddr32Nb => 11,
            Self::CoffSecRel => 12,
            Self::CoffSection => 13,
            Self::X86_64PcRel32 => 14,
            Self::X86_64TlsLe => 15,
            Self::X86_64TlsIe => 16,
            Self::X86_64TlsGd => 17,
            Self::Arm64TlsLeHi12 => 18,
            Self::Arm64TlsLeLo12 => 19,
            Self::Arm64TlsIePage21 => 20,
            Self::Arm64TlsIePageOff12 => 21,
            Self::Arm64TlsGdPage21 => 22,
            Self::Arm64TlsGdPageOff12 => 23,
            Self::CoffArm64SecRelLow12A => 24,
            Self::CoffArm64SecRelHigh12A => 25,
            Self::CoffArm64SecRelLow12L => 26,
            Self::MachoSubtractor64 => 27,
        }
    }

    /// Decodes a wire code into a [`JitRelocationKind`].
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Arm64Call26),
            2 => Some(Self::Arm64Page21),
            3 => Some(Self::Arm64PageOff12),
            4 => Some(Self::Arm64GotPage21),
            5 => Some(Self::Arm64GotPageOff12),
            6 => Some(Self::Absolute64),
            7 => Some(Self::X86_64Pc32),
            8 => Some(Self::X86_64Plt32),
            9 => Some(Self::X86_64GotPcRel),
            10 => Some(Self::CoffRel32),
            11 => Some(Self::CoffAddr32Nb),
            12 => Some(Self::CoffSecRel),
            13 => Some(Self::CoffSection),
            14 => Some(Self::X86_64PcRel32),
            15 => Some(Self::X86_64TlsLe),
            16 => Some(Self::X86_64TlsIe),
            17 => Some(Self::X86_64TlsGd),
            18 => Some(Self::Arm64TlsLeHi12),
            19 => Some(Self::Arm64TlsLeLo12),
            20 => Some(Self::Arm64TlsIePage21),
            21 => Some(Self::Arm64TlsIePageOff12),
            22 => Some(Self::Arm64TlsGdPage21),
            23 => Some(Self::Arm64TlsGdPageOff12),
            24 => Some(Self::CoffArm64SecRelLow12A),
            25 => Some(Self::CoffArm64SecRelHigh12A),
            26 => Some(Self::CoffArm64SecRelLow12L),
            27 => Some(Self::MachoSubtractor64),
            _ => None,
        }
    }

    /// Number of bytes patched by this relocation kind.
    pub const fn byte_width(self) -> usize {
        match self {
            Self::Absolute64 | Self::MachoSubtractor64 => 8,
            Self::CoffSection => 2,
            Self::Arm64Call26
            | Self::Arm64Page21
            | Self::Arm64PageOff12
            | Self::Arm64GotPage21
            | Self::Arm64GotPageOff12
            | Self::X86_64Pc32
            | Self::X86_64Plt32
            | Self::X86_64GotPcRel
            | Self::CoffRel32
            | Self::CoffAddr32Nb
            | Self::CoffSecRel
            | Self::X86_64PcRel32
            | Self::X86_64TlsLe
            | Self::X86_64TlsIe
            | Self::X86_64TlsGd
            | Self::Arm64TlsLeHi12
            | Self::Arm64TlsLeLo12
            | Self::Arm64TlsIePage21
            | Self::Arm64TlsIePageOff12
            | Self::Arm64TlsGdPage21
            | Self::Arm64TlsGdPageOff12
            | Self::CoffArm64SecRelLow12A
            | Self::CoffArm64SecRelHigh12A
            | Self::CoffArm64SecRelLow12L => 4,
        }
    }
}

/// Target of a relocation inside a `WJ1`/`WJ2` bundle.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JitRelocationTarget<'a> {
    /// Index into the bundle's function list.
    Function(u32),
    /// Index into the bundle's data list.
    Data(u32),
    /// Symbol resolved by the loader outside the bundle.
    External(&'a str),
}

/// A code relocation within a bundled function.
#[derive(Clone, Copy, Debug)]
pub struct JitFunctionRelocation<'a> {
    pub offset: u32,
    pub kind: JitRelocationKind,
    pub target: JitRelocationTarget<'a>,
    pub addend: i64,
}

/// A typed relocation within a bundled data object.
#[derive(Clone, Copy, Debug)]
pub struct JitDataRelocation<'a> {
    pub offset: u32,
    pub kind: JitRelocationKind,
    pub target: JitRelocationTarget<'a>,
    pub addend: i64,
}

impl<'a> JitDataRelocation<'a> {
    /// Constructs a standard 64-bit absolute pointer relocation (`JitRelocationKind::Absolute64`).
    pub const fn absolute64(offset: u32, target: JitRelocationTarget<'a>, addend: i64) -> Self {
        Self {
            offset,
            kind: JitRelocationKind::Absolute64,
            target,
            addend,
        }
    }
}

/// A patched function: symbol name, export flag, machine code, and relocations.
#[derive(Clone, Debug)]
pub struct JitFunction<'a> {
    pub name: &'a str,
    pub exported: bool,
    pub code: &'a [u8],
    pub relocations: Vec<JitFunctionRelocation<'a>>,
}

/// A data object referenced by patched functions.
#[derive(Clone, Debug)]
pub struct JitData<'a> {
    pub alignment: u32,
    pub bytes: &'a [u8],
    pub relocations: Vec<JitDataRelocation<'a>>,
}

/// Serializes `functions` and `datas` into a `WJ1\0` (when all data relocations are
/// `Absolute64`) or `WJ2\0` (when any data relocation uses an explicit non-`Absolute64` kind)
/// hotpatch bundle.
pub fn build_jit_patch_bundle(functions: &[JitFunction<'_>], datas: &[JitData<'_>]) -> Vec<u8> {
    let mut ext_syms: Vec<String> = Vec::new();
    let mut ext_index: HashMap<String, u32> = HashMap::new();
    let mut intern_ext = |name: &str| -> u32 {
        if let Some(&idx) = ext_index.get(name) {
            return idx;
        }
        let idx = ext_syms.len() as u32;
        ext_syms.push(name.to_string());
        ext_index.insert(name.to_string(), idx);
        idx
    };
    let mut resolve = |target: JitRelocationTarget<'_>| -> (u8, u32) {
        match target {
            JitRelocationTarget::Function(idx) => (0, idx),
            JitRelocationTarget::Data(idx) => (1, idx),
            JitRelocationTarget::External(name) => (2, intern_ext(name)),
        }
    };

    let needs_wj2 = datas.iter().any(|d| {
        d.relocations
            .iter()
            .any(|r| r.kind != JitRelocationKind::Absolute64)
    });

    type EncodedReloc = (u32, u8, u8, u32, i64);
    let fn_relocs: Vec<Vec<EncodedReloc>> = functions
        .iter()
        .map(|f| {
            f.relocations
                .iter()
                .map(|r| {
                    let (t_kind, t_idx) = resolve(r.target);
                    (r.offset, r.kind.code(), t_kind, t_idx, r.addend)
                })
                .collect()
        })
        .collect();
    let data_relocs: Vec<Vec<EncodedReloc>> = datas
        .iter()
        .map(|d| {
            d.relocations
                .iter()
                .map(|r| {
                    let (t_kind, t_idx) = resolve(r.target);
                    (r.offset, r.kind.code(), t_kind, t_idx, r.addend)
                })
                .collect()
        })
        .collect();

    let mut buf = Vec::with_capacity(4096);
    buf.extend_from_slice(if needs_wj2 { WJ2_MAGIC } else { WJ1_MAGIC });
    buf.extend_from_slice(&(functions.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(datas.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(ext_syms.len() as u32).to_le_bytes());
    for sym in &ext_syms {
        buf.extend_from_slice(&(sym.len() as u32).to_le_bytes());
        buf.extend_from_slice(sym.as_bytes());
    }
    for (d, rels) in datas.iter().zip(&data_relocs) {
        buf.extend_from_slice(&d.alignment.to_le_bytes());
        buf.extend_from_slice(&(d.bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(d.bytes);
        buf.extend_from_slice(&(rels.len() as u32).to_le_bytes());
        for &(off, kind, tk, ti, add) in rels {
            buf.extend_from_slice(&off.to_le_bytes());
            if needs_wj2 {
                buf.push(kind);
            }
            buf.push(tk);
            buf.extend_from_slice(&ti.to_le_bytes());
            buf.extend_from_slice(&add.to_le_bytes());
        }
    }
    for (f, rels) in functions.iter().zip(&fn_relocs) {
        buf.extend_from_slice(&(f.name.len() as u32).to_le_bytes());
        buf.extend_from_slice(f.name.as_bytes());
        buf.push(u8::from(f.exported));
        buf.extend_from_slice(&(f.code.len() as u32).to_le_bytes());
        buf.extend_from_slice(f.code);
        buf.extend_from_slice(&(rels.len() as u32).to_le_bytes());
        for &(off, kind, tk, ti, add) in rels {
            buf.extend_from_slice(&off.to_le_bytes());
            buf.push(kind);
            buf.push(tk);
            buf.extend_from_slice(&ti.to_le_bytes());
            buf.extend_from_slice(&add.to_le_bytes());
        }
    }
    buf
}

// ---------------------------------------------------------------------------
// Checked `WJ1\0` parser (used by `verify_patchable_bundle` and tooling)
// ---------------------------------------------------------------------------

/// Owned relocation target decoded from a `WJ1\0` bundle.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ParsedRelocationTarget {
    /// Index into `ParsedJitBundle::functions`.
    Function(u32),
    /// Index into `ParsedJitBundle::datas`.
    Data(u32),
    /// Index into `ParsedJitBundle::external_symbols`.
    External(u32),
}

/// Decoded code relocation entry inside a [`ParsedJitFunction`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParsedFunctionRelocation {
    pub offset: u32,
    pub kind: JitRelocationKind,
    pub target: ParsedRelocationTarget,
    pub addend: i64,
}

/// Decoded typed relocation entry inside a [`ParsedJitData`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParsedDataRelocation {
    pub offset: u32,
    pub kind: JitRelocationKind,
    pub target: ParsedRelocationTarget,
    pub addend: i64,
}

/// Decoded data object entry from a `WJ1\0` bundle.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParsedJitData<'a> {
    pub alignment: u32,
    pub bytes: &'a [u8],
    pub relocations: Vec<ParsedDataRelocation>,
}

/// Decoded function entry from a `WJ1\0` bundle.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParsedJitFunction<'a> {
    pub name: &'a str,
    pub exported: bool,
    pub code: &'a [u8],
    pub relocations: Vec<ParsedFunctionRelocation>,
}

/// Validated, zero-copy view of a `WJ1\0` JIT hotpatch bundle.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParsedJitBundle<'a> {
    pub external_symbols: Vec<&'a str>,
    pub datas: Vec<ParsedJitData<'a>>,
    pub functions: Vec<ParsedJitFunction<'a>>,
}

impl ParsedJitBundle<'_> {
    /// Computes a conservative aligned byte footprint for placing all bundled
    /// data objects and functions into an executable/data slack region.
    pub fn aligned_footprint(&self) -> Option<usize> {
        let mut cursor = 0usize;
        for d in &self.datas {
            let align = (d.alignment as usize).max(16);
            cursor = align_up_checked(cursor, align)?;
            cursor = cursor.checked_add(d.bytes.len())?;
        }
        for f in &self.functions {
            cursor = align_up_checked(cursor, 16)?;
            cursor = cursor.checked_add(f.code.len())?;
        }
        Some(cursor)
    }
}

fn align_up_checked(val: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    val.checked_add(mask).map(|v| v & !mask)
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8], PatchError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| PatchError::format(format!("WJ1 bundle offset overflow reading {what}")))?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| PatchError::format(format!("WJ1 bundle truncated reading {what}")))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self, what: &str) -> Result<u8, PatchError> {
        Ok(self.take(1, what)?[0])
    }

    fn read_u32(&mut self, what: &str) -> Result<u32, PatchError> {
        let b: [u8; 4] = self.take(4, what)?.try_into().unwrap();
        Ok(u32::from_le_bytes(b))
    }

    fn read_i64(&mut self, what: &str) -> Result<i64, PatchError> {
        let b: [u8; 8] = self.take(8, what)?.try_into().unwrap();
        Ok(i64::from_le_bytes(b))
    }

    fn read_str(&mut self, what: &str) -> Result<&'a str, PatchError> {
        let len = self.read_u32(what)? as usize;
        let bytes = self.take(len, what)?;
        let s = std::str::from_utf8(bytes)
            .map_err(|_| PatchError::format(format!("WJ1 bundle contains invalid UTF-8 in {what}")))?;
        if s.is_empty() {
            return Err(PatchError::format(format!("WJ1 bundle contains empty {what}")));
        }
        Ok(s)
    }
}

fn decode_target(
    target_kind: u8,
    target_index: u32,
    fn_count: u32,
    data_count: u32,
    ext_count: u32,
) -> Result<ParsedRelocationTarget, PatchError> {
    match target_kind {
        0 => {
            if target_index >= fn_count {
                return Err(PatchError::format(format!(
                    "WJ1 relocation function target index {target_index} out of bounds (fn_count={fn_count})"
                )));
            }
            Ok(ParsedRelocationTarget::Function(target_index))
        }
        1 => {
            if target_index >= data_count {
                return Err(PatchError::format(format!(
                    "WJ1 relocation data target index {target_index} out of bounds (data_count={data_count})"
                )));
            }
            Ok(ParsedRelocationTarget::Data(target_index))
        }
        2 => {
            if target_index >= ext_count {
                return Err(PatchError::format(format!(
                    "WJ1 relocation external symbol index {target_index} out of bounds (ext_count={ext_count})"
                )));
            }
            Ok(ParsedRelocationTarget::External(target_index))
        }
        other => Err(PatchError::format(format!(
            "WJ1 relocation has unknown target kind {other}"
        ))),
    }
}

/// Parses and validates a serialized `WJ1\0` or `WJ2\0` JIT hotpatch bundle with strict
/// bounds checking and zero unbounded pre-allocations.
pub fn parse_jit_patch_bundle(bundle: &[u8]) -> Result<ParsedJitBundle<'_>, PatchError> {
    if bundle.len() < 16 {
        return Err(PatchError::format(
            "WJ1 bundle shorter than 16-byte header",
        ));
    }
    let mut r = Reader::new(bundle);
    let magic = r.take(4, "magic")?;
    let is_wj2 = if magic == WJ1_MAGIC {
        false
    } else if magic == WJ2_MAGIC {
        true
    } else {
        return Err(PatchError::format(format!(
            "invalid WJ1/WJ2 bundle magic {magic:?}"
        )));
    };
    let fn_count = r.read_u32("fn_count")?;
    let data_count = r.read_u32("data_count")?;
    let ext_count = r.read_u32("ext_count")?;

    // Guard against bogus header counts before reserving memory:
    // Each ext sym needs >= 5B (len + >=1B name), each data needs >= 12B, each fn needs >= 14B.
    let min_needed = (ext_count as usize)
        .checked_mul(5)
        .and_then(|v| (data_count as usize).checked_mul(12).and_then(|d| v.checked_add(d)))
        .and_then(|v| (fn_count as usize).checked_mul(14).and_then(|f| v.checked_add(f)))
        .ok_or_else(|| PatchError::format("WJ1 bundle header counts overflow"))?;
    if min_needed > r.remaining() {
        return Err(PatchError::format(format!(
            "WJ1 bundle header counts require at least {min_needed} bytes, only {} remaining",
            r.remaining()
        )));
    }

    let mut external_symbols = Vec::with_capacity(ext_count as usize);
    for _ in 0..ext_count {
        external_symbols.push(r.read_str("external symbol name")?);
    }

    let data_reloc_entry_size = if is_wj2 { 18 } else { 17 };
    let mut datas = Vec::with_capacity(data_count as usize);
    for _ in 0..data_count {
        let alignment = r.read_u32("data alignment")?;
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(PatchError::format(format!(
                "WJ1 data alignment {alignment} is not a non-zero power of two"
            )));
        }
        let byte_len = r.read_u32("data byte length")? as usize;
        let bytes = r.take(byte_len, "data payload")?;
        let reloc_count = r.read_u32("data relocation count")? as usize;
        if reloc_count.saturating_mul(data_reloc_entry_size) > r.remaining() {
            return Err(PatchError::format(
                "WJ1 data relocation count exceeds remaining bundle bytes",
            ));
        }
        let mut relocations = Vec::with_capacity(reloc_count);
        for _ in 0..reloc_count {
            let offset = r.read_u32("data reloc offset")?;
            let kind = if is_wj2 {
                let kind_raw = r.read_u8("data reloc kind")?;
                JitRelocationKind::from_code(kind_raw).ok_or_else(|| {
                    PatchError::format(format!("WJ2 data has unknown relocation kind {kind_raw}"))
                })?
            } else {
                JitRelocationKind::Absolute64
            };
            let target_kind = r.read_u8("data reloc target kind")?;
            let target_index = r.read_u32("data reloc target index")?;
            let addend = r.read_i64("data reloc addend")?;
            let end = (offset as usize)
                .checked_add(kind.byte_width())
                .ok_or_else(|| PatchError::format("WJ1 data reloc offset overflow"))?;
            if end > bytes.len() {
                return Err(PatchError::format(format!(
                    "WJ1 data reloc offset {offset:#x}..{end:#x} exceeds data length {}",
                    bytes.len()
                )));
            }
            let target = decode_target(target_kind, target_index, fn_count, data_count, ext_count)?;
            relocations.push(ParsedDataRelocation {
                offset,
                kind,
                target,
                addend,
            });
        }
        datas.push(ParsedJitData {
            alignment,
            bytes,
            relocations,
        });
    }

    let mut functions = Vec::with_capacity(fn_count as usize);
    let mut seen_names: FxHashSet<&str> = FxHashSet::default();
    for _ in 0..fn_count {
        let name = r.read_str("function name")?;
        if !seen_names.insert(name) {
            return Err(PatchError::format(format!(
                "WJ1 bundle contains duplicate function `{name}`"
            )));
        }
        let exported_raw = r.read_u8("function export flag")?;
        let exported = match exported_raw {
            0 => false,
            1 => true,
            other => {
                return Err(PatchError::format(format!(
                    "WJ1 function `{name}` has invalid export flag {other}"
                )));
            }
        };
        let code_len = r.read_u32("function code length")? as usize;
        let code = r.take(code_len, "function code")?;
        let reloc_count = r.read_u32("function relocation count")? as usize;
        if reloc_count.saturating_mul(18) > r.remaining() {
            return Err(PatchError::format(format!(
                "WJ1 function `{name}` relocation count exceeds remaining bundle bytes"
            )));
        }
        let mut relocations = Vec::with_capacity(reloc_count);
        for _ in 0..reloc_count {
            let offset = r.read_u32("function reloc offset")?;
            let kind_raw = r.read_u8("function reloc kind")?;
            let kind = JitRelocationKind::from_code(kind_raw).ok_or_else(|| {
                PatchError::format(format!(
                    "WJ1 function `{name}` has unknown relocation kind {kind_raw}"
                ))
            })?;
            let target_kind = r.read_u8("function reloc target kind")?;
            let target_index = r.read_u32("function reloc target index")?;
            let addend = r.read_i64("function reloc addend")?;
            let end = (offset as usize)
                .checked_add(kind.byte_width())
                .ok_or_else(|| PatchError::format("WJ1 function reloc offset overflow"))?;
            if end > code.len() {
                return Err(PatchError::format(format!(
                    "WJ1 function `{name}` reloc {offset:#x}..{end:#x} exceeds code length {}",
                    code.len()
                )));
            }
            let target = decode_target(target_kind, target_index, fn_count, data_count, ext_count)?;
            relocations.push(ParsedFunctionRelocation {
                offset,
                kind,
                target,
                addend,
            });
        }
        functions.push(ParsedJitFunction {
            name,
            exported,
            code,
            relocations,
        });
    }

    if r.remaining() != 0 {
        return Err(PatchError::format(format!(
            "WJ1 bundle has {} unexpected trailing bytes",
            r.remaining()
        )));
    }

    Ok(ParsedJitBundle {
        external_symbols,
        datas,
        functions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_valid_wj1_bundle() {
        let code_a = [0x00, 0x00, 0x00, 0x94, 0xC0, 0x03, 0x5F, 0xD6];
        let code_b = [0xC0, 0x03, 0x5F, 0xD6];
        let data_bytes = [0u8; 16];
        let bytes = build_jit_patch_bundle(
            &[
                JitFunction {
                    name: "foo",
                    exported: true,
                    code: &code_a,
                    relocations: vec![
                        JitFunctionRelocation {
                            offset: 0,
                            kind: JitRelocationKind::Arm64Call26,
                            target: JitRelocationTarget::External("puts"),
                            addend: 0,
                        },
                        JitFunctionRelocation {
                            offset: 4,
                            kind: JitRelocationKind::Arm64Page21,
                            target: JitRelocationTarget::Data(0),
                            addend: 0,
                        },
                    ],
                },
                JitFunction {
                    name: "helper",
                    exported: false,
                    code: &code_b,
                    relocations: vec![],
                },
            ],
            &[JitData {
                alignment: 8,
                bytes: &data_bytes,
                relocations: vec![JitDataRelocation {
                    offset: 0,
                    kind: JitRelocationKind::Absolute64,
                    target: JitRelocationTarget::Function(1),
                    addend: 0,
                }],
            }],
        );

        assert_eq!(&bytes[0..4], WJ1_MAGIC);
        let parsed = parse_jit_patch_bundle(&bytes).unwrap();
        assert_eq!(parsed.external_symbols, vec!["puts"]);
        assert_eq!(parsed.datas.len(), 1);
        assert_eq!(parsed.datas[0].alignment, 8);
        assert_eq!(parsed.datas[0].relocations.len(), 1);
        assert_eq!(
            parsed.datas[0].relocations[0].kind,
            JitRelocationKind::Absolute64
        );
        assert_eq!(
            parsed.datas[0].relocations[0].target,
            ParsedRelocationTarget::Function(1)
        );
        assert_eq!(parsed.functions.len(), 2);
        assert_eq!(parsed.functions[0].name, "foo");
        assert!(parsed.functions[0].exported);
        assert_eq!(parsed.functions[1].name, "helper");
        assert!(!parsed.functions[1].exported);
    }

    #[test]
    fn rejects_malformed_wj1_bundles() {
        // Too short / wrong magic
        assert!(parse_jit_patch_bundle(b"WJ1").is_err());
        assert!(parse_jit_patch_bundle(b"BAD!\0\0\0\0\0\0\0\0\0\0\0\0").is_err());

        // Bogus huge counts (must fail cleanly without OOM)
        let mut bogus = Vec::new();
        bogus.extend_from_slice(WJ1_MAGIC);
        bogus.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        bogus.extend_from_slice(&0u32.to_le_bytes());
        bogus.extend_from_slice(&0u32.to_le_bytes());
        assert!(parse_jit_patch_bundle(&bogus).is_err());

        // Trailing garbage bytes
        let mut valid = build_jit_patch_bundle(
            &[JitFunction {
                name: "f",
                exported: true,
                code: &[0xC3],
                relocations: vec![],
            }],
            &[],
        );
        valid.push(0xAA);
        assert!(parse_jit_patch_bundle(&valid).is_err());

        // Duplicate function name
        let dup = build_jit_patch_bundle(
            &[
                JitFunction {
                    name: "dup",
                    exported: true,
                    code: &[0xC3],
                    relocations: vec![],
                },
                JitFunction {
                    name: "dup",
                    exported: true,
                    code: &[0xC3],
                    relocations: vec![],
                },
            ],
            &[],
        );
        assert!(parse_jit_patch_bundle(&dup).is_err());

        // Relocation offset out of bounds
        let oob = build_jit_patch_bundle(
            &[JitFunction {
                name: "short",
                exported: true,
                code: &[0xC3],
                relocations: vec![JitFunctionRelocation {
                    offset: 0,
                    kind: JitRelocationKind::Arm64Call26,
                    target: JitRelocationTarget::External("ext"),
                    addend: 0,
                }],
            }],
            &[],
        );
        assert!(parse_jit_patch_bundle(&oob).is_err());
    }
}
