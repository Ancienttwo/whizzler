//! Shared `.wzpgo` v1 profile format, symbol normalization, shard merging, and Auto-FDO parsers.
//!
//! Clean-room binary format (`WZPGO\x01\x00\x00`) with strict trailing 32-byte BLAKE3 integrity
//! verification, supporting both instrumentation-based edge/block profiles (`Instr`) and
//! hardware/OS sampling Auto-FDO profiles (`Sample`) from macOS `sample`/`dtrace` and Linux
//! `perf script` (IP samples + LBR branch stacks).

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use crate::hash::Blake3Hasher;

/// 8-byte magic header for Whizzler `.wzpgo` v1 profile files.
pub const WZPGO_MAGIC: [u8; 8] = *b"WZPGO\x01\x00\x00";

/// Trailing BLAKE3 checksum length in bytes.
pub const WZPGO_CHECKSUM_LEN: usize = 32;

/// Hard upper bound on record/entry counts during decode to prevent OOM on corrupt inputs.
const MAX_DECODE_RECORDS: usize = 4_000_000;
const MAX_DECODE_STRING_BYTES: usize = 16 * 1024 * 1024;

/// User/driver-facing PGO operating mode (`WHIZZLER_PGO`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum WzPgoMode {
    /// PGO completely disabled (zero compile-time and runtime overhead).
    #[default]
    Off,
    /// Emit sharded non-atomic edge counters + atexit `.wzpgo` v1 flusher.
    Record,
    /// Collect zero-instrumentation hardware/OS sampling Auto-FDO profile.
    Sample,
    /// Apply an explicit `.wzpgo` v1 profile during release optimization.
    Use,
    /// Automatically apply the latest depot `.wzpgo` profile for release builds if present.
    Auto,
}

impl WzPgoMode {
    /// Parses a `WHIZZLER_PGO` mode string (case-insensitive, whitespace-trimmed).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" | "none" | "false" => Some(Self::Off),
            "record" | "gen" | "generate" | "instrument" | "instr" => Some(Self::Record),
            "sample" | "autofdo" | "auto-fdo" | "pmu" => Some(Self::Sample),
            "use" | "apply" => Some(Self::Use),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }

    /// Canonical lowercase mode identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Record => "record",
            Self::Sample => "sample",
            Self::Use => "use",
            Self::Auto => "auto",
        }
    }

    /// Compact 1-byte tag for cache key domain separation.
    pub const fn key_tag(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::Record => 1,
            Self::Sample => 2,
            Self::Use => 3,
            Self::Auto => 4,
        }
    }
}

impl fmt::Display for WzPgoMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Wire-format profile kind stored inside `.wzpgo` v1 files.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum WzPgoKind {
    /// Instrumentation-collected exact CFG block/edge counts.
    Instr = 1,
    /// Sampling / Auto-FDO / PMU profile (`sample`, `dtrace`, `perf script` + LBR).
    Sample = 2,
}

impl WzPgoKind {
    /// Decodes a wire tag into [`WzPgoKind`].
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Instr),
            2 => Some(Self::Sample),
            _ => None,
        }
    }

    /// Canonical lowercase name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Instr => "instr",
            Self::Sample => "sample",
        }
    }
}

impl fmt::Display for WzPgoKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Exact instrumentation record for a single function.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WzPgoInstrRecord {
    /// Normalized symbol name (via [`normalize_pgo_symbol`]).
    pub normalized_symbol: String,
    /// Structural CFG hash computed over RPO block degrees + terminator opcodes.
    pub cfg_hash: u64,
    /// Function entry execution count (`0` is preserved explicitly).
    pub entry_count: u64,
    /// Per-block execution counts `(block_id, count)`, sorted & deduped, retaining `0` counts.
    pub block_counts: Vec<(u32, u64)>,
    /// Per-edge execution counts `(src_bb, dst_bb, count)`, sorted & deduped, retaining `0` counts.
    pub edge_counts: Vec<(u32, u32, u64)>,
}

/// Sampling / Auto-FDO record for a single function.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WzPgoSampleRecord {
    /// Normalized symbol name (via [`normalize_pgo_symbol`]).
    pub normalized_symbol: String,
    /// Total observed samples attributed to this function.
    pub total_samples: u64,
    /// Source-line samples `(line, discriminator, count)`, sorted & deduped.
    pub line_samples: Vec<(u32, u32, u64)>,
    /// LBR / branch-stack pairs `(src_line_or_off, dst_line_or_off, count)`, sorted & deduped.
    pub branch_pairs: Vec<(u32, u32, u64)>,
}

/// Unified `.wzpgo` v1 profile container.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WzPgoProfile {
    pub kind: WzPgoKind,
    pub target_triple: String,
    pub instr_records: Vec<WzPgoInstrRecord>,
    pub sample_records: Vec<WzPgoSampleRecord>,
}

/// Errors produced when decoding, validating, or merging `.wzpgo` v1 profiles.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WzPgoError {
    Truncated,
    BadMagic,
    InvalidKind(u8),
    InvalidUtf8,
    ChecksumMismatch,
    TrailingBytes,
    LimitExceeded,
    EmptyMerge,
    Io(String),
}

impl fmt::Display for WzPgoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, ".wzpgo profile is truncated"),
            Self::BadMagic => write!(f, ".wzpgo profile has invalid magic header"),
            Self::InvalidKind(k) => write!(f, ".wzpgo profile has invalid kind tag {k}"),
            Self::InvalidUtf8 => write!(f, ".wzpgo profile contains invalid UTF-8"),
            Self::ChecksumMismatch => write!(f, ".wzpgo profile BLAKE3 checksum mismatch"),
            Self::TrailingBytes => write!(f, ".wzpgo profile has unexpected trailing bytes"),
            Self::LimitExceeded => write!(f, ".wzpgo profile exceeds decode safety limits"),
            Self::EmptyMerge => write!(f, "cannot merge an empty list of .wzpgo profiles"),
            Self::Io(msg) => write!(f, ".wzpgo I/O error: {msg}"),
        }
    }
}

impl std::error::Error for WzPgoError {}

impl WzPgoProfile {
    /// Creates an empty instrumentation profile for `target_triple`.
    pub fn new_instr(target_triple: impl Into<String>) -> Self {
        Self {
            kind: WzPgoKind::Instr,
            target_triple: target_triple.into(),
            instr_records: Vec::new(),
            sample_records: Vec::new(),
        }
    }

    /// Creates an empty Auto-FDO sampling profile for `target_triple`.
    pub fn new_sample(target_triple: impl Into<String>) -> Self {
        Self {
            kind: WzPgoKind::Sample,
            target_triple: target_triple.into(),
            instr_records: Vec::new(),
            sample_records: Vec::new(),
        }
    }

    /// Returns `true` when the profile contains neither instrumentation nor sample records.
    pub fn is_empty(&self) -> bool {
        self.instr_records.is_empty() && self.sample_records.is_empty()
    }

    /// Total number of function records in this profile.
    pub fn record_count(&self) -> usize {
        self.instr_records.len() + self.sample_records.len()
    }

    /// Canonicalizes ordering of all records and sub-vectors in-place for deterministic output.
    pub fn canonicalize(&mut self) {
        for rec in &mut self.instr_records {
            rec.normalized_symbol = normalize_pgo_symbol(&rec.normalized_symbol);
            rec.block_counts = merge_u32_counts(&rec.block_counts);
            rec.edge_counts = merge_u32_pair_counts(&rec.edge_counts);
        }
        self.instr_records
            .sort_by(|a, b| a.normalized_symbol.cmp(&b.normalized_symbol).then(a.cfg_hash.cmp(&b.cfg_hash)));

        for rec in &mut self.sample_records {
            rec.normalized_symbol = normalize_pgo_symbol(&rec.normalized_symbol);
            rec.line_samples = merge_u32_pair_counts(&rec.line_samples);
            rec.branch_pairs = merge_u32_pair_counts(&rec.branch_pairs);
        }
        self.sample_records
            .sort_by(|a, b| a.normalized_symbol.cmp(&b.normalized_symbol));
    }

    /// Encodes this profile into the canonical `.wzpgo` v1 binary format with trailing 32-byte BLAKE3.
    pub fn encode(&self) -> Vec<u8> {
        let mut canon = self.clone();
        canon.canonicalize();

        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(&WZPGO_MAGIC);
        buf.push(canon.kind as u8);
        write_str(&mut buf, &canon.target_triple);

        write_u32(&mut buf, canon.instr_records.len() as u32);
        for rec in &canon.instr_records {
            write_str(&mut buf, &rec.normalized_symbol);
            write_u64(&mut buf, rec.cfg_hash);
            write_u64(&mut buf, rec.entry_count);
            write_u32(&mut buf, rec.block_counts.len() as u32);
            for &(bb, count) in &rec.block_counts {
                write_u32(&mut buf, bb);
                write_u64(&mut buf, count);
            }
            write_u32(&mut buf, rec.edge_counts.len() as u32);
            for &(src, dst, count) in &rec.edge_counts {
                write_u32(&mut buf, src);
                write_u32(&mut buf, dst);
                write_u64(&mut buf, count);
            }
        }

        write_u32(&mut buf, canon.sample_records.len() as u32);
        for rec in &canon.sample_records {
            write_str(&mut buf, &rec.normalized_symbol);
            write_u64(&mut buf, rec.total_samples);
            write_u32(&mut buf, rec.line_samples.len() as u32);
            for &(line, disc, count) in &rec.line_samples {
                write_u32(&mut buf, line);
                write_u32(&mut buf, disc);
                write_u64(&mut buf, count);
            }
            write_u32(&mut buf, rec.branch_pairs.len() as u32);
            for &(src, dst, count) in &rec.branch_pairs {
                write_u32(&mut buf, src);
                write_u32(&mut buf, dst);
                write_u64(&mut buf, count);
            }
        }

        let mut hasher = Blake3Hasher::new();
        hasher.update(&buf);
        let checksum = hasher.finalize();
        buf.extend_from_slice(&checksum);
        buf
    }

    /// Decodes a single `.wzpgo` v1 profile, strictly verifying magic, structure, no trailing bytes,
    /// and the trailing 32-byte BLAKE3 checksum.
    pub fn decode(bytes: &[u8]) -> Result<Self, WzPgoError> {
        if bytes.len() < WZPGO_MAGIC.len() + 1 + WZPGO_CHECKSUM_LEN {
            return Err(WzPgoError::Truncated);
        }
        if bytes[..WZPGO_MAGIC.len()] != WZPGO_MAGIC {
            return Err(WzPgoError::BadMagic);
        }
        // Fail-closed: verify trailing BLAKE3 checksum over the entire payload before trusting lengths.
        let payload_end = bytes.len() - WZPGO_CHECKSUM_LEN;
        let mut hasher = Blake3Hasher::new();
        hasher.update(&bytes[..payload_end]);
        let expected = hasher.finalize();
        if bytes[payload_end..] != expected[..] {
            // Distinguish truncation and trailing bytes from payload/checksum corruption.
            return match decode_one_frame(bytes) {
                Ok((_, consumed)) if consumed < bytes.len() => Err(WzPgoError::TrailingBytes),
                Err(WzPgoError::Truncated) => Err(WzPgoError::Truncated),
                _ => Err(WzPgoError::ChecksumMismatch),
            };
        }
        let (profile, consumed) = decode_one_frame(bytes)?;
        if consumed != bytes.len() {
            return Err(WzPgoError::TrailingBytes);
        }
        Ok(profile)
    }

    /// Decodes one or more concatenated `.wzpgo` v1 frames (such as multi-CGU or multi-process
    /// appended shards), verifying EVERY frame's magic and trailing 32-byte BLAKE3 checksum,
    /// and merges them via [`merge_profiles`].
    pub fn decode_multi(bytes: &[u8]) -> Result<Self, WzPgoError> {
        if bytes.is_empty() {
            return Err(WzPgoError::Truncated);
        }
        let mut frames = Vec::new();
        let mut offset = 0usize;
        while offset < bytes.len() {
            let (profile, consumed) = decode_one_frame(&bytes[offset..])?;
            frames.push(profile);
            offset += consumed;
        }
        merge_profiles(&frames)
    }

    /// Reads and decodes a `.wzpgo` v1 file (supporting both single-frame and concatenated shards).
    pub fn read_file(path: &Path) -> Result<Self, WzPgoError> {
        let bytes = std::fs::read(path).map_err(|e| WzPgoError::Io(e.to_string()))?;
        Self::decode_multi(&bytes)
    }

    /// Encodes and writes a `.wzpgo` v1 file to `path`.
    pub fn write_file(&self, path: &Path) -> Result<(), WzPgoError> {
        let bytes = self.encode();
        std::fs::write(path, bytes).map_err(|e| WzPgoError::Io(e.to_string()))
    }

    /// Returns the deterministic 64-char lowercase BLAKE3 hex digest of this profile's canonical wire bytes.
    pub fn blake3_hex(&self) -> String {
        let encoded = self.encode();
        let mut hasher = Blake3Hasher::new();
        hasher.update(&encoded);
        crate::hash::hex(&hasher.finalize())
    }
}

/// Decodes one `.wzpgo` v1 frame from the start of `bytes`, returning `(profile, total_frame_bytes)`.
fn decode_one_frame(bytes: &[u8]) -> Result<(WzPgoProfile, usize), WzPgoError> {
    if bytes.len() < WZPGO_MAGIC.len() + 1 + WZPGO_CHECKSUM_LEN {
        return Err(WzPgoError::Truncated);
    }
    if bytes[..WZPGO_MAGIC.len()] != WZPGO_MAGIC {
        return Err(WzPgoError::BadMagic);
    }

    let mut cur = Cursor::new(bytes, WZPGO_MAGIC.len());
    let kind_raw = cur.read_u8()?;
    let kind = WzPgoKind::from_u8(kind_raw).ok_or(WzPgoError::InvalidKind(kind_raw))?;
    let target_triple = cur.read_str()?;

    let instr_len = cur.read_count()?;
    let mut instr_records = Vec::with_capacity(instr_len.min(1024));
    for _ in 0..instr_len {
        let normalized_symbol = cur.read_str()?;
        let cfg_hash = cur.read_u64()?;
        let entry_count = cur.read_u64()?;
        let block_len = cur.read_count()?;
        let mut block_counts = Vec::with_capacity(block_len.min(256));
        for _ in 0..block_len {
            let bb = cur.read_u32()?;
            let count = cur.read_u64()?;
            block_counts.push((bb, count));
        }
        let edge_len = cur.read_count()?;
        let mut edge_counts = Vec::with_capacity(edge_len.min(256));
        for _ in 0..edge_len {
            let src = cur.read_u32()?;
            let dst = cur.read_u32()?;
            let count = cur.read_u64()?;
            edge_counts.push((src, dst, count));
        }
        instr_records.push(WzPgoInstrRecord {
            normalized_symbol,
            cfg_hash,
            entry_count,
            block_counts,
            edge_counts,
        });
    }

    let sample_len = cur.read_count()?;
    let mut sample_records = Vec::with_capacity(sample_len.min(1024));
    for _ in 0..sample_len {
        let normalized_symbol = cur.read_str()?;
        let total_samples = cur.read_u64()?;
        let line_len = cur.read_count()?;
        let mut line_samples = Vec::with_capacity(line_len.min(256));
        for _ in 0..line_len {
            let line = cur.read_u32()?;
            let disc = cur.read_u32()?;
            let count = cur.read_u64()?;
            line_samples.push((line, disc, count));
        }
        let br_len = cur.read_count()?;
        let mut branch_pairs = Vec::with_capacity(br_len.min(256));
        for _ in 0..br_len {
            let src = cur.read_u32()?;
            let dst = cur.read_u32()?;
            let count = cur.read_u64()?;
            branch_pairs.push((src, dst, count));
        }
        sample_records.push(WzPgoSampleRecord {
            normalized_symbol,
            total_samples,
            line_samples,
            branch_pairs,
        });
    }

    let payload_end = cur.pos;
    let frame_end = payload_end
        .checked_add(WZPGO_CHECKSUM_LEN)
        .ok_or(WzPgoError::Truncated)?;
    if frame_end > bytes.len() {
        return Err(WzPgoError::Truncated);
    }

    let mut hasher = Blake3Hasher::new();
    hasher.update(&bytes[..payload_end]);
    let expected = hasher.finalize();
    if bytes[payload_end..frame_end] != expected[..] {
        return Err(WzPgoError::ChecksumMismatch);
    }

    Ok((
        WzPgoProfile {
            kind,
            target_triple,
            instr_records,
            sample_records,
        },
        frame_end,
    ))
}

/// Normalizes a symbol name so profiles match stably across platforms, CGUs, hot/cold splitting,
/// and LTO internal symbol disambiguation.
///
/// Strips:
/// 1. Leading Mach-O `_` prefix (converting `__ZN...`/`__R...` -> `_ZN...`/`_R...`, and `_foo` -> `foo`,
///    while leaving ELF/COFF `_ZN...` and `_R...` intact).
/// 2. Trailing `.__wz_cold_*` hot/cold split outline suffixes.
/// 3. Trailing `__wz[ms]<M>_f<F>` LTO/CGU disambiguation suffixes (repeatedly if chained).
pub fn normalize_pgo_symbol(raw: &str) -> String {
    let mut s = raw.trim();

    // Strip leading Mach-O `_` prefix while preserving ELF Rust mangling prefixes `_ZN` / `_R`.
    if let Some(rest) = s.strip_prefix("__ZN") {
        // Re-slice from original string starting at second byte so `_ZN...` is preserved.
        let _ = rest;
        s = &s[1..];
    } else if let Some(rest) = s.strip_prefix("__R") {
        let _ = rest;
        s = &s[1..];
    } else if s.starts_with('_') && !s.starts_with("_ZN") && !s.starts_with("_R") {
        s = &s[1..];
    }

    // Iteratively strip trailing Whizzler suffixes so combinations in either order normalize cleanly.
    loop {
        let before = s;
        if let Some(idx) = s.find(".__wz_cold_") {
            s = &s[..idx];
        }
        if let Some(stripped) = strip_wz_disambig_suffix(s) {
            s = stripped;
        }
        if s == before {
            break;
        }
    }

    s.to_owned()
}

/// Strips a trailing `__wz[ms]<digits>_f<digits>` suffix if present.
fn strip_wz_disambig_suffix(s: &str) -> Option<&str> {
    let idx = s.rfind("__wz")?;
    let tail = &s[idx + 4..];
    let mut chars = tail.bytes().peekable();
    let tag = *chars.peek()?;
    if tag != b'm' && tag != b's' {
        return None;
    }
    chars.next();
    let mut m_digits = 0usize;
    while matches!(chars.peek(), Some(b'0'..=b'9')) {
        chars.next();
        m_digits += 1;
    }
    if m_digits == 0 {
        return None;
    }
    if chars.next() != Some(b'_') || chars.next() != Some(b'f') {
        return None;
    }
    let mut f_digits = 0usize;
    while matches!(chars.peek(), Some(b'0'..=b'9')) {
        chars.next();
        f_digits += 1;
    }
    if f_digits == 0 || chars.peek().is_some() {
        return None;
    }
    Some(&s[..idx])
}

type InstrAccMap = BTreeMap<(String, u64), (u64, BTreeMap<u32, u64>, BTreeMap<(u32, u32), u64>)>;
type SampleAccMap = BTreeMap<String, (u64, BTreeMap<(u32, u32), u64>, BTreeMap<(u32, u32), u64>)>;

/// Merges multiple `.wzpgo` profiles using saturating addition across all counters while
/// preserving explicit `0` block/edge counts.
pub fn merge_profiles(profiles: &[WzPgoProfile]) -> Result<WzPgoProfile, WzPgoError> {
    if profiles.is_empty() {
        return Err(WzPgoError::EmptyMerge);
    }

    let mut target_triple = String::new();
    let mut any_instr = false;
    let mut instr_map: InstrAccMap = BTreeMap::new();
    let mut sample_map: SampleAccMap = BTreeMap::new();

    for prof in profiles {
        if target_triple.is_empty() && !prof.target_triple.is_empty() {
            target_triple = prof.target_triple.clone();
        }
        if prof.kind == WzPgoKind::Instr || !prof.instr_records.is_empty() {
            any_instr = true;
        }
        for rec in &prof.instr_records {
            let sym = normalize_pgo_symbol(&rec.normalized_symbol);
            let entry = instr_map
                .entry((sym, rec.cfg_hash))
                .or_insert_with(|| (0, BTreeMap::new(), BTreeMap::new()));
            entry.0 = entry.0.saturating_add(rec.entry_count);
            for &(bb, count) in &rec.block_counts {
                let slot = entry.1.entry(bb).or_insert(0);
                *slot = slot.saturating_add(count);
            }
            for &(src, dst, count) in &rec.edge_counts {
                let slot = entry.2.entry((src, dst)).or_insert(0);
                *slot = slot.saturating_add(count);
            }
        }
        for rec in &prof.sample_records {
            let sym = normalize_pgo_symbol(&rec.normalized_symbol);
            let entry = sample_map
                .entry(sym)
                .or_insert_with(|| (0, BTreeMap::new(), BTreeMap::new()));
            entry.0 = entry.0.saturating_add(rec.total_samples);
            for &(line, disc, count) in &rec.line_samples {
                let slot = entry.1.entry((line, disc)).or_insert(0);
                *slot = slot.saturating_add(count);
            }
            for &(src, dst, count) in &rec.branch_pairs {
                let slot = entry.2.entry((src, dst)).or_insert(0);
                *slot = slot.saturating_add(count);
            }
        }
    }

    let kind = if any_instr {
        WzPgoKind::Instr
    } else {
        WzPgoKind::Sample
    };

    let instr_records = instr_map
        .into_iter()
        .map(|((normalized_symbol, cfg_hash), (entry_count, blocks, edges))| WzPgoInstrRecord {
            normalized_symbol,
            cfg_hash,
            entry_count,
            block_counts: blocks.into_iter().collect(),
            edge_counts: edges
                .into_iter()
                .map(|((src, dst), count)| (src, dst, count))
                .collect(),
        })
        .collect();

    let sample_records = sample_map
        .into_iter()
        .map(|(normalized_symbol, (total_samples, lines, branches))| WzPgoSampleRecord {
            normalized_symbol,
            total_samples,
            line_samples: lines
                .into_iter()
                .map(|((line, disc), count)| (line, disc, count))
                .collect(),
            branch_pairs: branches
                .into_iter()
                .map(|((src, dst), count)| (src, dst, count))
                .collect(),
        })
        .collect();

    Ok(WzPgoProfile {
        kind,
        target_triple,
        instr_records,
        sample_records,
    })
}

/// Parses macOS `sample` call-tree output (`<count> <symbol> (in <bin>) [+ <off>] [file:line]`)
/// and/or `dtrace` stack-aggregation output into a [`WzPgoProfile`] (`WzPgoKind::Sample`).
pub fn parse_macos_sample_text(text: &str, target_triple: &str) -> WzPgoProfile {
    let mut records: SampleAccMap = BTreeMap::new();

    let mut parsed_sample_lines = false;
    let mut dtrace_stack: Vec<String> = Vec::new();

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            dtrace_stack.clear();
            continue;
        }
        // Avoid double-counting the bottom summary tables of macOS `sample` output.
        if parsed_sample_lines
            && (trimmed.starts_with("Total number in stack")
                || trimmed.starts_with("Sort by top of stack"))
        {
            break;
        }

        // 1. Check for macOS `sample` call-tree line:
        //    `<tree-chars> <count> <symbol> (in <bin>) [+ <off>] [0xaddr] [file:line]`
        if let Some((count, symbol, line_opt)) = parse_sample_call_tree_line(raw_line) {
            parsed_sample_lines = true;
            dtrace_stack.clear();
            let norm = normalize_pgo_symbol(&symbol);
            if !norm.is_empty() {
                let entry = records
                    .entry(norm)
                    .or_insert_with(|| (0, BTreeMap::new(), BTreeMap::new()));
                entry.0 = entry.0.saturating_add(count);
                if let Some(line_no) = line_opt {
                    let slot = entry.1.entry((line_no, 0)).or_insert(0);
                    *slot = slot.saturating_add(count);
                }
            }
            continue;
        }

        // 2. Check for `dtrace` stack-aggregation count line (pure integer after stack frames).
        if !dtrace_stack.is_empty()
            && let Ok(count) = trimmed.parse::<u64>()
        {
            // Attribute count to each unique symbol in the stack (dedup recursive frames).
            let mut seen = Vec::with_capacity(dtrace_stack.len());
            for frame in dtrace_stack.drain(..) {
                let norm = normalize_pgo_symbol(&frame);
                if norm.is_empty() || seen.iter().any(|s| s == &norm) {
                    continue;
                }
                seen.push(norm.clone());
                let entry = records
                    .entry(norm)
                    .or_insert_with(|| (0, BTreeMap::new(), BTreeMap::new()));
                entry.0 = entry.0.saturating_add(count);
            }
            continue;
        }

        // 3. Check for `dtrace` stack frame: `module`symbol+0x18` (must be indented or contain `` ` ``).
        if let Some(sym) = parse_dtrace_frame_line(trimmed) {
            dtrace_stack.push(sym);
        } else {
            dtrace_stack.clear();
        }
    }

    build_sample_profile(target_triple, records)
}

/// Parses Linux `perf script` IP samples and LBR branch-pair output (`-e cycles:u -j any,u`)
/// into a [`WzPgoProfile`] (`WzPgoKind::Sample`).
pub fn parse_perf_script_text(text: &str, target_triple: &str) -> WzPgoProfile {
    let mut records: SampleAccMap = BTreeMap::new();

    let mut current_sym: Option<String> = None;
    let mut current_weight: u64 = 1;

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            current_sym = None;
            current_weight = 1;
            continue;
        }
        if trimmed.starts_with('#') {
            continue;
        }

        let is_indented = raw_line.starts_with(' ') || raw_line.starts_with('\t');

        if !is_indented {
            // Header line, e.g.:
            //   app 1234 12.345678:   10000 cycles:u:  55555100 hot_fn+0x10 (/bin/app) src/lib.rs:42 ...
            //   app 1234 12.345678:   10000 cycles:u:
            let weight = extract_perf_period(trimmed).unwrap_or(1);
            current_weight = weight;
            current_sym = None;

            // Check if the header carries an inline IP/symbol after `<event>:`
            if let Some(after_event) = slice_after_perf_event(trimmed) {
                let (inline_sym, inline_line, lbr_pairs) = parse_perf_payload(after_event);
                if let Some(sym) = inline_sym {
                    let norm = normalize_pgo_symbol(&sym);
                    if !norm.is_empty() {
                        let entry = records
                            .entry(norm.clone())
                            .or_insert_with(|| (0, BTreeMap::new(), BTreeMap::new()));
                        entry.0 = entry.0.saturating_add(weight);
                        if let Some(line_no) = inline_line {
                            let slot = entry.1.entry((line_no, 0)).or_insert(0);
                            *slot = slot.saturating_add(weight);
                        }
                        current_sym = Some(norm);
                    }
                }
                apply_lbr_pairs(&mut records, current_sym.as_deref(), weight, &lbr_pairs);
            }
        } else {
            // Indented callchain frame, srcline, or LBR brstack line.
            // First check standalone `file:line` line belonging to `current_sym`.
            if !trimmed.contains(' ')
                && !trimmed.contains('\t')
                && let Some(line_no) = parse_file_line_token(trimmed)
                && let Some(ref sym) = current_sym
            {
                let entry = records
                    .entry(sym.clone())
                    .or_insert_with(|| (0, BTreeMap::new(), BTreeMap::new()));
                let slot = entry.1.entry((line_no, 0)).or_insert(0);
                *slot = slot.saturating_add(current_weight);
                continue;
            }

            let (frame_sym, frame_line, lbr_pairs) = parse_perf_payload(trimmed);
            if let Some(sym) = frame_sym {
                let norm = normalize_pgo_symbol(&sym);
                if !norm.is_empty() {
                    let entry = records
                        .entry(norm.clone())
                        .or_insert_with(|| (0, BTreeMap::new(), BTreeMap::new()));
                    entry.0 = entry.0.saturating_add(current_weight);
                    if let Some(line_no) = frame_line {
                        let slot = entry.1.entry((line_no, 0)).or_insert(0);
                        *slot = slot.saturating_add(current_weight);
                    }
                    current_sym = Some(norm);
                }
            } else if let Some(line_no) = frame_line
                && let Some(ref sym) = current_sym
            {
                let entry = records
                    .entry(sym.clone())
                    .or_insert_with(|| (0, BTreeMap::new(), BTreeMap::new()));
                let slot = entry.1.entry((line_no, 0)).or_insert(0);
                *slot = slot.saturating_add(current_weight);
            }
            apply_lbr_pairs(
                &mut records,
                current_sym.as_deref(),
                current_weight,
                &lbr_pairs,
            );
        }
    }

    build_sample_profile(target_triple, records)
}

fn build_sample_profile(target_triple: &str, records: SampleAccMap) -> WzPgoProfile {
    let sample_records = records
        .into_iter()
        .map(|(normalized_symbol, (total_samples, lines, branches))| WzPgoSampleRecord {
            normalized_symbol,
            total_samples,
            line_samples: lines
                .into_iter()
                .map(|((line, disc), count)| (line, disc, count))
                .collect(),
            branch_pairs: branches
                .into_iter()
                .map(|((src, dst), count)| (src, dst, count))
                .collect(),
        })
        .collect();

    WzPgoProfile {
        kind: WzPgoKind::Sample,
        target_triple: target_triple.to_owned(),
        instr_records: Vec::new(),
        sample_records,
    }
}

/// Parses one macOS `sample` call-tree line:
/// `  + ! : | 420 my_fn  (in my_bin) + 48  [0x100003f20]  src/lib.rs:123`
fn parse_sample_call_tree_line(line: &str) -> Option<(u64, String, Option<u32>)> {
    let stripped = line.trim_start_matches(|c: char| {
        matches!(c, ' ' | '\t' | '+' | '!' | ':' | '|' | '│' | '├' | '└')
    });
    let mut parts = stripped.split_whitespace();
    let count_tok = parts.next()?;
    let count = count_tok.parse::<u64>().ok()?;
    if count == 0 {
        return None;
    }
    let rest = stripped[count_tok.len()..].trim_start();
    if rest.is_empty() {
        return None;
    }

    // Must look like a real `sample` frame (`(in ...)` or `[0x...]`).
    let (sym_raw, tail) = if let Some(in_idx) = rest.find("(in ") {
        (rest[..in_idx].trim(), &rest[in_idx..])
    } else {
        let br_idx = rest.find("[0x")?;
        (rest[..br_idx].trim(), &rest[br_idx..])
    };

    if sym_raw.is_empty() || sym_raw.starts_with("Thread_") || sym_raw.starts_with("???") {
        return None;
    }
    // Strip optional trailing `+ 0x...` or `+ 123` if attached before `[0x...]`.
    let sym = strip_symbol_offset(sym_raw);
    let line_no = extract_file_line_from_tail(tail);
    Some((count, sym.to_owned(), line_no))
}

/// Parses a `dtrace` stack frame like `myapp`hot_fn+0x18` or `libfoo.dylib`bar`.
fn parse_dtrace_frame_line(trimmed: &str) -> Option<String> {
    let tick = trimmed.find('`')?;
    let after = trimmed[tick + 1..].trim();
    if after.is_empty() || after.contains(' ') {
        return None;
    }
    let sym = strip_symbol_offset(after);
    if sym.is_empty() || sym.starts_with("0x") {
        return None;
    }
    Some(sym.to_owned())
}

fn strip_symbol_offset(s: &str) -> &str {
    let s = s.trim();
    if let Some(plus) = s.rfind("+0x") {
        s[..plus].trim()
    } else if let Some(plus) = s.rfind(" + ") {
        s[..plus].trim()
    } else {
        s
    }
}

fn extract_file_line_from_tail(tail: &str) -> Option<u32> {
    for tok in tail.split_whitespace().rev() {
        let cleaned = tok.trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | ',' | ';'));
        if let Some(line) = parse_file_line_token(cleaned) {
            return Some(line);
        }
    }
    None
}

fn parse_file_line_token(tok: &str) -> Option<u32> {
    if tok.starts_with("0x") || tok.contains("://") {
        return None;
    }
    let (file, line_str) = tok.rsplit_once(':')?;
    if file.is_empty() || file.ends_with(':') {
        return None;
    }
    // Reject event names like `cycles:u` or `cycles:ppp`.
    let line = line_str.parse::<u32>().ok()?;
    if line == 0 {
        return None;
    }
    // Require file part to contain a `.` or `/` or look like a filename/symbol.
    if file.contains('.') || file.contains('/') || file.contains('\\') {
        Some(line)
    } else {
        None
    }
}

/// Extracts event period from a `perf script` header line:
/// `comm pid [cpu] timestamp:  <period> <event>:`
fn extract_perf_period(header: &str) -> Option<u64> {
    // Find timestamp ending with `:` (digits + `.` + digits + `:`).
    let tokens: Vec<&str> = header.split_whitespace().collect();
    for (i, tok) in tokens.iter().enumerate() {
        if let Some(ts) = tok.strip_suffix(':')
            && ts.contains('.')
            && ts.chars().all(|c| c.is_ascii_digit() || c == '.')
            && let Some(next) = tokens.get(i + 1)
            && let Ok(period) = next.parse::<u64>()
        {
            return Some(period.max(1));
        }
    }
    None
}

/// Returns the substring after the `<event>:` token in a `perf script` header line.
fn slice_after_perf_event(header: &str) -> Option<&str> {
    // Header has `<ts>: [<period>] <event>: <rest>`
    // Locate the first token containing `.` and ending with `:`, then the next token ending with `:`.
    let mut found_ts = false;
    let mut byte_idx = 0usize;
    let bytes = header.as_bytes();
    while byte_idx < bytes.len() {
        while byte_idx < bytes.len() && bytes[byte_idx].is_ascii_whitespace() {
            byte_idx += 1;
        }
        let start = byte_idx;
        while byte_idx < bytes.len() && !bytes[byte_idx].is_ascii_whitespace() {
            byte_idx += 1;
        }
        if start == byte_idx {
            break;
        }
        let tok = &header[start..byte_idx];
        if !found_ts {
            if let Some(ts) = tok.strip_suffix(':')
                && ts.contains('.')
                && ts.chars().all(|c| c.is_ascii_digit() || c == '.')
            {
                found_ts = true;
            }
        } else if tok.ends_with(':') {
            return Some(header[byte_idx..].trim());
        }
    }
    None
}

struct ParsedLbrPair {
    sym: Option<String>,
    src: u32,
    dst: u32,
}

/// Parses an IP sample payload and/or LBR branch-stack tokens from a `perf script` line.
fn parse_perf_payload(payload: &str) -> (Option<String>, Option<u32>, Vec<ParsedLbrPair>) {
    let mut sym: Option<String> = None;
    let mut line_no: Option<u32> = None;
    let mut lbr_pairs = Vec::new();

    let tokens: Vec<&str> = payload.split_whitespace().collect();
    let mut i = 0usize;
    while i < tokens.len() {
        let tok = tokens[i];
        // LBR token: `from/to/pred/mispred/in_tx/abort[/cycles]` (at least 3 slashes).
        if tok.matches('/').count() >= 3
            && let Some(pair) = parse_lbr_token(tok)
        {
            lbr_pairs.push(pair);
            i += 1;
            continue;
        }
        // DSO token `(/path/to/bin)` or `([kernel.kallsyms])`
        if tok.starts_with('(') && tok.ends_with(')') {
            i += 1;
            continue;
        }
        // Source `file:line`
        if let Some(ln) = parse_file_line_token(tok.trim_matches(|c| c == '(' || c == ')')) {
            line_no = Some(ln);
            i += 1;
            continue;
        }
        // Hex IP address followed by symbol token
        if sym.is_none() && is_hex_addr(tok) {
            if let Some(next) = tokens.get(i + 1)
                && !next.starts_with('(')
                && next.matches('/').count() < 3
                && *next != "[unknown]"
            {
                let s = strip_symbol_offset(next);
                if !s.is_empty() {
                    sym = Some(s.to_owned());
                }
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        // Direct symbol token without leading IP (e.g. `perf script -F sym,srcline,brstack`)
        if sym.is_none()
            && tok != "[unknown]"
            && !tok.starts_with('[')
            && !tok.starts_with('(')
            && tok.matches('/').count() < 3
        {
            let s = strip_symbol_offset(tok);
            if !s.is_empty() && s.chars().any(|c| c.is_ascii_alphabetic() || c == '_') {
                sym = Some(s.to_owned());
            }
        }
        i += 1;
    }

    (sym, line_no, lbr_pairs)
}

fn is_hex_addr(tok: &str) -> bool {
    let hex = tok.strip_prefix("0x").unwrap_or(tok);
    !hex.is_empty() && hex.len() <= 16 && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

fn parse_lbr_token(tok: &str) -> Option<ParsedLbrPair> {
    let mut parts = tok.split('/');
    let from = parts.next()?;
    let to = parts.next()?;
    let _flags = parts.next()?;

    // Case 1: `sym:line/sym:line/...` or `file.rs:line/file.rs:line/...`
    if let (Some((f_left, f_line)), Some((t_left, t_line))) =
        (from.rsplit_once(':'), to.rsplit_once(':'))
        && let (Ok(src), Ok(dst)) = (f_line.parse::<u32>(), t_line.parse::<u32>())
    {
        let f_is_file = f_left.contains('.') || f_left.contains('/') || f_left.contains('\\');
        let t_is_file = t_left.contains('.') || t_left.contains('/') || t_left.contains('\\');
        if f_is_file != t_is_file {
            return None;
        }
        if f_is_file {
            // Cross-file branch pair: ignore.
            if f_left != t_left {
                return None;
            }
            return Some(ParsedLbrPair { sym: None, src, dst });
        }
        let f_sym = normalize_pgo_symbol(f_left);
        let t_sym = normalize_pgo_symbol(t_left);
        // Ignore cross-function LBR pairs (`caller:line/callee:line`).
        if f_sym.is_empty() || f_sym != t_sym {
            return None;
        }
        return Some(ParsedLbrPair {
            sym: Some(f_sym),
            src,
            dst,
        });
    }

    // Case 2: `sym+0xoff/sym+0xoff/...`
    if let (Some((f_sym_raw, f_off)), Some((t_sym_raw, t_off))) =
        (from.rsplit_once("+0x"), to.rsplit_once("+0x"))
        && let (Ok(src), Ok(dst)) = (u32::from_str_radix(f_off, 16), u32::from_str_radix(t_off, 16))
    {
        let f_sym = normalize_pgo_symbol(f_sym_raw);
        let t_sym = normalize_pgo_symbol(t_sym_raw);
        // Ignore cross-function LBR pairs (`caller+0x10/callee+0x0`).
        if f_sym.is_empty() || f_sym != t_sym {
            return None;
        }
        return Some(ParsedLbrPair {
            sym: Some(f_sym),
            src,
            dst,
        });
    }

    // Case 3: raw hex addresses `0x555510/0x555530/...`
    if let (Some(f_hex), Some(t_hex)) = (from.strip_prefix("0x"), to.strip_prefix("0x"))
        && let (Ok(src), Ok(dst)) = (u64::from_str_radix(f_hex, 16), u64::from_str_radix(t_hex, 16))
    {
        return Some(ParsedLbrPair {
            sym: None,
            src: src as u32,
            dst: dst as u32,
        });
    }

    None
}

fn apply_lbr_pairs(
    records: &mut SampleAccMap,
    current_sym: Option<&str>,
    weight: u64,
    pairs: &[ParsedLbrPair],
) {
    for pair in pairs {
        let target_sym = pair.sym.as_deref().or(current_sym);
        if let Some(sym) = target_sym
            && !sym.is_empty()
        {
            let entry = records
                .entry(sym.to_owned())
                .or_insert_with(|| (0, BTreeMap::new(), BTreeMap::new()));
            if entry.0 == 0 {
                entry.0 = weight;
            }
            let slot = entry.2.entry((pair.src, pair.dst)).or_insert(0);
            *slot = slot.saturating_add(weight);
        }
    }
}

fn merge_u32_counts(items: &[(u32, u64)]) -> Vec<(u32, u64)> {
    let mut map: BTreeMap<u32, u64> = BTreeMap::new();
    for &(k, v) in items {
        let slot = map.entry(k).or_insert(0);
        *slot = slot.saturating_add(v);
    }
    map.into_iter().collect()
}

fn merge_u32_pair_counts(items: &[(u32, u32, u64)]) -> Vec<(u32, u32, u64)> {
    let mut map: BTreeMap<(u32, u32), u64> = BTreeMap::new();
    for &(a, b, v) in items {
        let slot = map.entry((a, b)).or_insert(0);
        *slot = slot.saturating_add(v);
    }
    map.into_iter().map(|((a, b), v)| (a, b, v)).collect()
}

fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    write_u32(buf, s.len() as u32);
    buf.extend_from_slice(s.as_bytes());
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8], pos: usize) -> Self {
        Self { bytes, pos }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], WzPgoError> {
        let end = self.pos.checked_add(n).ok_or(WzPgoError::Truncated)?;
        if end > self.bytes.len() {
            return Err(WzPgoError::Truncated);
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, WzPgoError> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, WzPgoError> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, WzPgoError> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_count(&mut self) -> Result<usize, WzPgoError> {
        let n = self.read_u32()? as usize;
        if n > MAX_DECODE_RECORDS {
            return Err(WzPgoError::LimitExceeded);
        }
        Ok(n)
    }

    fn read_str(&mut self) -> Result<String, WzPgoError> {
        let len = self.read_u32()? as usize;
        if len > MAX_DECODE_STRING_BYTES {
            return Err(WzPgoError::LimitExceeded);
        }
        let raw = self.take(len)?;
        let s = std::str::from_utf8(raw).map_err(|_| WzPgoError::InvalidUtf8)?;
        Ok(s.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wzpgo_v1_roundtrip_and_tamper_rejection() {
        let mut prof = WzPgoProfile::new_instr("aarch64-apple-darwin");
        prof.instr_records.push(WzPgoInstrRecord {
            normalized_symbol: "_hot_kernel.__wz_cold_3".into(),
            cfg_hash: 0xDEAD_BEEF_CAFE_0001,
            entry_count: 10_000,
            block_counts: vec![(0, 10_000), (1, 9_999), (2, 0)],
            edge_counts: vec![(0, 1, 9_999), (0, 2, 0), (1, 3, 9_999)],
        });
        prof.sample_records.push(WzPgoSampleRecord {
            normalized_symbol: "__ZN4demo3foo17h1234567890abcdefE__wzm2_f7".into(),
            total_samples: 500,
            line_samples: vec![(42, 0, 480), (50, 1, 20)],
            branch_pairs: vec![(42, 43, 470), (42, 50, 10)],
        });

        let bytes = prof.encode();
        assert_eq!(&bytes[..8], &WZPGO_MAGIC);

        let decoded = WzPgoProfile::decode(&bytes).expect("decode valid .wzpgo");
        assert_eq!(decoded.kind, WzPgoKind::Instr);
        assert_eq!(decoded.target_triple, "aarch64-apple-darwin");
        assert_eq!(decoded.instr_records.len(), 1);
        assert_eq!(decoded.instr_records[0].normalized_symbol, "hot_kernel");
        // Explicit 0 block & edge counts preserved.
        assert_eq!(
            decoded.instr_records[0].block_counts,
            vec![(0, 10_000), (1, 9_999), (2, 0)]
        );
        assert_eq!(
            decoded.instr_records[0].edge_counts,
            vec![(0, 1, 9_999), (0, 2, 0), (1, 3, 9_999)]
        );
        assert_eq!(
            decoded.sample_records[0].normalized_symbol,
            "_ZN4demo3foo17h1234567890abcdefE"
        );
        assert_eq!(prof.blake3_hex().len(), 64);

        // Tamper 1 payload byte -> ChecksumMismatch.
        let mut tampered = bytes.clone();
        tampered[12] ^= 0xFF;
        assert_eq!(
            WzPgoProfile::decode(&tampered),
            Err(WzPgoError::ChecksumMismatch)
        );

        // Tamper 1 checksum byte -> ChecksumMismatch.
        let mut bad_ck = bytes.clone();
        let last = bad_ck.len() - 1;
        bad_ck[last] ^= 0x01;
        assert_eq!(
            WzPgoProfile::decode(&bad_ck),
            Err(WzPgoError::ChecksumMismatch)
        );

        // Truncated -> Truncated.
        assert_eq!(
            WzPgoProfile::decode(&bytes[..bytes.len() - 1]),
            Err(WzPgoError::Truncated)
        );

        // Bad magic -> BadMagic.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert_eq!(WzPgoProfile::decode(&bad_magic), Err(WzPgoError::BadMagic));

        // Trailing garbage -> TrailingBytes.
        let mut trailing = bytes.clone();
        trailing.extend_from_slice(b"junk");
        assert_eq!(
            WzPgoProfile::decode(&trailing),
            Err(WzPgoError::TrailingBytes)
        );
        assert!(WzPgoProfile::decode_multi(&trailing).is_err());
    }

    #[test]
    fn symbol_normalization_strips_macho_cold_and_disambig_suffixes() {
        assert_eq!(normalize_pgo_symbol("_foo"), "foo");
        assert_eq!(normalize_pgo_symbol("__ZN3app4mainE"), "_ZN3app4mainE");
        assert_eq!(normalize_pgo_symbol("_ZN3app4mainE"), "_ZN3app4mainE");
        assert_eq!(normalize_pgo_symbol("__RNvCs123_3app4main"), "_RNvCs123_3app4main");
        assert_eq!(normalize_pgo_symbol("_RNvCs123_3app4main"), "_RNvCs123_3app4main");
        assert_eq!(normalize_pgo_symbol("hot.__wz_cold_0"), "hot");
        assert_eq!(normalize_pgo_symbol("_hot__wzm12_f34.__wz_cold_1"), "hot");
        assert_eq!(normalize_pgo_symbol("helper__wzs3_f9"), "helper");
        assert_eq!(normalize_pgo_symbol("keep__wzx3_f9"), "keep__wzx3_f9");
    }

    #[test]
    fn merge_profiles_saturating_adds_and_preserves_zeros() {
        let mut p1 = WzPgoProfile::new_instr("x86_64-unknown-linux-gnu");
        p1.instr_records.push(WzPgoInstrRecord {
            normalized_symbol: "work".into(),
            cfg_hash: 77,
            entry_count: u64::MAX - 5,
            block_counts: vec![(0, 100), (1, 0)],
            edge_counts: vec![(0, 1, 0), (0, 2, 100)],
        });
        let mut p2 = WzPgoProfile::new_instr("x86_64-unknown-linux-gnu");
        p2.instr_records.push(WzPgoInstrRecord {
            normalized_symbol: "_work__wzm0_f1".into(),
            cfg_hash: 77,
            entry_count: 10,
            block_counts: vec![(0, 50), (1, 0)],
            edge_counts: vec![(0, 1, 0), (0, 2, 50)],
        });

        let merged = merge_profiles(&[p1.clone(), p2.clone()]).expect("merge succeeds");
        assert_eq!(merged.instr_records.len(), 1);
        let rec = &merged.instr_records[0];
        assert_eq!(rec.entry_count, u64::MAX);
        assert_eq!(rec.block_counts, vec![(0, 150), (1, 0)]);
        assert_eq!(rec.edge_counts, vec![(0, 1, 0), (0, 2, 150)]);

        // Concatenated decode_multi produces identical merged profile.
        let mut concat = p1.encode();
        concat.extend_from_slice(&p2.encode());
        let from_multi = WzPgoProfile::decode_multi(&concat).expect("decode_multi");
        assert_eq!(from_multi, merged);
    }

    #[test]
    fn parse_macos_sample_and_dtrace_text() {
        let sample_txt = r#"
Call graph:
    1000 Thread_1234   DispatchQueue_1
    + 1000 _main  (in demo) + 16  [0x100001000]  src/main.rs:10
    +   850 _hot_path  (in demo) + 48  [0x100001200]  src/hot.rs:42
    +   150 _cold_path.__wz_cold_0  (in demo) + 12  [0x100001400]  (src/hot.rs:99)

Total number in stack (recursive counted multiple, when >=5):
Sort by top of stack, same collapsed (when >= 5):
        _hot_path  (in demo)        850
"#;
        let prof = parse_macos_sample_text(sample_txt, "aarch64-apple-darwin");
        assert_eq!(prof.kind, WzPgoKind::Sample);
        let by_name = |name: &str| {
            prof.sample_records
                .iter()
                .find(|r| r.normalized_symbol == name)
                .unwrap()
        };
        assert_eq!(by_name("main").total_samples, 1000);
        assert_eq!(by_name("main").line_samples, vec![(10, 0, 1000)]);
        assert_eq!(by_name("hot_path").total_samples, 850);
        assert_eq!(by_name("hot_path").line_samples, vec![(42, 0, 850)]);
        assert_eq!(by_name("cold_path").total_samples, 150);
        assert_eq!(by_name("cold_path").line_samples, vec![(99, 0, 150)]);

        let dtrace_txt = r#"
              demo`_hot_loop+0x18
              demo`_main+0x10
                320
              demo`_cold_err+0x4
              demo`_main+0x24
                5
"#;
        let dprof = parse_macos_sample_text(dtrace_txt, "aarch64-apple-darwin");
        let d_hot = dprof
            .sample_records
            .iter()
            .find(|r| r.normalized_symbol == "hot_loop")
            .unwrap();
        let d_cold = dprof
            .sample_records
            .iter()
            .find(|r| r.normalized_symbol == "cold_err")
            .unwrap();
        assert_eq!(d_hot.total_samples, 320);
        assert_eq!(d_cold.total_samples, 5);
    }

    #[test]
    fn parse_linux_perf_script_ip_and_lbr() {
        let perf_txt = r#"
# perf script -e cycles:u -j any,u
bench 4242 123.456789:   50000 cycles:u:  5555555551a0 hot_loop+0x14 (/tmp/bench) src/lib.rs:42 hot_loop:42/hot_loop:44/P/-/-/0 hot_loop:44/hot_loop:42/P/-/-/0 hot_loop:44/other_fn:10/P/-/-/0 hot_loop+0x20/callee_fn+0x0/P/-/-/0
bench 4242 123.456900:   10000 cycles:u:
        555555555200 cold_handler+0x8 (/tmp/bench)
        src/lib.rs:108
        cold_handler+0x8/cold_handler+0x20/M/-/-/0
"#;
        let prof = parse_perf_script_text(perf_txt, "x86_64-unknown-linux-gnu");
        assert_eq!(prof.kind, WzPgoKind::Sample);
        let hot = prof
            .sample_records
            .iter()
            .find(|r| r.normalized_symbol == "hot_loop")
            .expect("hot_loop present");
        assert_eq!(hot.total_samples, 50_000);
        assert_eq!(hot.line_samples, vec![(42, 0, 50_000)]);
        // Cross-function LBR pairs (`hot_loop -> other_fn`, `hot_loop -> callee_fn`) MUST be ignored!
        assert_eq!(hot.branch_pairs, vec![(42, 44, 50_000), (44, 42, 50_000)]);

        let cold = prof
            .sample_records
            .iter()
            .find(|r| r.normalized_symbol == "cold_handler")
            .expect("cold_handler present");
        assert_eq!(cold.total_samples, 10_000);
        assert_eq!(cold.line_samples, vec![(108, 0, 10_000)]);
        assert_eq!(cold.branch_pairs, vec![(0x8, 0x20, 10_000)]);
    }

    #[test]
    fn wz_pgo_mode_parse_roundtrip() {
        for (input, expected) in [
            ("off", WzPgoMode::Off),
            ("0", WzPgoMode::Off),
            ("record", WzPgoMode::Record),
            ("sample", WzPgoMode::Sample),
            ("use", WzPgoMode::Use),
            ("auto", WzPgoMode::Auto),
        ] {
            assert_eq!(WzPgoMode::parse(input), Some(expected));
        }
        assert_eq!(WzPgoMode::parse("invalid_mode"), None);
    }
}
