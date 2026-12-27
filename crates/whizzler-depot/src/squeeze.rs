//! Packed encoding (D3.4): LZ4 block plus a 16-byte header, with decode guards.
//! Also the inline payload codec (raw LZ4 block; length and hash live in the entry)
//! and edition-2 solid/chunked LZ4 companion packs (`SQUEEZE_EDITION_PACK = 2`).

use crate::fault::IntegrityFault;
use crate::hexkey::{hash_of_bytes, HexKey};

/// `WZSQ`.
pub(crate) const SQUEEZE_MAGIC: &[u8; 4] = b"WZSQ";
pub(crate) const SQUEEZE_HEADER_BYTES: usize = 16;
const SQUEEZE_EDITION: u8 = 1;
/// Edition 2: solid/chunked LZ4 companion pack codec (faster decompression than zstd,
/// zero extra dependencies, reusing `expand_block` decode guards).
pub(crate) const SQUEEZE_EDITION_PACK: u8 = 2;
/// Maximum raw chunk size inside a chunked edition-2 pack (4 MiB).
const PACK_CHUNK_BYTES: usize = 4 << 20;
/// Maximum number of file entries permitted inside a single companion pack.
const PACK_MAX_ENTRIES: usize = 65_536;

/// Decoded objects are at most 1 GiB.
pub(crate) const OBJECT_DECODE_LIMIT_BYTES: u64 = 1 << 30;
/// Inline payloads are at most 256 KiB decoded.
pub(crate) const INLINE_DECODE_LIMIT_BYTES: u64 = 256 * 1024;
/// Decoded length may be at most this many times the compressed length.
pub(crate) const DECODE_RATIO_COUNT: u64 = 255;
/// Packing candidates: 4 KiB ..= 1 GiB, kept only if they save at least 4 KiB.
pub(crate) const PACK_MIN_BYTES: u64 = 4 * 1024;
pub(crate) const PACK_SAVING_MIN_BYTES: u64 = 4 * 1024;

/// Encodes a whole object: header + `lz4_flex::block::compress` output.
pub(crate) fn squeeze_bytes(raw: &[u8]) -> Vec<u8> {
    let packed = lz4_flex::block::compress(raw);
    let mut out = Vec::with_capacity(SQUEEZE_HEADER_BYTES + packed.len());
    out.extend_from_slice(SQUEEZE_MAGIC);
    out.push(SQUEEZE_EDITION);
    out.extend_from_slice(&[0, 0, 0]);
    out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    out.extend_from_slice(&packed);
    out
}

/// Decodes a squeezed object with every guard of D3.4 and checks its name.
/// Edition 1 (`SQUEEZE_EDITION = 1`) remains 100% backwards-compatible.
pub(crate) fn unsqueeze_bytes(encoded: &[u8], expected_len: Option<u64>, name: &HexKey) -> Result<Vec<u8>, IntegrityFault> {
    if encoded.len() < SQUEEZE_HEADER_BYTES || &encoded[..4] != SQUEEZE_MAGIC {
        return Err(IntegrityFault::Undecodable("bad header"));
    }
    if encoded[4] != SQUEEZE_EDITION || encoded[5..8] != [0, 0, 0] {
        return Err(IntegrityFault::Undecodable("unknown edition"));
    }
    let mut len_bytes = [0u8; 8];
    len_bytes.copy_from_slice(&encoded[8..16]);
    let decoded_len = u64::from_le_bytes(len_bytes);
    let raw = expand_block(&encoded[SQUEEZE_HEADER_BYTES..], decoded_len, OBJECT_DECODE_LIMIT_BYTES, expected_len)?;
    if hash_of_bytes(&raw) != *name {
        return Err(IntegrityFault::WrongHash);
    }
    Ok(raw)
}

/// Encodes an arbitrary byte payload using `WZSQ` edition 2 (solid for `<= 4 MiB`,
/// chunked LZ4 frames above 4 MiB). Header byte 5 is `0` for solid single-block and
/// `1` for chunked multi-block.
pub(crate) fn squeeze_pack_bytes(raw: &[u8]) -> Vec<u8> {
    if raw.len() <= PACK_CHUNK_BYTES {
        let packed = lz4_flex::block::compress(raw);
        let mut out = Vec::with_capacity(SQUEEZE_HEADER_BYTES + packed.len());
        out.extend_from_slice(SQUEEZE_MAGIC);
        out.push(SQUEEZE_EDITION_PACK);
        out.extend_from_slice(&[0, 0, 0]);
        out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
        out.extend_from_slice(&packed);
        return out;
    }
    let mut out = Vec::with_capacity(SQUEEZE_HEADER_BYTES + raw.len() / 2);
    out.extend_from_slice(SQUEEZE_MAGIC);
    out.push(SQUEEZE_EDITION_PACK);
    out.extend_from_slice(&[1, 0, 0]);
    out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    let chunk_count = raw.len().div_ceil(PACK_CHUNK_BYTES) as u32;
    out.extend_from_slice(&chunk_count.to_le_bytes());
    for chunk in raw.chunks(PACK_CHUNK_BYTES) {
        let packed = lz4_flex::block::compress(chunk);
        out.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        out.extend_from_slice(&(packed.len() as u32).to_le_bytes());
        out.extend_from_slice(&packed);
    }
    out
}

/// Returns `true` when `bytes` begins with a `WZSQ` edition-2 pack header.
pub(crate) fn is_squeeze_pack(bytes: &[u8]) -> bool {
    bytes.len() >= SQUEEZE_HEADER_BYTES
        && &bytes[..4] == SQUEEZE_MAGIC
        && bytes[4] == SQUEEZE_EDITION_PACK
}

/// Decodes a `WZSQ` edition-2 solid or chunked byte payload enforcing `limit` and
/// `expand_block` ratio/corruption guards.
pub(crate) fn unsqueeze_pack_bytes(encoded: &[u8], limit: u64) -> Result<Vec<u8>, IntegrityFault> {
    if encoded.len() < SQUEEZE_HEADER_BYTES || &encoded[..4] != SQUEEZE_MAGIC {
        return Err(IntegrityFault::Undecodable("bad header"));
    }
    if encoded[4] != SQUEEZE_EDITION_PACK || encoded[6..8] != [0, 0] {
        return Err(IntegrityFault::Undecodable("unknown edition"));
    }
    let mode = encoded[5];
    let mut len_bytes = [0u8; 8];
    len_bytes.copy_from_slice(&encoded[8..16]);
    let decoded_len = u64::from_le_bytes(len_bytes);
    let cap = limit.min(OBJECT_DECODE_LIMIT_BYTES);
    if decoded_len > cap {
        return Err(IntegrityFault::Undecodable("decoded length over the limit"));
    }
    match mode {
        0 => expand_block(&encoded[SQUEEZE_HEADER_BYTES..], decoded_len, cap, Some(decoded_len)),
        1 => {
            let body = &encoded[SQUEEZE_HEADER_BYTES..];
            if body.len() < 4 {
                return Err(IntegrityFault::Undecodable("truncated chunked pack"));
            }
            let chunk_count = u32::from_le_bytes([body[0], body[1], body[2], body[3]]) as usize;
            let mut at = 4usize;
            let mut out = Vec::with_capacity(decoded_len as usize);
            for _ in 0..chunk_count {
                if at + 8 > body.len() {
                    return Err(IntegrityFault::Undecodable("truncated pack chunk header"));
                }
                let raw_chunk_len = u32::from_le_bytes([body[at], body[at + 1], body[at + 2], body[at + 3]]) as u64;
                let packed_chunk_len =
                    u32::from_le_bytes([body[at + 4], body[at + 5], body[at + 6], body[at + 7]]) as usize;
                at += 8;
                let Some(end) = at.checked_add(packed_chunk_len) else {
                    return Err(IntegrityFault::Undecodable("pack chunk overflow"));
                };
                if end > body.len() {
                    return Err(IntegrityFault::Undecodable("truncated pack chunk"));
                }
                let remaining = decoded_len.saturating_sub(out.len() as u64);
                if raw_chunk_len > remaining {
                    return Err(IntegrityFault::Undecodable("pack chunk exceeds decoded length"));
                }
                let chunk = expand_block(&body[at..end], raw_chunk_len, cap, Some(raw_chunk_len))?;
                out.extend_from_slice(&chunk);
                at = end;
            }
            if at != body.len() || out.len() as u64 != decoded_len {
                return Err(IntegrityFault::Undecodable("pack length mismatch"));
            }
            Ok(out)
        }
        _ => Err(IntegrityFault::Undecodable("unknown pack mode")),
    }
}

/// Encodes a collection of named companion files into a single solid/chunked `WZSQ` v2 pack.
pub(crate) fn squeeze_pack(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(
        4 + entries.iter().map(|(name, body)| 12 + name.len() + body.len()).sum::<usize>(),
    );
    raw.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (name, body) in entries {
        let name_bytes = name.as_bytes();
        raw.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
        raw.extend_from_slice(name_bytes);
        raw.extend_from_slice(&(body.len() as u64).to_le_bytes());
        raw.extend_from_slice(body);
    }
    squeeze_pack_bytes(&raw)
}

/// Decodes a `WZSQ` v2 named-file pack enforcing `limit` on decoded size and entry bounds.
pub(crate) fn unsqueeze_pack(encoded: &[u8], limit: u64) -> Result<Vec<(String, Vec<u8>)>, IntegrityFault> {
    let raw = unsqueeze_pack_bytes(encoded, limit)?;
    if raw.len() < 4 {
        return Err(IntegrityFault::Undecodable("truncated pack table"));
    }
    let count = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    if count > PACK_MAX_ENTRIES {
        return Err(IntegrityFault::Undecodable("too many pack entries"));
    }
    let mut at = 4usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if at + 4 > raw.len() {
            return Err(IntegrityFault::Undecodable("truncated entry name length"));
        }
        let name_len = u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]) as usize;
        at += 4;
        let Some(name_end) = at.checked_add(name_len) else {
            return Err(IntegrityFault::Undecodable("entry name overflow"));
        };
        if name_end + 8 > raw.len() {
            return Err(IntegrityFault::Undecodable("truncated entry header"));
        }
        let name = std::str::from_utf8(&raw[at..name_end])
            .map_err(|_| IntegrityFault::Undecodable("non-UTF-8 entry name"))?
            .to_string();
        at = name_end;
        let body_len = u64::from_le_bytes(raw[at..at + 8].try_into().unwrap()) as usize;
        at += 8;
        let Some(body_end) = at.checked_add(body_len) else {
            return Err(IntegrityFault::Undecodable("entry body overflow"));
        };
        if body_end > raw.len() {
            return Err(IntegrityFault::Undecodable("truncated entry body"));
        }
        out.push((name, raw[at..body_end].to_vec()));
        at = body_end;
    }
    if at != raw.len() {
        return Err(IntegrityFault::Undecodable("trailing pack bytes"));
    }
    Ok(out)
}

/// Packs an inline payload (no header).
pub(crate) fn pack_inline(raw: &[u8]) -> Vec<u8> {
    lz4_flex::block::compress(raw)
}

/// Unpacks an inline payload with the 256 KiB limit and checks its hash.
pub(crate) fn unpack_inline(packed: &[u8], raw_len: u32, sha: &HexKey) -> Result<Vec<u8>, IntegrityFault> {
    let raw = expand_block(packed, raw_len as u64, INLINE_DECODE_LIMIT_BYTES, Some(raw_len as u64))?;
    if hash_of_bytes(&raw) != *sha {
        return Err(IntegrityFault::WrongHash);
    }
    Ok(raw)
}

fn expand_block(packed: &[u8], decoded_len: u64, limit: u64, expected: Option<u64>) -> Result<Vec<u8>, IntegrityFault> {
    if decoded_len > limit {
        return Err(IntegrityFault::Undecodable("decoded length over the limit"));
    }
    if let Some(expected) = expected
        && expected != decoded_len
    {
        return Err(IntegrityFault::WrongSize { expected, found: decoded_len });
    }
    if decoded_len > DECODE_RATIO_COUNT.saturating_mul(packed.len() as u64) {
        return Err(IntegrityFault::Undecodable("compression ratio over 255"));
    }
    let mut out = vec![0u8; decoded_len as usize];
    match lz4_flex::block::decompress_into(packed, &mut out) {
        Ok(n) if n as u64 == decoded_len => Ok(out),
        Ok(_) => Err(IntegrityFault::Undecodable("short block")),
        Err(_) => Err(IntegrityFault::Undecodable("corrupt block")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<u8> {
        (0..20_000u32).flat_map(|i| (i % 97).to_le_bytes()).collect()
    }

    #[test]
    fn squeeze_round_trip() {
        let raw = sample();
        let name = hash_of_bytes(&raw);
        let packed = squeeze_bytes(&raw);
        assert_eq!(&packed[..4], b"WZSQ");
        assert_eq!(packed[4], 1);
        assert!(packed.len() < raw.len());
        assert_eq!(unsqueeze_bytes(&packed, Some(raw.len() as u64), &name).unwrap(), raw);
        assert_eq!(unsqueeze_bytes(&packed, None, &name).unwrap(), raw);
        let empty = squeeze_bytes(b"");
        assert_eq!(unsqueeze_bytes(&empty, Some(0), &hash_of_bytes(b"")).unwrap(), b"");
        let inline = pack_inline(b"hello hello hello");
        assert_eq!(unpack_inline(&inline, 17, &hash_of_bytes(b"hello hello hello")).unwrap(), b"hello hello hello");
    }

    #[test]
    fn squeeze_guards_reject_bad_input() {
        let raw = sample();
        let name = hash_of_bytes(&raw);
        let packed = squeeze_bytes(&raw);
        // Size mismatch.
        assert!(matches!(
            unsqueeze_bytes(&packed, Some(raw.len() as u64 + 1), &name),
            Err(IntegrityFault::WrongSize { .. })
        ));
        // Hash mismatch.
        assert_eq!(unsqueeze_bytes(&packed, None, &hash_of_bytes(b"other")), Err(IntegrityFault::WrongHash));
        // Over the limit.
        let mut over = packed.clone();
        over[8..16].copy_from_slice(&(OBJECT_DECODE_LIMIT_BYTES + 1).to_le_bytes());
        assert!(matches!(unsqueeze_bytes(&over, None, &name), Err(IntegrityFault::Undecodable(_))));
        // Ratio over 255.
        let mut greedy = squeeze_bytes(b"tiny");
        let block_len = (greedy.len() - SQUEEZE_HEADER_BYTES) as u64;
        greedy[8..16].copy_from_slice(&(DECODE_RATIO_COUNT * block_len + 1).to_le_bytes());
        assert_eq!(
            unsqueeze_bytes(&greedy, None, &hash_of_bytes(b"tiny")),
            Err(IntegrityFault::Undecodable("compression ratio over 255"))
        );
        // Bad magic and truncation.
        let mut bad = packed.clone();
        bad[0] = b'X';
        assert!(unsqueeze_bytes(&bad, None, &name).is_err());
        assert!(unsqueeze_bytes(&packed[..packed.len() - 3], None, &name).is_err());
        // Inline limit.
        assert!(matches!(
            unpack_inline(&pack_inline(&[1u8; 10]), (INLINE_DECODE_LIMIT_BYTES + 1) as u32, &hash_of_bytes(&[1u8; 10])),
            Err(IntegrityFault::Undecodable(_))
        ));
    }

    #[test]
    fn squeeze_pack_v2_solid_and_chunked_round_trip_and_guards() {
        let a = "hello repeated companion json ".repeat(200);
        let b = vec![42u8; 4096];
        let packed = squeeze_pack(&[("a.json", a.as_bytes()), ("sub/b.bin", &b)]);
        assert!(is_squeeze_pack(&packed));
        assert_eq!(&packed[..4], b"WZSQ");
        assert_eq!(packed[4], SQUEEZE_EDITION_PACK);
        assert_eq!(packed[5], 0, "small payload uses solid mode");
        assert!(packed.len() < a.len() + b.len());

        let decoded = unsqueeze_pack(&packed, 1 << 20).unwrap();
        assert_eq!(decoded, vec![("a.json".to_string(), a.as_bytes().to_vec()), ("sub/b.bin".to_string(), b)]);

        // Empty pack round-trips cleanly.
        let empty = squeeze_pack(&[]);
        assert_eq!(unsqueeze_pack(&empty, 1024).unwrap(), Vec::<(String, Vec<u8>)>::new());

        // Edition-1 decoder rejects edition-2 packs (and vice versa).
        assert!(unsqueeze_bytes(&packed, None, &hash_of_bytes(&packed)).is_err());
        let v1 = squeeze_bytes(b"v1 payload");
        assert!(!is_squeeze_pack(&v1));
        assert!(unsqueeze_pack_bytes(&v1, 1024).is_err());

        // Decode limit guard enforced on v2 packs.
        assert!(matches!(
            unsqueeze_pack(&packed, 64),
            Err(IntegrityFault::Undecodable("decoded length over the limit"))
        ));

        // Chunked mode (> 4 MiB) round-trips cleanly.
        let big: Vec<u8> = (0..(PACK_CHUNK_BYTES + 123_456)).map(|i| ((i * 31) % 251) as u8).collect();
        let chunked = squeeze_pack_bytes(&big);
        assert_eq!(chunked[4], SQUEEZE_EDITION_PACK);
        assert_eq!(chunked[5], 1, "> 4 MiB payload uses chunked mode");
        assert_eq!(unsqueeze_pack_bytes(&chunked, 16 << 20).unwrap(), big);
        assert!(unsqueeze_pack_bytes(&chunked[..chunked.len() - 4], 16 << 20).is_err());
    }
}
