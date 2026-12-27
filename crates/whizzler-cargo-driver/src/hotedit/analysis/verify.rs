//! Compare complete metadata, never a source-level guess about visibility.
//! This reader is deliberately coupled to one rustc layout. The compiler
//! includes the local HIR in the crate hash even for a private body. It also
//! stores a source digest next to the file name in the encoded SourceFile.
//! No bytes in either compiler output are changed.
use super::super::recipe::SourceStamp;
use std::path::Path;

const MAGIC: &[u8] = b"rust\0\0\0\x0c";
const VERSION: &[u8] = b",rustc 1.102.0-nightly (8eb778d04 2026-11-12)\xc1";
const HASH: std::ops::Range<usize> = 24..40;

fn source_position(bytes: &[u8], hash: &[u8; 32], file: &Path) -> Option<usize> {
    let mut places = memchr::memmem::find_iter(bytes, hash);
    let pos = places.next()?;
    let name = file.file_name()?.to_str()?.as_bytes();
    // The encoded name ends in the rustc string terminator, followed by
    // the SourceFileHash algorithm tag and the fixed array length.
    if places.next().is_some()
        || pos < HASH.end + VERSION.len() + name.len() + 4
        || !bytes[..pos - 4].ends_with(name)
        || bytes[pos - 4] != 0xc1
        || bytes[pos - 2..pos] != [2, 32]
    {
        return None;
    }
    Some(pos)
}

pub(super) fn contains_baseline(bytes: &[u8], path: &Path, old: &SourceStamp) -> Option<()> {
    if !bytes.starts_with(MAGIC) || !bytes.get(HASH.end..)?.starts_with(VERSION) {
        return None;
    }
    source_position(bytes, &old.content_hash?, path)?;
    Some(())
}

pub(super) enum Difference {
    Body,
    LocalCandidate { offset: usize, literal: String },
}

/// rustc encodes a trivial 64-bit integer and its decimal rendering.
/// Recognize only this complete pair. The pair alone proves nothing about
/// visibility, so the caller must ask the compiler about the literal's scope.
fn integer(bytes: &[u8], start: usize) -> Option<(String, usize)> {
    let record = bytes.get(start..)?;
    // The type can be written directly or as a two-byte shorthand to
    // an earlier type. Its encoding must survive the edit byte for byte.
    let ty = record.get(8..14)?;
    let shorthand = ty[0] & 0x80 != 0 && (1..128).contains(&ty[1]) && ty[2..] == [0; 4];
    if start < 3 || bytes[start - 3..start] != [0, 0, 8] || !(ty == [3, 0, 0, 0, 0, 0] || shorthand)
    {
        return None;
    }
    let value = u64::from_le_bytes(record[..8].try_into().ok()?).to_string();
    let end = 15 + value.len();
    if *record.get(14)? as usize != value.len()
        || record.get(15..end)? != value.as_bytes()
        || *record.get(end)? != 0xc1
    {
        return None;
    }
    Some((value, start + end + 1))
}

fn candidate(a: &[u8], b: &[u8], path: &Path, hash: &[u8; 32]) -> Option<Difference> {
    let first = a.iter().zip(b).position(|(x, y)| x != y)?;
    for start in first.saturating_sub(7)..=first {
        let (Some((then, end)), Some((now, to))) = (integer(a, start), integer(b, start)) else {
            continue;
        };
        if then == now
            || to != end
            || a[start + 8..start + 15] != b[start + 8..start + 15]
            || a[end..] != b[to..]
        {
            continue;
        }
        // Verify the entire original file. A simultaneous change anywhere
        // else must fail the proof.
        let source = std::fs::read(path).ok()?;
        let mut matches = memchr::memmem::find_iter(&source, now.as_bytes());
        for offset in matches.by_ref().take(32) {
            let mut sha = wz_runtime::conductor::sha256::Sha256::new();
            sha.update(&source[..offset]);
            sha.update(then.as_bytes());
            sha.update(&source[offset + now.len()..]);
            if &sha.finish() == hash {
                return Some(Difference::LocalCandidate {
                    offset,
                    literal: now,
                });
            }
        }
    }
    None
}

pub(super) fn compare(
    a: &[u8],
    b: &[u8],
    path: &Path,
    old: &SourceStamp,
    new: &SourceStamp,
) -> Option<Difference> {
    if old.len != new.len
        || a.len() != b.len()
        || !a.starts_with(MAGIC)
        || !a.get(HASH.end..)?.starts_with(VERSION)
        || a[..HASH.start] != b[..HASH.start]
    {
        return None;
    }
    let then = old.content_hash?;
    let at = source_position(a, &then, path)?;
    if source_position(b, &new.content_hash?, path)? != at || a[at + 32..] != b[at + 32..] {
        return None;
    }
    let before = &a[HASH.end..at];
    let after = &b[HASH.end..at];
    if before == after {
        Some(Difference::Body)
    } else {
        candidate(before, after, path, &then)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stamp(digest: u8) -> SourceStamp {
        SourceStamp {
            len: 42,
            mod_ns: 0,
            dev: 0,
            ino: 0,
            ctime_ns: 0,
            content_hash: Some([digest; 32]),
        }
    }

    fn sample(digest: u8) -> Vec<u8> {
        let mut v = MAGIC.to_vec();
        v.resize(HASH.start, 0);
        v.resize(HASH.end, digest);
        v.extend_from_slice(VERSION);
        v.extend_from_slice(b"/root/file.rs\xc1\x13\x02\x20");
        v.extend_from_slice(&[digest; 32]);
        v.extend_from_slice(b"metadata");
        v
    }

    #[test]
    fn only_the_crate_and_matching_source_hash_are_ignored() {
        let mut a = sample(7);
        let mut b = sample(8);
        let path = Path::new("file.rs");
        let same = |a: &[u8], b: &[u8]| {
            matches!(
                compare(a, b, path, &stamp(7), &stamp(8)),
                Some(Difference::Body)
            )
        };
        assert!(same(&a, &b));
        for i in 0..a.len() {
            b[i] ^= 1;
            assert_eq!(same(&a, &b), HASH.contains(&i), "byte {i}");
            b[i] ^= 1;
            assert!(!same(&a, &b[..i]));
        }
        assert!(compare(&a, &b, Path::new("another.rs"), &stamp(7), &stamp(8)).is_none());
        a.extend_from_slice(&[7; 32]);
        b.extend_from_slice(&[8; 32]);
        assert!(!same(&a, &b));
    }

    #[test]
    fn integer_pair_must_be_complete_and_consistent() {
        let mut record = vec![0, 0, 8];
        record.extend_from_slice(&128u64.to_le_bytes());
        record.extend_from_slice(&[3, 0, 0, 0, 0, 0, 3]);
        record.extend_from_slice(b"128\xc1");
        assert_eq!(integer(&record, 3), Some(("128".into(), record.len())));
        for i in 0..record.len() {
            assert!(integer(&record[..i], 3).is_none());
        }
        record[3] = 129;
        assert!(integer(&record, 3).is_none());
    }
}
