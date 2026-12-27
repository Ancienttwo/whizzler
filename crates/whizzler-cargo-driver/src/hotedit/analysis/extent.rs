//! Model a small insertion in a single local initializer. Recover the
//! exact baseline from its digest, then put the added width in trailing
//! whitespace. The compiler still has to verify scope and both outputs.
use super::SourceStamp;
use std::path::Path;
use wz_runtime::conductor::sha256::Sha256;

pub(super) struct Control {
    pub text: Vec<u8>,
    pub offset: usize,
}

pub(super) fn prepare(path: &Path, old: &SourceStamp, now: &SourceStamp) -> Option<Control> {
    let growth = now.len.checked_sub(old.len)?;
    if !(1..=32).contains(&growth) || now.len > 256 * 1024 {
        return None;
    }
    let src = std::fs::read(path).ok()?;
    if src.len() as u64 != now.len {
        return None;
    }
    recover(src, growth as usize, old.content_hash?)
}

fn recover(mut src: Vec<u8>, growth: usize, hash: [u8; 32]) -> Option<Control> {
    let mut start = 0;
    let mut remaining = 64usize;
    while let Some(len) = memchr::memchr(b'\n', &src[start..]) {
        let end = start + len;
        let line = &src[start..end];
        start = end + 1;
        let Some(binding) = line.trim_ascii_start().strip_prefix(b"let ") else {
            continue;
        };
        let Some(binding) = binding.strip_suffix(b";") else {
            continue;
        };
        if !binding.is_ascii() || binding.iter().any(|c| b"!#{};/\"'\\".contains(c)) {
            continue;
        }
        let Some(eq) = memchr::memmem::find(binding, b" = ") else {
            continue;
        };
        let init = &binding[eq + 3..];
        for (i, inserted) in init.windows(growth).enumerate() {
            let digits = inserted
                .strip_prefix(b" + ")
                .or_else(|| inserted.strip_prefix(b" - "));
            if let Some(number) = digits {
                if number.is_empty() || !number.iter().all(u8::is_ascii_digit) {
                    continue;
                }
            } else if !inserted.iter().all(u8::is_ascii_digit)
                || !(i > 0 && init[i - 1].is_ascii_digit()
                    || init.get(i + growth).is_some_and(u8::is_ascii_digit))
            {
                continue;
            }
            // Bound the cost even on pathological source. A digest mismatch
            // anywhere, including on a different line, disqualifies the edit.
            remaining = remaining.checked_sub(1)?;
            let offset = end - 1 - init.len() + i;
            let mut sha = Sha256::new();
            sha.update(&src[..offset]);
            sha.update(&src[offset + growth..]);
            if sha.finish() != hash {
                continue;
            }
            src.copy_within(offset + growth..end, offset);
            src[end - growth..end].fill(b' ');
            return Some(Control { text: src, offset });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project(old: &str, new: &str) -> Option<Control> {
        let mut sha = Sha256::new();
        sha.update(old.as_bytes());
        recover(
            new.as_bytes().to_vec(),
            new.len().checked_sub(old.len())?,
            sha.finish(),
        )
    }

    #[test]
    fn recovers_only_the_original_tokens_and_retains_all_line_offsets() {
        for (old, new) in [
            ("n + 1", "n + 11"),
            ("n + 1", "n + 16"),
            ("name.len()", "name.len() + 2"),
            ("a + b", "a + b - 10"),
        ] {
            let example = |e: &str| format!("// café\n    let v = f({e});\nnext();\n");
            let first = example(old);
            let second = example(new);
            let control = project(&first, &second).unwrap();
            assert_eq!(control.text.len(), second.len());
            assert_eq!(
                control.text,
                first
                    .replacen(
                        ";\n",
                        &format!(";{}\n", " ".repeat(second.len() - first.len())),
                        1
                    )
                    .as_bytes()
            );
            assert!(control.offset >= second.find("f(").unwrap());
        }
    }

    #[test]
    fn declines_ambiguous_insertions() {
        for (old, new) in [
            ("let v = 3;\nv\n", "let v = 33;\nx\n"),
            ("let v = 1;\n", "let v = 1 + 1;\n\n"),
            ("let v = a;\n", "let v = b + 1;\n"),
            ("let v = f!(1);\n", "let v = f!(11);\n"),
            ("let v = \"1\";\n", "let v = \"11\";\n"),
            ("let v = f(1); // 1\n", "let v = f(2); // 11\n"),
            ("const V: i32 = 1;\n", "const V: i32 = 11;\n"),
            ("let v = 1;\n", "let v = 1; let x = 3;\n"),
            ("let v = n;\n", "let v = n + 1.5;\n"),
        ] {
            assert!(project(old, new).is_none(), "{new}");
        }
    }
}
