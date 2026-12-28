//! GAS assembly lexer, comment stripper, string unescaper, and statement splitter.

use wz_target::Arch;

use crate::AsmError;

/// Controls how `#` is interpreted during comment stripping and lexing.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum CommentStyle {
    /// x86-64 GAS style: `#`, `//`, and `/* ... */` are comments anywhere outside quotes.
    HashAnywhere,
    /// AArch64 GAS style: `//` and `/* ... */` are comments anywhere, while `#` starts a
    /// line comment only at the start of a line or statement (`#imm` inside operands is preserved).
    Arm64,
}

impl CommentStyle {
    #[inline]
    pub const fn for_arch(arch: Arch) -> Self {
        match arch {
            Arch::AArch64 => Self::Arm64,
            _ => Self::HashAnywhere,
        }
    }
}

/// Token payload emitted by [`tokenize`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenKind {
    /// Identifier, directive name (`.foo`), or bare symbol/mnemonic.
    Ident(String),
    /// AT&T register prefixed with `%` (payload excludes `%`).
    Register(String),
    /// Integer literal (hex `0x`, bin `0b`, oct `0o`/`0...`, or decimal).
    Int(u128),
    /// Unescaped string literal bytes.
    Str(Vec<u8>),
    /// Character literal (`'a'`).
    Char(u8),
    /// Numeric local label reference (`1f` -> `(1, true)`, `2b` -> `(2, false)`).
    NumericLabelRef { num: u32, forward: bool },
    Colon,
    Comma,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Amp,
    Pipe,
    Caret,
    Tilde,
    Bang,
    Shl,
    Shr,
    EqEq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    At,
    Dollar,
    Hash,
    Semi,
    Newline,
}

/// A single token with 1-based line number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub line: usize,
}

/// Strips `/* ... */`, `// ...`, and (according to `style`) `# ...` comments while
/// preserving string literals (`"..."`), character literals (`'...'`), and newlines.
pub fn strip_comments(src: &str, style: CommentStyle) -> Result<String, AsmError> {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut in_string = false;
    let mut in_char = false;
    let mut line_start_or_semi = true;
    let mut line = 1usize;

    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if b == b'\\' && i + 1 < bytes.len() {
                out.push('\\');
                let ch = src[i + 1..].chars().next().unwrap();
                out.push(ch);
                if ch == '\n' {
                    line += 1;
                }
                i += 1 + ch.len_utf8();
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            if b == b'\n' {
                line += 1;
                line_start_or_semi = true;
            }
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if in_char {
            if b == b'\\' && i + 1 < bytes.len() {
                out.push('\\');
                let ch = src[i + 1..].chars().next().unwrap();
                out.push(ch);
                i += 1 + ch.len_utf8();
                continue;
            }
            if b == b'\'' {
                in_char = false;
            }
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }

        if b == b'"' {
            in_string = true;
            line_start_or_semi = false;
            out.push('"');
            i += 1;
            continue;
        }
        if b == b'\'' {
            // Character literal `'c'` or `'\n'` (only treat as char literal if closed within 4 bytes).
            let closed = (i + 2 < bytes.len() && bytes[i + 1] != b'\\' && bytes[i + 2] == b'\'')
                || (i + 3 < bytes.len() && bytes[i + 1] == b'\\' && bytes[i + 3] == b'\'');
            if closed {
                in_char = true;
            }
            line_start_or_semi = false;
            out.push('\'');
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let start_line = line;
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                    line += 1;
                    line_start_or_semi = true;
                }
                i += 1;
            }
            if !closed {
                return Err(AsmError::new("unterminated `/*` block comment").at_line(start_line));
            }
            out.push(' ');
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'#' && (style == CommentStyle::HashAnywhere || line_start_or_semi) {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'\n' {
            line += 1;
            line_start_or_semi = true;
            out.push('\n');
            i += 1;
            continue;
        }
        if b == b';' {
            line_start_or_semi = true;
            out.push(';');
            i += 1;
            continue;
        }
        if !b.is_ascii_whitespace() {
            line_start_or_semi = false;
        }
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok(out)
}

/// Splits a single comment-stripped line on `;` outside quotes.
pub fn split_semicolons(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut in_string = false;
    let mut start = 0usize;
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if in_string {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        match bytes[i] {
            b'"' => in_string = true,
            b';' => {
                out.push(&line[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    out.push(&line[start..]);
    out
}

/// Splits comma-separated arguments while respecting `"..."`, `(...)`, `[...]`, and `<...>`.
pub fn split_csv_respecting_quotes(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut in_string = false;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut start = 0usize;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if in_string {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        match bytes[i] {
            b'"' => in_string = true,
            b'(' => paren_depth += 1,
            b')' => paren_depth = paren_depth.saturating_sub(1),
            b'[' => bracket_depth += 1,
            b']' => bracket_depth = bracket_depth.saturating_sub(1),
            b',' if paren_depth == 0 && bracket_depth == 0 => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    out.push(&s[start..]);
    out
}

/// Removes matching outer `"..."` quotes from a trimmed token, if present.
#[inline]
pub fn unquote_token(tok: &str) -> &str {
    let t = tok.trim();
    t.strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(t)
}

/// Parses a GAS string literal (`"..."`) with full escape decoding (`\n`, `\r`, `\t`,
/// `\\`, `\"`, `\'`, `\a`, `\b`, `\f`, `\v`, `\xHH`, `\0..7` octal).
pub fn parse_gas_string(tok: &str) -> Result<Vec<u8>, AsmError> {
    let t = tok.trim();
    let inner = t
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .ok_or_else(|| AsmError::new(format!("expected quoted string literal, got `{tok}`")))?;
    unescape_gas_bytes(inner)
}

/// Unescapes the interior of a GAS string literal (without outer quotes).
pub fn unescape_gas_bytes(inner: &str) -> Result<Vec<u8>, AsmError> {
    let bytes = inner.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'\\' {
            out.push(bytes[i]);
            i += 1;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            return Err(AsmError::new("unterminated escape sequence in string literal"));
        }
        match bytes[i] {
            b'n' => {
                out.push(b'\n');
                i += 1;
            }
            b'r' => {
                out.push(b'\r');
                i += 1;
            }
            b't' => {
                out.push(b'\t');
                i += 1;
            }
            b'\\' => {
                out.push(b'\\');
                i += 1;
            }
            b'"' => {
                out.push(b'"');
                i += 1;
            }
            b'\'' => {
                out.push(b'\'');
                i += 1;
            }
            b'a' => {
                out.push(0x07);
                i += 1;
            }
            b'b' => {
                out.push(0x08);
                i += 1;
            }
            b'f' => {
                out.push(0x0c);
                i += 1;
            }
            b'v' => {
                out.push(0x0b);
                i += 1;
            }
            b'x' => {
                i += 1;
                let start = i;
                while i < bytes.len() && i - start < 2 && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                }
                if i == start {
                    return Err(AsmError::new("invalid `\\x` escape in string literal"));
                }
                let val = u8::from_str_radix(&inner[start..i], 16)
                    .map_err(|_| AsmError::new("invalid `\\x` escape in string literal"))?;
                out.push(val);
            }
            b'0'..=b'7' => {
                let start = i;
                let mut val = 0u32;
                while i < bytes.len() && i - start < 3 && (b'0'..=b'7').contains(&bytes[i]) {
                    val = val * 8 + u32::from(bytes[i] - b'0');
                    i += 1;
                }
                if val > 255 {
                    return Err(AsmError::new("octal escape out of byte range"));
                }
                out.push(val as u8);
            }
            other => {
                return Err(AsmError::unsupported(format!(
                    "string escape `\\{}`",
                    other as char
                )));
            }
        }
    }
    Ok(out)
}

/// Returns `true` if `s` is a valid GAS symbol/label identifier.
#[inline]
pub fn is_valid_symbol_name(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$' | b'@'))
}

/// Parses a numeric local label reference such as `1f`, `1F`, `2b`, `2B`.
pub fn parse_numeric_label_ref(tok: &str) -> Option<(u32, bool)> {
    let t = tok.trim();
    if let Some(num) = t.strip_suffix('f').or_else(|| t.strip_suffix('F'))
        && !num.is_empty()
        && num.bytes().all(|b| b.is_ascii_digit())
    {
        return num.parse().ok().map(|n| (n, true));
    }
    if let Some(num) = t.strip_suffix('b').or_else(|| t.strip_suffix('B'))
        && !num.is_empty()
        && num.bytes().all(|b| b.is_ascii_digit())
    {
        return num.parse().ok().map(|n| (n, false));
    }
    None
}

/// Parses a GAS integer literal (hex `0x`, bin `0b`, oct `0o` or leading `0`, decimal).
pub fn parse_uint_literal(tok: &str) -> Option<u128> {
    let t = tok.trim();
    if t.is_empty() {
        return None;
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return (!hex.is_empty())
            .then(|| u128::from_str_radix(hex, 16).ok())
            .flatten();
    }
    if let Some(bin) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
        return (!bin.is_empty())
            .then(|| u128::from_str_radix(bin, 2).ok())
            .flatten();
    }
    if let Some(oct) = t.strip_prefix("0o").or_else(|| t.strip_prefix("0O")) {
        return (!oct.is_empty())
            .then(|| u128::from_str_radix(oct, 8).ok())
            .flatten();
    }
    if t.len() > 1 && t.starts_with('0') && t.bytes().all(|b| (b'0'..=b'7').contains(&b)) {
        return u128::from_str_radix(&t[1..], 8).ok();
    }
    t.parse::<u128>().ok()
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || matches!(b, b'_' | b'.' | b'$')
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$')
}

/// Tokenizes a GAS source string into [`Token`]s.
pub fn tokenize(src: &str, style: CommentStyle) -> Result<Vec<Token>, AsmError> {
    let stripped = strip_comments(src, style)?;
    let bytes = stripped.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    let mut line = 1usize;

    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' => {
                i += 1;
            }
            b'\n' => {
                tokens.push(Token {
                    kind: TokenKind::Newline,
                    line,
                });
                line += 1;
                i += 1;
            }
            b';' => {
                tokens.push(Token {
                    kind: TokenKind::Semi,
                    line,
                });
                i += 1;
            }
            b':' => {
                tokens.push(Token {
                    kind: TokenKind::Colon,
                    line,
                });
                i += 1;
            }
            b',' => {
                tokens.push(Token {
                    kind: TokenKind::Comma,
                    line,
                });
                i += 1;
            }
            b'(' => {
                tokens.push(Token {
                    kind: TokenKind::LParen,
                    line,
                });
                i += 1;
            }
            b')' => {
                tokens.push(Token {
                    kind: TokenKind::RParen,
                    line,
                });
                i += 1;
            }
            b'[' => {
                tokens.push(Token {
                    kind: TokenKind::LBracket,
                    line,
                });
                i += 1;
            }
            b']' => {
                tokens.push(Token {
                    kind: TokenKind::RBracket,
                    line,
                });
                i += 1;
            }
            b'{' => {
                tokens.push(Token {
                    kind: TokenKind::LBrace,
                    line,
                });
                i += 1;
            }
            b'}' => {
                tokens.push(Token {
                    kind: TokenKind::RBrace,
                    line,
                });
                i += 1;
            }
            b'+' => {
                tokens.push(Token {
                    kind: TokenKind::Plus,
                    line,
                });
                i += 1;
            }
            b'-' => {
                tokens.push(Token {
                    kind: TokenKind::Minus,
                    line,
                });
                i += 1;
            }
            b'*' => {
                tokens.push(Token {
                    kind: TokenKind::Star,
                    line,
                });
                i += 1;
            }
            b'/' => {
                tokens.push(Token {
                    kind: TokenKind::Slash,
                    line,
                });
                i += 1;
            }
            b'&' => {
                tokens.push(Token {
                    kind: TokenKind::Amp,
                    line,
                });
                i += 1;
            }
            b'|' => {
                tokens.push(Token {
                    kind: TokenKind::Pipe,
                    line,
                });
                i += 1;
            }
            b'^' => {
                tokens.push(Token {
                    kind: TokenKind::Caret,
                    line,
                });
                i += 1;
            }
            b'~' => {
                tokens.push(Token {
                    kind: TokenKind::Tilde,
                    line,
                });
                i += 1;
            }
            b'@' => {
                tokens.push(Token {
                    kind: TokenKind::At,
                    line,
                });
                i += 1;
            }
            b'#' => {
                tokens.push(Token {
                    kind: TokenKind::Hash,
                    line,
                });
                i += 1;
            }
            b'!' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    tokens.push(Token {
                        kind: TokenKind::Ne,
                        line,
                    });
                    i += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Bang,
                        line,
                    });
                    i += 1;
                }
            }
            b'=' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    tokens.push(Token {
                        kind: TokenKind::EqEq,
                        line,
                    });
                    i += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Eq,
                        line,
                    });
                    i += 1;
                }
            }
            b'<' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'<' {
                    tokens.push(Token {
                        kind: TokenKind::Shl,
                        line,
                    });
                    i += 2;
                } else if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    tokens.push(Token {
                        kind: TokenKind::Le,
                        line,
                    });
                    i += 2;
                } else if i + 1 < bytes.len() && bytes[i + 1] == b'>' {
                    tokens.push(Token {
                        kind: TokenKind::Ne,
                        line,
                    });
                    i += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Lt,
                        line,
                    });
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'>' {
                    tokens.push(Token {
                        kind: TokenKind::Shr,
                        line,
                    });
                    i += 2;
                } else if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    tokens.push(Token {
                        kind: TokenKind::Ge,
                        line,
                    });
                    i += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Gt,
                        line,
                    });
                    i += 1;
                }
            }
            b'%' => {
                if i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphabetic() {
                    let start = i + 1;
                    i += 1;
                    while i < bytes.len()
                        && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
                    {
                        i += 1;
                    }
                    tokens.push(Token {
                        kind: TokenKind::Register(stripped[start..i].to_owned()),
                        line,
                    });
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Percent,
                        line,
                    });
                    i += 1;
                }
            }
            b'$' => {
                if i + 1 < bytes.len() && is_ident_start(bytes[i + 1]) {
                    // Bare `$` token followed by identifier (e.g. AT&T `$SYM` immediate),
                    // unless `$` is part of an identifier in the middle.
                    tokens.push(Token {
                        kind: TokenKind::Dollar,
                        line,
                    });
                    i += 1;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Dollar,
                        line,
                    });
                    i += 1;
                }
            }
            b'"' => {
                let start_line = line;
                i += 1;
                let start = i;
                let mut closed = false;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        closed = true;
                        break;
                    }
                    if bytes[i] == b'\n' {
                        line += 1;
                    }
                    i += 1;
                }
                if !closed {
                    return Err(AsmError::new("unterminated string literal").at_line(start_line));
                }
                let unescaped = unescape_gas_bytes(&stripped[start..i])
                    .map_err(|e| e.at_line(start_line))?;
                i += 1;
                tokens.push(Token {
                    kind: TokenKind::Str(unescaped),
                    line: start_line,
                });
            }
            b'\'' => {
                let start_line = line;
                if i + 2 < bytes.len() && bytes[i + 1] != b'\\' && bytes[i + 2] == b'\'' {
                    tokens.push(Token {
                        kind: TokenKind::Char(bytes[i + 1]),
                        line: start_line,
                    });
                    i += 3;
                } else if i + 3 < bytes.len() && bytes[i + 1] == b'\\' && bytes[i + 3] == b'\'' {
                    let esc = unescape_gas_bytes(&stripped[i + 1..i + 3])
                        .map_err(|e| e.at_line(start_line))?;
                    tokens.push(Token {
                        kind: TokenKind::Char(esc[0]),
                        line: start_line,
                    });
                    i += 4;
                } else {
                    return Err(AsmError::new("invalid character literal").at_line(start_line));
                }
            }
            b'0'..=b'9' => {
                let start = i;
                if b == b'0'
                    && i + 1 < bytes.len()
                    && matches!(bytes[i + 1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
                {
                    i += 2;
                    while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                        i += 1;
                    }
                    let slice = &stripped[start..i];
                    let val = parse_uint_literal(slice).ok_or_else(|| {
                        AsmError::new(format!("invalid integer literal `{slice}`")).at_line(line)
                    })?;
                    tokens.push(Token {
                        kind: TokenKind::Int(val),
                        line,
                    });
                } else {
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i < bytes.len()
                        && matches!(bytes[i], b'f' | b'F' | b'b' | b'B')
                        && (i + 1 >= bytes.len() || !is_ident_cont(bytes[i + 1]))
                    {
                        let num_str = &stripped[start..i];
                        let forward = matches!(bytes[i], b'f' | b'F');
                        i += 1;
                        let num = num_str.parse::<u32>().map_err(|_| {
                            AsmError::new(format!("numeric label `{num_str}` out of u32"))
                                .at_line(line)
                        })?;
                        tokens.push(Token {
                            kind: TokenKind::NumericLabelRef { num, forward },
                            line,
                        });
                    } else {
                        let slice = &stripped[start..i];
                        let val = parse_uint_literal(slice).ok_or_else(|| {
                            AsmError::new(format!("invalid integer literal `{slice}`"))
                                .at_line(line)
                        })?;
                        tokens.push(Token {
                            kind: TokenKind::Int(val),
                            line,
                        });
                    }
                }
            }
            _ if is_ident_start(b) => {
                let start = i;
                i += 1;
                while i < bytes.len() && is_ident_cont(bytes[i]) {
                    i += 1;
                }
                tokens.push(Token {
                    kind: TokenKind::Ident(stripped[start..i].to_owned()),
                    line,
                });
            }
            other => {
                return Err(
                    AsmError::new(format!("unexpected character `{}`", other as char))
                        .at_line(line),
                );
            }
        }
    }
    Ok(tokens)
}
