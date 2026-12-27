use super::ParseError;

// ===========================================================================
// Lexer
// ===========================================================================

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum TokKind {
    Ident(String),
    Sym(String),   // @name or @"..."
    Local(String), // %name
    Str(String),   // "..."
    Int(String),   // 123, -45, 0x1a2b
    Float(String), // 1.5, -2.0e3
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    LAngle,
    RAngle,
    Comma,
    Colon,
    Eq,
    Arrow, // ->
    Dots,  // ...
    Plus,
    Minus,
    Eof,
}

#[derive(Clone, Debug)]
pub(super) struct Token {
    pub(super) kind: TokKind,
    pub(super) line: usize,
    pub(super) col: usize,
}

pub(super) struct Lexer<'a> {
    src: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> Lexer<'a> {
    pub(super) fn new(input: &'a str) -> Self {
        Self {
            src: input.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn err(&self, msg: impl Into<String>) -> ParseError {
        ParseError {
            line: self.line,
            col: self.col,
            message: msg.into(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.src.get(self.pos + offset).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(b)
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            while let Some(b) = self.peek() {
                if b.is_ascii_whitespace() {
                    self.bump();
                } else {
                    break;
                }
            }
            if self.peek() == Some(b'#')
                || (self.peek() == Some(b'/') && self.peek_at(1) == Some(b'/'))
                || self.peek() == Some(b';')
            {
                while let Some(b) = self.bump() {
                    if b == b'\n' {
                        break;
                    }
                }
                continue;
            }
            break;
        }
    }

    fn read_quoted_string(&mut self) -> Result<String, ParseError> {
        let start_line = self.line;
        let start_col = self.col;
        debug_assert_eq!(self.bump(), Some(b'"'));
        let mut out = String::new();
        while let Some(b) = self.bump() {
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                let esc = self.bump().ok_or(ParseError {
                    line: start_line,
                    col: start_col,
                    message: "unterminated escape sequence in string literal".to_owned(),
                })?;
                match esc {
                    b'\\' => out.push('\\'),
                    b'"' => out.push('"'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'0' => out.push('\0'),
                    b'u' => {
                        if self.bump() != Some(b'{') {
                            return Err(self.err("expected '{' after \\u"));
                        }
                        let mut hex = String::new();
                        let mut closed = false;
                        while let Some(hb) = self.bump() {
                            if hb == b'}' {
                                closed = true;
                                break;
                            }
                            hex.push(hb as char);
                        }
                        if !closed {
                            return Err(self.err("unterminated \\u{...} escape (expected '}')"));
                        }
                        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                            return Err(self.err("invalid \\u{...} hex escape"));
                        }
                        let cp = u32::from_str_radix(&hex, 16)
                            .map_err(|_| self.err("invalid \\u{...} hex escape"))?;
                        let ch = char::from_u32(cp)
                            .ok_or_else(|| self.err("invalid unicode scalar in \\u{...}"))?;
                        out.push(ch);
                    }
                    other => {
                        return Err(
                            self.err(format!("unknown string escape '\\{}'", other as char))
                        );
                    }
                }
            } else if b < 0x80 {
                out.push(b as char);
            } else {
                // Multi-byte UTF-8 sequence: step back 1 and decode char from str slice
                self.pos -= 1;
                self.col -= 1;
                let rest = std::str::from_utf8(&self.src[self.pos..])
                    .map_err(|_| self.err("invalid UTF-8 in string literal"))?;
                let ch = rest
                    .chars()
                    .next()
                    .ok_or_else(|| self.err("unexpected EOF"))?;
                self.pos += ch.len_utf8();
                self.col += 1;
                out.push(ch);
            }
        }
        Err(ParseError {
            line: start_line,
            col: start_col,
            message: "unterminated string literal".to_owned(),
        })
    }

    fn read_ident_bytes(&mut self, allow_dot: bool, allow_dash: bool) -> String {
        let start = self.pos;
        while let Some(b) = self.peek() {
            let ok = b.is_ascii_alphanumeric()
                || b == b'_'
                || b == b'$'
                || (allow_dot && b == b'.')
                || (allow_dash && b == b'-');
            if ok {
                self.bump();
            } else {
                break;
            }
        }
        String::from_utf8_lossy(&self.src[start..self.pos]).into_owned()
    }

    pub(super) fn tokenize(mut self) -> Result<Vec<Token>, ParseError> {
        let mut tokens = Vec::new();
        loop {
            self.skip_ws_and_comments();
            let line = self.line;
            let col = self.col;
            let Some(b) = self.peek() else {
                tokens.push(Token {
                    kind: TokKind::Eof,
                    line,
                    col,
                });
                return Ok(tokens);
            };

            let kind = match b {
                b'(' => {
                    self.bump();
                    TokKind::LParen
                }
                b')' => {
                    self.bump();
                    TokKind::RParen
                }
                b'[' => {
                    self.bump();
                    TokKind::LBracket
                }
                b']' => {
                    self.bump();
                    TokKind::RBracket
                }
                b'{' => {
                    self.bump();
                    TokKind::LBrace
                }
                b'}' => {
                    self.bump();
                    TokKind::RBrace
                }
                b'<' => {
                    self.bump();
                    TokKind::LAngle
                }
                b'>' => {
                    self.bump();
                    TokKind::RAngle
                }
                b',' => {
                    self.bump();
                    TokKind::Comma
                }
                b':' => {
                    self.bump();
                    TokKind::Colon
                }
                b'=' => {
                    self.bump();
                    TokKind::Eq
                }
                b'+' => {
                    self.bump();
                    TokKind::Plus
                }
                b'-' => {
                    if self.peek_at(1) == Some(b'>') {
                        self.bump();
                        self.bump();
                        TokKind::Arrow
                    } else if self.peek_at(1).is_some_and(|c| c.is_ascii_digit()) {
                        self.read_number()?
                    } else {
                        self.bump();
                        TokKind::Minus
                    }
                }
                b'.' => {
                    if self.peek_at(1) == Some(b'.') && self.peek_at(2) == Some(b'.') {
                        self.bump();
                        self.bump();
                        self.bump();
                        TokKind::Dots
                    } else {
                        return Err(self.err("unexpected '.'"));
                    }
                }
                b'"' => TokKind::Str(self.read_quoted_string()?),
                b'@' => {
                    self.bump();
                    if self.peek() == Some(b'"') {
                        TokKind::Sym(self.read_quoted_string()?)
                    } else {
                        let name = self.read_ident_bytes(true, false);
                        if name.is_empty() {
                            return Err(self.err("expected symbol name after '@'"));
                        }
                        TokKind::Sym(name)
                    }
                }
                b'%' => {
                    self.bump();
                    let name = self.read_ident_bytes(false, false);
                    if name.is_empty() {
                        return Err(self.err("expected local name after '%'"));
                    }
                    TokKind::Local(name)
                }
                c if c.is_ascii_digit() => self.read_number()?,
                c if c.is_ascii_alphabetic() || c == b'_' => {
                    // Allow '.' inside identifiers for dotted opcodes like `const.i64`, `add.nsw`, `icmp.sgt`
                    // Stop before `...` or non-ident chars
                    let mut s = String::new();
                    while let Some(ch) = self.peek() {
                        if ch.is_ascii_alphanumeric() || ch == b'_' || ch == b'-' {
                            s.push(ch as char);
                            self.bump();
                        } else if ch == b'.'
                            && self
                                .peek_at(1)
                                .is_some_and(|n| n.is_ascii_alphanumeric() || n == b'_')
                        {
                            s.push('.');
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    TokKind::Ident(s)
                }
                other => {
                    return Err(self.err(format!("unexpected character '{}'", other as char)));
                }
            };
            tokens.push(Token { kind, line, col });
        }
    }

    fn read_number(&mut self) -> Result<TokKind, ParseError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.bump();
        }
        if self.peek() == Some(b'0') && matches!(self.peek_at(1), Some(b'x' | b'X')) {
            self.bump();
            self.bump();
            let hex_start = self.pos;
            while let Some(b) = self.peek() {
                if b.is_ascii_hexdigit() || b == b'_' {
                    self.bump();
                } else {
                    break;
                }
            }
            if self.pos == hex_start {
                return Err(self.err("expected hex digits after 0x"));
            }
            return Ok(TokKind::Int(
                String::from_utf8_lossy(&self.src[start..self.pos]).into_owned(),
            ));
        }

        let mut is_float = false;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.bump();
            } else {
                break;
            }
        }
        if self.peek() == Some(b'.') && self.peek_at(1).is_some_and(|c| c.is_ascii_digit()) {
            is_float = true;
            self.bump();
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.bump();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.bump();
            }
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        let s = String::from_utf8_lossy(&self.src[start..self.pos]).into_owned();
        if is_float {
            Ok(TokKind::Float(s))
        } else {
            Ok(TokKind::Int(s))
        }
    }
}

