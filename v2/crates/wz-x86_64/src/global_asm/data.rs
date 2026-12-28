//! Comment stripping, constant expression evaluation, section specification parsing,
//! and static data assembly for x86-64 module-level `global_asm!`.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_obj::{
    Linkage as ObjLinkage, ObjSymbolId, RelocKind as ObjRelocKind, Relocation,
    SectionKind as ObjSectionKind, Visibility as ObjVisibility,
};
use wz_target::ObjectFormat;

use crate::CodegenError;
use crate::enc::{Cc, Gpr, GprSize, Segment, SymRef, SymReloc, VecReg, VecWidth};

use super::{BranchTarget, GlobalAsmData, GlobalAsmExtern, SyntaxMode};

/// Maximum byte count accepted by a single `.zero` / `.space` / `.skip` / `.fill`
/// directive in an initialized data section (16 MiB).
pub(super) const MAX_INIT_ZERO_FILL: u64 = 16 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum SectionState {
    Text {
        override_spec: Option<String>,
    },
    Data {
        kind: ObjSectionKind,
        override_spec: Option<String>,
        retained: bool,
        emit_empty_anchor: bool,
    },
    Ignored,
}

impl SectionState {
    pub(super) fn default_align(&self) -> u32 {
        match self {
            Self::Text { .. } => 16,
            Self::Data { .. } | Self::Ignored => 1,
        }
    }

    pub(super) fn is_text(&self) -> bool {
        matches!(self, Self::Text { .. })
    }

    pub(super) fn is_data(&self) -> bool {
        matches!(self, Self::Data { .. })
    }
}

#[derive(Clone, Debug)]
pub(super) enum DataExpr {
    Int(i128),
    Symbol { name: String, addend: i64 },
    PcRelSymbol { name: String, addend: i64 },
    SymDiff { lhs: String, rhs: String, addend: i64 },
}

#[derive(Clone, Debug)]
pub(super) enum DataItem {
    Bytes(Vec<u8>),
    Zero { count: u64, fill: u8 },
    Align { align: u32, fill: u8, max_skip: Option<u32> },
    Reloc32 { sym: String, addend: i64 },
    Reloc64 { sym: String, addend: i64 },
    RelocPcRel32 { sym: String, addend: i64 },
    RelocPcRel64 { sym: String, addend: i64 },
    RelocRva { sym: String, addend: i64 },
    RelocSymDiff { width: u8, lhs: String, rhs: String, addend: i64 },
}

#[derive(Clone, Debug)]
pub(super) struct RawData {
    /// `None` for anonymous chunks / section anchors (assigned a unique local symbol name).
    pub name: Option<String>,
    pub section: ObjSectionKind,
    pub section_override: Option<String>,
    pub align: u32,
    pub retained: bool,
    pub allow_empty: bool,
    pub is_common: bool,
    pub force_local: bool,
    pub items: Vec<DataItem>,
}

/// Strips `/* ... */` block comments, `// ...` line comments, and `# ...` line comments
/// while preserving string literals (`"..."`), character literals (`'...'`), and newlines.
pub(super) fn strip_asm_comments(src: &str) -> Result<String, CodegenError> {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut in_string = false;
    while i < bytes.len() {
        if in_string {
            let b = bytes[i];
            if b == b'\\' && i + 1 < bytes.len() {
                out.push('\\');
                let next_ch = src[i + 1..].chars().next().unwrap();
                out.push(next_ch);
                i += 1 + next_ch.len_utf8();
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if bytes[i] == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        }
        // Preserve simple single-quoted character literals (`'#'`, `'\''`) so `#` inside one
        // is never treated as a comment start.
        if bytes[i] == b'\'' {
            if i + 3 < bytes.len() && bytes[i + 1] == b'\\' && bytes[i + 3] == b'\'' {
                out.push_str(&src[i..i + 4]);
                i += 4;
                continue;
            }
            if i + 2 < bytes.len() && bytes[i + 2] == b'\'' {
                out.push_str(&src[i..i + 3]);
                i += 3;
                continue;
            }
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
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
                }
                i += 1;
            }
            if !closed {
                return Err(CodegenError::unsupported(
                    "global_asm unterminated block comment",
                ));
            }
            out.push(' ');
            continue;
        }
        if (i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/') || bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok(out)
}

/// Splits a single comment-stripped line on `;` outside double quotes.
pub(super) fn split_semicolons(line: &str) -> Vec<&str> {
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

/// Splits a comma-separated directive argument list outside double quotes and parentheses.
pub(super) fn split_csv_respecting_quotes(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut in_string = false;
    let mut paren_depth = 0usize;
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
            b',' if paren_depth == 0 => {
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

pub(super) fn unquote_token(tok: &str) -> &str {
    let t = tok.trim();
    t.strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(t)
}

pub(super) fn is_valid_symbol_name(s: &str) -> bool {
    !s.is_empty()
        && !s.bytes().all(|b| b.is_ascii_digit())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$' | b'?'))
}

pub(super) fn is_local_label_name(name: &str, obj_fmt: ObjectFormat) -> bool {
    name.starts_with(".L") || (obj_fmt == ObjectFormat::MachO && name.starts_with('L') && name.len() > 1)
}

pub(super) fn parse_numeric_label_ref(tok: &str) -> Option<(u32, bool)> {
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

pub(super) fn parse_i128_imm(tok: &str) -> Option<i128> {
    let t = tok.trim();
    if t.is_empty() {
        return None;
    }
    let (neg, rest) = if let Some(r) = t.strip_prefix('-') {
        (true, r.trim())
    } else if let Some(r) = t.strip_prefix('+') {
        (false, r.trim())
    } else {
        (false, t)
    };
    let mag: u128 = if let Some(hex) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
        u128::from_str_radix(hex, 16).ok()?
    } else if let Some(bin) = rest.strip_prefix("0b").or_else(|| rest.strip_prefix("0B")) {
        u128::from_str_radix(bin, 2).ok()?
    } else if let Some(oct) = rest.strip_prefix("0o").or_else(|| rest.strip_prefix("0O")) {
        u128::from_str_radix(oct, 8).ok()?
    } else {
        rest.parse::<u128>().ok()?
    };
    if neg {
        if mag == (i128::MAX as u128) + 1 {
            Some(i128::MIN)
        } else {
            i128::try_from(mag).ok().map(|v| -v)
        }
    } else {
        i128::try_from(mag).ok()
    }
}

/// Evaluates an integer constant expression using `.set`/`.equ` definitions.
pub(super) fn eval_const_expr(expr: &str, consts: &FxHashMap<String, i128>) -> Option<i128> {
    let mut parser = ConstExprParser {
        src: expr.as_bytes(),
        pos: 0,
        consts,
    };
    let val = parser.parse_or()?;
    parser.skip_ws();
    if parser.pos == parser.src.len() {
        Some(val)
    } else {
        None
    }
}

pub(super) fn parse_u32_expr(tok: &str, consts: &FxHashMap<String, i128>) -> Option<u32> {
    let v = eval_const_expr(tok.trim(), consts)?;
    u32::try_from(v).ok()
}

struct ConstExprParser<'a> {
    src: &'a [u8],
    pos: usize,
    consts: &'a FxHashMap<String, i128>,
}

impl<'a> ConstExprParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn parse_or(&mut self) -> Option<i128> {
        let mut lhs = self.parse_xor()?;
        while self.peek() == Some(b'|') {
            if self.src.get(self.pos + 1) == Some(&b'|') {
                break;
            }
            self.pos += 1;
            lhs |= self.parse_xor()?;
        }
        Some(lhs)
    }

    fn parse_xor(&mut self) -> Option<i128> {
        let mut lhs = self.parse_and()?;
        while self.peek() == Some(b'^') {
            self.pos += 1;
            lhs ^= self.parse_and()?;
        }
        Some(lhs)
    }

    fn parse_and(&mut self) -> Option<i128> {
        let mut lhs = self.parse_shift()?;
        while self.peek() == Some(b'&') {
            if self.src.get(self.pos + 1) == Some(&b'&') {
                break;
            }
            self.pos += 1;
            lhs &= self.parse_shift()?;
        }
        Some(lhs)
    }

    fn parse_shift(&mut self) -> Option<i128> {
        let mut lhs = self.parse_add()?;
        loop {
            self.skip_ws();
            if self.pos + 1 < self.src.len()
                && self.src[self.pos] == b'<'
                && self.src[self.pos + 1] == b'<'
            {
                self.pos += 2;
                let rhs = u32::try_from(self.parse_add()?).ok()?;
                lhs = lhs.checked_shl(rhs)?;
            } else if self.pos + 1 < self.src.len()
                && self.src[self.pos] == b'>'
                && self.src[self.pos + 1] == b'>'
            {
                self.pos += 2;
                let rhs = u32::try_from(self.parse_add()?).ok()?;
                lhs = lhs.checked_shr(rhs)?;
            } else {
                break;
            }
        }
        Some(lhs)
    }

    fn parse_add(&mut self) -> Option<i128> {
        let mut lhs = self.parse_mul()?;
        loop {
            match self.peek() {
                Some(b'+') => {
                    self.pos += 1;
                    lhs = lhs.checked_add(self.parse_mul()?)?;
                }
                Some(b'-') => {
                    self.pos += 1;
                    lhs = lhs.checked_sub(self.parse_mul()?)?;
                }
                _ => break,
            }
        }
        Some(lhs)
    }

    fn parse_mul(&mut self) -> Option<i128> {
        let mut lhs = self.parse_unary()?;
        loop {
            match self.peek() {
                Some(b'*') => {
                    self.pos += 1;
                    lhs = lhs.checked_mul(self.parse_unary()?)?;
                }
                Some(b'/') => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    if rhs == 0 {
                        return None;
                    }
                    lhs = lhs.checked_div(rhs)?;
                }
                Some(b'%') => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    if rhs == 0 {
                        return None;
                    }
                    lhs = lhs.checked_rem(rhs)?;
                }
                _ => break,
            }
        }
        Some(lhs)
    }

    fn parse_unary(&mut self) -> Option<i128> {
        match self.peek()? {
            b'+' => {
                self.pos += 1;
                self.parse_unary()
            }
            b'-' => {
                self.pos += 1;
                self.parse_unary()?.checked_neg()
            }
            b'~' => {
                self.pos += 1;
                Some(!self.parse_unary()?)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Option<i128> {
        self.skip_ws();
        let b = *self.src.get(self.pos)?;
        if b == b'(' {
            self.pos += 1;
            let v = self.parse_or()?;
            if self.peek() != Some(b')') {
                return None;
            }
            self.pos += 1;
            return Some(v);
        }
        if b == b'\'' {
            if self.pos + 3 < self.src.len()
                && self.src[self.pos + 1] == b'\\'
                && self.src[self.pos + 3] == b'\''
            {
                let ch = match self.src[self.pos + 2] {
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    b'0' => 0,
                    b'\\' => b'\\',
                    b'\'' => b'\'',
                    b'"' => b'"',
                    _ => return None,
                };
                self.pos += 4;
                return Some(i128::from(ch));
            }
            if self.pos + 2 < self.src.len() && self.src[self.pos + 2] == b'\'' {
                let ch = self.src[self.pos + 1];
                self.pos += 3;
                return Some(i128::from(ch));
            }
            return None;
        }
        if b.is_ascii_digit() {
            let start = self.pos;
            if b == b'0' && self.pos + 1 < self.src.len() {
                match self.src[self.pos + 1] {
                    b'x' | b'X' => {
                        self.pos += 2;
                        let hex_start = self.pos;
                        while self.pos < self.src.len() && self.src[self.pos].is_ascii_hexdigit() {
                            self.pos += 1;
                        }
                        if self.pos == hex_start {
                            return None;
                        }
                        let s = std::str::from_utf8(&self.src[hex_start..self.pos]).ok()?;
                        return u128::from_str_radix(s, 16)
                            .ok()
                            .and_then(|v| i128::try_from(v).ok());
                    }
                    b'b' | b'B' => {
                        self.pos += 2;
                        let bin_start = self.pos;
                        while self.pos < self.src.len()
                            && matches!(self.src[self.pos], b'0' | b'1')
                        {
                            self.pos += 1;
                        }
                        if self.pos == bin_start {
                            return None;
                        }
                        let s = std::str::from_utf8(&self.src[bin_start..self.pos]).ok()?;
                        return u128::from_str_radix(s, 2)
                            .ok()
                            .and_then(|v| i128::try_from(v).ok());
                    }
                    b'o' | b'O' => {
                        self.pos += 2;
                        let oct_start = self.pos;
                        while self.pos < self.src.len()
                            && (b'0'..=b'7').contains(&self.src[self.pos])
                        {
                            self.pos += 1;
                        }
                        if self.pos == oct_start {
                            return None;
                        }
                        let s = std::str::from_utf8(&self.src[oct_start..self.pos]).ok()?;
                        return u128::from_str_radix(s, 8)
                            .ok()
                            .and_then(|v| i128::try_from(v).ok());
                    }
                    _ => {}
                }
            }
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            let s = std::str::from_utf8(&self.src[start..self.pos]).ok()?;
            return s.parse::<u128>().ok().and_then(|v| i128::try_from(v).ok());
        }
        if b.is_ascii_alphabetic() || matches!(b, b'_' | b'.' | b'$') {
            let start = self.pos;
            while self.pos < self.src.len()
                && (self.src[self.pos].is_ascii_alphanumeric()
                    || matches!(self.src[self.pos], b'_' | b'.' | b'$'))
            {
                self.pos += 1;
            }
            let ident = std::str::from_utf8(&self.src[start..self.pos]).ok()?;
            return self.consts.get(ident).copied();
        }
        None
    }
}

/// Splits an expression at top-level `+` and `-` operators (outside parentheses).
pub(super) fn split_top_level_additive(expr: &str) -> Result<Vec<(i8, &str)>, CodegenError> {
    let bytes = expr.as_bytes();
    let mut terms = Vec::new();
    let mut depth = 0usize;
    let mut sign: i8 = 1;
    let mut i = 0usize;

    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'-' {
        sign = -1;
        i += 1;
    } else if i < bytes.len() && bytes[i] == b'+' {
        i += 1;
    }
    let mut start = i;

    while i < bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => {
                if depth == 0 {
                    return Err(CodegenError::unsupported(&format!(
                        "global_asm unbalanced `)` in `{expr}`"
                    )));
                }
                depth -= 1;
            }
            b'+' | b'-' if depth == 0 => {
                let piece = expr[start..i].trim();
                if !piece.is_empty() {
                    terms.push((sign, piece));
                    sign = if bytes[i] == b'+' { 1 } else { -1 };
                    start = i + 1;
                } else {
                    // Consecutive sign (`+ -4` or `- -4`): fold sign into next term.
                    if bytes[i] == b'-' {
                        sign = -sign;
                    }
                    start = i + 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    if depth != 0 {
        return Err(CodegenError::unsupported(&format!(
            "global_asm unbalanced `(` in `{expr}`"
        )));
    }
    let tail = expr[start..].trim();
    if !tail.is_empty() {
        terms.push((sign, tail));
    }
    Ok(terms)
}

pub(super) fn parse_data_expr(
    tok: &str,
    consts: &FxHashMap<String, i128>,
) -> Result<DataExpr, CodegenError> {
    let t = tok.trim();
    if t.is_empty() {
        return Err(CodegenError::unsupported("global_asm empty data operand"));
    }
    if let Some(v) = eval_const_expr(t, consts) {
        return Ok(DataExpr::Int(v));
    }

    let terms = split_top_level_additive(t)?;
    if terms.is_empty() {
        return Err(CodegenError::unsupported(&format!(
            "global_asm data operand `{t}`"
        )));
    }

    let mut pos_sym: Option<String> = None;
    let mut neg_sym: Option<String> = None;
    let mut pc_count: i32 = 0;
    let mut const_sum: i128 = 0;

    for (sign, piece) in terms {
        if let Some(v) = eval_const_expr(piece, consts) {
            let signed = if sign < 0 {
                v.checked_neg()
            } else {
                Some(v)
            }
            .ok_or_else(|| {
                CodegenError::unsupported(&format!("global_asm integer overflow in `{t}`"))
            })?;
            const_sum = const_sum.checked_add(signed).ok_or_else(|| {
                CodegenError::unsupported(&format!("global_asm integer overflow in `{t}`"))
            })?;
        } else if piece == "." {
            pc_count += i32::from(sign);
        } else {
            let sym = unquote_token(piece);
            if !is_valid_symbol_name(sym) {
                return Err(CodegenError::unsupported(&format!(
                    "global_asm data expression `{t}`"
                )));
            }
            if sign > 0 {
                if pos_sym.is_some() {
                    return Err(CodegenError::unsupported(&format!(
                        "global_asm multi-symbol data expression `{t}`"
                    )));
                }
                pos_sym = Some(sym.to_owned());
            } else {
                if neg_sym.is_some() {
                    return Err(CodegenError::unsupported(&format!(
                        "global_asm multi-symbol data expression `{t}`"
                    )));
                }
                neg_sym = Some(sym.to_owned());
            }
        }
    }

    match (pos_sym, neg_sym, pc_count) {
        (None, None, 0) => Ok(DataExpr::Int(const_sum)),
        (Some(name), None, 0) => {
            let addend = i64::try_from(const_sum).map_err(|_| {
                CodegenError::unsupported(&format!("global_asm addend overflow in `{t}`"))
            })?;
            Ok(DataExpr::Symbol { name, addend })
        }
        (Some(name), None, -1) => {
            let addend = i64::try_from(const_sum).map_err(|_| {
                CodegenError::unsupported(&format!("global_asm addend overflow in `{t}`"))
            })?;
            Ok(DataExpr::PcRelSymbol { name, addend })
        }
        (Some(lhs), Some(rhs), 0) => {
            let addend = i64::try_from(const_sum).map_err(|_| {
                CodegenError::unsupported(&format!("global_asm addend overflow in `{t}`"))
            })?;
            Ok(DataExpr::SymDiff { lhs, rhs, addend })
        }
        _ => Err(CodegenError::unsupported(&format!(
            "global_asm data expression `{t}`"
        ))),
    }
}

pub(super) fn parse_asm_string_literal(tok: &str) -> Result<Vec<u8>, CodegenError> {
    let t = tok.trim();
    let inner = t
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .ok_or_else(|| {
            CodegenError::unsupported(&format!("global_asm string literal `{tok}`"))
        })?;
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
            return Err(CodegenError::unsupported(
                "global_asm unterminated escape in string literal",
            ));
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
                    return Err(CodegenError::unsupported(
                        "global_asm invalid \\x escape in string literal",
                    ));
                }
                let val = u8::from_str_radix(&inner[start..i], 16).map_err(|_| {
                    CodegenError::unsupported("global_asm invalid \\x escape in string literal")
                })?;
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
                    return Err(CodegenError::unsupported(
                        "global_asm octal escape out of byte range",
                    ));
                }
                out.push(val as u8);
            }
            other => {
                return Err(CodegenError::unsupported(&format!(
                    "global_asm string escape `\\{}`",
                    other as char
                )));
            }
        }
    }
    Ok(out)
}

const MACHO_VALID_SECTION_TYPES: &[&str] = &[
    "regular",
    "zerofill",
    "cstring_literals",
    "4byte_literals",
    "8byte_literals",
    "16byte_literals",
    "literal_pointers",
    "non_lazy_symbol_pointers",
    "lazy_symbol_pointers",
    "symbol_stubs",
    "mod_init_funcs",
    "mod_term_funcs",
    "coalesced",
    "gb_zerofill",
    "interposing",
    "dtrace_dof",
    "lazy_dylib_symbol_pointers",
    "thread_local_regular",
    "thread_local_zerofill",
    "thread_local_variables",
    "thread_local_variable_pointers",
    "thread_local_init_function_pointers",
];

const MACHO_VALID_SECTION_ATTRS: &[&str] = &[
    "pure_instructions",
    "no_toc",
    "strip_static_syms",
    "no_dead_strip",
    "live_support",
    "self_modifying_code",
    "debug",
    "some_instructions",
    "ext_reloc",
    "loc_reloc",
];

pub(super) fn parse_section_spec(
    arg: &str,
    obj_fmt: ObjectFormat,
) -> Result<SectionState, CodegenError> {
    let raw_parts = split_csv_respecting_quotes(arg);
    let first = unquote_token(raw_parts.first().copied().unwrap_or(""));
    if first.is_empty() {
        return Err(CodegenError::unsupported("global_asm empty section name"));
    }
    if first == ".note.GNU-stack" {
        return Ok(SectionState::Ignored);
    }

    if obj_fmt == ObjectFormat::MachO {
        return parse_macho_section_spec(arg, first, &raw_parts);
    }

    if first.starts_with(".note.") {
        return Err(CodegenError::unsupported(&format!(
            "global_asm section `{arg}`"
        )));
    }
    let flags = raw_parts
        .get(1)
        .map(|s| unquote_token(s))
        .unwrap_or("");
    let raw_ty = raw_parts.get(2).map(|s| s.trim()).unwrap_or("");
    let ty = raw_ty
        .strip_prefix('%')
        .or_else(|| raw_ty.strip_prefix('@'))
        .unwrap_or(raw_ty);
    if !ty.is_empty() && !matches!(ty, "progbits" | "nobits" | "init_array" | "fini_array") {
        return Err(CodegenError::unsupported(&format!(
            "global_asm section type `{raw_ty}` in `{arg}`"
        )));
    }
    if flags.contains('G') {
        return Err(CodegenError::unsupported(&format!(
            "global_asm COMDAT group section `{arg}`"
        )));
    }
    if obj_fmt == ObjectFormat::Coff && flags.contains('n') {
        return Err(CodegenError::unsupported(&format!(
            "global_asm non-loaded COFF section `{arg}`"
        )));
    }

    // Validate optional trailing arguments beyond type (e.g. `,unique,4026531840` or merge entsize).
    if raw_parts.len() > 3 {
        let mut idx = 3usize;
        if flags.contains('M') && idx < raw_parts.len() && parse_i128_imm(raw_parts[idx]).is_some()
        {
            idx += 1;
        }
        if idx < raw_parts.len() {
            if raw_parts[idx].trim() == "unique"
                && idx + 2 == raw_parts.len()
                && parse_i128_imm(raw_parts[idx + 1]).is_some_and(|v| v >= 0)
            {
                // Valid GNU/LLVM unique section ID.
            } else {
                return Err(CodegenError::unsupported(&format!(
                    "global_asm section `{arg}`"
                )));
            }
        }
    }

    let is_exec = flags.contains('x')
        || first == ".text"
        || first.starts_with(".text.")
        || first.starts_with(".text$");
    let is_write = flags.contains('w')
        || first == ".data"
        || first.starts_with(".data.")
        || first.starts_with(".data$")
        || first == ".bss"
        || first.starts_with(".bss.")
        || first.starts_with(".bss$");
    let is_nobits = ty == "nobits"
        || (obj_fmt == ObjectFormat::Coff && flags.contains('b'))
        || first == ".bss"
        || first.starts_with(".bss.")
        || first.starts_with(".bss$")
        || first == ".tbss";
    let is_tls = flags.contains('T')
        || first == ".tdata"
        || first == ".tbss"
        || first == ".tls"
        || first.starts_with(".tls$");
    let retained = flags.contains('R');
    let is_init_array = ty == "init_array"
        || first == ".init_array"
        || first.starts_with(".init_array.")
        || (obj_fmt == ObjectFormat::Coff && first == ".CRT$XCU");
    let is_fini_array = ty == "fini_array"
        || first == ".fini_array"
        || first.starts_with(".fini_array.")
        || (obj_fmt == ObjectFormat::Coff && first.starts_with(".CRT$XT"));

    if is_exec {
        let override_spec = if first == ".text" {
            None
        } else {
            Some(first.to_owned())
        };
        return Ok(SectionState::Text { override_spec });
    }
    if is_nobits {
        let kind = if is_tls {
            ObjSectionKind::TlsBss
        } else {
            ObjSectionKind::Bss
        };
        let override_spec = if first == ".bss" || first == ".tbss" {
            None
        } else {
            Some(first.to_owned())
        };
        return Ok(SectionState::Data {
            kind,
            override_spec,
            retained,
            emit_empty_anchor: false,
        });
    }

    let kind = if is_init_array {
        ObjSectionKind::InitArray
    } else if is_fini_array {
        ObjSectionKind::FiniArray
    } else if is_tls {
        ObjSectionKind::TlsData
    } else if is_write {
        ObjSectionKind::Data
    } else {
        ObjSectionKind::Rodata
    };
    let is_std = match obj_fmt {
        ObjectFormat::Coff => matches!(first, ".rdata" | ".rodata" | ".data" | ".tdata" | ".tls$"),
        _ => matches!(
            first,
            ".rodata" | ".data" | ".tdata" | ".init_array" | ".fini_array"
        ),
    };
    let override_spec = if is_std { None } else { Some(first.to_owned()) };
    let emit_empty_anchor = retained || (override_spec.is_some() && flags.contains('a'));
    Ok(SectionState::Data {
        kind,
        override_spec,
        retained,
        emit_empty_anchor,
    })
}

fn parse_macho_section_spec(
    arg: &str,
    first: &str,
    raw_parts: &[&str],
) -> Result<SectionState, CodegenError> {
    if raw_parts.len() == 1 {
        return match first {
            ".text" => Ok(SectionState::Text {
                override_spec: None,
            }),
            ".rodata" | ".rdata" => Ok(SectionState::Data {
                kind: ObjSectionKind::Rodata,
                override_spec: None,
                retained: false,
                emit_empty_anchor: false,
            }),
            ".data" => Ok(SectionState::Data {
                kind: ObjSectionKind::Data,
                override_spec: None,
                retained: false,
                emit_empty_anchor: false,
            }),
            ".bss" => Ok(SectionState::Data {
                kind: ObjSectionKind::Bss,
                override_spec: None,
                retained: false,
                emit_empty_anchor: false,
            }),
            ".tdata" => Ok(SectionState::Data {
                kind: ObjSectionKind::TlsData,
                override_spec: None,
                retained: false,
                emit_empty_anchor: false,
            }),
            ".tbss" => Ok(SectionState::Data {
                kind: ObjSectionKind::TlsBss,
                override_spec: None,
                retained: false,
                emit_empty_anchor: false,
            }),
            _ => Err(CodegenError::unsupported(&format!(
                "global_asm Mach-O section `{arg}`"
            ))),
        };
    }
    if raw_parts.len() > 4 {
        return Err(CodegenError::unsupported(&format!(
            "global_asm Mach-O section `{arg}` has too many components"
        )));
    }
    let seg = first;
    let sect = unquote_token(raw_parts[1]);
    if seg.is_empty() || sect.is_empty() || seg.len() > 16 || sect.len() > 16 {
        return Err(CodegenError::unsupported(&format!(
            "global_asm Mach-O section `{arg}`"
        )));
    }
    let ty = raw_parts.get(2).map(|s| s.trim()).filter(|s| !s.is_empty());
    let attrs = raw_parts.get(3).map(|s| s.trim()).filter(|s| !s.is_empty());

    if let Some(ty_str) = ty
        && !MACHO_VALID_SECTION_TYPES.contains(&ty_str)
    {
        return Err(CodegenError::unsupported(&format!(
            "global_asm Mach-O section type `{ty_str}` in `{arg}`"
        )));
    }

    let mut retained = false;
    let mut has_inst_attr = false;
    if let Some(attrs_str) = attrs {
        for attr in attrs_str.split('+').map(str::trim).filter(|s| !s.is_empty()) {
            if !MACHO_VALID_SECTION_ATTRS.contains(&attr) {
                return Err(CodegenError::unsupported(&format!(
                    "global_asm Mach-O section attribute `{attr}` in `{arg}`"
                )));
            }
            if attr == "no_dead_strip" {
                retained = true;
            }
            if matches!(attr, "pure_instructions" | "some_instructions") {
                has_inst_attr = true;
            }
        }
    }

    let mut normalized = format!("{seg},{sect}");
    if let Some(ty_str) = ty {
        normalized.push(',');
        normalized.push_str(ty_str);
        if let Some(attrs_str) = attrs {
            normalized.push(',');
            normalized.push_str(attrs_str);
        }
    } else if attrs.is_some() {
        return Err(CodegenError::unsupported(&format!(
            "global_asm Mach-O section `{arg}` has attributes without section type"
        )));
    }

    let is_std_text = seg == "__TEXT" && sect == "__text";
    if is_std_text || has_inst_attr {
        let override_spec = if is_std_text && !retained {
            None
        } else {
            Some(normalized)
        };
        return Ok(SectionState::Text { override_spec });
    }

    let is_zerofill = matches!(
        ty,
        Some("zerofill" | "gb_zerofill" | "thread_local_zerofill")
    );
    if is_zerofill {
        let kind = if ty == Some("thread_local_zerofill") {
            ObjSectionKind::TlsBss
        } else {
            ObjSectionKind::Bss
        };
        return Ok(SectionState::Data {
            kind,
            override_spec: Some(normalized),
            retained,
            emit_empty_anchor: false,
        });
    }

    let kind = match ty {
        Some("thread_local_regular") => ObjSectionKind::TlsData,
        Some("mod_init_funcs") => ObjSectionKind::InitArray,
        Some("mod_term_funcs") => ObjSectionKind::FiniArray,
        _ if seg == "__TEXT" || seg == "__DATA_CONST" => ObjSectionKind::Rodata,
        _ => ObjSectionKind::Data,
    };
    Ok(SectionState::Data {
        kind,
        override_spec: Some(normalized),
        retained,
        emit_empty_anchor: retained,
    })
}

pub(super) fn linker_name_for_ir(name: &str, obj_fmt: ObjectFormat) -> String {
    if let Some(stripped) = name.strip_prefix('\x01') {
        stripped.to_owned()
    } else if obj_fmt == ObjectFormat::MachO {
        let mut s = String::with_capacity(name.len() + 1);
        s.push('_');
        s.push_str(name);
        s
    } else {
        name.to_owned()
    }
}

pub(super) struct DataAssembleCtx<'a> {
    pub obj_fmt: ObjectFormat,
    pub globals: &'a FxHashSet<String>,
    pub weaks: &'a FxHashSet<String>,
    pub hiddens: &'a FxHashSet<String>,
    pub protecteds: &'a FxHashSet<String>,
    pub locals: &'a FxHashSet<String>,
    pub retained_syms: &'a FxHashSet<String>,
    pub all_syms: &'a mut FxHashMap<String, SymRef>,
    pub next_sym: &'a mut u32,
    pub extra_externs: &'a mut Vec<GlobalAsmExtern>,
}

impl DataAssembleCtx<'_> {
    fn resolve_symbol(&mut self, sym_name: &str) -> SymRef {
        if let Some(&sym) = self.all_syms.get(sym_name) {
            return sym;
        }
        let sym = SymRef(*self.next_sym);
        *self.next_sym += 1;
        self.all_syms.insert(sym_name.to_owned(), sym);
        self.extra_externs.push(GlobalAsmExtern {
            sym,
            name: sym_name.to_owned(),
            weak_import: self.weaks.contains(sym_name),
        });
        sym
    }
}

pub(super) fn assemble_raw_data_item(
    rd: RawData,
    sym: SymRef,
    name: String,
    ctx: &mut DataAssembleCtx<'_>,
) -> Result<GlobalAsmData, CodegenError> {
    if rd.items.is_empty() && !rd.allow_empty {
        return Err(CodegenError::unsupported(&format!(
            "global_asm empty data symbol `{name}`"
        )));
    }

    let is_bss = rd.section.is_bss();
    let mut bytes: Vec<u8> = Vec::new();
    let mut zero_fill_len: u64 = 0;
    let mut relocs: Vec<Relocation> = Vec::new();
    let mut align = rd.align.max(1);

    for item in rd.items {
        match item {
            DataItem::Bytes(b) => {
                if is_bss {
                    if b.iter().any(|&x| x != 0) {
                        return Err(CodegenError::unsupported(
                            "global_asm non-zero bytes in BSS section",
                        ));
                    }
                    zero_fill_len = zero_fill_len
                        .checked_add(b.len() as u64)
                        .ok_or_else(|| CodegenError::unsupported("global_asm BSS size overflow"))?;
                } else {
                    bytes.extend_from_slice(&b);
                }
            }
            DataItem::Zero { count, fill } => {
                if is_bss {
                    zero_fill_len = zero_fill_len
                        .checked_add(count)
                        .ok_or_else(|| CodegenError::unsupported("global_asm BSS size overflow"))?;
                } else {
                    let new_len = bytes.len().checked_add(count as usize).ok_or_else(|| {
                        CodegenError::unsupported("global_asm data section size overflow")
                    })?;
                    if new_len as u64 > MAX_INIT_ZERO_FILL {
                        return Err(CodegenError::unsupported(
                            "global_asm initialized data exceeds size cap",
                        ));
                    }
                    bytes.resize(new_len, fill);
                }
            }
            DataItem::Align {
                align: a,
                fill,
                max_skip,
            } => {
                let cur_len = if is_bss {
                    zero_fill_len
                } else {
                    bytes.len() as u64
                };
                let mask = u64::from(a - 1);
                let rem = cur_len & mask;
                let pad = if rem == 0 { 0 } else { u64::from(a) - rem };
                if max_skip.is_none_or(|m| pad <= u64::from(m)) {
                    align = align.max(a);
                    if is_bss {
                        zero_fill_len = zero_fill_len.checked_add(pad).ok_or_else(|| {
                            CodegenError::unsupported("global_asm BSS align overflow")
                        })?;
                    } else if pad > 0 {
                        bytes.resize(bytes.len() + pad as usize, fill);
                    }
                }
            }
            DataItem::Reloc32 {
                sym: target_name,
                addend,
            } => {
                let offset = u32::try_from(bytes.len()).map_err(|_| {
                    CodegenError::unsupported("global_asm data relocation offset overflow")
                })?;
                let target_sym = ctx.resolve_symbol(&target_name);
                bytes.extend_from_slice(&0u32.to_le_bytes());
                relocs.push(Relocation {
                    offset,
                    symbol: ObjSymbolId(target_sym.0),
                    kind: ObjRelocKind::Abs32,
                    addend,
                });
            }
            DataItem::Reloc64 {
                sym: target_name,
                addend,
            } => {
                let offset = u32::try_from(bytes.len()).map_err(|_| {
                    CodegenError::unsupported("global_asm data relocation offset overflow")
                })?;
                let target_sym = ctx.resolve_symbol(&target_name);
                bytes.extend_from_slice(&0u64.to_le_bytes());
                relocs.push(Relocation {
                    offset,
                    symbol: ObjSymbolId(target_sym.0),
                    kind: ObjRelocKind::Abs64,
                    addend,
                });
            }
            DataItem::RelocPcRel32 {
                sym: target_name,
                addend,
            } => {
                let offset = u32::try_from(bytes.len()).map_err(|_| {
                    CodegenError::unsupported("global_asm data relocation offset overflow")
                })?;
                if rd.name.as_deref() == Some(target_name.as_str()) {
                    // Self-relative `self + addend - .`: exact compile-time constant!
                    let delta = addend
                        .checked_sub(i64::from(offset))
                        .and_then(|v| i32::try_from(v).ok())
                        .ok_or_else(|| {
                            CodegenError::unsupported(
                                "global_asm self-relative 32-bit offset overflow",
                            )
                        })?;
                    bytes.extend_from_slice(&delta.to_le_bytes());
                } else {
                    let target_sym = ctx.resolve_symbol(&target_name);
                    bytes.extend_from_slice(&0u32.to_le_bytes());
                    relocs.push(Relocation {
                        offset,
                        symbol: ObjSymbolId(target_sym.0),
                        kind: ObjRelocKind::PcRel32,
                        addend,
                    });
                }
            }
            DataItem::RelocPcRel64 {
                sym: target_name,
                addend,
            } => {
                let offset = u32::try_from(bytes.len()).map_err(|_| {
                    CodegenError::unsupported("global_asm data relocation offset overflow")
                })?;
                if rd.name.as_deref() == Some(target_name.as_str()) {
                    let delta = addend.checked_sub(i64::from(offset)).ok_or_else(|| {
                        CodegenError::unsupported(
                            "global_asm self-relative 64-bit offset overflow",
                        )
                    })?;
                    bytes.extend_from_slice(&delta.to_le_bytes());
                } else if ctx.obj_fmt == ObjectFormat::MachO {
                    // Mach-O paired SUBTRACTOR + UNSIGNED relocation:
                    // `(target_sym + (addend - offset)) - self_sym = (target_sym + addend) - .`
                    let target_sym = ctx.resolve_symbol(&target_name);
                    let adj = addend.checked_sub(i64::from(offset)).ok_or_else(|| {
                        CodegenError::unsupported(
                            "global_asm Mach-O 64-bit PC-relative addend overflow",
                        )
                    })?;
                    bytes.extend_from_slice(&0u64.to_le_bytes());
                    relocs.push(Relocation {
                        offset,
                        symbol: ObjSymbolId(sym.0),
                        kind: ObjRelocKind::Subtractor64,
                        addend: 0,
                    });
                    relocs.push(Relocation {
                        offset,
                        symbol: ObjSymbolId(target_sym.0),
                        kind: ObjRelocKind::Abs64,
                        addend: adj,
                    });
                } else {
                    return Err(CodegenError::unsupported(
                        "global_asm 64-bit PC-relative data relocation on ELF/COFF",
                    ));
                }
            }
            DataItem::RelocRva {
                sym: target_name,
                addend,
            } => {
                if ctx.obj_fmt != ObjectFormat::Coff {
                    return Err(CodegenError::unsupported(
                        "global_asm `.rva` directive on non-COFF target",
                    ));
                }
                let offset = u32::try_from(bytes.len()).map_err(|_| {
                    CodegenError::unsupported("global_asm data relocation offset overflow")
                })?;
                let target_sym = ctx.resolve_symbol(&target_name);
                bytes.extend_from_slice(&0u32.to_le_bytes());
                relocs.push(Relocation {
                    offset,
                    symbol: ObjSymbolId(target_sym.0),
                    kind: ObjRelocKind::CoffAddr32Nb,
                    addend,
                });
            }
            DataItem::RelocSymDiff {
                width,
                lhs,
                rhs,
                addend,
            } => {
                let offset = u32::try_from(bytes.len()).map_err(|_| {
                    CodegenError::unsupported("global_asm data relocation offset overflow")
                })?;
                if lhs == rhs {
                    match width {
                        4 => bytes.extend_from_slice(&(addend as u32).to_le_bytes()),
                        8 => bytes.extend_from_slice(&(addend as u64).to_le_bytes()),
                        _ => unreachable!(),
                    }
                } else if width == 4 && rd.name.as_deref() == Some(rhs.as_str()) {
                    // `lhs - self + addend == lhs + (addend + offset) - .`
                    let adj = addend.checked_add(i64::from(offset)).ok_or_else(|| {
                        CodegenError::unsupported("global_asm symbol diff addend overflow")
                    })?;
                    let target_sym = ctx.resolve_symbol(&lhs);
                    bytes.extend_from_slice(&0u32.to_le_bytes());
                    relocs.push(Relocation {
                        offset,
                        symbol: ObjSymbolId(target_sym.0),
                        kind: ObjRelocKind::PcRel32,
                        addend: adj,
                    });
                } else if width == 8 && ctx.obj_fmt == ObjectFormat::MachO {
                    let lhs_sym = ctx.resolve_symbol(&lhs);
                    let rhs_sym = ctx.resolve_symbol(&rhs);
                    bytes.extend_from_slice(&0u64.to_le_bytes());
                    relocs.push(Relocation {
                        offset,
                        symbol: ObjSymbolId(rhs_sym.0),
                        kind: ObjRelocKind::Subtractor64,
                        addend: 0,
                    });
                    relocs.push(Relocation {
                        offset,
                        symbol: ObjSymbolId(lhs_sym.0),
                        kind: ObjRelocKind::Abs64,
                        addend,
                    });
                } else {
                    return Err(CodegenError::unsupported(&format!(
                        "global_asm symbol difference `{lhs} - {rhs}`"
                    )));
                }
            }
        }
    }

    let linkage = if rd.name.is_none() || rd.force_local || ctx.locals.contains(&name) {
        ObjLinkage::Local
    } else if rd.is_common {
        ObjLinkage::Common
    } else if ctx.weaks.contains(&name) {
        ObjLinkage::Weak
    } else if ctx.globals.contains(&name) {
        ObjLinkage::Global
    } else {
        ObjLinkage::Local
    };
    let visibility = if linkage == ObjLinkage::Local {
        ObjVisibility::Default
    } else if ctx.hiddens.contains(&name) {
        ObjVisibility::Hidden
    } else if ctx.protecteds.contains(&name) {
        ObjVisibility::Protected
    } else {
        ObjVisibility::Default
    };
    let retained = rd.retained || ctx.retained_syms.contains(&name);

    Ok(GlobalAsmData {
        sym,
        name,
        linkage,
        visibility,
        section: rd.section,
        section_override: rd.section_override,
        bytes,
        zero_fill_len,
        align,
        relocs,
        retained,
    })
}

fn parse_gpr_name(s: &str) -> Option<(Gpr, GprSize)> {
    if let Some(rest) = s.strip_prefix('r') {
        let (num_s, sz) = if let Some(n) = rest.strip_suffix('d') {
            (n, GprSize::B32)
        } else if let Some(n) = rest.strip_suffix('w') {
            (n, GprSize::B16)
        } else if let Some(n) = rest.strip_suffix('b') {
            (n, GprSize::B8)
        } else {
            (rest, GprSize::B64)
        };
        if let Ok(n) = num_s.parse::<u8>()
            && (8..=15).contains(&n)
        {
            return Gpr::from_enc(n).map(|g| (g, sz));
        }
    }
    const LEGACY: [(&str, &str, &str, &str, Gpr); 8] = [
        ("rax", "eax", "ax", "al", Gpr::Rax),
        ("rcx", "ecx", "cx", "cl", Gpr::Rcx),
        ("rdx", "edx", "dx", "dl", Gpr::Rdx),
        ("rbx", "ebx", "bx", "bl", Gpr::Rbx),
        ("rsp", "esp", "sp", "spl", Gpr::Rsp),
        ("rbp", "ebp", "bp", "bpl", Gpr::Rbp),
        ("rsi", "esi", "si", "sil", Gpr::Rsi),
        ("rdi", "edi", "di", "dil", Gpr::Rdi),
    ];
    for (q, d, w, b, g) in LEGACY {
        if s == q {
            return Some((g, GprSize::B64));
        }
        if s == d {
            return Some((g, GprSize::B32));
        }
        if s == w {
            return Some((g, GprSize::B16));
        }
        if s == b {
            return Some((g, GprSize::B8));
        }
    }
    None
}

fn strip_reg_prefix(tok: &str, syntax: SyntaxMode) -> Option<String> {
    let t = tok.trim();
    if let Some(rest) = t.strip_prefix('%') {
        syntax.allow_reg_prefix().then(|| rest.to_ascii_lowercase())
    } else if syntax.require_reg_prefix() {
        None
    } else {
        Some(t.to_ascii_lowercase())
    }
}

pub(super) fn parse_gpr_token(tok: &str, syntax: SyntaxMode) -> Option<(Gpr, GprSize)> {
    parse_gpr_name(&strip_reg_prefix(tok, syntax)?)
}

pub(super) fn parse_gpr64_token(
    tok: &str,
    syntax: SyntaxMode,
    what: &str,
    raw: &str,
) -> Result<Gpr, CodegenError> {
    let (g, sz) = parse_gpr_token(tok, syntax)
        .ok_or_else(|| CodegenError::unsupported(&format!("global_asm {what} `{raw}`")))?;
    if sz != GprSize::B64 {
        return Err(CodegenError::unsupported(&format!(
            "global_asm non-64-bit address register in `{raw}`"
        )));
    }
    Ok(g)
}

pub(super) fn parse_vec_token(tok: &str, syntax: SyntaxMode) -> Option<(VecReg, VecWidth)> {
    let norm = strip_reg_prefix(tok, syntax)?;
    let (rest, width) = if let Some(r) = norm.strip_prefix("xmm") {
        (r, VecWidth::V128)
    } else {
        (norm.strip_prefix("ymm")?, VecWidth::V256)
    };
    let n = rest.parse::<u8>().ok()?;
    (n < 16).then(|| (VecReg::new(n), width))
}

pub(super) fn is_rip_token(tok: &str, syntax: SyntaxMode) -> bool {
    strip_reg_prefix(tok, syntax).as_deref() == Some("rip")
}

pub(super) fn parse_cc(s: &str) -> Option<Cc> {
    match s {
        "o" => Some(Cc::O),
        "no" => Some(Cc::No),
        "b" | "c" | "nae" => Some(Cc::B),
        "ae" | "nb" | "nc" => Some(Cc::Ae),
        "e" | "z" => Some(Cc::E),
        "ne" | "nz" => Some(Cc::Ne),
        "be" | "na" => Some(Cc::Be),
        "a" | "nbe" => Some(Cc::A),
        "s" => Some(Cc::S),
        "ns" => Some(Cc::Ns),
        "p" | "pe" => Some(Cc::P),
        "np" | "po" => Some(Cc::Np),
        "l" | "nge" => Some(Cc::L),
        "ge" | "nl" => Some(Cc::Ge),
        "le" | "ng" => Some(Cc::Le),
        "g" | "nle" => Some(Cc::G),
        _ => None,
    }
}

pub(super) fn split_operands(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '[' | '(' | '{' => depth += 1,
            ']' | ')' | '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                let p = s[start..idx].trim();
                if !p.is_empty() {
                    parts.push(p);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

fn split_sym_modifier(tok: &str) -> Result<(&str, Option<SymReloc>), CodegenError> {
    let t = tok.trim();
    let Some((base, modifier)) = t.split_once('@') else {
        return Ok((t, None));
    };
    let reloc = match modifier.trim().to_ascii_lowercase().as_str() {
        "plt" => SymReloc::Call,
        "gotpcrel" | "gotpcrelx" | "rex_gotpcrelx" | "got" => SymReloc::GotPcRel,
        "gottpoff" => SymReloc::TlsIe,
        "tpoff" => SymReloc::TlsLe,
        "tlsgd" => SymReloc::TlsGd,
        "tlvp" => SymReloc::TlsTlv,
        _ => {
            return Err(CodegenError::unsupported(&format!(
                "global_asm symbol relocation modifier in `{tok}`"
            )));
        }
    };
    Ok((base.trim(), Some(reloc)))
}

pub(super) fn parse_rip_target_term(
    term: &str,
    raw: &str,
) -> Result<(BranchTarget, SymReloc), CodegenError> {
    let (sym_tok, mod_reloc) = split_sym_modifier(term)?;
    let target = if let Some((num, forward)) = parse_numeric_label_ref(sym_tok) {
        BranchTarget::Numeric { num, forward }
    } else {
        let name = unquote_token(sym_tok);
        if !is_valid_symbol_name(name) {
            return Err(CodegenError::unsupported(&format!(
                "global_asm memory symbol in `{raw}`"
            )));
        }
        BranchTarget::Symbol(name.to_owned())
    };
    Ok((target, mod_reloc.unwrap_or(SymReloc::PcRel)))
}

pub(super) fn parse_branch_target_tok(tok: &str) -> Result<BranchTarget, CodegenError> {
    let (base, reloc) = split_sym_modifier(tok)?;
    if let Some(r) = reloc
        && r != SymReloc::Call
    {
        return Err(CodegenError::unsupported(&format!(
            "global_asm branch target `{tok}`"
        )));
    }
    if let Some((num, forward)) = parse_numeric_label_ref(base) {
        return Ok(BranchTarget::Numeric { num, forward });
    }
    let name = unquote_token(base);
    if is_valid_symbol_name(name) {
        return Ok(BranchTarget::Symbol(name.to_owned()));
    }
    Err(CodegenError::unsupported(&format!(
        "global_asm branch target `{tok}`"
    )))
}

pub(super) fn strip_leading_segment(s: &str, syntax: SyntaxMode) -> (Option<Segment>, &str) {
    let trimmed = s.trim_start();
    if let Some(colon) = trimmed.find(':') {
        let seg = match strip_reg_prefix(trimmed[..colon].trim(), syntax).as_deref() {
            Some("fs") => Some(Segment::Fs),
            Some("gs") => Some(Segment::Gs),
            _ => None,
        };
        if let Some(seg) = seg {
            return (Some(seg), trimmed[colon + 1..].trim_start());
        }
    }
    (None, trimmed)
}

pub(super) fn find_matching_open_paren(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.last() != Some(&b')') {
        return None;
    }
    let mut depth = 0usize;
    for i in (0..bytes.len()).rev() {
        match bytes[i] {
            b')' => depth += 1,
            b'(' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}
