//! Full GAS constant and symbolic expression parser & evaluator.
//!
//! Supports:
//! - Unary: `+`, `-`, `~`, `!`
//! - Binary: `*`, `/`, `%`, `<<`, `>>`, `&`, `^`, `|`, `+`, `-`, `==`, `!=`, `<`, `<=`, `>`, `>=`
//! - Current-location counter `.`
//! - Symbol differences (`L2 - L1`, `. - func`) folded to constants when both reside in the same section
//! - Symbol + addend (`sym + 8`, `sym - 4`)
//! - Relocation modifiers (`@PLT`, `@GOTPCREL`, `@GOTPCRELX`, `@TPOFF`, `@GOTTPOFF`, `@TLSGD`,
//!   `@IMGREL`, `@SECREL`, `@TLVP`, `@PAGE`, `@PAGEOFF`, `:lo12:`, `:got_lo12:`, `:tprel_lo12:`, etc.)

use rustc_hash::FxHashMap;

use crate::AsmError;
use crate::lexer::{CommentStyle, Token, TokenKind, tokenize};

/// Relocation modifier attached to a symbolic expression.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RelocModifier {
    Plt,
    GotPcRel,
    GotPcRelX,
    Got,
    TpOff,
    GotTpOff,
    TlsGd,
    TlsLd,
    ImgRel,
    SecRel,
    Tlvp,
    Page,
    PageOff,
    GotPage,
    GotPageOff,
    Lo12,
    GotLo12,
    TprelLo12,
    TprelLo12Nc,
    TprelHi12,
    Other(String),
}

impl RelocModifier {
    pub fn from_at_suffix(raw: &str) -> Self {
        match raw.to_ascii_uppercase().as_str() {
            "PLT" => Self::Plt,
            "GOTPCREL" => Self::GotPcRel,
            "GOTPCRELX" | "REX_GOTPCRELX" => Self::GotPcRelX,
            "GOT" => Self::Got,
            "TPOFF" => Self::TpOff,
            "GOTTPOFF" => Self::GotTpOff,
            "TLSGD" => Self::TlsGd,
            "TLSLD" => Self::TlsLd,
            "IMGREL" => Self::ImgRel,
            "SECREL" | "SECREL32" => Self::SecRel,
            "TLVP" => Self::Tlvp,
            "PAGE" => Self::Page,
            "PAGEOFF" => Self::PageOff,
            "GOTPAGE" => Self::GotPage,
            "GOTPAGEOFF" => Self::GotPageOff,
            _ => Self::Other(raw.to_owned()),
        }
    }

    pub fn from_colon_prefix(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "imgrel" => Some(Self::ImgRel),
            "lo12" => Some(Self::Lo12),
            "got_lo12" => Some(Self::GotLo12),
            "tprel_lo12" => Some(Self::TprelLo12),
            "tprel_lo12_nc" => Some(Self::TprelLo12Nc),
            "tprel_hi12" => Some(Self::TprelHi12),
            _ => None,
        }
    }
}

/// Evaluated GAS expression value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExprValue {
    /// Pure integer constant.
    Abs(i128),
    /// Relocatable symbol + signed byte addend + optional relocation modifier.
    Sym {
        name: String,
        addend: i64,
        modifier: Option<RelocModifier>,
    },
    /// Difference between two symbols (`lhs - rhs + addend`) whose offsets were not yet known
    /// in the same section.
    SymDiff {
        lhs: String,
        rhs: String,
        addend: i64,
    },
}

impl ExprValue {
    #[inline]
    pub fn as_abs(&self) -> Option<i128> {
        match *self {
            Self::Abs(v) => Some(v),
            _ => None,
        }
    }
}

/// Evaluation environment holding `.equ`/`.set` definitions, section-local label offsets,
/// and the current location counter `.`.
#[derive(Clone, Debug, Default)]
pub struct ExprEnv {
    /// Symbols defined via `.equ` / `.set` / `=`.
    pub equs: FxHashMap<String, ExprValue>,
    /// Label byte offsets keyed by label name -> `(section_id, byte_offset)`.
    pub labels: FxHashMap<String, (u32, u64)>,
    /// Current location counter `.` as `(section_id, byte_offset)`.
    pub current_dot: Option<(u32, u64)>,
}

impl ExprEnv {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn define_equ(&mut self, name: impl Into<String>, val: ExprValue) {
        self.equs.insert(name.into(), val);
    }

    pub fn define_label(&mut self, name: impl Into<String>, section_id: u32, offset: u64) {
        self.labels.insert(name.into(), (section_id, offset));
    }

    pub fn set_dot(&mut self, section_id: u32, offset: u64) {
        self.current_dot = Some((section_id, offset));
    }

    pub fn is_defined(&self, name: &str) -> bool {
        self.equs.contains_key(name) || self.labels.contains_key(name)
    }

    fn resolve_label_pos(&self, name: &str) -> Option<(u32, u64)> {
        if name == "." {
            return self.current_dot;
        }
        self.labels.get(name).copied()
    }
}

/// Parses and evaluates a GAS expression string under `env`.
pub fn eval_expr(src: &str, env: &ExprEnv) -> Result<ExprValue, AsmError> {
    let tokens = tokenize(src, CommentStyle::Arm64)?;
    let filtered: Vec<Token> = tokens
        .into_iter()
        .filter(|t| !matches!(t.kind, TokenKind::Newline | TokenKind::Semi))
        .collect();
    if filtered.is_empty() {
        return Err(AsmError::new("empty expression"));
    }
    let mut parser = ExprParser {
        tokens: &filtered,
        pos: 0,
        env,
        depth: 0,
    };
    let val = parser.parse_cmp()?;
    if parser.pos < parser.tokens.len() {
        return Err(AsmError::new(format!(
            "unexpected trailing token `{:?}` in expression `{src}`",
            parser.tokens[parser.pos].kind
        )));
    }
    Ok(val)
}

/// Alias for [`eval_expr`] with an empty environment.
pub fn parse_expr(src: &str) -> Result<ExprValue, AsmError> {
    eval_expr(src, &ExprEnv::default())
}

struct ExprParser<'a> {
    tokens: &'a [Token],
    pos: usize,
    env: &'a ExprEnv,
    depth: usize,
}

impl<'a> ExprParser<'a> {
    fn peek(&self) -> Option<&TokenKind> {
        self.tokens.get(self.pos).map(|t| &t.kind)
    }

    fn bump(&mut self) -> Option<&TokenKind> {
        let tok = self.tokens.get(self.pos).map(|t| &t.kind);
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn parse_cmp(&mut self) -> Result<ExprValue, AsmError> {
        let mut lhs = self.parse_bitor()?;
        while let Some(op) = self.peek().cloned() {
            if !matches!(
                op,
                TokenKind::EqEq
                    | TokenKind::Ne
                    | TokenKind::Lt
                    | TokenKind::Le
                    | TokenKind::Gt
                    | TokenKind::Ge
            ) {
                break;
            }
            self.bump();
            let rhs = self.parse_bitor()?;
            let a = lhs
                .as_abs()
                .ok_or_else(|| AsmError::new("comparison requires constant operands"))?;
            let b = rhs
                .as_abs()
                .ok_or_else(|| AsmError::new("comparison requires constant operands"))?;
            let cond = match op {
                TokenKind::EqEq => a == b,
                TokenKind::Ne => a != b,
                TokenKind::Lt => a < b,
                TokenKind::Le => a <= b,
                TokenKind::Gt => a > b,
                TokenKind::Ge => a >= b,
                _ => unreachable!(),
            };
            lhs = ExprValue::Abs(if cond { 1 } else { 0 });
        }
        Ok(lhs)
    }

    fn parse_bitor(&mut self) -> Result<ExprValue, AsmError> {
        let mut lhs = self.parse_bitxor()?;
        while matches!(self.peek(), Some(TokenKind::Pipe)) {
            self.bump();
            let rhs = self.parse_bitxor()?;
            let a = lhs
                .as_abs()
                .ok_or_else(|| AsmError::new("bitwise `|` requires constant operands"))?;
            let b = rhs
                .as_abs()
                .ok_or_else(|| AsmError::new("bitwise `|` requires constant operands"))?;
            lhs = ExprValue::Abs(a | b);
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<ExprValue, AsmError> {
        let mut lhs = self.parse_bitand()?;
        while matches!(self.peek(), Some(TokenKind::Caret)) {
            self.bump();
            let rhs = self.parse_bitand()?;
            let a = lhs
                .as_abs()
                .ok_or_else(|| AsmError::new("bitwise `^` requires constant operands"))?;
            let b = rhs
                .as_abs()
                .ok_or_else(|| AsmError::new("bitwise `^` requires constant operands"))?;
            lhs = ExprValue::Abs(a ^ b);
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<ExprValue, AsmError> {
        let mut lhs = self.parse_shift()?;
        while matches!(self.peek(), Some(TokenKind::Amp)) {
            self.bump();
            let rhs = self.parse_shift()?;
            let a = lhs
                .as_abs()
                .ok_or_else(|| AsmError::new("bitwise `&` requires constant operands"))?;
            let b = rhs
                .as_abs()
                .ok_or_else(|| AsmError::new("bitwise `&` requires constant operands"))?;
            lhs = ExprValue::Abs(a & b);
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<ExprValue, AsmError> {
        let mut lhs = self.parse_add()?;
        while let Some(op) = self.peek().cloned() {
            if !matches!(op, TokenKind::Shl | TokenKind::Shr) {
                break;
            }
            self.bump();
            let rhs = self.parse_add()?;
            let a = lhs
                .as_abs()
                .ok_or_else(|| AsmError::new("shift requires constant operands"))?;
            let b = rhs
                .as_abs()
                .ok_or_else(|| AsmError::new("shift requires constant operands"))?;
            let sh = u32::try_from(b)
                .map_err(|_| AsmError::new(format!("invalid shift amount {b}")))?;
            if sh >= 128 {
                lhs = ExprValue::Abs(if op == TokenKind::Shr && a < 0 { -1 } else { 0 });
            } else {
                lhs = ExprValue::Abs(match op {
                    TokenKind::Shl => a.wrapping_shl(sh),
                    TokenKind::Shr => a.wrapping_shr(sh),
                    _ => unreachable!(),
                });
            }
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<ExprValue, AsmError> {
        let mut lhs = self.parse_mul()?;
        while let Some(op) = self.peek().cloned() {
            if !matches!(op, TokenKind::Plus | TokenKind::Minus) {
                break;
            }
            self.bump();
            let rhs = self.parse_mul()?;
            lhs = match (op, lhs, rhs) {
                (TokenKind::Plus, ExprValue::Abs(a), ExprValue::Abs(b)) => {
                    ExprValue::Abs(a.wrapping_add(b))
                }
                (TokenKind::Minus, ExprValue::Abs(a), ExprValue::Abs(b)) => {
                    ExprValue::Abs(a.wrapping_sub(b))
                }
                (
                    TokenKind::Plus,
                    ExprValue::Sym {
                        name,
                        addend,
                        modifier,
                    },
                    ExprValue::Abs(b),
                )
                | (
                    TokenKind::Plus,
                    ExprValue::Abs(b),
                    ExprValue::Sym {
                        name,
                        addend,
                        modifier,
                    },
                ) => {
                    let delta = i64::try_from(b)
                        .map_err(|_| AsmError::new("symbol addend out of i64 range"))?;
                    ExprValue::Sym {
                        name,
                        addend: addend.wrapping_add(delta),
                        modifier,
                    }
                }
                (
                    TokenKind::Minus,
                    ExprValue::Sym {
                        name,
                        addend,
                        modifier,
                    },
                    ExprValue::Abs(b),
                ) => {
                    let delta = i64::try_from(b)
                        .map_err(|_| AsmError::new("symbol addend out of i64 range"))?;
                    ExprValue::Sym {
                        name,
                        addend: addend.wrapping_sub(delta),
                        modifier,
                    }
                }
                (
                    TokenKind::Plus,
                    ExprValue::SymDiff { lhs, rhs, addend },
                    ExprValue::Abs(b),
                )
                | (
                    TokenKind::Plus,
                    ExprValue::Abs(b),
                    ExprValue::SymDiff { lhs, rhs, addend },
                ) => {
                    let delta = i64::try_from(b)
                        .map_err(|_| AsmError::new("symbol diff addend out of i64 range"))?;
                    ExprValue::SymDiff {
                        lhs,
                        rhs,
                        addend: addend.wrapping_add(delta),
                    }
                }
                (
                    TokenKind::Minus,
                    ExprValue::SymDiff { lhs, rhs, addend },
                    ExprValue::Abs(b),
                ) => {
                    let delta = i64::try_from(b)
                        .map_err(|_| AsmError::new("symbol diff addend out of i64 range"))?;
                    ExprValue::SymDiff {
                        lhs,
                        rhs,
                        addend: addend.wrapping_sub(delta),
                    }
                }
                (
                    TokenKind::Minus,
                    ExprValue::Sym {
                        name: l,
                        addend: la,
                        modifier: None,
                    },
                    ExprValue::Sym {
                        name: r,
                        addend: ra,
                        modifier: None,
                    },
                ) => {
                    let extra = la.wrapping_sub(ra);
                    if l == r {
                        ExprValue::Abs(i128::from(extra))
                    } else if let (Some((ls, lo)), Some((rs, ro))) =
                        (self.env.resolve_label_pos(&l), self.env.resolve_label_pos(&r))
                        && ls == rs
                    {
                        let diff = (lo as i128) - (ro as i128) + i128::from(extra);
                        ExprValue::Abs(diff)
                    } else {
                        ExprValue::SymDiff {
                            lhs: l,
                            rhs: r,
                            addend: extra,
                        }
                    }
                }
                _ => {
                    return Err(AsmError::new(
                        "unsupported symbolic combination in additive expression",
                    ));
                }
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<ExprValue, AsmError> {
        let mut lhs = self.parse_unary()?;
        while let Some(op) = self.peek().cloned() {
            if !matches!(op, TokenKind::Star | TokenKind::Slash | TokenKind::Percent) {
                break;
            }
            self.bump();
            let rhs = self.parse_unary()?;
            let a = lhs
                .as_abs()
                .ok_or_else(|| AsmError::new("multiplicative op requires constant operands"))?;
            let b = rhs
                .as_abs()
                .ok_or_else(|| AsmError::new("multiplicative op requires constant operands"))?;
            lhs = match op {
                TokenKind::Star => ExprValue::Abs(a.wrapping_mul(b)),
                TokenKind::Slash => {
                    if b == 0 {
                        return Err(AsmError::new("division by zero in assembly expression"));
                    }
                    ExprValue::Abs(a.wrapping_div(b))
                }
                TokenKind::Percent => {
                    if b == 0 {
                        return Err(AsmError::new("modulo by zero in assembly expression"));
                    }
                    ExprValue::Abs(a.wrapping_rem(b))
                }
                _ => unreachable!(),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<ExprValue, AsmError> {
        if self.depth > 64 {
            return Err(AsmError::new("expression nesting depth exceeded"));
        }
        self.depth += 1;
        let res = match self.peek().cloned() {
            Some(TokenKind::Plus) => {
                self.bump();
                self.parse_unary()
            }
            Some(TokenKind::Minus) => {
                self.bump();
                let v = self.parse_unary()?;
                match v {
                    ExprValue::Abs(n) => Ok(ExprValue::Abs(n.wrapping_neg())),
                    _ => Err(AsmError::new("cannot negate symbolic expression")),
                }
            }
            Some(TokenKind::Tilde) => {
                self.bump();
                let v = self.parse_unary()?;
                match v {
                    ExprValue::Abs(n) => Ok(ExprValue::Abs(!n)),
                    _ => Err(AsmError::new("cannot bitwise-invert symbolic expression")),
                }
            }
            Some(TokenKind::Bang) => {
                self.bump();
                let v = self.parse_unary()?;
                match v {
                    ExprValue::Abs(n) => Ok(ExprValue::Abs(if n == 0 { 1 } else { 0 })),
                    _ => Err(AsmError::new("cannot logical-invert symbolic expression")),
                }
            }
            _ => self.parse_primary(),
        };
        self.depth -= 1;
        res
    }

    fn parse_primary(&mut self) -> Result<ExprValue, AsmError> {
        match self.bump().cloned() {
            Some(TokenKind::Int(v)) => {
                let signed = i128::try_from(v).unwrap_or(v as i128);
                Ok(ExprValue::Abs(signed))
            }
            Some(TokenKind::Char(c)) => Ok(ExprValue::Abs(i128::from(c))),
            Some(TokenKind::LParen) => {
                let inner = self.parse_cmp()?;
                match self.bump() {
                    Some(TokenKind::RParen) => Ok(inner),
                    _ => Err(AsmError::new("expected `)` in expression")),
                }
            }
            Some(TokenKind::Colon) => {
                // ARM64 relocation prefix `:lo12:sym`, `:got_lo12:sym`, `:tprel_lo12:sym`, etc.
                let Some(TokenKind::Ident(mod_name)) = self.bump().cloned() else {
                    return Err(AsmError::new("expected relocation modifier after `:`"));
                };
                if !matches!(self.bump(), Some(TokenKind::Colon)) {
                    return Err(AsmError::new(format!(
                        "expected closing `:` after `:{mod_name}`"
                    )));
                }
                let modifier = RelocModifier::from_colon_prefix(&mod_name).ok_or_else(|| {
                    AsmError::unsupported(format!("relocation modifier `:{mod_name}:`"))
                })?;
                let inner = self.parse_primary()?;
                match inner {
                    ExprValue::Sym {
                        name,
                        addend,
                        modifier: None,
                    } => Ok(ExprValue::Sym {
                        name,
                        addend,
                        modifier: Some(modifier),
                    }),
                    _ => Err(AsmError::new(format!(
                        "`:{mod_name}:` modifier requires a symbol operand"
                    ))),
                }
            }
            Some(TokenKind::Ident(name)) => {
                // Check trailing `@MODIFIER` (e.g. `foo@PLT`, `bar@GOTPCREL`, `baz@TPOFF`).
                let modifier = if matches!(self.peek(), Some(TokenKind::At)) {
                    self.bump();
                    let Some(TokenKind::Ident(mod_name)) = self.bump().cloned() else {
                        return Err(AsmError::new("expected modifier name after `@`"));
                    };
                    Some(RelocModifier::from_at_suffix(&mod_name))
                } else {
                    None
                };

                if modifier.is_none()
                    && let Some(equ_val) = self.env.equs.get(&name)
                {
                    return Ok(equ_val.clone());
                }
                Ok(ExprValue::Sym {
                    name,
                    addend: 0,
                    modifier,
                })
            }
            Some(TokenKind::NumericLabelRef { num, forward }) => {
                let dir = if forward { 'f' } else { 'b' };
                Ok(ExprValue::Sym {
                    name: format!("{num}{dir}"),
                    addend: 0,
                    modifier: None,
                })
            }
            Some(other) => Err(AsmError::new(format!(
                "unexpected token `{other:?}` in expression"
            ))),
            None => Err(AsmError::new("unexpected end of expression")),
        }
    }
}
