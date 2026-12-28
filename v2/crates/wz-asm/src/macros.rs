//! GAS macro, repeat, and conditional assembly preprocessor.
//!
//! Expands:
//! - `.macro name [param[=default], ...]` ... `.endm` (positional/named/default params,
//!   `\@` unique invocation counter, `\()` token pasting, `.exitm`, `:req`/`:vararg`)
//! - `.rept count` ... `.endr`
//! - `.irp param, val1, ...` ... `.endr`
//! - `.irpc param, chars` ... `.endr`
//! - `.if`, `.ifeq`, `.ifne`, `.iflt`, `.ifle`, `.ifgt`, `.ifge`, `.ifdef`, `.ifndef`,
//!   `.ifb`, `.ifnb`, `.ifc`, `.ifnc`, `.else`, `.elseif`, `.endif`
//! - `.equ` / `.set` / `sym = expr`
//! - `.altmacro` / `.noaltmacro` (`%expr` expansion and `<...>` arg quoting)

use rustc_hash::FxHashMap;

use crate::AsmError;
use crate::expr::{ExprEnv, ExprValue, eval_expr};
use crate::lexer::{
    CommentStyle, is_valid_symbol_name, split_csv_respecting_quotes, split_semicolons,
    strip_comments,
};

const MAX_EXPANSION_DEPTH: usize = 64;
const MAX_REPEAT_COUNT: usize = 65_536;
const MAX_OUTPUT_LINES: usize = 512_000;

#[derive(Clone, Debug)]
struct MacroParam {
    name: String,
    default: Option<String>,
    required: bool,
    vararg: bool,
}

#[derive(Clone, Debug)]
struct MacroDef {
    params: Vec<MacroParam>,
    body: Vec<String>,
}

#[derive(Clone, Debug)]
struct CondFrame {
    parent_active: bool,
    branch_active: bool,
    taken_any: bool,
    saw_else: bool,
}

/// Output of macro/conditional preprocessing.
#[derive(Clone, Debug)]
pub struct PreprocessedAsm {
    /// Expanded statement lines (with comments stripped and macros/repeats/ifs resolved).
    pub lines: Vec<String>,
    /// Final `.equ` / `.set` / `=` definitions visible after preprocessing.
    pub equ_env: ExprEnv,
}

/// Stateful GAS preprocessor.
#[derive(Clone, Debug, Default)]
pub struct MacroPreprocessor {
    macros: FxHashMap<String, MacroDef>,
    env: ExprEnv,
    macro_counter: u64,
    altmacro: bool,
}

impl MacroPreprocessor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn define_symbol(&mut self, name: impl Into<String>, value: ExprValue) {
        self.env.define_equ(name, value);
    }

    /// Preprocesses one or more GAS source blocks in order, sharing macro and `.equ` state.
    pub fn preprocess_blocks(
        &mut self,
        blocks: &[String],
        comment_style: CommentStyle,
    ) -> Result<PreprocessedAsm, AsmError> {
        let mut out_lines = Vec::new();
        for block in blocks {
            let stripped = strip_comments(block, comment_style)?;
            let raw_lines: Vec<String> = stripped.lines().map(str::to_owned).collect();
            self.expand_lines(&raw_lines, 0, &mut out_lines)?;
        }
        Ok(PreprocessedAsm {
            lines: out_lines,
            equ_env: self.env.clone(),
        })
    }

    /// Convenience helper for preprocessing a single GAS snippet.
    pub fn preprocess(
        &mut self,
        src: &str,
        comment_style: CommentStyle,
    ) -> Result<PreprocessedAsm, AsmError> {
        let stripped = strip_comments(src, comment_style)?;
        let raw_lines: Vec<String> = stripped.lines().map(str::to_owned).collect();
        let mut out_lines = Vec::new();
        self.expand_lines(&raw_lines, 0, &mut out_lines)?;
        Ok(PreprocessedAsm {
            lines: out_lines,
            equ_env: self.env.clone(),
        })
    }

    fn expand_lines(
        &mut self,
        lines: &[String],
        depth: usize,
        out: &mut Vec<String>,
    ) -> Result<bool, AsmError> {
        if depth > MAX_EXPANSION_DEPTH {
            return Err(AsmError::new(
                "macro/repeat expansion exceeded maximum nesting depth",
            ));
        }

        let mut cond_stack: Vec<CondFrame> = Vec::new();
        let mut idx = 0usize;

        while idx < lines.len() {
            if out.len() > MAX_OUTPUT_LINES {
                return Err(AsmError::new("macro expansion exceeded output line limit"));
            }

            let line = lines[idx].trim();
            idx += 1;
            if line.is_empty() {
                continue;
            }

            let active = cond_stack.last().is_none_or(|f| f.branch_active);
            let (head_raw, rest) = split_first_word(line);
            let head = head_raw.to_ascii_lowercase();

            // Conditional directives are ALWAYS tracked even in inactive branches.
            match head.as_str() {
                ".if" | ".ifeq" | ".ifne" | ".iflt" | ".ifle" | ".ifgt" | ".ifge" | ".ifdef"
                | ".ifndef" | ".ifb" | ".ifnb" | ".ifc" | ".ifnc" => {
                    let cond = if active {
                        self.eval_cond(&head, rest)?
                    } else {
                        false
                    };
                    cond_stack.push(CondFrame {
                        parent_active: active,
                        branch_active: active && cond,
                        taken_any: active && cond,
                        saw_else: false,
                    });
                    continue;
                }
                ".elseif" => {
                    let Some(top) = cond_stack.last_mut() else {
                        return Err(AsmError::new("`.elseif` without matching `.if`"));
                    };
                    if top.saw_else {
                        return Err(AsmError::new("`.elseif` after `.else`"));
                    }
                    if top.parent_active && !top.taken_any {
                        let cond = self.eval_cond(".if", rest)?;
                        top.branch_active = cond;
                        top.taken_any = cond;
                    } else {
                        top.branch_active = false;
                    }
                    continue;
                }
                ".else" => {
                    let Some(top) = cond_stack.last_mut() else {
                        return Err(AsmError::new("`.else` without matching `.if`"));
                    };
                    if top.saw_else {
                        return Err(AsmError::new("duplicate `.else` in conditional block"));
                    }
                    top.saw_else = true;
                    top.branch_active = top.parent_active && !top.taken_any;
                    if top.branch_active {
                        top.taken_any = true;
                    }
                    continue;
                }
                ".endif" => {
                    if cond_stack.pop().is_none() {
                        return Err(AsmError::new("`.endif` without matching `.if`"));
                    }
                    continue;
                }
                _ => {}
            }

            if !active {
                continue;
            }

            match head.as_str() {
                ".exitm" => {
                    if depth == 0 {
                        return Err(AsmError::new("`.exitm` outside of `.macro`"));
                    }
                    return Ok(true);
                }
                ".altmacro" => {
                    self.altmacro = true;
                    continue;
                }
                ".noaltmacro" => {
                    self.altmacro = false;
                    continue;
                }
                ".macro" => {
                    let (name, params) = parse_macro_header(rest)?;
                    let (body, next_idx) = collect_block(lines, idx, ".macro", ".endm")?;
                    idx = next_idx;
                    self.macros
                        .insert(name.to_ascii_lowercase(), MacroDef { params, body });
                    continue;
                }
                ".purgem" => {
                    for sym in split_csv_respecting_quotes(rest) {
                        let s = sym.trim().to_ascii_lowercase();
                        if !s.is_empty() {
                            self.macros.remove(&s);
                        }
                    }
                    continue;
                }
                ".rept" => {
                    let val = eval_expr(rest, &self.env)?;
                    let count_raw = val.as_abs().ok_or_else(|| {
                        AsmError::new(format!("`.rept` count must be constant: `{rest}`"))
                    })?;
                    let count = usize::try_from(count_raw).map_err(|_| {
                        AsmError::new(format!("invalid `.rept` count `{count_raw}`"))
                    })?;
                    if count > MAX_REPEAT_COUNT {
                        return Err(AsmError::new(format!(
                            "`.rept` count {count} exceeds cap {MAX_REPEAT_COUNT}"
                        )));
                    }
                    let (body, next_idx) = collect_repeat_block(lines, idx)?;
                    idx = next_idx;
                    for _ in 0..count {
                        let exited = self.expand_lines(&body, depth + 1, out)?;
                        if exited {
                            return Ok(true);
                        }
                    }
                    continue;
                }
                ".irp" => {
                    let parts = split_csv_respecting_quotes(rest);
                    let param = parts
                        .first()
                        .copied()
                        .unwrap_or("")
                        .trim();
                    if !is_valid_symbol_name(param) {
                        return Err(AsmError::new(format!(
                            "invalid `.irp` parameter name `{param}`"
                        )));
                    }
                    let (body, next_idx) = collect_repeat_block(lines, idx)?;
                    idx = next_idx;
                    let values: Vec<&str> = if parts.len() <= 1 {
                        vec![""]
                    } else {
                        parts[1..].iter().map(|s| s.trim()).collect()
                    };
                    for val in values {
                        let substituted: Vec<String> = body
                            .iter()
                            .map(|bline| substitute_single_param(bline, param, val))
                            .collect();
                        let exited = self.expand_lines(&substituted, depth + 1, out)?;
                        if exited {
                            return Ok(true);
                        }
                    }
                    continue;
                }
                ".irpc" => {
                    let Some((param_raw, chars_raw)) = rest.split_once(',') else {
                        return Err(AsmError::new("`.irpc` expects `param, string`"));
                    };
                    let param = param_raw.trim();
                    if !is_valid_symbol_name(param) {
                        return Err(AsmError::new(format!(
                            "invalid `.irpc` parameter name `{param}`"
                        )));
                    }
                    let chars_str = chars_raw.trim();
                    let unquoted = chars_str
                        .strip_prefix('"')
                        .and_then(|s| s.strip_suffix('"'))
                        .unwrap_or(chars_str);
                    let (body, next_idx) = collect_repeat_block(lines, idx)?;
                    idx = next_idx;
                    for ch in unquoted.chars() {
                        let mut buf = [0u8; 4];
                        let val = ch.encode_utf8(&mut buf);
                        let substituted: Vec<String> = body
                            .iter()
                            .map(|bline| substitute_single_param(bline, param, val))
                            .collect();
                        let exited = self.expand_lines(&substituted, depth + 1, out)?;
                        if exited {
                            return Ok(true);
                        }
                    }
                    continue;
                }
                ".equ" | ".set" | ".equiv" => {
                    self.handle_equ_directive(&head, rest, out)?;
                    continue;
                }
                _ => {}
            }

            // Check semicolon-separated statements on the line for `sym = expr` or macro invocation.
            let stmts = split_semicolons(line);
            for raw_stmt in stmts {
                let stmt = raw_stmt.trim();
                if stmt.is_empty() {
                    continue;
                }
                if let Some((lhs, rhs)) = split_assignment(stmt) {
                    if let Ok(val) = eval_expr(rhs, &self.env) {
                        self.env.define_equ(lhs.to_owned(), val.clone());
                        // Also keep symbol-to-symbol alias directives visible to the driver.
                        if matches!(val, ExprValue::Sym { addend: 0, modifier: None, .. }) {
                            out.push(format!(".set {lhs}, {rhs}"));
                        }
                    } else {
                        out.push(stmt.to_owned());
                    }
                    continue;
                }
                // Check if the statement invokes a defined `.macro`.
                let (m_head, m_rest) = split_first_word(stmt);
                let m_key = m_head.to_ascii_lowercase();
                if let Some(mdef) = self.macros.get(&m_key).cloned() {
                    let expanded = self.instantiate_macro(&mdef, m_rest)?;
                    let _ = self.expand_lines(&expanded, depth + 1, out)?;
                    continue;
                }
                out.push(stmt.to_owned());
            }
        }

        if !cond_stack.is_empty() {
            return Err(AsmError::new("unterminated `.if` conditional block"));
        }
        Ok(false)
    }

    fn handle_equ_directive(
        &mut self,
        dir: &str,
        rest: &str,
        out: &mut Vec<String>,
    ) -> Result<(), AsmError> {
        let Some((lhs_raw, rhs_raw)) = rest.split_once(',') else {
            return Err(AsmError::new(format!("`{dir}` requires `symbol, expr`")));
        };
        let lhs = lhs_raw.trim();
        let rhs = rhs_raw.trim();
        if !is_valid_symbol_name(lhs) {
            return Err(AsmError::new(format!("invalid `{dir}` symbol `{lhs}`")));
        }
        if dir == ".equiv" && self.env.is_defined(lhs) {
            return Err(AsmError::new(format!(
                "`.equiv` symbol `{lhs}` is already defined"
            )));
        }
        match eval_expr(rhs, &self.env) {
            Ok(val) => {
                self.env.define_equ(lhs.to_owned(), val.clone());
                if matches!(val, ExprValue::Sym { addend: 0, modifier: None, .. }) {
                    out.push(format!(".set {lhs}, {rhs}"));
                }
            }
            Err(_) => {
                // Expression might depend on later labels (e.g. `.equ sz, . - start`); forward to driver.
                out.push(format!("{dir} {lhs}, {rhs}"));
            }
        }
        Ok(())
    }

    fn eval_cond(&self, dir: &str, rest: &str) -> Result<bool, AsmError> {
        let arg = rest.trim();
        match dir {
            ".if" | ".ifne" => {
                let v = eval_expr(arg, &self.env)?
                    .as_abs()
                    .ok_or_else(|| AsmError::new(format!("`{dir}` requires constant expression `{arg}`")))?;
                Ok(v != 0)
            }
            ".ifeq" => {
                let v = eval_expr(arg, &self.env)?
                    .as_abs()
                    .ok_or_else(|| AsmError::new(format!("`.ifeq` requires constant expression `{arg}`")))?;
                Ok(v == 0)
            }
            ".iflt" => {
                let v = eval_expr(arg, &self.env)?
                    .as_abs()
                    .ok_or_else(|| AsmError::new(format!("`.iflt` requires constant expression `{arg}`")))?;
                Ok(v < 0)
            }
            ".ifle" => {
                let v = eval_expr(arg, &self.env)?
                    .as_abs()
                    .ok_or_else(|| AsmError::new(format!("`.ifle` requires constant expression `{arg}`")))?;
                Ok(v <= 0)
            }
            ".ifgt" => {
                let v = eval_expr(arg, &self.env)?
                    .as_abs()
                    .ok_or_else(|| AsmError::new(format!("`.ifgt` requires constant expression `{arg}`")))?;
                Ok(v > 0)
            }
            ".ifge" => {
                let v = eval_expr(arg, &self.env)?
                    .as_abs()
                    .ok_or_else(|| AsmError::new(format!("`.ifge` requires constant expression `{arg}`")))?;
                Ok(v >= 0)
            }
            ".ifdef" => Ok(self.env.is_defined(arg) || self.macros.contains_key(&arg.to_ascii_lowercase())),
            ".ifndef" => {
                Ok(!self.env.is_defined(arg) && !self.macros.contains_key(&arg.to_ascii_lowercase()))
            }
            ".ifb" => Ok(arg.is_empty()),
            ".ifnb" => Ok(!arg.is_empty()),
            ".ifc" | ".ifnc" => {
                let Some((a, b)) = arg.split_once(',') else {
                    return Err(AsmError::new(format!("`{dir}` requires `str1, str2`")));
                };
                let eq = a.trim() == b.trim();
                Ok(if dir == ".ifc" { eq } else { !eq })
            }
            _ => Err(AsmError::unsupported(format!("conditional `{dir}`"))),
        }
    }

    fn instantiate_macro(&mut self, def: &MacroDef, raw_args: &str) -> Result<Vec<String>, AsmError> {
        let raw_list = split_macro_args(raw_args, self.altmacro);
        let mut bound: FxHashMap<String, String> = FxHashMap::default();
        let mut pos_idx = 0usize;

        for (i, raw_arg) in raw_list.iter().enumerate() {
            let trimmed = raw_arg.trim();
            // Check named argument `param=value` if param matches a formal parameter.
            if let Some((k, v)) = trimmed.split_once('=') {
                let key = k.trim();
                if def.params.iter().any(|p| p.name.eq_ignore_ascii_case(key)) {
                    let val = self.eval_altmacro_arg(v.trim())?;
                    bound.insert(key.to_ascii_lowercase(), val);
                    continue;
                }
            }
            if pos_idx < def.params.len() {
                let param = &def.params[pos_idx];
                if param.vararg {
                    let joined = raw_list[i..]
                        .iter()
                        .map(|s| s.trim())
                        .collect::<Vec<_>>()
                        .join(", ");
                    bound.insert(param.name.to_ascii_lowercase(), joined);
                    break;
                }
                let val = self.eval_altmacro_arg(trimmed)?;
                bound.insert(param.name.to_ascii_lowercase(), val);
                pos_idx += 1;
            }
        }

        // Fill defaults and validate required params.
        for param in &def.params {
            let key = param.name.to_ascii_lowercase();
            if let std::collections::hash_map::Entry::Vacant(e) = bound.entry(key) {
                if let Some(ref def_val) = param.default {
                    e.insert(def_val.clone());
                } else if param.required {
                    return Err(AsmError::new(format!(
                        "missing required macro argument `{}`",
                        param.name
                    )));
                } else {
                    e.insert(String::new());
                }
            }
        }

        let invocation_id = self.macro_counter;
        self.macro_counter += 1;
        let counter_str = invocation_id.to_string();

        // Collect `LOCAL` declarations in altmacro mode.
        let mut local_map: FxHashMap<String, String> = FxHashMap::default();
        let mut expanded = Vec::with_capacity(def.body.len());

        for bline in &def.body {
            if self.altmacro {
                let (h, r) = split_first_word(bline.trim());
                if h.eq_ignore_ascii_case("local") {
                    for sym in split_csv_respecting_quotes(r) {
                        let s = sym.trim();
                        if !s.is_empty() {
                            local_map.insert(s.to_owned(), format!(".L__wz_loc_{s}_{invocation_id}"));
                        }
                    }
                    continue;
                }
            }
            let mut substituted = substitute_macro_line(bline, &bound, &counter_str);
            if !local_map.is_empty() {
                for (orig, unique) in &local_map {
                    substituted = replace_whole_word(&substituted, orig, unique);
                }
            }
            expanded.push(substituted);
        }

        Ok(expanded)
    }

    fn eval_altmacro_arg(&self, arg: &str) -> Result<String, AsmError> {
        if self.altmacro {
            if let Some(inner) = arg.strip_prefix('<').and_then(|s| s.strip_suffix('>')) {
                return Ok(inner.to_owned());
            }
            if let Some(expr_s) = arg.strip_prefix('%') {
                let v = eval_expr(expr_s, &self.env)?;
                if let Some(n) = v.as_abs() {
                    return Ok(n.to_string());
                }
            }
        }
        Ok(arg.to_owned())
    }
}

fn split_first_word(s: &str) -> (&str, &str) {
    let s = s.trim();
    match s.find(|c: char| c.is_ascii_whitespace()) {
        Some(pos) => (&s[..pos], s[pos..].trim()),
        None => (s, ""),
    }
}

/// Checks if `stmt` is a GAS symbol assignment `ident = expr` (not `==`).
fn split_assignment(stmt: &str) -> Option<(&str, &str)> {
    let bytes = stmt.as_bytes();
    let mut i = 0usize;
    let mut in_quotes = false;
    while i < bytes.len() {
        if bytes[i] == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            in_quotes = !in_quotes;
        } else if !in_quotes && bytes[i] == b'=' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                return None;
            }
            if i > 0 && matches!(bytes[i - 1], b'!' | b'<' | b'>') {
                return None;
            }
            let lhs = stmt[..i].trim();
            let rhs = stmt[i + 1..].trim();
            if is_valid_symbol_name(lhs)
                && !lhs.starts_with('.')
                && !lhs.bytes().all(|b| b.is_ascii_digit())
                && !rhs.is_empty()
            {
                return Some((lhs, rhs));
            }
            return None;
        }
        i += 1;
    }
    None
}

fn parse_macro_header(rest: &str) -> Result<(String, Vec<MacroParam>), AsmError> {
    let (name, param_str) = split_first_word(rest);
    if !is_valid_symbol_name(name) {
        return Err(AsmError::new(format!("invalid `.macro` name `{name}`")));
    }
    let mut params = Vec::new();
    let trimmed = param_str.trim();
    if trimmed.is_empty() {
        return Ok((name.to_owned(), params));
    }

    // GAS allows macro parameters separated by commas OR whitespace.
    let raw_parts: Vec<&str> = if trimmed.contains(',') {
        split_csv_respecting_quotes(trimmed)
    } else {
        trimmed.split_whitespace().collect()
    };

    for raw in raw_parts {
        let p = raw.trim();
        if p.is_empty() {
            continue;
        }
        let (name_qual, default) = match p.split_once('=') {
            Some((l, r)) => (l.trim(), Some(r.trim().to_owned())),
            None => (p, None),
        };
        let (pname, required, vararg) = match name_qual.split_once(':') {
            Some((n, qual)) => {
                let q = qual.trim().to_ascii_lowercase();
                (n.trim(), q == "req", q == "vararg")
            }
            None => (name_qual, false, false),
        };
        if !is_valid_symbol_name(pname) {
            return Err(AsmError::new(format!(
                "invalid `.macro` parameter `{pname}`"
            )));
        }
        params.push(MacroParam {
            name: pname.to_owned(),
            default,
            required,
            vararg,
        });
    }
    Ok((name.to_owned(), params))
}

fn collect_block(
    lines: &[String],
    mut idx: usize,
    open_dir: &str,
    close_dir: &str,
) -> Result<(Vec<String>, usize), AsmError> {
    let mut body = Vec::new();
    let mut nest = 1usize;
    while idx < lines.len() {
        let line = &lines[idx];
        idx += 1;
        let (head, _) = split_first_word(line.trim());
        let hl = head.to_ascii_lowercase();
        if hl == open_dir {
            nest += 1;
        } else if hl == close_dir {
            nest -= 1;
            if nest == 0 {
                return Ok((body, idx));
            }
        }
        body.push(line.clone());
    }
    Err(AsmError::new(format!(
        "unterminated `{open_dir}` (missing `{close_dir}`)"
    )))
}

fn collect_repeat_block(
    lines: &[String],
    mut idx: usize,
) -> Result<(Vec<String>, usize), AsmError> {
    let mut body = Vec::new();
    let mut nest = 1usize;
    while idx < lines.len() {
        let line = &lines[idx];
        idx += 1;
        let (head, _) = split_first_word(line.trim());
        let hl = head.to_ascii_lowercase();
        if matches!(hl.as_str(), ".rept" | ".irp" | ".irpc") {
            nest += 1;
        } else if hl == ".endr" {
            nest -= 1;
            if nest == 0 {
                return Ok((body, idx));
            }
        }
        body.push(line.clone());
    }
    Err(AsmError::new("unterminated repeat block (missing `.endr`)"))
}

fn split_macro_args(raw: &str, altmacro: bool) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let bytes = trimmed.as_bytes();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut in_quotes = false;
    let mut angle_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let has_comma = {
        let mut found = false;
        let mut q = false;
        let mut j = 0;
        while j < bytes.len() {
            if bytes[j] == b'"' && (j == 0 || bytes[j - 1] != b'\\') {
                q = !q;
            } else if !q && bytes[j] == b',' {
                found = true;
                break;
            }
            j += 1;
        }
        found
    };

    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_quotes = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_quotes = true,
            b'<' if altmacro => angle_depth += 1,
            b'>' if altmacro && angle_depth > 0 => angle_depth -= 1,
            b'(' => paren_depth += 1,
            b')' => paren_depth = paren_depth.saturating_sub(1),
            b'[' => bracket_depth += 1,
            b']' => bracket_depth = bracket_depth.saturating_sub(1),
            b',' if angle_depth == 0 && paren_depth == 0 && bracket_depth == 0 => {
                out.push(trimmed[start..i].trim().to_owned());
                start = i + 1;
            }
            b' ' | b'\t'
                if !has_comma && angle_depth == 0 && paren_depth == 0 && bracket_depth == 0 =>
            {
                let part = trimmed[start..i].trim();
                if !part.is_empty() {
                    out.push(part.to_owned());
                }
                while i + 1 < bytes.len() && matches!(bytes[i + 1], b' ' | b'\t') {
                    i += 1;
                }
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    let tail = trimmed[start..].trim();
    if !tail.is_empty() || has_comma {
        out.push(tail.to_owned());
    }
    out
}

fn substitute_single_param(line: &str, param: &str, value: &str) -> String {
    let mut map = FxHashMap::default();
    map.insert(param.to_ascii_lowercase(), value.to_owned());
    substitute_macro_line(line, &map, "")
}

fn substitute_macro_line(
    line: &str,
    params: &FxHashMap<String, String>,
    counter_str: &str,
) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            if bytes[i + 1] == b'@' && !counter_str.is_empty() {
                out.push_str(counter_str);
                i += 2;
                continue;
            }
            if bytes[i + 1] == b'(' && i + 2 < bytes.len() && bytes[i + 2] == b')' {
                // Token pasting `\()` — strip separator completely.
                i += 3;
                continue;
            }
            if bytes[i + 1].is_ascii_alphabetic() || bytes[i + 1] == b'_' {
                let start = i + 1;
                let mut end = start;
                while end < bytes.len()
                    && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_')
                {
                    end += 1;
                }
                let name = &line[start..end];
                if let Some(val) = params.get(&name.to_ascii_lowercase()) {
                    out.push_str(val);
                    i = end;
                    continue;
                }
            }
        }
        let ch = line[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn replace_whole_word(line: &str, word: &str, replacement: &str) -> String {
    let bytes = line.as_bytes();
    let wbytes = word.as_bytes();
    if wbytes.is_empty() || bytes.len() < wbytes.len() {
        return line.to_owned();
    }
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if i + wbytes.len() <= bytes.len() && &bytes[i..i + wbytes.len()] == wbytes {
            let prev_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let next_ok = i + wbytes.len() == bytes.len()
                || !(bytes[i + wbytes.len()].is_ascii_alphanumeric()
                    || bytes[i + wbytes.len()] == b'_');
            if prev_ok && next_ok {
                out.push_str(replacement);
                i += wbytes.len();
                continue;
            }
        }
        let ch = line[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}
