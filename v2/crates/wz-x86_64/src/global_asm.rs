//! Clean-room x86-64 module-level `global_asm!` parser and assembler.
//!
//! Supports Intel (`noprefix` default, plus `prefix`) and AT&T (`prefix` and `noprefix`)
//! syntax with dynamic `.intel_syntax` / `.att_syntax` switching across ELF, PE/COFF,
//! and Mach-O targets. Unknown directives and instructions fail closed with
//! [`CodegenError::unsupported`] so bytes are never silently dropped.

mod data;
mod instruction;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::Module;
use wz_obj::{
    Linkage as ObjLinkage, Relocation, SectionKind as ObjSectionKind, Visibility as ObjVisibility,
};
use wz_target::ObjectFormat;

use crate::CodegenError;
use crate::enc::{Assembler, LabelId, SymRef};

use self::data::{
    DataAssembleCtx, DataExpr, DataItem, MAX_INIT_ZERO_FILL, RawData, SectionState,
    assemble_raw_data_item, eval_const_expr, is_local_label_name, is_valid_symbol_name,
    linker_name_for_ir, parse_asm_string_literal, parse_data_expr, parse_section_spec,
    parse_u32_expr, split_csv_respecting_quotes, split_semicolons, strip_asm_comments,
    unquote_token,
};
use self::instruction::{
    EmitInstCtx, FuncStmt, emit_parsed_inst, is_unconditional_terminator, parse_inst_stmt,
    stmt_branch_target_symbol, stmt_emits_code,
};

/// One assembled executable function emitted by module-level `global_asm!`.
#[derive(Clone, Debug)]
pub struct GlobalAsmFunction {
    pub sym: SymRef,
    pub name: String,
    pub linkage: ObjLinkage,
    pub visibility: ObjVisibility,
    pub section_override: Option<String>,
    pub bytes: Vec<u8>,
    pub align: u32,
    pub relocs: Vec<Relocation>,
}

/// One assembled static data object (or empty section anchor) emitted by `global_asm!`.
#[derive(Clone, Debug)]
pub struct GlobalAsmData {
    pub sym: SymRef,
    pub name: String,
    pub linkage: ObjLinkage,
    pub visibility: ObjVisibility,
    pub section: ObjSectionKind,
    pub section_override: Option<String>,
    pub bytes: Vec<u8>,
    pub zero_fill_len: u64,
    pub align: u32,
    pub relocs: Vec<Relocation>,
    pub retained: bool,
}

/// An external symbol referenced by `global_asm!` that was not declared in IR.
#[derive(Clone, Debug)]
pub struct GlobalAsmExtern {
    pub sym: SymRef,
    pub name: String,
    pub weak_import: bool,
}

/// Output produced by [`assemble_global_asm`].
#[derive(Clone, Debug, Default)]
pub struct GlobalAsmOutput {
    pub functions: Vec<GlobalAsmFunction>,
    pub data: Vec<GlobalAsmData>,
    pub externs: Vec<GlobalAsmExtern>,
    pub weak_extern_syms: Vec<SymRef>,
}

/// Active x86-64 assembly syntax dialect.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum SyntaxMode {
    /// `.intel_syntax noprefix` (default, matching `wz-mir`).
    IntelNoPrefix,
    /// Bare `.intel_syntax` (accepts Intel operands with or without `%` register prefix).
    IntelFlexible,
    /// `.intel_syntax prefix` (Intel operand order, `%` required on registers).
    IntelPrefix,
    /// `.att_syntax` / `.att_syntax prefix` (AT&T operand order, `%` required on registers).
    AttPrefix,
    /// `.att_syntax noprefix` (AT&T operand order, `%` optional on registers).
    AttNoPrefix,
}

impl SyntaxMode {
    #[inline]
    pub(super) fn is_att(self) -> bool {
        matches!(self, Self::AttPrefix | Self::AttNoPrefix)
    }

    #[inline]
    pub(super) fn allow_reg_prefix(self) -> bool {
        !matches!(self, Self::IntelNoPrefix)
    }

    #[inline]
    pub(super) fn require_reg_prefix(self) -> bool {
        matches!(self, Self::IntelPrefix | Self::AttPrefix)
    }
}

/// A branch/call/RIP target: numeric local label (`1f`/`1b`) or named symbol/label.
#[derive(Clone, Debug)]
pub(super) enum BranchTarget {
    Numeric { num: u32, forward: bool },
    Symbol(String),
}

struct RawFunc {
    name: String,
    section_override: Option<String>,
    align: u32,
    stmts: Vec<FuncStmt>,
    branch_targets: FxHashSet<String>,
}

impl RawFunc {
    fn new(name: String, section_override: Option<String>, align: u32) -> Self {
        Self {
            name,
            section_override,
            align: align.max(1),
            stmts: Vec::new(),
            branch_targets: FxHashSet::default(),
        }
    }

    fn has_code(&self) -> bool {
        self.stmts.iter().any(stmt_emits_code)
    }

    fn ended_unconditionally(&self) -> bool {
        self.stmts
            .iter()
            .rev()
            .find(|s| stmt_emits_code(s))
            .is_some_and(is_unconditional_terminator)
    }
}

/// Parses a single statement prefix `label:` (numeric or named), returning `(label, rest)`.
/// Does NOT treat segment prefixes (`fs:`, `gs:`, `%fs:`, `%gs:`, etc.) as labels.
fn peel_label(stmt: &str) -> Option<(&str, &str)> {
    let s = stmt.trim_start();
    if s.is_empty() {
        return None;
    }
    let bytes = s.as_bytes();
    let mut in_quotes = false;
    let mut i = 0usize;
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
        if b == b'"' {
            in_quotes = true;
            i += 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            return None;
        }
        if b == b':' {
            let raw_lbl = &s[..i];
            let lbl = unquote_token(raw_lbl);
            if lbl.is_empty() {
                return None;
            }
            let lower = lbl.to_ascii_lowercase();
            let seg_stem = lower.strip_prefix('%').unwrap_or(lower.as_str());
            if matches!(seg_stem, "cs" | "ds" | "es" | "fs" | "gs" | "ss") {
                return None;
            }
            let valid = lbl.bytes().all(|c| c.is_ascii_digit()) || is_valid_symbol_name(lbl);
            if valid {
                return Some((lbl, s[i + 1..].trim_start()));
            }
            return None;
        }
        i += 1;
    }
    None
}

fn split_directive(stmt: &str) -> (&str, &str) {
    let split = stmt.find(char::is_whitespace).unwrap_or(stmt.len());
    (&stmt[..split], stmt[split..].trim())
}

/// Pre-scans all `global_asm!` blocks to collect symbol names known to be function entries
/// or exported symbols (`.globl`, `.weak`, `.hidden`, `.protected`, `.type @function`,
/// `.seh_proc`, COFF `.def ... .type 32`, and direct `call` targets).
fn prescan_known_func_syms(blocks: &[String], obj_fmt: ObjectFormat) -> FxHashSet<String> {
    let mut known = FxHashSet::default();
    let mut coff_def: Option<String> = None;

    for block in blocks {
        let Ok(clean) = strip_asm_comments(block) else {
            continue;
        };
        for line in clean.lines() {
            for raw_stmt in split_semicolons(line) {
                let mut stmt = raw_stmt.trim();
                while let Some((_, rest)) = peel_label(stmt) {
                    stmt = rest;
                }
                if stmt.is_empty() {
                    continue;
                }
                if stmt.starts_with('.') {
                    let (dir, arg) = split_directive(stmt);
                    match dir.to_ascii_lowercase().as_str() {
                        ".globl" | ".global" | ".weak" | ".weak_definition" | ".hidden"
                        | ".private_extern" | ".protected" => {
                            for p in split_csv_respecting_quotes(arg) {
                                let name = unquote_token(p);
                                if is_valid_symbol_name(name) {
                                    known.insert(name.to_owned());
                                }
                            }
                        }
                        ".seh_proc" => {
                            let name = unquote_token(arg);
                            if is_valid_symbol_name(name) {
                                known.insert(name.to_owned());
                            }
                        }
                        ".def" => {
                            let name = unquote_token(arg);
                            if is_valid_symbol_name(name) {
                                coff_def = Some(name.to_owned());
                            }
                        }
                        ".endef" => {
                            coff_def = None;
                        }
                        ".type" => {
                            let parts = split_csv_respecting_quotes(arg);
                            if parts.len() == 1 {
                                if let Some(ref sym) = coff_def
                                    && arg.trim() == "32"
                                {
                                    known.insert(sym.clone());
                                }
                            } else if parts.len() >= 2 {
                                let ty = parts[1].trim().to_ascii_lowercase();
                                if matches!(ty.as_str(), "@function" | "%function" | "function") {
                                    let name = unquote_token(parts[0]);
                                    if is_valid_symbol_name(name) {
                                        known.insert(name.to_owned());
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                } else {
                    let (mnem, arg) = split_directive(stmt);
                    if matches!(mnem.to_ascii_lowercase().as_str(), "call" | "callq") {
                        let target = arg.split('@').next().unwrap_or("").trim();
                        let name = unquote_token(target);
                        if is_valid_symbol_name(name) && !is_local_label_name(name, obj_fmt) {
                            known.insert(name.to_owned());
                        }
                    }
                }
            }
        }
    }
    known
}

fn parse_align_bytes(
    tok: &str,
    consts: &FxHashMap<String, i128>,
    stmt: &str,
) -> Result<u32, CodegenError> {
    let val = parse_u32_expr(tok, consts)
        .ok_or_else(|| CodegenError::unsupported(&format!("global_asm alignment in `{stmt}`")))?;
    if val == 0 {
        return Ok(1);
    }
    if !val.is_power_of_two() || val > 4096 {
        return Err(CodegenError::unsupported(&format!(
            "global_asm alignment `{val}` in `{stmt}`"
        )));
    }
    Ok(val)
}

fn parse_align_p2(
    tok: &str,
    consts: &FxHashMap<String, i128>,
    stmt: &str,
) -> Result<u32, CodegenError> {
    let shift = parse_u32_expr(tok, consts)
        .ok_or_else(|| CodegenError::unsupported(&format!("global_asm alignment in `{stmt}`")))?;
    if shift > 12 {
        return Err(CodegenError::unsupported(&format!(
            "global_asm power-of-2 alignment `{shift}` in `{stmt}`"
        )));
    }
    Ok(1u32 << shift)
}

fn parse_align_args(
    arg: &str,
    is_p2: bool,
    consts: &FxHashMap<String, i128>,
    stmt: &str,
) -> Result<(u32, Option<u8>, Option<u32>), CodegenError> {
    let parts = split_csv_respecting_quotes(arg);
    if parts.is_empty() || parts.len() > 3 {
        return Err(CodegenError::unsupported(&format!(
            "global_asm alignment directive `{stmt}`"
        )));
    }
    let align = if is_p2 {
        parse_align_p2(parts[0], consts, stmt)?
    } else {
        parse_align_bytes(parts[0], consts, stmt)?
    };
    let fill = if let Some(&f) = parts.get(1)
        && !f.trim().is_empty()
    {
        let v = eval_const_expr(f.trim(), consts)
            .ok_or_else(|| CodegenError::unsupported(&format!("global_asm align fill `{stmt}`")))?;
        if !(i128::from(i8::MIN)..=i128::from(u8::MAX)).contains(&v) {
            return Err(CodegenError::unsupported(&format!(
                "global_asm align fill out of byte range `{stmt}`"
            )));
        }
        Some(v as u8)
    } else {
        None
    };
    let max_skip = if let Some(&m) = parts.get(2)
        && !m.trim().is_empty()
    {
        Some(
            parse_u32_expr(m, consts).ok_or_else(|| {
                CodegenError::unsupported(&format!("global_asm align max_skip `{stmt}`"))
            })?,
        )
    } else {
        None
    };
    Ok((align, fill, max_skip))
}

fn is_supported_cfi_directive(dir: &str) -> bool {
    matches!(
        dir,
        ".cfi_startproc"
            | ".cfi_endproc"
            | ".cfi_def_cfa"
            | ".cfi_def_cfa_offset"
            | ".cfi_def_cfa_register"
            | ".cfi_offset"
            | ".cfi_restore"
            | ".cfi_rel_offset"
            | ".cfi_adjust_cfa_offset"
            | ".cfi_remember_state"
            | ".cfi_restore_state"
            | ".cfi_undefined"
            | ".cfi_same_value"
            | ".cfi_escape"
            | ".cfi_personality"
            | ".cfi_lsda"
            | ".cfi_signal_frame"
            | ".cfi_register"
            | ".cfi_return_column"
            | ".cfi_sections"
            | ".cfi_val_offset"
            | ".cfi_window_save"
            | ".cfi_negate_ra_state"
    )
}

fn is_supported_seh_directive(dir: &str) -> bool {
    matches!(
        dir,
        ".seh_proc"
            | ".seh_endproc"
            | ".seh_pushreg"
            | ".seh_stackalloc"
            | ".seh_endprologue"
            | ".seh_setframe"
            | ".seh_savereg"
            | ".seh_savexmm"
            | ".seh_pushframe"
            | ".seh_handler"
            | ".seh_handlerdata"
            | ".seh_nop"
            | ".seh_code"
    )
}

fn add_symbol_list(
    arg: &str,
    stmt: &str,
    mut on_sym: impl FnMut(String),
) -> Result<(), CodegenError> {
    let parts = split_csv_respecting_quotes(arg);
    if parts.is_empty() {
        return Err(CodegenError::unsupported(&format!(
            "global_asm empty symbol directive `{stmt}`"
        )));
    }
    for p in parts {
        let name = unquote_token(p);
        if !is_valid_symbol_name(name) {
            return Err(CodegenError::unsupported(&format!(
                "global_asm invalid symbol `{name}` in `{stmt}`"
            )));
        }
        on_sym(name.to_owned());
    }
    Ok(())
}

fn ensure_data_chunk<'a>(
    current_data: &'a mut Option<RawData>,
    current_section: &SectionState,
    pending_align: &mut Option<u32>,
    section_had_items: &mut bool,
    stmt: &str,
) -> Result<&'a mut RawData, CodegenError> {
    let SectionState::Data {
        kind,
        override_spec,
        retained,
        ..
    } = current_section
    else {
        return Err(CodegenError::unsupported(&format!(
            "global_asm data directive outside data section `{stmt}`"
        )));
    };
    *section_had_items = true;
    Ok(current_data.get_or_insert_with(|| RawData {
        name: None,
        section: kind.clone(),
        section_override: override_spec.clone(),
        align: pending_align
            .take()
            .unwrap_or_else(|| current_section.default_align()),
        retained: *retained,
        allow_empty: false,
        is_common: false,
        force_local: false,
        items: Vec::new(),
    }))
}

fn push_int_bytes(
    width: usize,
    val: i128,
    stmt: &str,
    out: &mut Vec<u8>,
) -> Result<(), CodegenError> {
    match width {
        1 => {
            if !(i128::from(i8::MIN)..=i128::from(u8::MAX)).contains(&val) {
                return Err(CodegenError::unsupported(&format!(
                    "global_asm `.byte` overflow in `{stmt}`"
                )));
            }
            out.push(val as u8);
        }
        2 => {
            if !(i128::from(i16::MIN)..=i128::from(u16::MAX)).contains(&val) {
                return Err(CodegenError::unsupported(&format!(
                    "global_asm 16-bit integer overflow in `{stmt}`"
                )));
            }
            out.extend_from_slice(&(val as u16).to_le_bytes());
        }
        4 => {
            if !(i128::from(i32::MIN)..=i128::from(u32::MAX)).contains(&val) {
                return Err(CodegenError::unsupported(&format!(
                    "global_asm 32-bit integer overflow in `{stmt}`"
                )));
            }
            out.extend_from_slice(&(val as u32).to_le_bytes());
        }
        8 => {
            if !(i128::from(i64::MIN)..=i128::from(u64::MAX)).contains(&val) {
                return Err(CodegenError::unsupported(&format!(
                    "global_asm 64-bit integer overflow in `{stmt}`"
                )));
            }
            out.extend_from_slice(&(val as u64).to_le_bytes());
        }
        _ => unreachable!(),
    }
    Ok(())
}

/// Assembles all module-level `global_asm!` blocks in `module` for x86-64.
pub fn assemble_global_asm(
    module: &Module,
    func_syms: &[SymRef],
    data_syms: &[SymRef],
    next_sym: &mut u32,
) -> Result<GlobalAsmOutput, CodegenError> {
    if module.global_asm.is_empty() {
        return Ok(GlobalAsmOutput::default());
    }

    let obj_fmt = module.target.object_format();
    let known_func_syms = prescan_known_func_syms(&module.global_asm, obj_fmt);

    let mut globals: FxHashSet<String> = FxHashSet::default();
    let mut locals: FxHashSet<String> = FxHashSet::default();
    let mut weaks: FxHashSet<String> = FxHashSet::default();
    let mut weak_order: Vec<String> = Vec::new();
    let mut hiddens: FxHashSet<String> = FxHashSet::default();
    let mut protecteds: FxHashSet<String> = FxHashSet::default();
    let mut retained_syms: FxHashSet<String> = FxHashSet::default();
    let mut consts: FxHashMap<String, i128> = FxHashMap::default();

    let mut raw_funcs: Vec<RawFunc> = Vec::new();
    let mut raw_data: Vec<RawData> = Vec::new();
    let mut current_func: Option<RawFunc> = None;
    let mut current_data: Option<RawData> = None;
    let mut current_section = SectionState::Text {
        override_spec: None,
    };
    let mut prev_section = SectionState::Text {
        override_spec: None,
    };
    let mut section_stack: Vec<(SectionState, SectionState)> = Vec::new();
    let mut section_had_items = false;
    let mut pending_align: Option<u32> = None;
    let mut pending_lock = false;
    let mut syntax = SyntaxMode::IntelNoPrefix;
    let mut coff_def_sym: Option<String> = None;

    let flush_current = |current_func: &mut Option<RawFunc>,
                         current_data: &mut Option<RawData>,
                         raw_funcs: &mut Vec<RawFunc>,
                         raw_data: &mut Vec<RawData>| {
        if let Some(f) = current_func.take() {
            raw_funcs.push(f);
        }
        if let Some(d) = current_data.take() {
            raw_data.push(d);
        }
    };

    let leave_section = |current_section: &SectionState,
                         section_had_items: bool,
                         current_func: &mut Option<RawFunc>,
                         current_data: &mut Option<RawData>,
                         raw_funcs: &mut Vec<RawFunc>,
                         raw_data: &mut Vec<RawData>| {
        flush_current(current_func, current_data, raw_funcs, raw_data);
        if !section_had_items
            && let SectionState::Data {
                kind,
                override_spec,
                retained,
                emit_empty_anchor: true,
            } = current_section
        {
            raw_data.push(RawData {
                name: None,
                section: kind.clone(),
                section_override: override_spec.clone(),
                align: 1,
                retained: *retained,
                allow_empty: true,
                is_common: false,
                force_local: false,
                items: Vec::new(),
            });
        }
    };

    for block in &module.global_asm {
        let stripped = strip_asm_comments(block)?;
        for line in stripped.lines() {
            for raw_stmt in split_semicolons(line) {
                let mut stmt = raw_stmt.trim();
                if stmt.is_empty() {
                    continue;
                }

                // Peel zero or more leading `label:` definitions on this statement.
                while let Some((lbl, rest)) = peel_label(stmt) {
                    if pending_lock {
                        return Err(CodegenError::unsupported(
                            "global_asm dangling `lock` prefix before label",
                        ));
                    }
                    if lbl.bytes().all(|b| b.is_ascii_digit()) {
                        let num: u32 = lbl.parse().map_err(|_| {
                            CodegenError::unsupported(&format!(
                                "global_asm numeric label `{lbl}` overflow"
                            ))
                        })?;
                        if !current_section.is_text() {
                            return Err(CodegenError::unsupported(&format!(
                                "global_asm numeric label `{lbl}:` outside executable section"
                            )));
                        }
                        let cur = current_func.as_mut().ok_or_else(|| {
                            CodegenError::unsupported(&format!(
                                "global_asm numeric label `{lbl}:` before function label"
                            ))
                        })?;
                        cur.stmts.push(FuncStmt::NumericLabel(num));
                    } else if let SectionState::Text { ref override_spec } = current_section {
                        section_had_items = true;
                        let is_local = is_local_label_name(lbl, obj_fmt);
                        let start_new_func = match current_func.as_ref() {
                            None => true,
                            Some(_) if is_local => false,
                            Some(_) if known_func_syms.contains(lbl) => true,
                            Some(cur) => {
                                cur.ended_unconditionally() && !cur.branch_targets.contains(lbl)
                            }
                        };
                        if start_new_func {
                            if let Some(prev) = current_func.take() {
                                raw_funcs.push(prev);
                            }
                            let align = pending_align
                                .take()
                                .unwrap_or_else(|| current_section.default_align());
                            current_func = Some(RawFunc::new(
                                lbl.to_owned(),
                                override_spec.clone(),
                                align,
                            ));
                        } else if let Some(cur) = current_func.as_mut() {
                            cur.stmts.push(FuncStmt::LocalLabel(lbl.to_owned()));
                        }
                    } else if let SectionState::Data {
                        ref kind,
                        ref override_spec,
                        retained,
                        ..
                    } = current_section
                    {
                        section_had_items = true;
                        if let Some(prev) = current_data.take() {
                            raw_data.push(prev);
                        }
                        let align = pending_align
                            .take()
                            .unwrap_or_else(|| current_section.default_align());
                        current_data = Some(RawData {
                            name: Some(lbl.to_owned()),
                            section: kind.clone(),
                            section_override: override_spec.clone(),
                            align,
                            retained,
                            allow_empty: false,
                            is_common: false,
                            force_local: false,
                            items: Vec::new(),
                        });
                    } else {
                        return Err(CodegenError::unsupported(&format!(
                            "global_asm label `{lbl}:` inside ignored section"
                        )));
                    }
                    stmt = rest;
                }

                if stmt.is_empty() {
                    continue;
                }

                // Standalone `lock` statement (e.g. `lock; cmpxchg ...`).
                if stmt.eq_ignore_ascii_case("lock") {
                    if !current_section.is_text() {
                        return Err(CodegenError::unsupported(
                            "global_asm `lock` outside executable section",
                        ));
                    }
                    pending_lock = true;
                    continue;
                }

                // Symbol assignment shorthand `NAME = EXPR`.
                if !stmt.starts_with('.')
                    && let Some((lhs, rhs)) = stmt.split_once('=')
                {
                    let lhs_t = lhs.trim();
                    if !lhs_t.contains(char::is_whitespace) && is_valid_symbol_name(lhs_t) {
                        let val = eval_const_expr(rhs.trim(), &consts).ok_or_else(|| {
                            CodegenError::unsupported(&format!("global_asm assignment `{stmt}`"))
                        })?;
                        consts.insert(lhs_t.to_owned(), val);
                        continue;
                    }
                }

                // Directives (`.`-prefixed).
                if stmt.starts_with('.') {
                    if pending_lock {
                        return Err(CodegenError::unsupported(&format!(
                            "global_asm dangling `lock` before directive `{stmt}`"
                        )));
                    }
                    let (raw_dir, arg) = split_directive(stmt);
                    let dir = raw_dir.to_ascii_lowercase();

                    match dir.as_str() {
                        // Syntax mode switching.
                        ".intel_syntax" => {
                            syntax = match arg.to_ascii_lowercase().as_str() {
                                "noprefix" => SyntaxMode::IntelNoPrefix,
                                "prefix" => SyntaxMode::IntelPrefix,
                                "" => SyntaxMode::IntelFlexible,
                                _ => {
                                    return Err(CodegenError::unsupported(&format!(
                                        "global_asm syntax directive `{stmt}`"
                                    )));
                                }
                            };
                        }
                        ".att_syntax" => {
                            syntax = match arg.to_ascii_lowercase().as_str() {
                                "" | "prefix" => SyntaxMode::AttPrefix,
                                "noprefix" => SyntaxMode::AttNoPrefix,
                                _ => {
                                    return Err(CodegenError::unsupported(&format!(
                                        "global_asm syntax directive `{stmt}`"
                                    )));
                                }
                            };
                        }

                        // Linkage & visibility.
                        ".globl" | ".global" => {
                            add_symbol_list(arg, stmt, |s| {
                                globals.insert(s);
                            })?;
                        }
                        ".local" => {
                            add_symbol_list(arg, stmt, |s| {
                                locals.insert(s);
                            })?;
                        }
                        ".weak" | ".weak_definition" | ".weak_reference" => {
                            add_symbol_list(arg, stmt, |s| {
                                if weaks.insert(s.clone()) {
                                    weak_order.push(s);
                                }
                            })?;
                        }
                        ".hidden" => {
                            add_symbol_list(arg, stmt, |s| {
                                hiddens.insert(s);
                            })?;
                        }
                        ".private_extern" => {
                            add_symbol_list(arg, stmt, |s| {
                                globals.insert(s.clone());
                                hiddens.insert(s);
                            })?;
                        }
                        ".protected" => {
                            add_symbol_list(arg, stmt, |s| {
                                protecteds.insert(s);
                            })?;
                        }
                        ".no_dead_strip" => {
                            add_symbol_list(arg, stmt, |s| {
                                retained_syms.insert(s);
                            })?;
                        }

                        // Metadata, COFF symbol declarations, SEH, CFI, benign annotations.
                        ".type" => {
                            let parts = split_csv_respecting_quotes(arg);
                            if parts.len() == 1 {
                                if coff_def_sym.is_none() || eval_const_expr(arg, &consts).is_none()
                                {
                                    return Err(CodegenError::unsupported(&format!(
                                        "global_asm `.type` directive `{stmt}`"
                                    )));
                                }
                            } else if parts.len() == 2 {
                                let sym = unquote_token(parts[0]);
                                let ty = parts[1].trim().to_ascii_lowercase();
                                if !is_valid_symbol_name(sym)
                                    || !matches!(
                                        ty.as_str(),
                                        "@function"
                                            | "%function"
                                            | "function"
                                            | "@object"
                                            | "%object"
                                            | "object"
                                            | "@notype"
                                            | "%notype"
                                            | "notype"
                                            | "@tls_object"
                                            | "%tls_object"
                                            | "tls_object"
                                    )
                                {
                                    return Err(CodegenError::unsupported(&format!(
                                        "global_asm `.type` directive `{stmt}`"
                                    )));
                                }
                            } else {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `.type` directive `{stmt}`"
                                )));
                            }
                        }
                        ".size" => {
                            let parts = split_csv_respecting_quotes(arg);
                            if parts.len() != 2 || !is_valid_symbol_name(unquote_token(parts[0])) {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `.size` directive `{stmt}`"
                                )));
                            }
                        }
                        ".def" => {
                            let sym = unquote_token(arg);
                            if !is_valid_symbol_name(sym) {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `.def` directive `{stmt}`"
                                )));
                            }
                            coff_def_sym = Some(sym.to_owned());
                        }
                        ".scl" => {
                            let cls = eval_const_expr(arg, &consts).ok_or_else(|| {
                                CodegenError::unsupported(&format!(
                                    "global_asm `.scl` directive `{stmt}`"
                                ))
                            })?;
                            if let Some(ref sym) = coff_def_sym
                                && cls == 3
                                && !globals.contains(sym)
                            {
                                locals.insert(sym.clone());
                            }
                        }
                        ".endef" => {
                            coff_def_sym = None;
                        }
                        ".subsection" => {
                            if parse_u32_expr(arg, &consts).is_none() {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `.subsection` directive `{stmt}`"
                                )));
                            }
                        }
                        ".subsections_via_symbols" | ".ident" | ".file" | ".loc" | ".code64" => {}
                        d if is_supported_cfi_directive(d) => {}
                        d if is_supported_seh_directive(d) => {
                            if obj_fmt != ObjectFormat::Coff {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm SEH directive `{stmt}` on non-COFF target"
                                )));
                            }
                        }

                        // Constant definitions.
                        ".set" | ".equ" | ".equiv" => {
                            let parts = split_csv_respecting_quotes(arg);
                            if parts.len() != 2 {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `{raw_dir}` directive `{stmt}`"
                                )));
                            }
                            let name = unquote_token(parts[0]);
                            if !is_valid_symbol_name(name) {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm invalid constant name in `{stmt}`"
                                )));
                            }
                            if dir == ".equiv" && consts.contains_key(name) {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `.equiv` redefinition of `{name}`"
                                )));
                            }
                            let val = eval_const_expr(parts[1].trim(), &consts).ok_or_else(|| {
                                CodegenError::unsupported(&format!(
                                    "global_asm non-constant `{raw_dir}` expression `{stmt}`"
                                ))
                            })?;
                            consts.insert(name.to_owned(), val);
                        }

                        // Section switching.
                        ".text" | ".data" | ".rodata" | ".rdata" | ".const" | ".const_data"
                        | ".bss" | ".tdata" | ".tbss" | ".section" | ".pushsection"
                        | ".popsection" | ".previous" => {
                            leave_section(
                                &current_section,
                                section_had_items,
                                &mut current_func,
                                &mut current_data,
                                &mut raw_funcs,
                                &mut raw_data,
                            );
                            pending_align = None;
                            section_had_items = false;

                            match dir.as_str() {
                                ".popsection" => {
                                    let (cur, prev) = section_stack.pop().ok_or_else(|| {
                                        CodegenError::unsupported(
                                            "global_asm `.popsection` with empty section stack",
                                        )
                                    })?;
                                    current_section = cur;
                                    prev_section = prev;
                                }
                                ".previous" => {
                                    std::mem::swap(&mut current_section, &mut prev_section);
                                }
                                _ => {
                                    let next = match dir.as_str() {
                                        ".text" => SectionState::Text {
                                            override_spec: None,
                                        },
                                        ".data" => SectionState::Data {
                                            kind: ObjSectionKind::Data,
                                            override_spec: None,
                                            retained: false,
                                            emit_empty_anchor: false,
                                        },
                                        ".rodata" | ".rdata" | ".const" | ".const_data" => {
                                            SectionState::Data {
                                                kind: ObjSectionKind::Rodata,
                                                override_spec: None,
                                                retained: false,
                                                emit_empty_anchor: false,
                                            }
                                        }
                                        ".bss" => SectionState::Data {
                                            kind: ObjSectionKind::Bss,
                                            override_spec: None,
                                            retained: false,
                                            emit_empty_anchor: false,
                                        },
                                        ".tdata" => SectionState::Data {
                                            kind: ObjSectionKind::TlsData,
                                            override_spec: None,
                                            retained: false,
                                            emit_empty_anchor: false,
                                        },
                                        ".tbss" => SectionState::Data {
                                            kind: ObjSectionKind::TlsBss,
                                            override_spec: None,
                                            retained: false,
                                            emit_empty_anchor: false,
                                        },
                                        ".section" | ".pushsection" => {
                                            parse_section_spec(arg, obj_fmt)?
                                        }
                                        _ => unreachable!(),
                                    };
                                    if dir == ".pushsection" {
                                        section_stack.push((
                                            current_section.clone(),
                                            prev_section.clone(),
                                        ));
                                    }
                                    prev_section = current_section;
                                    current_section = next;
                                }
                            }
                        }

                        // Alignment directives.
                        ".align" | ".balign" | ".p2align" => {
                            let is_p2 = dir == ".p2align"
                                || (dir == ".align" && obj_fmt == ObjectFormat::MachO);
                            let (align, fill, max_skip) =
                                parse_align_args(arg, is_p2, &consts, stmt)?;
                            if current_section.is_text() {
                                if let Some(cur) = current_func.as_mut() {
                                    if !cur.has_code() && max_skip.is_none() {
                                        cur.align = cur.align.max(align);
                                    } else {
                                        cur.stmts.push(FuncStmt::Align {
                                            align,
                                            fill,
                                            max_skip,
                                        });
                                    }
                                } else {
                                    pending_align = Some(pending_align.unwrap_or(1).max(align));
                                }
                            } else if current_section.is_data() {
                                if let Some(cur) = current_data.as_mut() {
                                    if cur.items.is_empty() && max_skip.is_none() {
                                        cur.align = cur.align.max(align);
                                    } else {
                                        cur.items.push(DataItem::Align {
                                            align,
                                            fill: fill.unwrap_or(0),
                                            max_skip,
                                        });
                                    }
                                } else {
                                    pending_align = Some(pending_align.unwrap_or(1).max(align));
                                }
                            }
                        }

                        // Data emission directives.
                        ".byte" | ".2byte" | ".short" | ".value" | ".word" | ".hword"
                        | ".4byte" | ".long" | ".int" | ".8byte" | ".quad" => {
                            let width: usize = match dir.as_str() {
                                ".byte" => 1,
                                ".2byte" | ".short" | ".value" | ".word" | ".hword" => 2,
                                ".4byte" | ".long" | ".int" => 4,
                                _ => 8,
                            };
                            let parts = split_csv_respecting_quotes(arg);
                            if parts.is_empty() {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm empty data directive `{stmt}`"
                                )));
                            }
                            if current_section.is_text() {
                                let cur = current_func.as_mut().ok_or_else(|| {
                                    CodegenError::unsupported(&format!(
                                        "global_asm raw data in `.text` before function label `{stmt}`"
                                    ))
                                })?;
                                let mut raw = Vec::with_capacity(parts.len() * width);
                                for p in parts {
                                    let DataExpr::Int(v) = parse_data_expr(p, &consts)? else {
                                        return Err(CodegenError::unsupported(&format!(
                                            "global_asm relocatable data directive inside `.text` `{stmt}`"
                                        )));
                                    };
                                    push_int_bytes(width, v, stmt, &mut raw)?;
                                }
                                cur.stmts.push(FuncStmt::RawBytes(raw));
                            } else {
                                let chunk = ensure_data_chunk(
                                    &mut current_data,
                                    &current_section,
                                    &mut pending_align,
                                    &mut section_had_items,
                                    stmt,
                                )?;
                                for p in parts {
                                    match parse_data_expr(p, &consts)? {
                                        DataExpr::Int(v) => {
                                            let mut b = Vec::with_capacity(width);
                                            push_int_bytes(width, v, stmt, &mut b)?;
                                            chunk.items.push(DataItem::Bytes(b));
                                        }
                                        DataExpr::Symbol { name, addend } => match width {
                                            4 => chunk
                                                .items
                                                .push(DataItem::Reloc32 { sym: name, addend }),
                                            8 => chunk
                                                .items
                                                .push(DataItem::Reloc64 { sym: name, addend }),
                                            _ => {
                                                return Err(CodegenError::unsupported(&format!(
                                                    "global_asm {width}-byte symbol relocation in `{stmt}`"
                                                )));
                                            }
                                        },
                                        DataExpr::PcRelSymbol { name, addend } => match width {
                                            4 => chunk.items.push(DataItem::RelocPcRel32 {
                                                sym: name,
                                                addend,
                                            }),
                                            8 => chunk.items.push(DataItem::RelocPcRel64 {
                                                sym: name,
                                                addend,
                                            }),
                                            _ => {
                                                return Err(CodegenError::unsupported(&format!(
                                                    "global_asm {width}-byte PC-rel relocation in `{stmt}`"
                                                )));
                                            }
                                        },
                                        DataExpr::SymDiff { lhs, rhs, addend } => match width {
                                            4 | 8 => chunk.items.push(DataItem::RelocSymDiff {
                                                width: width as u8,
                                                lhs,
                                                rhs,
                                                addend,
                                            }),
                                            _ => {
                                                return Err(CodegenError::unsupported(&format!(
                                                    "global_asm {width}-byte symbol diff in `{stmt}`"
                                                )));
                                            }
                                        },
                                    }
                                }
                            }
                        }

                        ".rva" => {
                            if obj_fmt != ObjectFormat::Coff {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `.rva` directive on non-COFF target `{stmt}`"
                                )));
                            }
                            let parts = split_csv_respecting_quotes(arg);
                            if parts.is_empty() {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm empty `.rva` `{stmt}`"
                                )));
                            }
                            let chunk = ensure_data_chunk(
                                &mut current_data,
                                &current_section,
                                &mut pending_align,
                                &mut section_had_items,
                                stmt,
                            )?;
                            for p in parts {
                                let DataExpr::Symbol { name, addend } =
                                    parse_data_expr(p, &consts)?
                                else {
                                    return Err(CodegenError::unsupported(&format!(
                                        "global_asm `.rva` requires symbol expression `{stmt}`"
                                    )));
                                };
                                chunk.items.push(DataItem::RelocRva { sym: name, addend });
                            }
                        }

                        ".ascii" | ".asciz" | ".string" => {
                            let nul = dir != ".ascii";
                            let parts = split_csv_respecting_quotes(arg);
                            if parts.is_empty() {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm empty string directive `{stmt}`"
                                )));
                            }
                            let chunk = ensure_data_chunk(
                                &mut current_data,
                                &current_section,
                                &mut pending_align,
                                &mut section_had_items,
                                stmt,
                            )?;
                            let mut bytes = Vec::new();
                            for p in parts {
                                bytes.extend_from_slice(&parse_asm_string_literal(p)?);
                                if nul {
                                    bytes.push(0);
                                }
                            }
                            chunk.items.push(DataItem::Bytes(bytes));
                        }

                        ".zero" | ".space" | ".skip" => {
                            let parts = split_csv_respecting_quotes(arg);
                            if parts.is_empty() || parts.len() > 2 {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `{raw_dir}` directive `{stmt}`"
                                )));
                            }
                            let count = eval_const_expr(parts[0].trim(), &consts)
                                .and_then(|v| u64::try_from(v).ok())
                                .ok_or_else(|| {
                                    CodegenError::unsupported(&format!(
                                        "global_asm `{raw_dir}` size `{stmt}`"
                                    ))
                                })?;
                            let fill = if let Some(&f) = parts.get(1)
                                && !f.trim().is_empty()
                            {
                                let v = eval_const_expr(f.trim(), &consts).ok_or_else(|| {
                                    CodegenError::unsupported(&format!(
                                        "global_asm `{raw_dir}` fill `{stmt}`"
                                    ))
                                })?;
                                if !(i128::from(i8::MIN)..=i128::from(u8::MAX)).contains(&v) {
                                    return Err(CodegenError::unsupported(&format!(
                                        "global_asm `{raw_dir}` fill out of byte range `{stmt}`"
                                    )));
                                }
                                v as u8
                            } else {
                                0
                            };
                            let chunk = ensure_data_chunk(
                                &mut current_data,
                                &current_section,
                                &mut pending_align,
                                &mut section_had_items,
                                stmt,
                            )?;
                            if !chunk.section.is_bss() && count > MAX_INIT_ZERO_FILL {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `{raw_dir}` size `{count}` exceeds 16 MiB cap"
                                )));
                            }
                            if chunk.section.is_bss() && fill != 0 && count > 0 {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm non-zero fill in BSS `{stmt}`"
                                )));
                            }
                            chunk.items.push(DataItem::Zero { count, fill });
                        }

                        ".fill" => {
                            let parts = split_csv_respecting_quotes(arg);
                            if parts.is_empty() || parts.len() > 3 {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `.fill` directive `{stmt}`"
                                )));
                            }
                            let repeat = eval_const_expr(parts[0].trim(), &consts)
                                .and_then(|v| u64::try_from(v).ok())
                                .ok_or_else(|| {
                                    CodegenError::unsupported(&format!(
                                        "global_asm `.fill` repeat `{stmt}`"
                                    ))
                                })?;
                            let elem_size = if let Some(&sz) = parts.get(1)
                                && !sz.trim().is_empty()
                            {
                                let v = eval_const_expr(sz.trim(), &consts).ok_or_else(|| {
                                    CodegenError::unsupported(&format!(
                                        "global_asm `.fill` size `{stmt}`"
                                    ))
                                })?;
                                if v < 0 {
                                    return Err(CodegenError::unsupported(&format!(
                                        "global_asm negative `.fill` size `{stmt}`"
                                    )));
                                }
                                usize::try_from(v.min(8)).unwrap_or(8)
                            } else {
                                1
                            };
                            let val = if let Some(&v) = parts.get(2)
                                && !v.trim().is_empty()
                            {
                                eval_const_expr(v.trim(), &consts).ok_or_else(|| {
                                    CodegenError::unsupported(&format!(
                                        "global_asm `.fill` value `{stmt}`"
                                    ))
                                })? as u64
                            } else {
                                0
                            };
                            let chunk = ensure_data_chunk(
                                &mut current_data,
                                &current_section,
                                &mut pending_align,
                                &mut section_had_items,
                                stmt,
                            )?;
                            let total = repeat.checked_mul(elem_size as u64).ok_or_else(|| {
                                CodegenError::unsupported("global_asm `.fill` size overflow")
                            })?;
                            if total == 0 {
                                continue;
                            }
                            if elem_size == 1 {
                                let fill = (val & 0xFF) as u8;
                                if !chunk.section.is_bss() && total > MAX_INIT_ZERO_FILL {
                                    return Err(CodegenError::unsupported(
                                        "global_asm `.fill` exceeds 16 MiB cap",
                                    ));
                                }
                                if chunk.section.is_bss() && fill != 0 {
                                    return Err(CodegenError::unsupported(
                                        "global_asm non-zero `.fill` in BSS",
                                    ));
                                }
                                chunk.items.push(DataItem::Zero { count: total, fill });
                            } else if val == 0 {
                                if !chunk.section.is_bss() && total > MAX_INIT_ZERO_FILL {
                                    return Err(CodegenError::unsupported(
                                        "global_asm `.fill` exceeds 16 MiB cap",
                                    ));
                                }
                                chunk.items.push(DataItem::Zero {
                                    count: total,
                                    fill: 0,
                                });
                            } else {
                                if chunk.section.is_bss() {
                                    return Err(CodegenError::unsupported(
                                        "global_asm non-zero `.fill` in BSS",
                                    ));
                                }
                                if total > MAX_INIT_ZERO_FILL {
                                    return Err(CodegenError::unsupported(
                                        "global_asm `.fill` exceeds 16 MiB cap",
                                    ));
                                }
                                let pat = &val.to_le_bytes()[..elem_size];
                                let mut buf = Vec::with_capacity(total as usize);
                                for _ in 0..repeat {
                                    buf.extend_from_slice(pat);
                                }
                                chunk.items.push(DataItem::Bytes(buf));
                            }
                        }

                        ".comm" | ".lcomm" => {
                            let parts = split_csv_respecting_quotes(arg);
                            if parts.len() < 2 || parts.len() > 3 {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `{raw_dir}` directive `{stmt}`"
                                )));
                            }
                            let name = unquote_token(parts[0]);
                            if !is_valid_symbol_name(name) {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm invalid symbol in `{stmt}`"
                                )));
                            }
                            let size = eval_const_expr(parts[1].trim(), &consts)
                                .and_then(|v| u64::try_from(v).ok())
                                .ok_or_else(|| {
                                    CodegenError::unsupported(&format!(
                                        "global_asm `{raw_dir}` size `{stmt}`"
                                    ))
                                })?;
                            let align = if let Some(&a) = parts.get(2)
                                && !a.trim().is_empty()
                            {
                                if obj_fmt == ObjectFormat::MachO {
                                    parse_align_p2(a, &consts, stmt)?
                                } else {
                                    parse_align_bytes(a, &consts, stmt)?
                                }
                            } else {
                                1
                            };
                            let is_lcomm = dir == ".lcomm";
                            raw_data.push(RawData {
                                name: Some(name.to_owned()),
                                section: ObjSectionKind::Bss,
                                section_override: None,
                                align,
                                retained: false,
                                allow_empty: false,
                                is_common: !is_lcomm,
                                force_local: is_lcomm,
                                items: vec![DataItem::Zero {
                                    count: size,
                                    fill: 0,
                                }],
                            });
                        }

                        _ => {
                            return Err(CodegenError::unsupported(&format!(
                                "global_asm directive `{stmt}`"
                            )));
                        }
                    }
                    continue;
                }

                // Instruction statement in executable section.
                if !current_section.is_text() {
                    return Err(CodegenError::unsupported(&format!(
                        "global_asm instruction outside executable section `{stmt}`"
                    )));
                }
                let cur = current_func.as_mut().ok_or_else(|| {
                    CodegenError::unsupported(&format!(
                        "global_asm instruction before function label `{stmt}`"
                    ))
                })?;
                let parsed = parse_inst_stmt(stmt, syntax, pending_lock, &consts)?;
                pending_lock = false;
                if let Some(target_sym) = stmt_branch_target_symbol(&parsed) {
                    cur.branch_targets.insert(target_sym.to_owned());
                }
                cur.stmts.push(parsed);
            }
        }
    }

    if pending_lock {
        return Err(CodegenError::unsupported(
            "global_asm dangling `lock` prefix at end of block",
        ));
    }
    leave_section(
        &current_section,
        section_had_items,
        &mut current_func,
        &mut current_data,
        &mut raw_funcs,
        &mut raw_data,
    );

    // Build initial linker-name -> SymRef map from module IR functions, externs, and data.
    let mut all_syms: FxHashMap<String, SymRef> = FxHashMap::default();
    let mut existing_extern_fn_syms: FxHashMap<String, SymRef> = FxHashMap::default();
    for f in &module.functions {
        all_syms.insert(
            linker_name_for_ir(&f.name, obj_fmt),
            func_syms[f.id.index()],
        );
    }
    for ext in &module.extern_funcs {
        let lname = linker_name_for_ir(&ext.name, obj_fmt);
        let sym = func_syms[ext.id.index()];
        existing_extern_fn_syms.insert(lname.clone(), sym);
        all_syms.insert(lname, sym);
    }
    for (idx, d) in module.data_objects.iter().enumerate() {
        all_syms.insert(linker_name_for_ir(&d.name, obj_fmt), data_syms[idx]);
    }

    let mut seen_defined: FxHashSet<String> = FxHashSet::default();
    let mut assigned_fn_syms: Vec<SymRef> = Vec::with_capacity(raw_funcs.len());
    for rf in &raw_funcs {
        if !seen_defined.insert(rf.name.clone()) {
            return Err(CodegenError::unsupported(&format!(
                "global_asm duplicate symbol `{}`",
                rf.name
            )));
        }
        let sym = if let Some(&ext_sym) = existing_extern_fn_syms.get(&rf.name) {
            ext_sym
        } else {
            let id = SymRef(*next_sym);
            *next_sym += 1;
            id
        };
        all_syms.insert(rf.name.clone(), sym);
        assigned_fn_syms.push(sym);
    }

    let mut synth_data_idx = 0u32;
    let mut assigned_data_syms: Vec<(SymRef, String)> = Vec::with_capacity(raw_data.len());
    for rd in &raw_data {
        let name = if let Some(ref explicit) = rd.name {
            if !seen_defined.insert(explicit.clone()) {
                return Err(CodegenError::unsupported(&format!(
                    "global_asm duplicate symbol `{explicit}`"
                )));
            }
            explicit.clone()
        } else {
            let prefix = if obj_fmt == ObjectFormat::MachO {
                if rd.allow_empty && rd.items.is_empty() {
                    "l__wz_gasm_anchor_"
                } else {
                    "l__wz_gasm_data_"
                }
            } else if rd.allow_empty && rd.items.is_empty() {
                ".L__wz_gasm_anchor_"
            } else {
                ".L__wz_gasm_data_"
            };
            loop {
                let candidate = format!("{prefix}{synth_data_idx}");
                synth_data_idx += 1;
                if !all_syms.contains_key(&candidate) && seen_defined.insert(candidate.clone()) {
                    break candidate;
                }
            }
        };
        let sym = SymRef(*next_sym);
        *next_sym += 1;
        all_syms.insert(name.clone(), sym);
        assigned_data_syms.push((sym, name));
    }

    let mut extra_externs: Vec<GlobalAsmExtern> = Vec::new();

    // Assemble functions using `crate::enc::Assembler`.
    let mut out_funcs = Vec::with_capacity(raw_funcs.len());
    for (rf, sym) in raw_funcs.into_iter().zip(assigned_fn_syms) {
        if !rf.has_code() {
            return Err(CodegenError::unsupported(&format!(
                "global_asm empty function symbol `{}`",
                rf.name
            )));
        }

        let mut a = Assembler::new();
        let mut numeric_defs: Vec<(u32, usize, LabelId)> = Vec::new();
        let mut local_defs: FxHashMap<String, LabelId> = FxHashMap::default();
        for (idx, st) in rf.stmts.iter().enumerate() {
            match st {
                FuncStmt::NumericLabel(num) => {
                    numeric_defs.push((*num, idx, a.create_label()));
                }
                FuncStmt::LocalLabel(name) => {
                    if local_defs.contains_key(name) {
                        return Err(CodegenError::unsupported(&format!(
                            "global_asm duplicate local label `{name}` in `{}`",
                            rf.name
                        )));
                    }
                    local_defs.insert(name.clone(), a.create_label());
                }
                _ => {}
            }
        }

        let mut func_align = rf.align;
        let mut num_cursor = 0usize;
        {
            let mut emit_ctx = EmitInstCtx {
                func_name: &rf.name,
                numeric_defs: &numeric_defs,
                local_defs: &local_defs,
                all_syms: &mut all_syms,
                next_sym,
                extra_externs: &mut extra_externs,
                weaks: &weaks,
            };
            for (pos, st) in rf.stmts.iter().enumerate() {
                match st {
                    FuncStmt::NumericLabel(_) => {
                        let lbl = numeric_defs[num_cursor].2;
                        num_cursor += 1;
                        a.bind_label(lbl);
                    }
                    FuncStmt::LocalLabel(name) => {
                        let lbl = local_defs[name];
                        a.bind_label(lbl);
                    }
                    FuncStmt::Align {
                        align,
                        fill,
                        max_skip,
                    } => {
                        let cur_len = a.len() as u32;
                        let mask = align - 1;
                        let rem = cur_len & mask;
                        let pad = if rem == 0 { 0 } else { align - rem };
                        if max_skip.is_none_or(|m| pad <= m) {
                            func_align = func_align.max(*align);
                            if pad > 0 {
                                if let Some(byte) = fill {
                                    a.emit_raw(&vec![*byte; pad as usize]);
                                } else {
                                    a.nop_len(pad as usize);
                                }
                            }
                        }
                    }
                    FuncStmt::RawBytes(bytes) => {
                        a.emit_raw(bytes);
                    }
                    FuncStmt::Inst(inst) => {
                        emit_parsed_inst(&mut a, inst, pos, &mut emit_ctx)?;
                    }
                }
            }
        }

        let assembled = a.finish(obj_fmt)?;
        let linkage = if locals.contains(&rf.name) {
            ObjLinkage::Local
        } else if weaks.contains(&rf.name) {
            ObjLinkage::Weak
        } else if globals.contains(&rf.name) {
            ObjLinkage::Global
        } else {
            ObjLinkage::Local
        };
        let visibility = if linkage == ObjLinkage::Local {
            ObjVisibility::Default
        } else if hiddens.contains(&rf.name) {
            ObjVisibility::Hidden
        } else if protecteds.contains(&rf.name) {
            ObjVisibility::Protected
        } else {
            ObjVisibility::Default
        };

        out_funcs.push(GlobalAsmFunction {
            sym,
            name: rf.name,
            linkage,
            visibility,
            section_override: rf.section_override,
            bytes: assembled.bytes,
            align: func_align.max(assembled.align),
            relocs: assembled.relocs,
        });
    }

    // Assemble static data objects.
    let mut out_data = Vec::with_capacity(raw_data.len());
    {
        let mut data_ctx = DataAssembleCtx {
            obj_fmt,
            globals: &globals,
            weaks: &weaks,
            hiddens: &hiddens,
            protecteds: &protecteds,
            locals: &locals,
            retained_syms: &retained_syms,
            all_syms: &mut all_syms,
            next_sym,
            extra_externs: &mut extra_externs,
        };
        for (rd, (sym, name)) in raw_data.into_iter().zip(assigned_data_syms) {
            out_data.push(assemble_raw_data_item(rd, sym, name, &mut data_ctx)?);
        }
    }

    // Any `.weak` / `.weak_reference` symbol not defined inside `global_asm!` marks an
    // external reference weak (e.g., ELF `__start_`/`__stop_` section bounds).
    let mut weak_extern_syms: Vec<SymRef> = Vec::new();
    let mut seen_weak_extern_syms: FxHashSet<u32> = FxHashSet::default();
    for sym_name in weak_order {
        if seen_defined.contains(&sym_name) {
            continue;
        }
        if let Some(&existing_sym) = all_syms.get(&sym_name) {
            if let Some(ext) = extra_externs.iter_mut().find(|e| e.sym == existing_sym) {
                ext.weak_import = true;
            } else if seen_weak_extern_syms.insert(existing_sym.0) {
                weak_extern_syms.push(existing_sym);
            }
        } else {
            let sym = SymRef(*next_sym);
            *next_sym += 1;
            all_syms.insert(sym_name.clone(), sym);
            extra_externs.push(GlobalAsmExtern {
                sym,
                name: sym_name,
                weak_import: true,
            });
        }
    }

    Ok(GlobalAsmOutput {
        functions: out_funcs,
        data: out_data,
        externs: extra_externs,
        weak_extern_syms,
    })
}
