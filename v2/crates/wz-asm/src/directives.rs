//! GAS directives parser: sections (ELF/Mach-O/COFF/COMDAT), visibility/linkage,
//! alignment, syntax mode (`.att_syntax`/`.intel_syntax`), and data directives.

use wz_obj::SectionKind as ObjSectionKind;
use wz_target::{Arch, ObjectFormat};

use crate::AsmError;
use crate::expr::{ExprEnv, ExprValue, eval_expr};
use crate::lexer::{
    is_valid_symbol_name, parse_gas_string, split_csv_respecting_quotes, unquote_token,
};

/// Active x86-64 operand/register syntax mode.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default)]
pub enum SyntaxMode {
    /// Intel syntax without `%` register prefixes (`mov rax, rbx`). Default for Rust `global_asm!`.
    #[default]
    Intel,
    /// AT&T syntax with `%` register prefixes and reversed operands (`movq %rbx, %rax`).
    Att,
}

/// Active section state tracked across `.text`/`.data`/`.section`/`.pushsection`/`.popsection`/`.previous`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SectionState {
    Text {
        override_spec: Option<String>,
        comdat: Option<String>,
    },
    Data {
        kind: ObjSectionKind,
        override_spec: Option<String>,
        comdat: Option<String>,
        retained: bool,
        emit_empty_anchor: bool,
    },
    Ignored,
}

impl SectionState {
    #[inline]
    pub fn default_align(&self, arch: Arch) -> u32 {
        match self {
            Self::Text { .. } => match arch {
                Arch::AArch64 => 4,
                _ => 1,
            },
            Self::Data { .. } | Self::Ignored => 1,
        }
    }

    #[inline]
    pub fn is_text(&self) -> bool {
        matches!(self, Self::Text { .. })
    }

    #[inline]
    pub fn is_data(&self) -> bool {
        matches!(self, Self::Data { .. })
    }
}

/// Alignment directive operand (`align` in bytes, optional fill byte, optional max skip).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct AlignSpec {
    pub align: u32,
    pub fill: u8,
    pub max_skip: Option<u32>,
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

/// Parses a `.section` / `.pushsection` argument string across ELF, Mach-O, and COFF.
pub fn parse_section_spec(arg: &str, obj_fmt: ObjectFormat) -> Result<SectionState, AsmError> {
    let raw_parts = split_csv_respecting_quotes(arg);
    let first = unquote_token(raw_parts.first().copied().unwrap_or(""));
    if first.is_empty() {
        return Err(AsmError::unsupported("empty section name"));
    }
    if first == ".note.GNU-stack" {
        return Ok(SectionState::Ignored);
    }

    if obj_fmt == ObjectFormat::MachO {
        return parse_macho_section(arg, &raw_parts, first);
    }
    if obj_fmt == ObjectFormat::Coff {
        return parse_coff_section(arg, &raw_parts, first);
    }
    parse_elf_section(arg, &raw_parts, first)
}

fn parse_macho_section(
    arg: &str,
    raw_parts: &[&str],
    first: &str,
) -> Result<SectionState, AsmError> {
    if raw_parts.len() == 1 {
        return match first {
            ".text" => Ok(SectionState::Text {
                override_spec: None,
                comdat: None,
            }),
            ".rodata" | ".const" => Ok(SectionState::Data {
                kind: ObjSectionKind::Rodata,
                override_spec: None,
                comdat: None,
                retained: false,
                emit_empty_anchor: false,
            }),
            ".data" => Ok(SectionState::Data {
                kind: ObjSectionKind::Data,
                override_spec: None,
                comdat: None,
                retained: false,
                emit_empty_anchor: false,
            }),
            ".bss" => Ok(SectionState::Data {
                kind: ObjSectionKind::Bss,
                override_spec: None,
                comdat: None,
                retained: false,
                emit_empty_anchor: false,
            }),
            _ => Err(AsmError::unsupported(format!("Mach-O section `{arg}`"))),
        };
    }
    if raw_parts.len() > 4 {
        return Err(AsmError::unsupported(format!(
            "Mach-O section `{arg}` has too many components"
        )));
    }
    let seg = first;
    let sect = unquote_token(raw_parts[1]);
    if seg.is_empty() || sect.is_empty() || seg.len() > 16 || sect.len() > 16 {
        return Err(AsmError::unsupported(format!("Mach-O section `{arg}`")));
    }
    let ty = raw_parts.get(2).map(|s| s.trim()).filter(|s| !s.is_empty());
    let attrs = raw_parts.get(3).map(|s| s.trim()).filter(|s| !s.is_empty());

    if let Some(ty_str) = ty
        && !MACHO_VALID_SECTION_TYPES.contains(&ty_str)
    {
        return Err(AsmError::unsupported(format!(
            "Mach-O section type `{ty_str}` in `{arg}`"
        )));
    }

    let mut retained = false;
    let mut has_inst_attr = false;
    if let Some(attrs_str) = attrs {
        for attr in attrs_str.split('+').map(str::trim).filter(|s| !s.is_empty()) {
            if !MACHO_VALID_SECTION_ATTRS.contains(&attr) {
                return Err(AsmError::unsupported(format!(
                    "Mach-O section attribute `{attr}` in `{arg}`"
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
        return Err(AsmError::unsupported(format!(
            "Mach-O section `{arg}` has attributes without section type"
        )));
    }

    let is_std_text = seg == "__TEXT" && sect == "__text";
    if is_std_text || has_inst_attr {
        let override_spec = if is_std_text && !retained {
            None
        } else {
            Some(normalized)
        };
        return Ok(SectionState::Text {
            override_spec,
            comdat: None,
        });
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
            comdat: None,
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
        comdat: None,
        retained,
        emit_empty_anchor: retained,
    })
}

fn parse_coff_section(
    arg: &str,
    raw_parts: &[&str],
    first: &str,
) -> Result<SectionState, AsmError> {
    let flags = raw_parts
        .get(1)
        .map(|s| unquote_token(s))
        .unwrap_or("");
    let mut comdat = None;
    // Optional COFF `.section name,"flags",discard,group` or `one_only,group` or `same_size,group`.
    if raw_parts.len() >= 4 {
        let sel = raw_parts[2].trim().to_ascii_lowercase();
        if matches!(
            sel.as_str(),
            "discard" | "one_only" | "same_size" | "same_contents" | "associative" | "largest"
        ) {
            let group = unquote_token(raw_parts[3]);
            if !group.is_empty() {
                comdat = Some(group.to_owned());
            }
        }
    }
    if flags.contains('n') && !flags.contains('a') && !flags.contains('r') && !flags.contains('w') && !flags.contains('x') {
        return Ok(SectionState::Ignored);
    }

    let is_exec = flags.contains('x') || first == ".text" || first.starts_with(".text.") || first.starts_with(".text$");
    let is_bss = flags.contains('b') || matches!(first, ".bss" | ".tbss") || first.starts_with(".bss.") || first.starts_with(".bss$");
    let is_write = flags.contains('w')
        || first == ".data"
        || first.starts_with(".data.")
        || first.starts_with(".data$")
        || is_bss;
    let is_tls = matches!(first, ".tls" | ".tdata" | ".tbss") || first.starts_with(".tls$");

    if is_exec {
        let override_spec = if first == ".text" {
            None
        } else {
            Some(first.to_owned())
        };
        return Ok(SectionState::Text {
            override_spec,
            comdat,
        });
    }
    if is_bss {
        let kind = if is_tls {
            ObjSectionKind::TlsBss
        } else {
            ObjSectionKind::Bss
        };
        let override_spec = if matches!(first, ".bss" | ".tbss") {
            None
        } else {
            Some(first.to_owned())
        };
        return Ok(SectionState::Data {
            kind,
            override_spec,
            comdat,
            retained: false,
            emit_empty_anchor: false,
        });
    }
    let is_init_array = first.starts_with(".CRT$XC") || first.starts_with(".CRT$XI");
    let kind = if is_init_array {
        ObjSectionKind::InitArray
    } else if is_tls {
        ObjSectionKind::TlsData
    } else if is_write {
        ObjSectionKind::Data
    } else {
        ObjSectionKind::Rodata
    };
    let is_std = matches!(first, ".rdata" | ".rodata" | ".data" | ".tdata");
    let override_spec = if is_std { None } else { Some(first.to_owned()) };
    let emit_empty_anchor = override_spec.is_some();
    let _ = arg;
    Ok(SectionState::Data {
        kind,
        override_spec,
        comdat,
        retained: false,
        emit_empty_anchor,
    })
}

fn parse_elf_section(
    arg: &str,
    raw_parts: &[&str],
    first: &str,
) -> Result<SectionState, AsmError> {
    if first.starts_with(".note.") {
        return Err(AsmError::unsupported(format!("ELF note section `{arg}`")));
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
        return Err(AsmError::unsupported(format!(
            "ELF section type `{raw_ty}` in `{arg}`"
        )));
    }

    let mut comdat = None;
    if raw_parts.len() > 3 {
        let mut idx = 3usize;
        if flags.contains('M')
            && idx < raw_parts.len()
            && eval_expr(raw_parts[idx], &ExprEnv::default())
                .ok()
                .and_then(|v| v.as_abs())
                .is_some()
        {
            idx += 1;
        }
        if flags.contains('G') && idx < raw_parts.len() {
            let group = unquote_token(raw_parts[idx]);
            if !group.is_empty() {
                comdat = Some(group.to_owned());
                idx += 1;
            }
            if idx < raw_parts.len() && raw_parts[idx].trim().eq_ignore_ascii_case("comdat") {
                idx += 1;
            }
        }
        if idx < raw_parts.len() {
            if raw_parts[idx].trim() == "unique"
                && idx + 2 == raw_parts.len()
                && eval_expr(raw_parts[idx + 1], &ExprEnv::default())
                    .ok()
                    .and_then(|v| v.as_abs())
                    .is_some_and(|v| v >= 0)
            {
                // Valid GNU/LLVM unique section ID (used by `link-section` anchors).
            } else {
                return Err(AsmError::unsupported(format!("ELF section `{arg}`")));
            }
        }
    }

    let is_exec = flags.contains('x') || first == ".text" || first.starts_with(".text.");
    let is_write = flags.contains('w')
        || first == ".data"
        || first.starts_with(".data.")
        || first == ".bss"
        || first.starts_with(".bss.");
    let is_nobits = ty == "nobits" || first == ".bss" || first.starts_with(".bss.");
    let is_tls = flags.contains('T') || first == ".tdata" || first == ".tbss";
    let retained = flags.contains('R');
    let is_init_array =
        ty == "init_array" || first == ".init_array" || first.starts_with(".init_array.");
    let is_fini_array =
        ty == "fini_array" || first == ".fini_array" || first.starts_with(".fini_array.");

    if is_exec {
        let override_spec = if first == ".text" {
            None
        } else {
            Some(first.to_owned())
        };
        return Ok(SectionState::Text {
            override_spec,
            comdat,
        });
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
            comdat,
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
    let is_std = matches!(
        first,
        ".rodata" | ".data" | ".tdata" | ".init_array" | ".fini_array"
    );
    let override_spec = if is_std { None } else { Some(first.to_owned()) };
    let emit_empty_anchor = retained || (override_spec.is_some() && flags.contains('a'));
    Ok(SectionState::Data {
        kind,
        override_spec,
        comdat,
        retained,
        emit_empty_anchor,
    })
}

/// Parses `.align` / `.p2align` / `.balign` taking architecture/format conventions into account:
/// - `.p2align N`: always `1 << N`
/// - `.balign N`: always `N` bytes (power of two)
/// - `.align N`: `1 << N` on AArch64 or Mach-O; `N` bytes on x86-64 ELF/COFF.
pub fn parse_align_directive(
    dir: &str,
    arg: &str,
    arch: Arch,
    obj_fmt: ObjectFormat,
    env: &ExprEnv,
) -> Result<AlignSpec, AsmError> {
    let parts = split_csv_respecting_quotes(arg);
    let first = parts.first().copied().unwrap_or("").trim();
    let raw_val = eval_expr(first, env)?
        .as_abs()
        .ok_or_else(|| AsmError::new(format!("`{dir}` alignment must be constant: `{arg}`")))?;
    let raw_align = u32::try_from(raw_val)
        .map_err(|_| AsmError::new(format!("`{dir}` alignment `{raw_val}` out of range")))?;

    let is_power_of_two_arg = match dir {
        ".p2align" => true,
        ".balign" => false,
        ".align" => arch == Arch::AArch64 || obj_fmt == ObjectFormat::MachO,
        _ => false,
    };

    let bytes = if is_power_of_two_arg {
        if raw_align > 12 {
            return Err(AsmError::unsupported(format!(
                "`{dir} {raw_align}` exceeds 4096-byte alignment"
            )));
        }
        1u32 << raw_align
    } else {
        if raw_align == 0 {
            1
        } else if !raw_align.is_power_of_two() || raw_align > 4096 {
            return Err(AsmError::unsupported(format!(
                "`{dir} {raw_align}` must be a power of two <= 4096"
            )));
        } else {
            raw_align
        }
    };

    let fill = match parts.get(1).map(|s| s.trim()).filter(|s| !s.is_empty()) {
        Some(f_str) => {
            let v = eval_expr(f_str, env)?
                .as_abs()
                .ok_or_else(|| AsmError::new(format!("`{dir}` fill must be constant: `{f_str}`")))?;
            (v as i64 & 0xff) as u8
        }
        None => 0u8,
    };
    let max_skip = match parts.get(2).map(|s| s.trim()).filter(|s| !s.is_empty()) {
        Some(m_str) => {
            let v = eval_expr(m_str, env)?
                .as_abs()
                .ok_or_else(|| AsmError::new(format!("`{dir}` max_skip must be constant: `{m_str}`")))?;
            Some(
                u32::try_from(v)
                    .map_err(|_| AsmError::new(format!("`{dir}` invalid max_skip `{v}`")))?,
            )
        }
        None => None,
    };

    Ok(AlignSpec {
        align: bytes,
        fill,
        max_skip,
    })
}

/// Parses `.fill repeat[, size[, value]]` into raw emitted bytes.
pub fn parse_fill_directive(arg: &str, env: &ExprEnv, max_bytes: usize) -> Result<Vec<u8>, AsmError> {
    let parts = split_csv_respecting_quotes(arg);
    let repeat_raw = eval_expr(parts.first().copied().unwrap_or(""), env)?
        .as_abs()
        .ok_or_else(|| AsmError::new(format!("`.fill` repeat must be constant: `{arg}`")))?;
    let repeat = usize::try_from(repeat_raw)
        .map_err(|_| AsmError::new(format!("`.fill` negative repeat `{repeat_raw}`")))?;
    let size = match parts.get(1).map(|s| s.trim()).filter(|s| !s.is_empty()) {
        Some(s) => {
            let v = eval_expr(s, env)?
                .as_abs()
                .ok_or_else(|| AsmError::new(format!("`.fill` size must be constant: `{s}`")))?;
            usize::try_from(v)
                .map_err(|_| AsmError::new(format!("`.fill` invalid size `{v}`")))?
                .min(8)
        }
        None => 1,
    };
    let value = match parts.get(2).map(|s| s.trim()).filter(|s| !s.is_empty()) {
        Some(s) => {
            let v = eval_expr(s, env)?
                .as_abs()
                .ok_or_else(|| AsmError::new(format!("`.fill` value must be constant: `{s}`")))?;
            v as i64 as u64
        }
        None => 0u64,
    };
    let total = repeat
        .checked_mul(size)
        .ok_or_else(|| AsmError::new("`.fill` byte count overflow"))?;
    if total > max_bytes {
        return Err(AsmError::unsupported(format!(
            "`.fill` total size {total} exceeds cap {max_bytes}"
        )));
    }
    let val_bytes = value.to_le_bytes();
    let mut out = Vec::with_capacity(total);
    for _ in 0..repeat {
        out.extend_from_slice(&val_bytes[..size]);
    }
    Ok(out)
}

/// Parses `.comm sym, size[, align]` or `.lcomm sym, size[, align]`.
pub fn parse_comm_directive(
    dir: &str,
    arg: &str,
    env: &ExprEnv,
) -> Result<(String, u64, u32), AsmError> {
    let parts = split_csv_respecting_quotes(arg);
    if parts.len() < 2 || parts.len() > 3 {
        return Err(AsmError::new(format!(
            "`{dir}` expects `symbol, size[, align]`, got `{arg}`"
        )));
    }
    let sym = parts[0].trim();
    if !is_valid_symbol_name(sym) {
        return Err(AsmError::new(format!("invalid `{dir}` symbol `{sym}`")));
    }
    let size_raw = eval_expr(parts[1], env)?
        .as_abs()
        .ok_or_else(|| AsmError::new(format!("`{dir}` size must be constant: `{arg}`")))?;
    let size = u64::try_from(size_raw)
        .map_err(|_| AsmError::new(format!("`{dir}` negative size `{size_raw}`")))?;
    let align = if let Some(a_str) = parts.get(2).map(|s| s.trim()).filter(|s| !s.is_empty()) {
        let a_raw = eval_expr(a_str, env)?
            .as_abs()
            .ok_or_else(|| AsmError::new(format!("`{dir}` align must be constant: `{a_str}`")))?;
        let a = u32::try_from(a_raw)
            .map_err(|_| AsmError::new(format!("`{dir}` invalid align `{a_raw}`")))?;
        if a == 0 || !a.is_power_of_two() {
            return Err(AsmError::new(format!(
                "`{dir}` alignment `{a}` must be a power of two"
            )));
        }
        a
    } else {
        1
    };
    Ok((sym.to_owned(), size, align))
}

/// Parses `.ascii` / `.asciz` / `.string` operands into raw bytes.
pub fn parse_string_data_directive(dir: &str, arg: &str) -> Result<Vec<u8>, AsmError> {
    let nul = dir != ".ascii";
    let ops = split_csv_respecting_quotes(arg);
    if ops.iter().all(|o| o.trim().is_empty()) {
        return Err(AsmError::new(format!("`{dir}` missing string operand")));
    }
    let mut out = Vec::new();
    for op in ops {
        out.extend_from_slice(&parse_gas_string(op)?);
        if nul {
            out.push(0);
        }
    }
    Ok(out)
}

/// Parses `.att_syntax [prefix|noprefix]` or `.intel_syntax [prefix|noprefix]`.
pub fn parse_syntax_directive(dir: &str) -> Option<SyntaxMode> {
    match dir {
        ".att_syntax" => Some(SyntaxMode::Att),
        ".intel_syntax" => Some(SyntaxMode::Intel),
        _ => None,
    }
}

/// Parses comma-separated symbol names for `.globl`/`.weak`/`.hidden`/`.protected`/`.internal`/`.local`.
pub fn parse_symbol_list(dir: &str, arg: &str) -> Result<Vec<String>, AsmError> {
    let mut out = Vec::new();
    for sym in arg.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if !is_valid_symbol_name(sym) {
            return Err(AsmError::new(format!("invalid `{dir}` symbol `{sym}`")));
        }
        out.push(sym.to_owned());
    }
    if out.is_empty() {
        return Err(AsmError::new(format!("`{dir}` missing symbol name")));
    }
    Ok(out)
}

/// Evaluates an expression list (e.g. `.byte`, `.2byte`, `.4byte`, `.8byte`) under `env`.
pub fn parse_expr_list(dir: &str, arg: &str, env: &ExprEnv) -> Result<Vec<ExprValue>, AsmError> {
    let ops = split_csv_respecting_quotes(arg);
    if ops.iter().all(|o| o.trim().is_empty()) {
        return Err(AsmError::new(format!("`{dir}` missing operand")));
    }
    let mut out = Vec::with_capacity(ops.len());
    for op in ops {
        out.push(eval_expr(op, env)?);
    }
    Ok(out)
}
