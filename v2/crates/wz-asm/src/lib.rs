//! Clean-room pure-Rust GNU Assembler (GAS) frontend crate shared across
//! Whizzler v2 backends (`wz-x86_64`, `wz-arm64`).
//!
//! Zero `unsafe` code, zero `libLLVM` dependency. Provides:
//! - [`lexer`]: GAS tokenizer, comment stripping, string unescaping, numeric local labels (`1:`/`1f`/`1b`).
//! - [`expr`]: Full constant and symbolic expression evaluator (`L2 - L1`, `.`, `@PLT`/`@GOTPCREL`/`@TPOFF`/`@TLSGD`/`:lo12:`).
//! - [`macros`]: `.macro`/`.endm`, `.rept`/`.endr`, `.irp`/`.irpc`, `.if*`/`.else`/`.elseif`/`.endif`, `.equ`/`.set`/`=`, `.altmacro`.
//! - [`directives`]: Section management (ELF/Mach-O/COFF/COMDAT), visibility/linkage, alignment, data directives, `.att_syntax`/`.intel_syntax`.
//! - [`cfi`]: DWARF `.cfi_*` state machine emitting `wz_obj::CfiOp` & `UnwindRecord::DwarfCfi`.
//! - [`seh`]: Windows x64 & ARM64 `.seh_*` state machine emitting `UnwindRecord::Win64Unwind` & `UnwindRecord::WinArm64Unwind`.
//! - [`driver`]: Target-agnostic `global_asm!` driver via [`driver::ArchAsmEmitter`].

pub mod cfi;
pub mod directives;
pub mod driver;
pub mod expr;
pub mod lexer;
pub mod macros;
pub mod seh;

use core::fmt;

/// Error returned by the `wz-asm` GAS frontend or a target [`driver::ArchAsmEmitter`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsmError {
    pub message: String,
    pub line: Option<usize>,
}

impl AsmError {
    #[inline]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            line: None,
        }
    }

    #[inline]
    pub fn unsupported(what: impl AsRef<str>) -> Self {
        Self {
            message: format!("wz-asm: unsupported {}", what.as_ref()),
            line: None,
        }
    }

    #[inline]
    pub fn at_line(mut self, line: usize) -> Self {
        if self.line.is_none() {
            self.line = Some(line);
        }
        self
    }
}

impl fmt::Display for AsmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.line {
            Some(line) => write!(f, "{} (line {line})", self.message),
            None => f.write_str(&self.message),
        }
    }
}

impl std::error::Error for AsmError {}

pub use directives::{SectionState, SyntaxMode};
pub use driver::{
    ArchAsmEmitter, AssembledFunctionBody, FnEvent, FunctionAsmInput, GlobalAsmAlias,
    GlobalAsmData, GlobalAsmDirective, GlobalAsmExtern, GlobalAsmFunction, GlobalAsmOutput,
    SymbolResolver, assemble_global_asm,
};
pub use expr::{ExprEnv, ExprValue, RelocModifier, eval_expr, parse_expr};
pub use lexer::{CommentStyle, Token, TokenKind, tokenize};
