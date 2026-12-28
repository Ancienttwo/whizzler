//! WebAssembly Exception Handling (`+exception-handling`, Phase 4 `try_table` /
//! `throw` / `throw_ref` / `exnref` / `tag` section) binary encoding and
//! `tool-conventions` Linking v2 event/tag symbol + relocation helpers.

use crate::encode::{
    R_WASM_TYPE_INDEX_LEB, ValType, WASM_SYM_EXPLICIT_NAME, WASM_SYM_UNDEFINED, WasmReloc,
    write_wasm_str,
};
use crate::leb128::{write_fixed_uleb32, write_uleb128_u32};

/// Standard WebAssembly Tag section ID (`0x0D` = 13).
///
/// Per the WebAssembly specification, section 13 (`Tag`) MUST appear after
/// `Memory(5)` (and `Function(3)`) and before `Global(6)` / `Code(10)`.
pub const SEC_TAG: u8 = 13;

/// External import kind for a tag in the Import section (`0x04`).
pub const IMPORT_KIND_TAG: u8 = 0x04;

/// Tag attribute byte for an exception tag (`0x00`).
pub const TAG_ATTR_EXCEPTION: u8 = 0x00;

/// Linking v2 symbol table kind for a tag/event symbol (`WASM_SYMBOL_TYPE_EVENT = 4`).
pub const SYMTAB_EVENT: u8 = 4;

/// Alias for [`SYMTAB_EVENT`] matching LLVM's `WASM_SYMBOL_TYPE_EVENT`.
pub const WASM_SYMBOL_TYPE_EVENT: u8 = SYMTAB_EVENT;

/// Linking v2 relocation type for a 5-byte padded LEB128 tag index (`R_WASM_TAG_INDEX_LEB = 10`).
pub const R_WASM_TAG_INDEX_LEB: u8 = 10;

/// Legacy alias for [`R_WASM_TAG_INDEX_LEB`] (`R_WASM_EVENT_INDEX_LEB = 10`).
pub const R_WASM_EVENT_INDEX_LEB: u8 = R_WASM_TAG_INDEX_LEB;

/// `throw <tag_idx>` opcode (`0x08`).
pub const OP_THROW: u8 = 0x08;

/// `throw_ref` opcode (`0x0A`).
pub const OP_THROW_REF: u8 = 0x0A;

/// `try_table <blocktype> <vec(catch_clause)>` opcode (`0x1F`).
pub const OP_TRY_TABLE: u8 = 0x1F;

/// `catch <tag> <label>` clause prefix (`0x00`).
pub const CATCH_CLAUSE_CATCH: u8 = 0x00;
/// `catch_ref <tag> <label>` clause prefix (`0x01`).
pub const CATCH_CLAUSE_CATCH_REF: u8 = 0x01;
/// `catch_all <label>` clause prefix (`0x02`).
pub const CATCH_CLAUSE_CATCH_ALL: u8 = 0x02;
/// `catch_all_ref <label>` clause prefix (`0x03`).
pub const CATCH_CLAUSE_CATCH_ALL_REF: u8 = 0x03;

/// Structured WebAssembly block type (`block`, `loop`, `if`, `try_table`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum WasmBlockType {
    /// `0x40`: empty block type `() -> ()`.
    Empty,
    /// Single result value type (`() -> (vt)`).
    Val(ValType),
    /// Non-negative index into the Type section (emits `R_WASM_TYPE_INDEX_LEB`).
    TypeIdx(u32),
}

/// Catch clause inside a WebAssembly `try_table` instruction (`0x1F`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CatchClause {
    /// `0x00 <tag> <label>`: catches `tag` and branches with tag payload values.
    Catch {
        tag_idx: u32,
        tag_sym_idx: u32,
        label: u32,
    },
    /// `0x01 <tag> <label>`: catches `tag` and branches with tag payload values + `exnref`.
    CatchRef {
        tag_idx: u32,
        tag_sym_idx: u32,
        label: u32,
    },
    /// `0x02 <label>`: catches any exception and branches with no values.
    CatchAll { label: u32 },
    /// `0x03 <label>`: catches any exception and branches with `exnref`.
    CatchAllRef { label: u32 },
}

/// WebAssembly Exception Handling instruction (`+exception-handling`).
#[derive(Clone, Debug, PartialEq)]
pub enum EhOp {
    /// `0x08 <tag_idx>`: throws an exception for `tag_idx` (relocated by `R_WASM_TAG_INDEX_LEB`).
    Throw { tag_idx: u32, tag_sym_idx: u32 },
    /// `0x0A`: pops an `exnref` from the operand stack and rethrows it.
    ThrowRef,
    /// `0x1F <block_type> <vec(catch_clause)>`: opens a `try_table` block (closed by `WasmOp::End`).
    TryTable {
        block_type: WasmBlockType,
        clauses: Vec<CatchClause>,
    },
}

/// Imported WebAssembly exception tag entry (`ImportKind::Tag = 0x04`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WasmTagImport {
    pub module: String,
    pub name: String,
    /// Index into the module's Type section pointing to a `(param ...) -> ()` func type.
    pub type_idx: u32,
}

/// Defined WebAssembly exception tag entry emitted in Section 13 (`Tag`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct WasmDefinedTag {
    /// Index into the module's Type section pointing to a `(param ...) -> ()` func type.
    pub type_idx: u32,
}

/// Encodes a [`WasmBlockType`], emitting `R_WASM_TYPE_INDEX_LEB` for `TypeIdx`.
pub fn encode_block_type(bt: WasmBlockType, out: &mut Vec<u8>, relocs: &mut Vec<WasmReloc>) {
    match bt {
        WasmBlockType::Empty => out.push(0x40),
        WasmBlockType::Val(vt) => out.push(vt as u8),
        WasmBlockType::TypeIdx(type_idx) => {
            let off = out.len() as u32;
            write_fixed_uleb32(out, type_idx);
            relocs.push(WasmReloc {
                rtype: R_WASM_TYPE_INDEX_LEB,
                offset: off,
                index: type_idx,
                addend: None,
            });
        }
    }
}

/// Encodes an [`EhOp`] instruction, appending `R_WASM_TAG_INDEX_LEB` /
/// `R_WASM_TYPE_INDEX_LEB` relocations to `relocs`.
pub fn encode_eh_op(op: &EhOp, out: &mut Vec<u8>, relocs: &mut Vec<WasmReloc>) {
    match op {
        EhOp::Throw {
            tag_idx,
            tag_sym_idx,
        } => {
            out.push(OP_THROW);
            let off = out.len() as u32;
            write_fixed_uleb32(out, *tag_idx);
            relocs.push(WasmReloc {
                rtype: R_WASM_TAG_INDEX_LEB,
                offset: off,
                index: *tag_sym_idx,
                addend: None,
            });
        }
        EhOp::ThrowRef => {
            out.push(OP_THROW_REF);
        }
        EhOp::TryTable {
            block_type,
            clauses,
        } => {
            out.push(OP_TRY_TABLE);
            encode_block_type(*block_type, out, relocs);
            write_uleb128_u32(out, clauses.len() as u32);
            for clause in clauses {
                match *clause {
                    CatchClause::Catch {
                        tag_idx,
                        tag_sym_idx,
                        label,
                    } => {
                        out.push(CATCH_CLAUSE_CATCH);
                        let off = out.len() as u32;
                        write_fixed_uleb32(out, tag_idx);
                        relocs.push(WasmReloc {
                            rtype: R_WASM_TAG_INDEX_LEB,
                            offset: off,
                            index: tag_sym_idx,
                            addend: None,
                        });
                        write_uleb128_u32(out, label);
                    }
                    CatchClause::CatchRef {
                        tag_idx,
                        tag_sym_idx,
                        label,
                    } => {
                        out.push(CATCH_CLAUSE_CATCH_REF);
                        let off = out.len() as u32;
                        write_fixed_uleb32(out, tag_idx);
                        relocs.push(WasmReloc {
                            rtype: R_WASM_TAG_INDEX_LEB,
                            offset: off,
                            index: tag_sym_idx,
                            addend: None,
                        });
                        write_uleb128_u32(out, label);
                    }
                    CatchClause::CatchAll { label } => {
                        out.push(CATCH_CLAUSE_CATCH_ALL);
                        write_uleb128_u32(out, label);
                    }
                    CatchClause::CatchAllRef { label } => {
                        out.push(CATCH_CLAUSE_CATCH_ALL_REF);
                        write_uleb128_u32(out, label);
                    }
                }
            }
        }
    }
}

/// Encodes a single tag import entry inside `SEC_IMPORT`.
pub fn encode_tag_import(imp: &WasmTagImport, out: &mut Vec<u8>) {
    write_wasm_str(out, &imp.module);
    write_wasm_str(out, &imp.name);
    out.push(IMPORT_KIND_TAG);
    out.push(TAG_ATTR_EXCEPTION);
    write_uleb128_u32(out, imp.type_idx);
}

/// Encodes the payload of Section 13 (`SEC_TAG`) for all defined exception tags.
pub fn encode_tag_section(tags: &[WasmDefinedTag]) -> Vec<u8> {
    let mut sec = Vec::with_capacity(1 + tags.len() * 3);
    write_uleb128_u32(&mut sec, tags.len() as u32);
    for tag in tags {
        sec.push(TAG_ATTR_EXCEPTION);
        write_uleb128_u32(&mut sec, tag.type_idx);
    }
    sec
}

/// Encodes a `SYMTAB_EVENT` (`4`) symbol entry inside `WASM_SYMBOL_TABLE`.
pub fn encode_event_symbol(flags: u32, event_idx: u32, name: Option<&str>, out: &mut Vec<u8>) {
    out.push(SYMTAB_EVENT);
    write_uleb128_u32(out, flags);
    write_uleb128_u32(out, event_idx);
    let is_undef = (flags & WASM_SYM_UNDEFINED) != 0;
    let explicit = (flags & WASM_SYM_EXPLICIT_NAME) != 0;
    if !is_undef || explicit {
        write_wasm_str(out, name.unwrap_or(""));
    }
}
