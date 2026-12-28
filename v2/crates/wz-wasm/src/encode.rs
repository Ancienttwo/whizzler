//! Relocatable WebAssembly `.o` binary writer implementing the
//! `tool-conventions` Linking v2 specification (`linking`, `reloc.CODE`,
//! `reloc.DATA`, `target_features`).

use rustc_hash::FxHashMap;
use wz_ir::{Linkage, Visibility};
use wz_target::WasmFeatures;

use crate::encode_eh::{
    encode_block_type, encode_eh_op, encode_event_symbol, encode_tag_import, encode_tag_section,
};
pub use crate::encode_eh::{
    CatchClause, EhOp, IMPORT_KIND_TAG, R_WASM_EVENT_INDEX_LEB, R_WASM_TAG_INDEX_LEB, SEC_TAG,
    SYMTAB_EVENT, TAG_ATTR_EXCEPTION, WASM_SYMBOL_TYPE_EVENT, WasmBlockType, WasmDefinedTag,
    WasmTagImport,
};
use crate::encode_simd::{AtomicOp, SimdOp, encode_atomic_op, encode_simd_op};
use crate::leb128::{
    write_fixed_sleb32, write_fixed_uleb32, write_sleb128_i32, write_sleb128_i64,
    write_uleb128_u32,
};

/// WebAssembly binary magic + version 1 header (`\0asm\x01\0\0\0`).
pub const WASM_MAGIC_VERSION: [u8; 8] = [0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];

// Standard section IDs.
pub const SEC_CUSTOM: u8 = 0;
pub const SEC_TYPE: u8 = 1;
pub const SEC_IMPORT: u8 = 2;
pub const SEC_FUNCTION: u8 = 3;
pub const SEC_CODE: u8 = 10;
pub const SEC_DATA: u8 = 11;

// Linking v2 subsection IDs.
pub const WASM_SEGMENT_INFO: u8 = 5;
pub const WASM_INIT_FUNCS: u8 = 6;
pub const WASM_COMDAT_INFO: u8 = 7;
pub const WASM_SYMBOL_TABLE: u8 = 8;

// Linking v2 segment flags (`llvm/BinaryFormat/Wasm.h` / `tool-conventions` Linking.md).
// Note: bit 0 (`0x01`) marks mergeable NUL-terminated string segments; bit 1 (`0x02`) is TLS.
pub const WASM_SEG_FLAG_STRINGS: u32 = 0x01;
pub const WASM_SEG_FLAG_TLS: u32 = 0x02;
pub const WASM_SEG_FLAG_RETAIN: u32 = 0x04;

// Linking v2 symbol kinds.
pub const SYMTAB_FUNCTION: u8 = 0;
pub const SYMTAB_DATA: u8 = 1;
pub const SYMTAB_GLOBAL: u8 = 2;
pub const SYMTAB_TABLE: u8 = 5;

// Linking v2 symbol flags.
pub const WASM_SYM_BINDING_WEAK: u32 = 0x01;
pub const WASM_SYM_BINDING_LOCAL: u32 = 0x02;
pub const WASM_SYM_VISIBILITY_HIDDEN: u32 = 0x04;
pub const WASM_SYM_UNDEFINED: u32 = 0x10;
pub const WASM_SYM_EXPORTED: u32 = 0x20;
pub const WASM_SYM_EXPLICIT_NAME: u32 = 0x40;
pub const WASM_SYM_NO_STRIP: u32 = 0x80;

// Linking v2 relocation types.
pub const R_WASM_FUNCTION_INDEX_LEB: u8 = 0;
pub const R_WASM_TABLE_INDEX_SLEB: u8 = 1;
pub const R_WASM_TABLE_INDEX_I32: u8 = 2;
pub const R_WASM_MEMORY_ADDR_LEB: u8 = 3;
pub const R_WASM_MEMORY_ADDR_SLEB: u8 = 4;
pub const R_WASM_MEMORY_ADDR_I32: u8 = 5;
pub const R_WASM_TYPE_INDEX_LEB: u8 = 6;
pub const R_WASM_GLOBAL_INDEX_LEB: u8 = 7;
pub const R_WASM_TABLE_NUMBER_LEB: u8 = 20;

/// WebAssembly value type.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum ValType {
    I32 = 0x7F,
    I64 = 0x7E,
    F32 = 0x7D,
    F64 = 0x7C,
    V128 = 0x7B,
    ExnRef = 0x69,
}

/// Deduplicated WebAssembly function signature `(params) -> (results)`.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct WasmFuncType {
    pub params: Vec<ValType>,
    pub results: Vec<ValType>,
}

/// Memory argument `(align_log2, offset)` for loads/stores.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct MemArg {
    pub align_log2: u32,
    pub offset: u32,
}

/// Typed intermediate WebAssembly instruction emitted by `emit.rs` and optimized by `opt_size.rs`.
#[derive(Clone, Debug, PartialEq)]
pub enum WasmOp {
    // Control flow
    Unreachable,
    Nop,
    BlockEmpty,
    BlockTyped(WasmBlockType),
    LoopEmpty,
    IfEmpty,
    Else,
    End,
    Br(u32),
    BrIf(u32),
    BrTable {
        targets: Vec<u32>,
        default: u32,
    },
    Return,
    /// Direct call (patched via `R_WASM_FUNCTION_INDEX_LEB` with symbol index `sym_idx`).
    Call {
        func_idx: u32,
        sym_idx: u32,
    },
    /// Tail call (requires `tail_call` feature).
    ReturnCall {
        func_idx: u32,
        sym_idx: u32,
    },
    /// Indirect call (patched via `R_WASM_TYPE_INDEX_LEB`).
    CallIndirect {
        type_idx: u32,
        table_sym_idx: Option<u32>,
    },
    /// Indirect tail call.
    ReturnCallIndirect {
        type_idx: u32,
        table_sym_idx: Option<u32>,
    },

    // Parametric
    Drop,
    Select,

    // Locals & globals
    LocalGet(u32),
    LocalSet(u32),
    LocalTee(u32),
    GlobalGet {
        global_idx: u32,
        sym_idx: u32,
    },
    GlobalSet {
        global_idx: u32,
        sym_idx: u32,
    },

    // Linear memory loads & stores
    I32Load(MemArg),
    I64Load(MemArg),
    F32Load(MemArg),
    F64Load(MemArg),
    I32Load8S(MemArg),
    I32Load8U(MemArg),
    I32Load16S(MemArg),
    I32Load16U(MemArg),
    I64Load8S(MemArg),
    I64Load8U(MemArg),
    I64Load16S(MemArg),
    I64Load16U(MemArg),
    I64Load32S(MemArg),
    I64Load32U(MemArg),
    I32Store(MemArg),
    I64Store(MemArg),
    F32Store(MemArg),
    F64Store(MemArg),
    I32Store8(MemArg),
    I32Store16(MemArg),
    I64Store8(MemArg),
    I64Store16(MemArg),
    I64Store32(MemArg),

    // Core memory size / grow & bulk memory
    MemorySize,
    MemoryGrow,
    MemoryCopy,
    MemoryFill,

    // Constants & relocatable symbol addresses
    I32Const(i32),
    I64Const(i64),
    F32Const(u32),
    F64Const(u64),
    /// Relocatable linear memory address (`i32.const` + `R_WASM_MEMORY_ADDR_SLEB`).
    I32ConstMemAddr {
        sym_idx: u32,
        addend: i32,
    },
    /// Relocatable indirect function table index (`i32.const` + `R_WASM_TABLE_INDEX_SLEB`).
    I32ConstTableIdx {
        sym_idx: u32,
    },

    // i32 comparisons
    I32Eqz,
    I32Eq,
    I32Ne,
    I32LtS,
    I32LtU,
    I32GtS,
    I32GtU,
    I32LeS,
    I32LeU,
    I32GeS,
    I32GeU,

    // i64 comparisons
    I64Eqz,
    I64Eq,
    I64Ne,
    I64LtS,
    I64LtU,
    I64GtS,
    I64GtU,
    I64LeS,
    I64LeU,
    I64GeS,
    I64GeU,

    // f32 comparisons
    F32Eq,
    F32Ne,
    F32Lt,
    F32Gt,
    F32Le,
    F32Ge,

    // f64 comparisons
    F64Eq,
    F64Ne,
    F64Lt,
    F64Gt,
    F64Le,
    F64Ge,

    // i32 arithmetic & bitwise
    I32Clz,
    I32Ctz,
    I32Popcnt,
    I32Add,
    I32Sub,
    I32Mul,
    I32DivS,
    I32DivU,
    I32RemS,
    I32RemU,
    I32And,
    I32Or,
    I32Xor,
    I32Shl,
    I32ShrS,
    I32ShrU,
    I32Rotl,
    I32Rotr,

    // i64 arithmetic & bitwise
    I64Clz,
    I64Ctz,
    I64Popcnt,
    I64Add,
    I64Sub,
    I64Mul,
    I64DivS,
    I64DivU,
    I64RemS,
    I64RemU,
    I64And,
    I64Or,
    I64Xor,
    I64Shl,
    I64ShrS,
    I64ShrU,
    I64Rotl,
    I64Rotr,

    // f32 arithmetic
    F32Abs,
    F32Neg,
    F32Ceil,
    F32Floor,
    F32Trunc,
    F32Nearest,
    F32Sqrt,
    F32Add,
    F32Sub,
    F32Mul,
    F32Div,
    F32Min,
    F32Max,
    F32Copysign,

    // f64 arithmetic
    F64Abs,
    F64Neg,
    F64Ceil,
    F64Floor,
    F64Trunc,
    F64Nearest,
    F64Sqrt,
    F64Add,
    F64Sub,
    F64Mul,
    F64Div,
    F64Min,
    F64Max,
    F64Copysign,

    // Conversions
    I32WrapI64,
    I32TruncF32S,
    I32TruncF32U,
    I32TruncF64S,
    I32TruncF64U,
    I64ExtendI32S,
    I64ExtendI32U,
    I64TruncF32S,
    I64TruncF32U,
    I64TruncF64S,
    I64TruncF64U,
    F32ConvertI32S,
    F32ConvertI32U,
    F32ConvertI64S,
    F32ConvertI64U,
    F32DemoteF64,
    F64ConvertI32S,
    F64ConvertI32U,
    F64ConvertI64S,
    F64ConvertI64U,
    F64PromoteF32,
    I32ReinterpretF32,
    I64ReinterpretF64,
    F32ReinterpretI32,
    F64ReinterpretI64,

    // Sign-extension operators
    I32Extend8S,
    I32Extend16S,
    I64Extend8S,
    I64Extend16S,
    I64Extend32S,

    // Saturating float-to-int conversions (0xFC)
    I32TruncSatF32S,
    I32TruncSatF32U,
    I32TruncSatF64S,
    I32TruncSatF64U,
    I64TruncSatF32S,
    I64TruncSatF32U,
    I64TruncSatF64S,
    I64TruncSatF64U,

    // Fixed-width & relaxed SIMD128 (0xFD)
    Simd(SimdOp),

    // Threads / atomics (0xFE)
    Atomic(AtomicOp),

    // Exception handling (`+exception-handling`: `try_table`, `throw`, `throw_ref`)
    Eh(EhOp),
}

/// Relocation entry in `"reloc.CODE"` or `"reloc.DATA"`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct WasmReloc {
    pub rtype: u8,
    pub offset: u32,
    pub index: u32,
    pub addend: Option<i32>,
}

/// Compiled function body ready for binary encoding.
#[derive(Clone, Debug)]
pub struct EncodedFunction {
    pub type_idx: u32,
    /// Non-parameter local variable types (in index order starting at `param_count`).
    pub locals: Vec<ValType>,
    /// Final optimized instruction sequence (excluding the trailing function `end`).
    pub ops: Vec<WasmOp>,
}

/// Data segment ready for binary encoding.
#[derive(Clone, Debug)]
pub struct EncodedDataSegment {
    pub name: String,
    pub align_log2: u32,
    pub flags: u32,
    pub bytes: Vec<u8>,
    /// Relocations relative to the start of this segment's `bytes`.
    pub relocs: Vec<DataSegReloc>,
}

/// Relocation inside a data segment (`offset` relative to start of segment bytes).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct DataSegReloc {
    pub rtype: u8,
    pub offset: u32,
    pub sym_idx: u32,
    pub addend: Option<i32>,
}

/// Linking v2 symbol table entry.
#[derive(Clone, Debug)]
pub enum WasmSymbol {
    Function {
        flags: u32,
        func_idx: u32,
        name: Option<String>,
    },
    Data {
        flags: u32,
        name: String,
        defined: Option<(u32, u32, u32)>, // (seg_idx, offset, size)
    },
    Global {
        flags: u32,
        global_idx: u32,
        name: Option<String>,
    },
    Table {
        flags: u32,
        table_idx: u32,
        name: Option<String>,
    },
    Event {
        flags: u32,
        event_idx: u32,
        name: Option<String>,
    },
}

/// Linking v2 init function entry (`WASM_INIT_FUNCS`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct WasmInitFunc {
    pub priority: u32,
    pub sym_idx: u32,
}

/// Linking v2 COMDAT group (`WASM_COMDAT_INFO`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WasmComdat {
    pub name: String,
    pub flags: u32,
    /// `(kind, index)` pairs (`0 = DATA`, `1 = FUNCTION`).
    pub syms: Vec<(u8, u32)>,
}

/// Imported external function entry.
#[derive(Clone, Debug)]
pub struct WasmFuncImport {
    pub module: String,
    pub name: String,
    pub type_idx: u32,
}

/// Complete relocatable Wasm `.o` object builder.
#[derive(Clone, Debug)]
pub struct WasmObjectBuilder {
    pub features: WasmFeatures,
    pub types: Vec<WasmFuncType>,
    type_dedup: FxHashMap<WasmFuncType, u32>,
    pub import_table: bool,
    pub import_stack_pointer: bool,
    pub func_imports: Vec<WasmFuncImport>,
    pub tag_imports: Vec<WasmTagImport>,
    pub defined_funcs: Vec<EncodedFunction>,
    pub defined_tags: Vec<WasmDefinedTag>,
    pub data_segments: Vec<EncodedDataSegment>,
    pub symbols: Vec<WasmSymbol>,
    pub init_funcs: Vec<WasmInitFunc>,
    pub comdats: Vec<WasmComdat>,
    pub custom_sections: Vec<(String, Vec<u8>)>,
}

impl WasmObjectBuilder {
    pub fn new(features: WasmFeatures) -> Self {
        Self {
            features,
            types: Vec::new(),
            type_dedup: FxHashMap::default(),
            import_table: false,
            import_stack_pointer: false,
            func_imports: Vec::new(),
            tag_imports: Vec::new(),
            defined_funcs: Vec::new(),
            defined_tags: Vec::new(),
            data_segments: Vec::new(),
            symbols: Vec::new(),
            init_funcs: Vec::new(),
            comdats: Vec::new(),
            custom_sections: Vec::new(),
        }
    }

    /// Interns a deduplicated function type and returns its 0-based type index.
    pub fn intern_type(&mut self, ty: WasmFuncType) -> u32 {
        if let Some(&idx) = self.type_dedup.get(&ty) {
            return idx;
        }
        let idx = self.types.len() as u32;
        self.type_dedup.insert(ty.clone(), idx);
        self.types.push(ty);
        idx
    }

    /// Serializes the complete relocatable WebAssembly `.o` binary.
    pub fn finish(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4096);
        out.extend_from_slice(&WASM_MAGIC_VERSION);

        let mut section_count: u32 = 0;

        // 1. Type section (id = 1)
        if !self.types.is_empty() {
            let mut sec = Vec::new();
            write_uleb128_u32(&mut sec, self.types.len() as u32);
            for ty in &self.types {
                sec.push(0x60); // functype
                write_uleb128_u32(&mut sec, ty.params.len() as u32);
                for &p in &ty.params {
                    sec.push(p as u8);
                }
                write_uleb128_u32(&mut sec, ty.results.len() as u32);
                for &r in &ty.results {
                    sec.push(r as u8);
                }
            }
            emit_section(&mut out, SEC_TYPE, &sec);
            section_count += 1;
        }

        // 2. Import section (id = 2)
        // Always import `env.__linear_memory`, plus optional table, stack pointer, and extern funcs.
        {
            let mut sec = Vec::new();
            let import_count = 1u32
                + u32::from(self.import_table)
                + u32::from(self.import_stack_pointer)
                + self.func_imports.len() as u32
                + self.tag_imports.len() as u32;
            write_uleb128_u32(&mut sec, import_count);

            // env.__linear_memory (shared memory when `+atomics`, unshared min=0 otherwise)
            write_wasm_str(&mut sec, "env");
            write_wasm_str(&mut sec, "__linear_memory");
            sec.push(0x02); // memory import
            if self.features.atomics {
                sec.push(0x03); // limits: has_max | shared
                write_uleb128_u32(&mut sec, 0);
                write_uleb128_u32(&mut sec, 65536);
            } else {
                sec.push(0x00); // limits: min only
                write_uleb128_u32(&mut sec, 0);
            }

            // env.__indirect_function_table (funcref table min=0)
            if self.import_table {
                write_wasm_str(&mut sec, "env");
                write_wasm_str(&mut sec, "__indirect_function_table");
                sec.push(0x01); // table import
                sec.push(0x70); // funcref
                sec.push(0x00); // limits: min only
                write_uleb128_u32(&mut sec, 0);
            }

            // env.__stack_pointer (mutable i32 global)
            if self.import_stack_pointer {
                write_wasm_str(&mut sec, "env");
                write_wasm_str(&mut sec, "__stack_pointer");
                sec.push(0x03); // global import
                sec.push(ValType::I32 as u8);
                sec.push(0x01); // mutable
            }

            // External function imports
            for imp in &self.func_imports {
                write_wasm_str(&mut sec, &imp.module);
                write_wasm_str(&mut sec, &imp.name);
                sec.push(0x00); // function import
                write_uleb128_u32(&mut sec, imp.type_idx);
            }

            // External exception tag imports (kind = 0x04)
            for tag_imp in &self.tag_imports {
                encode_tag_import(tag_imp, &mut sec);
            }

            emit_section(&mut out, SEC_IMPORT, &sec);
            section_count += 1;
        }

        // 3. Function section (id = 3)
        if !self.defined_funcs.is_empty() {
            let mut sec = Vec::new();
            write_uleb128_u32(&mut sec, self.defined_funcs.len() as u32);
            for f in &self.defined_funcs {
                write_uleb128_u32(&mut sec, f.type_idx);
            }
            emit_section(&mut out, SEC_FUNCTION, &sec);
            section_count += 1;
        }

        // 3b. Tag section (id = 13; spec order: after Memory(5)/Function(3), before Global(6)/Code(10))
        if !self.defined_tags.is_empty() {
            let sec = encode_tag_section(&self.defined_tags);
            emit_section(&mut out, SEC_TAG, &sec);
            section_count += 1;
        }

        // 4. Code section (id = 10)
        let mut code_sec_index: Option<u32> = None;
        let mut code_relocs: Vec<WasmReloc> = Vec::new();
        if !self.defined_funcs.is_empty() {
            let mut sec = Vec::new();
            write_uleb128_u32(&mut sec, self.defined_funcs.len() as u32);
            for f in &self.defined_funcs {
                let mut body = Vec::with_capacity(f.ops.len() * 2 + 16);
                let mut body_relocs = Vec::new();

                // Run-length encode local declarations.
                let mut groups: Vec<(u32, ValType)> = Vec::new();
                for &vt in &f.locals {
                    if let Some(last) = groups.last_mut()
                        && last.1 == vt
                    {
                        last.0 += 1;
                    } else {
                        groups.push((1, vt));
                    }
                }
                write_uleb128_u32(&mut body, groups.len() as u32);
                for (cnt, vt) in groups {
                    write_uleb128_u32(&mut body, cnt);
                    body.push(vt as u8);
                }

                // Encode instructions, recording body-relative relocations.
                for op in &f.ops {
                    encode_op(op, &mut body, &mut body_relocs);
                }
                body.push(0x0B); // function end

                write_uleb128_u32(&mut sec, body.len() as u32);
                let body_base = sec.len() as u32;
                sec.extend_from_slice(&body);
                for mut r in body_relocs {
                    r.offset += body_base;
                    code_relocs.push(r);
                }
            }
            code_sec_index = Some(section_count);
            emit_section(&mut out, SEC_CODE, &sec);
            section_count += 1;
        }

        // 5. Data section (id = 11)
        let mut data_sec_index: Option<u32> = None;
        let mut data_relocs: Vec<WasmReloc> = Vec::new();
        if !self.data_segments.is_empty() {
            let mut sec = Vec::new();
            write_uleb128_u32(&mut sec, self.data_segments.len() as u32);
            let mut running_offset: u32 = 0;
            for seg in &self.data_segments {
                let align = 1u32.checked_shl(seg.align_log2).unwrap_or(1).max(1);
                running_offset = (running_offset + align - 1) & !(align - 1);

                sec.push(0x00); // active segment, memory 0
                sec.push(0x41); // i32.const
                write_sleb128_i32(&mut sec, running_offset as i32);
                sec.push(0x0B); // end init expr
                write_uleb128_u32(&mut sec, seg.bytes.len() as u32);
                let bytes_base = sec.len() as u32;
                sec.extend_from_slice(&seg.bytes);
                for r in &seg.relocs {
                    data_relocs.push(WasmReloc {
                        rtype: r.rtype,
                        offset: bytes_base + r.offset,
                        index: r.sym_idx,
                        addend: r.addend,
                    });
                }
                running_offset = running_offset.saturating_add(seg.bytes.len() as u32);
            }
            data_sec_index = Some(section_count);
            emit_section(&mut out, SEC_DATA, &sec);
            section_count += 1;
        }

        // 6. Custom section "linking" (version 2)
        {
            let mut linking = Vec::new();
            write_uleb128_u32(&mut linking, 2); // linking metadata version 2

            // WASM_SEGMENT_INFO (5)
            if !self.data_segments.is_empty() {
                let mut sub = Vec::new();
                write_uleb128_u32(&mut sub, self.data_segments.len() as u32);
                for seg in &self.data_segments {
                    write_wasm_str(&mut sub, &seg.name);
                    write_uleb128_u32(&mut sub, seg.align_log2);
                    write_uleb128_u32(&mut sub, seg.flags);
                }
                emit_subsection(&mut linking, WASM_SEGMENT_INFO, &sub);
            }

            // WASM_INIT_FUNCS (6)
            if !self.init_funcs.is_empty() {
                let mut sub = Vec::new();
                write_uleb128_u32(&mut sub, self.init_funcs.len() as u32);
                for init in &self.init_funcs {
                    write_uleb128_u32(&mut sub, init.priority);
                    write_uleb128_u32(&mut sub, init.sym_idx);
                }
                emit_subsection(&mut linking, WASM_INIT_FUNCS, &sub);
            }

            // WASM_COMDAT_INFO (7)
            if !self.comdats.is_empty() {
                let mut sub = Vec::new();
                write_uleb128_u32(&mut sub, self.comdats.len() as u32);
                for c in &self.comdats {
                    write_wasm_str(&mut sub, &c.name);
                    write_uleb128_u32(&mut sub, c.flags);
                    write_uleb128_u32(&mut sub, c.syms.len() as u32);
                    for &(kind, idx) in &c.syms {
                        sub.push(kind);
                        write_uleb128_u32(&mut sub, idx);
                    }
                }
                emit_subsection(&mut linking, WASM_COMDAT_INFO, &sub);
            }

            // WASM_SYMBOL_TABLE (8)
            {
                let mut sub = Vec::new();
                write_uleb128_u32(&mut sub, self.symbols.len() as u32);
                for sym in &self.symbols {
                    match sym {
                        WasmSymbol::Function {
                            flags,
                            func_idx,
                            name,
                        } => {
                            sub.push(SYMTAB_FUNCTION);
                            write_uleb128_u32(&mut sub, *flags);
                            write_uleb128_u32(&mut sub, *func_idx);
                            let is_undef = (*flags & WASM_SYM_UNDEFINED) != 0;
                            let explicit = (*flags & WASM_SYM_EXPLICIT_NAME) != 0;
                            if !is_undef || explicit {
                                write_wasm_str(&mut sub, name.as_deref().unwrap_or(""));
                            }
                        }
                        WasmSymbol::Data {
                            flags,
                            name,
                            defined,
                        } => {
                            sub.push(SYMTAB_DATA);
                            write_uleb128_u32(&mut sub, *flags);
                            write_wasm_str(&mut sub, name);
                            if let Some((seg_idx, offset, size)) = *defined {
                                write_uleb128_u32(&mut sub, seg_idx);
                                write_uleb128_u32(&mut sub, offset);
                                write_uleb128_u32(&mut sub, size);
                            }
                        }
                        WasmSymbol::Global {
                            flags,
                            global_idx,
                            name,
                        } => {
                            sub.push(SYMTAB_GLOBAL);
                            write_uleb128_u32(&mut sub, *flags);
                            write_uleb128_u32(&mut sub, *global_idx);
                            let is_undef = (*flags & WASM_SYM_UNDEFINED) != 0;
                            let explicit = (*flags & WASM_SYM_EXPLICIT_NAME) != 0;
                            if !is_undef || explicit {
                                write_wasm_str(&mut sub, name.as_deref().unwrap_or(""));
                            }
                        }
                        WasmSymbol::Table {
                            flags,
                            table_idx,
                            name,
                        } => {
                            sub.push(SYMTAB_TABLE);
                            write_uleb128_u32(&mut sub, *flags);
                            write_uleb128_u32(&mut sub, *table_idx);
                            let is_undef = (*flags & WASM_SYM_UNDEFINED) != 0;
                            let explicit = (*flags & WASM_SYM_EXPLICIT_NAME) != 0;
                            if !is_undef || explicit {
                                write_wasm_str(&mut sub, name.as_deref().unwrap_or(""));
                            }
                        }
                        WasmSymbol::Event {
                            flags,
                            event_idx,
                            name,
                        } => {
                            encode_event_symbol(*flags, *event_idx, name.as_deref(), &mut sub);
                        }
                    }
                }
                emit_subsection(&mut linking, WASM_SYMBOL_TABLE, &sub);
            }

            emit_custom_section(&mut out, "linking", &linking);
            let _ = section_count;
        }

        // 7. Custom section "reloc.CODE"
        if let Some(csec) = code_sec_index
            && !code_relocs.is_empty()
        {
            emit_reloc_section(&mut out, "reloc.CODE", csec, &code_relocs);
        }

        // 8. Custom section "reloc.DATA"
        if let Some(dsec) = data_sec_index
            && !data_relocs.is_empty()
        {
            emit_reloc_section(&mut out, "reloc.DATA", dsec, &data_relocs);
        }

        // 9. Custom section "target_features"
        {
            let mut feats: Vec<&'static str> = Vec::new();
            if self.features.mutable_globals {
                feats.push("mutable-globals");
            }
            if self.features.sign_ext {
                feats.push("sign-ext");
            }
            if self.features.nontrapping_fptoint {
                feats.push("nontrapping-fptoint");
            }
            if self.features.bulk_memory {
                feats.push("bulk-memory");
            }
            if self.features.multivalue {
                feats.push("multivalue");
            }
            if self.features.simd128 {
                feats.push("simd128");
            }
            if self.features.reference_types {
                feats.push("reference-types");
            }
            if self.features.tail_call {
                feats.push("tail-call");
            }
            if self.features.relaxed_simd {
                feats.push("relaxed-simd");
            }
            if self.features.atomics {
                feats.push("atomics");
            }
            if self.features.exception_handling {
                feats.push("exception-handling");
            }
            if !feats.is_empty() {
                let mut tf = Vec::new();
                write_uleb128_u32(&mut tf, feats.len() as u32);
                for f in feats {
                    tf.push(b'+');
                    write_wasm_str(&mut tf, f);
                }
                emit_custom_section(&mut out, "target_features", &tf);
            }
        }

        // 10. Extra custom sections (e.g. `.wzir` for lazy stubs)
        for (name, payload) in &self.custom_sections {
            emit_custom_section(&mut out, name, payload);
        }

        out
    }
}

/// Maps `wz_ir::Linkage` + `wz_ir::Visibility` to Linking v2 symbol flags.
pub fn symbol_flags(linkage: Linkage, visibility: Visibility, is_defined: bool) -> u32 {
    let mut flags = 0u32;
    if !is_defined {
        flags |= WASM_SYM_UNDEFINED;
    } else {
        match linkage {
            Linkage::Internal | Linkage::Private => {
                flags |= WASM_SYM_BINDING_LOCAL;
            }
            Linkage::WeakAny | Linkage::WeakOdr | Linkage::LinkOnceAny | Linkage::LinkOnceOdr => {
                flags |= WASM_SYM_BINDING_WEAK;
            }
            Linkage::External | Linkage::Common | Linkage::AvailableExternally => {}
        }
    }
    if visibility == Visibility::Hidden {
        flags |= WASM_SYM_VISIBILITY_HIDDEN;
    }
    flags
}

fn emit_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    write_uleb128_u32(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

fn emit_custom_section(out: &mut Vec<u8>, name: &str, payload: &[u8]) {
    let mut body = Vec::with_capacity(name.len() + 5 + payload.len());
    write_wasm_str(&mut body, name);
    body.extend_from_slice(payload);
    emit_section(out, SEC_CUSTOM, &body);
}

fn emit_subsection(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    write_uleb128_u32(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

fn emit_reloc_section(out: &mut Vec<u8>, name: &str, sec_idx: u32, relocs: &[WasmReloc]) {
    let mut payload = Vec::with_capacity(16 + relocs.len() * 12);
    write_uleb128_u32(&mut payload, sec_idx);
    write_uleb128_u32(&mut payload, relocs.len() as u32);
    for r in relocs {
        payload.push(r.rtype);
        write_uleb128_u32(&mut payload, r.offset);
        write_uleb128_u32(&mut payload, r.index);
        if let Some(addend) = r.addend {
            write_sleb128_i32(&mut payload, addend);
        }
    }
    emit_custom_section(out, name, &payload);
}

pub fn write_wasm_str(out: &mut Vec<u8>, s: &str) {
    write_uleb128_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn encode_memarg(out: &mut Vec<u8>, arg: MemArg) {
    write_uleb128_u32(out, arg.align_log2);
    write_uleb128_u32(out, arg.offset);
}

fn encode_op(op: &WasmOp, out: &mut Vec<u8>, relocs: &mut Vec<WasmReloc>) {
    match *op {
        WasmOp::Unreachable => out.push(0x00),
        WasmOp::Nop => out.push(0x01),
        WasmOp::BlockEmpty => {
            out.push(0x02);
            out.push(0x40);
        }
        WasmOp::BlockTyped(bt) => {
            out.push(0x02);
            encode_block_type(bt, out, relocs);
        }
        WasmOp::LoopEmpty => {
            out.push(0x03);
            out.push(0x40);
        }
        WasmOp::IfEmpty => {
            out.push(0x04);
            out.push(0x40);
        }
        WasmOp::Else => out.push(0x05),
        WasmOp::End => out.push(0x0B),
        WasmOp::Br(depth) => {
            out.push(0x0C);
            write_uleb128_u32(out, depth);
        }
        WasmOp::BrIf(depth) => {
            out.push(0x0D);
            write_uleb128_u32(out, depth);
        }
        WasmOp::BrTable {
            ref targets,
            default,
        } => {
            out.push(0x0E);
            write_uleb128_u32(out, targets.len() as u32);
            for &t in targets {
                write_uleb128_u32(out, t);
            }
            write_uleb128_u32(out, default);
        }
        WasmOp::Return => out.push(0x0F),
        WasmOp::Call { func_idx, sym_idx } => {
            out.push(0x10);
            let off = out.len() as u32;
            write_fixed_uleb32(out, func_idx);
            relocs.push(WasmReloc {
                rtype: R_WASM_FUNCTION_INDEX_LEB,
                offset: off,
                index: sym_idx,
                addend: None,
            });
        }
        WasmOp::ReturnCall { func_idx, sym_idx } => {
            out.push(0x12);
            let off = out.len() as u32;
            write_fixed_uleb32(out, func_idx);
            relocs.push(WasmReloc {
                rtype: R_WASM_FUNCTION_INDEX_LEB,
                offset: off,
                index: sym_idx,
                addend: None,
            });
        }
        WasmOp::CallIndirect {
            type_idx,
            table_sym_idx,
        } => {
            out.push(0x11);
            let type_off = out.len() as u32;
            write_fixed_uleb32(out, type_idx);
            relocs.push(WasmReloc {
                rtype: R_WASM_TYPE_INDEX_LEB,
                offset: type_off,
                index: type_idx,
                addend: None,
            });
            if let Some(tsym) = table_sym_idx {
                let tbl_off = out.len() as u32;
                write_fixed_uleb32(out, 0);
                relocs.push(WasmReloc {
                    rtype: R_WASM_TABLE_NUMBER_LEB,
                    offset: tbl_off,
                    index: tsym,
                    addend: None,
                });
            } else {
                out.push(0x00);
            }
        }
        WasmOp::ReturnCallIndirect {
            type_idx,
            table_sym_idx,
        } => {
            out.push(0x13);
            let type_off = out.len() as u32;
            write_fixed_uleb32(out, type_idx);
            relocs.push(WasmReloc {
                rtype: R_WASM_TYPE_INDEX_LEB,
                offset: type_off,
                index: type_idx,
                addend: None,
            });
            if let Some(tsym) = table_sym_idx {
                let tbl_off = out.len() as u32;
                write_fixed_uleb32(out, 0);
                relocs.push(WasmReloc {
                    rtype: R_WASM_TABLE_NUMBER_LEB,
                    offset: tbl_off,
                    index: tsym,
                    addend: None,
                });
            } else {
                out.push(0x00);
            }
        }

        WasmOp::Drop => out.push(0x1A),
        WasmOp::Select => out.push(0x1B),

        WasmOp::LocalGet(idx) => {
            out.push(0x20);
            write_uleb128_u32(out, idx);
        }
        WasmOp::LocalSet(idx) => {
            out.push(0x21);
            write_uleb128_u32(out, idx);
        }
        WasmOp::LocalTee(idx) => {
            out.push(0x22);
            write_uleb128_u32(out, idx);
        }
        WasmOp::GlobalGet {
            global_idx,
            sym_idx,
        } => {
            out.push(0x23);
            let off = out.len() as u32;
            write_fixed_uleb32(out, global_idx);
            relocs.push(WasmReloc {
                rtype: R_WASM_GLOBAL_INDEX_LEB,
                offset: off,
                index: sym_idx,
                addend: None,
            });
        }
        WasmOp::GlobalSet {
            global_idx,
            sym_idx,
        } => {
            out.push(0x24);
            let off = out.len() as u32;
            write_fixed_uleb32(out, global_idx);
            relocs.push(WasmReloc {
                rtype: R_WASM_GLOBAL_INDEX_LEB,
                offset: off,
                index: sym_idx,
                addend: None,
            });
        }

        WasmOp::I32Load(m) => {
            out.push(0x28);
            encode_memarg(out, m);
        }
        WasmOp::I64Load(m) => {
            out.push(0x29);
            encode_memarg(out, m);
        }
        WasmOp::F32Load(m) => {
            out.push(0x2A);
            encode_memarg(out, m);
        }
        WasmOp::F64Load(m) => {
            out.push(0x2B);
            encode_memarg(out, m);
        }
        WasmOp::I32Load8S(m) => {
            out.push(0x2C);
            encode_memarg(out, m);
        }
        WasmOp::I32Load8U(m) => {
            out.push(0x2D);
            encode_memarg(out, m);
        }
        WasmOp::I32Load16S(m) => {
            out.push(0x2E);
            encode_memarg(out, m);
        }
        WasmOp::I32Load16U(m) => {
            out.push(0x2F);
            encode_memarg(out, m);
        }
        WasmOp::I64Load8S(m) => {
            out.push(0x30);
            encode_memarg(out, m);
        }
        WasmOp::I64Load8U(m) => {
            out.push(0x31);
            encode_memarg(out, m);
        }
        WasmOp::I64Load16S(m) => {
            out.push(0x32);
            encode_memarg(out, m);
        }
        WasmOp::I64Load16U(m) => {
            out.push(0x33);
            encode_memarg(out, m);
        }
        WasmOp::I64Load32S(m) => {
            out.push(0x34);
            encode_memarg(out, m);
        }
        WasmOp::I64Load32U(m) => {
            out.push(0x35);
            encode_memarg(out, m);
        }
        WasmOp::I32Store(m) => {
            out.push(0x36);
            encode_memarg(out, m);
        }
        WasmOp::I64Store(m) => {
            out.push(0x37);
            encode_memarg(out, m);
        }
        WasmOp::F32Store(m) => {
            out.push(0x38);
            encode_memarg(out, m);
        }
        WasmOp::F64Store(m) => {
            out.push(0x39);
            encode_memarg(out, m);
        }
        WasmOp::I32Store8(m) => {
            out.push(0x3A);
            encode_memarg(out, m);
        }
        WasmOp::I32Store16(m) => {
            out.push(0x3B);
            encode_memarg(out, m);
        }
        WasmOp::I64Store8(m) => {
            out.push(0x3C);
            encode_memarg(out, m);
        }
        WasmOp::I64Store16(m) => {
            out.push(0x3D);
            encode_memarg(out, m);
        }
        WasmOp::I64Store32(m) => {
            out.push(0x3E);
            encode_memarg(out, m);
        }

        WasmOp::MemorySize => out.extend_from_slice(&[0x3F, 0x00]),
        WasmOp::MemoryGrow => out.extend_from_slice(&[0x40, 0x00]),
        WasmOp::MemoryCopy => out.extend_from_slice(&[0xFC, 0x0A, 0x00, 0x00]),
        WasmOp::MemoryFill => out.extend_from_slice(&[0xFC, 0x0B, 0x00]),

        WasmOp::I32Const(v) => {
            out.push(0x41);
            write_sleb128_i32(out, v);
        }
        WasmOp::I64Const(v) => {
            out.push(0x42);
            write_sleb128_i64(out, v);
        }
        WasmOp::F32Const(bits) => {
            out.push(0x43);
            out.extend_from_slice(&bits.to_le_bytes());
        }
        WasmOp::F64Const(bits) => {
            out.push(0x44);
            out.extend_from_slice(&bits.to_le_bytes());
        }
        WasmOp::I32ConstMemAddr { sym_idx, addend } => {
            out.push(0x41);
            let off = out.len() as u32;
            write_fixed_sleb32(out, addend);
            relocs.push(WasmReloc {
                rtype: R_WASM_MEMORY_ADDR_SLEB,
                offset: off,
                index: sym_idx,
                addend: Some(addend),
            });
        }
        WasmOp::I32ConstTableIdx { sym_idx } => {
            out.push(0x41);
            let off = out.len() as u32;
            write_fixed_sleb32(out, 0);
            relocs.push(WasmReloc {
                rtype: R_WASM_TABLE_INDEX_SLEB,
                offset: off,
                index: sym_idx,
                addend: None,
            });
        }

        WasmOp::I32Eqz => out.push(0x45),
        WasmOp::I32Eq => out.push(0x46),
        WasmOp::I32Ne => out.push(0x47),
        WasmOp::I32LtS => out.push(0x48),
        WasmOp::I32LtU => out.push(0x49),
        WasmOp::I32GtS => out.push(0x4A),
        WasmOp::I32GtU => out.push(0x4B),
        WasmOp::I32LeS => out.push(0x4C),
        WasmOp::I32LeU => out.push(0x4D),
        WasmOp::I32GeS => out.push(0x4E),
        WasmOp::I32GeU => out.push(0x4F),

        WasmOp::I64Eqz => out.push(0x50),
        WasmOp::I64Eq => out.push(0x51),
        WasmOp::I64Ne => out.push(0x52),
        WasmOp::I64LtS => out.push(0x53),
        WasmOp::I64LtU => out.push(0x54),
        WasmOp::I64GtS => out.push(0x55),
        WasmOp::I64GtU => out.push(0x56),
        WasmOp::I64LeS => out.push(0x57),
        WasmOp::I64LeU => out.push(0x58),
        WasmOp::I64GeS => out.push(0x59),
        WasmOp::I64GeU => out.push(0x5A),

        WasmOp::F32Eq => out.push(0x5B),
        WasmOp::F32Ne => out.push(0x5C),
        WasmOp::F32Lt => out.push(0x5D),
        WasmOp::F32Gt => out.push(0x5E),
        WasmOp::F32Le => out.push(0x5F),
        WasmOp::F32Ge => out.push(0x60),

        WasmOp::F64Eq => out.push(0x61),
        WasmOp::F64Ne => out.push(0x62),
        WasmOp::F64Lt => out.push(0x63),
        WasmOp::F64Gt => out.push(0x64),
        WasmOp::F64Le => out.push(0x65),
        WasmOp::F64Ge => out.push(0x66),

        WasmOp::I32Clz => out.push(0x67),
        WasmOp::I32Ctz => out.push(0x68),
        WasmOp::I32Popcnt => out.push(0x69),
        WasmOp::I32Add => out.push(0x6A),
        WasmOp::I32Sub => out.push(0x6B),
        WasmOp::I32Mul => out.push(0x6C),
        WasmOp::I32DivS => out.push(0x6D),
        WasmOp::I32DivU => out.push(0x6E),
        WasmOp::I32RemS => out.push(0x6F),
        WasmOp::I32RemU => out.push(0x70),
        WasmOp::I32And => out.push(0x71),
        WasmOp::I32Or => out.push(0x72),
        WasmOp::I32Xor => out.push(0x73),
        WasmOp::I32Shl => out.push(0x74),
        WasmOp::I32ShrS => out.push(0x75),
        WasmOp::I32ShrU => out.push(0x76),
        WasmOp::I32Rotl => out.push(0x77),
        WasmOp::I32Rotr => out.push(0x78),

        WasmOp::I64Clz => out.push(0x79),
        WasmOp::I64Ctz => out.push(0x7A),
        WasmOp::I64Popcnt => out.push(0x7B),
        WasmOp::I64Add => out.push(0x7C),
        WasmOp::I64Sub => out.push(0x7D),
        WasmOp::I64Mul => out.push(0x7E),
        WasmOp::I64DivS => out.push(0x7F),
        WasmOp::I64DivU => out.push(0x80),
        WasmOp::I64RemS => out.push(0x81),
        WasmOp::I64RemU => out.push(0x82),
        WasmOp::I64And => out.push(0x83),
        WasmOp::I64Or => out.push(0x84),
        WasmOp::I64Xor => out.push(0x85),
        WasmOp::I64Shl => out.push(0x86),
        WasmOp::I64ShrS => out.push(0x87),
        WasmOp::I64ShrU => out.push(0x88),
        WasmOp::I64Rotl => out.push(0x89),
        WasmOp::I64Rotr => out.push(0x8A),

        WasmOp::F32Abs => out.push(0x8B),
        WasmOp::F32Neg => out.push(0x8C),
        WasmOp::F32Ceil => out.push(0x8D),
        WasmOp::F32Floor => out.push(0x8E),
        WasmOp::F32Trunc => out.push(0x8F),
        WasmOp::F32Nearest => out.push(0x90),
        WasmOp::F32Sqrt => out.push(0x91),
        WasmOp::F32Add => out.push(0x92),
        WasmOp::F32Sub => out.push(0x93),
        WasmOp::F32Mul => out.push(0x94),
        WasmOp::F32Div => out.push(0x95),
        WasmOp::F32Min => out.push(0x96),
        WasmOp::F32Max => out.push(0x97),
        WasmOp::F32Copysign => out.push(0x98),

        WasmOp::F64Abs => out.push(0x99),
        WasmOp::F64Neg => out.push(0x9A),
        WasmOp::F64Ceil => out.push(0x9B),
        WasmOp::F64Floor => out.push(0x9C),
        WasmOp::F64Trunc => out.push(0x9D),
        WasmOp::F64Nearest => out.push(0x9E),
        WasmOp::F64Sqrt => out.push(0x9F),
        WasmOp::F64Add => out.push(0xA0),
        WasmOp::F64Sub => out.push(0xA1),
        WasmOp::F64Mul => out.push(0xA2),
        WasmOp::F64Div => out.push(0xA3),
        WasmOp::F64Min => out.push(0xA4),
        WasmOp::F64Max => out.push(0xA5),
        WasmOp::F64Copysign => out.push(0xA6),

        WasmOp::I32WrapI64 => out.push(0xA7),
        WasmOp::I32TruncF32S => out.push(0xA8),
        WasmOp::I32TruncF32U => out.push(0xA9),
        WasmOp::I32TruncF64S => out.push(0xAA),
        WasmOp::I32TruncF64U => out.push(0xAB),
        WasmOp::I64ExtendI32S => out.push(0xAC),
        WasmOp::I64ExtendI32U => out.push(0xAD),
        WasmOp::I64TruncF32S => out.push(0xAE),
        WasmOp::I64TruncF32U => out.push(0xAF),
        WasmOp::I64TruncF64S => out.push(0xB0),
        WasmOp::I64TruncF64U => out.push(0xB1),
        WasmOp::F32ConvertI32S => out.push(0xB2),
        WasmOp::F32ConvertI32U => out.push(0xB3),
        WasmOp::F32ConvertI64S => out.push(0xB4),
        WasmOp::F32ConvertI64U => out.push(0xB5),
        WasmOp::F32DemoteF64 => out.push(0xB6),
        WasmOp::F64ConvertI32S => out.push(0xB7),
        WasmOp::F64ConvertI32U => out.push(0xB8),
        WasmOp::F64ConvertI64S => out.push(0xB9),
        WasmOp::F64ConvertI64U => out.push(0xBA),
        WasmOp::F64PromoteF32 => out.push(0xBB),
        WasmOp::I32ReinterpretF32 => out.push(0xBC),
        WasmOp::I64ReinterpretF64 => out.push(0xBD),
        WasmOp::F32ReinterpretI32 => out.push(0xBE),
        WasmOp::F64ReinterpretI64 => out.push(0xBF),

        WasmOp::I32Extend8S => out.push(0xC0),
        WasmOp::I32Extend16S => out.push(0xC1),
        WasmOp::I64Extend8S => out.push(0xC2),
        WasmOp::I64Extend16S => out.push(0xC3),
        WasmOp::I64Extend32S => out.push(0xC4),

        WasmOp::I32TruncSatF32S => out.extend_from_slice(&[0xFC, 0x00]),
        WasmOp::I32TruncSatF32U => out.extend_from_slice(&[0xFC, 0x01]),
        WasmOp::I32TruncSatF64S => out.extend_from_slice(&[0xFC, 0x02]),
        WasmOp::I32TruncSatF64U => out.extend_from_slice(&[0xFC, 0x03]),
        WasmOp::I64TruncSatF32S => out.extend_from_slice(&[0xFC, 0x04]),
        WasmOp::I64TruncSatF32U => out.extend_from_slice(&[0xFC, 0x05]),
        WasmOp::I64TruncSatF64S => out.extend_from_slice(&[0xFC, 0x06]),
        WasmOp::I64TruncSatF64U => out.extend_from_slice(&[0xFC, 0x07]),

        WasmOp::Simd(ref sop) => encode_simd_op(sop, out),
        WasmOp::Atomic(ref aop) => encode_atomic_op(aop, out),
        WasmOp::Eh(ref eop) => encode_eh_op(eop, out, relocs),
    }
}

/// Emits a minimal valid relocatable Wasm `.o` carrying a deferred `.wzir` payload
/// and sentinel marker data symbol.
pub fn emit_lazy_stub_object(sentinel_name: &str, wzlt_bytes: &[u8]) -> Vec<u8> {
    let mut builder = WasmObjectBuilder::new(WasmFeatures::baseline());
    builder.data_segments.push(EncodedDataSegment {
        name: ".rodata".to_owned(),
        align_log2: 3,
        flags: 0,
        bytes: vec![0u8; 8],
        relocs: Vec::new(),
    });
    builder.symbols.push(WasmSymbol::Data {
        flags: 0,
        name: sentinel_name.to_owned(),
        defined: Some((0, 0, 8)),
    });
    if !wzlt_bytes.is_empty() {
        builder
            .custom_sections
            .push((".wzir".to_owned(), wzlt_bytes.to_vec()));
    }
    builder.finish()
}
