//! Stackified WebAssembly expression emitter, linear memory shadow-stack frame
//! layout, and full `wz-ir` instruction lowerer for `wasm32`.

mod fp_mem;
mod int_ops;
mod stackify;

use rustc_hash::FxHashSet;
use stackify::compute_inlineable_values;
use wz_ir::{
    BlockId, CallTarget, ConstData, DataId, DataRelocKind, FCmpPred, FuncEntry, Function,
    GlobalRef, ICmpPred, Inst, InstFlags, InstId, Linkage, Module, Opcode, TypeId, ValueFlags,
    ValueId,
};
use wz_target::{Arch, CpuFeatures, OptLevel, WasmFeatures};

use crate::WasmError;
use crate::cfg::{CfgLabel, CfgOp, structurize_function};
use crate::encode::{
    DataSegReloc, EncodedDataSegment, EncodedFunction, R_WASM_MEMORY_ADDR_I32,
    R_WASM_TABLE_INDEX_I32, ValType, WASM_SYM_EXPLICIT_NAME, WASM_SYM_UNDEFINED, WasmFuncImport,
    WasmFuncType, WasmObjectBuilder, WasmOp, WasmSymbol, symbol_flags,
};
use crate::opt_size::{optimize_function_locals, plan_data_segments};

/// Maximum recursive inlining depth for single-use stackified expressions.
const MAX_INLINE_DEPTH: usize = 16;

/// Maps a `wz-ir` `TypeId` to its flattened sequence of WebAssembly value types.
pub(crate) fn lower_type(ty: TypeId) -> Result<Vec<ValType>, WasmError> {
    if ty.is_void() {
        return Ok(Vec::new());
    }
    match ty {
        TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::PTR => Ok(vec![ValType::I32]),
        TypeId::I64 => Ok(vec![ValType::I64]),
        TypeId::I128 => Ok(vec![ValType::I64, ValType::I64]),
        TypeId::F32 => Ok(vec![ValType::F32]),
        TypeId::F64 => Ok(vec![ValType::F64]),
        TypeId::F16 | TypeId::F128 | TypeId::TOKEN => Err(WasmError::Unsupported(format!(
            "unsupported wasm32 scalar type `{ty}`"
        ))),
        other => {
            if let Some((a, b)) = other.pair_elements() {
                let mut v = lower_type(a)?;
                v.extend(lower_type(b)?);
                Ok(v)
            } else if let Some((elem, count)) = other.multi_elements() {
                let one = lower_type(elem)?;
                let mut v = Vec::with_capacity(one.len() * count as usize);
                for _ in 0..count {
                    v.extend_from_slice(&one);
                }
                Ok(v)
            } else if other.is_vec() {
                Err(WasmError::Unsupported(format!(
                    "SIMD vector type `{other}` is not yet lowered by wz-wasm"
                )))
            } else {
                Err(WasmError::InvalidIr(format!("invalid TypeId `{other}`")))
            }
        }
    }
}

fn lower_signature(sig: &wz_ir::Signature) -> Result<WasmFuncType, WasmError> {
    let mut params = Vec::with_capacity(sig.params.len());
    for &p in &sig.params {
        params.extend(lower_type(p)?);
    }
    let mut results = Vec::with_capacity(sig.returns.len());
    for &r in &sig.returns {
        results.extend(lower_type(r)?);
    }
    Ok(WasmFuncType { params, results })
}

/// Module-wide index tables built once before lowering functions.
pub(super) struct ModuleEnv {
    pub(super) features: WasmFeatures,
    opt_level: OptLevel,
    /// `FuncId.index()` -> Wasm function index (`0..num_externs` imported, then defined).
    func_wasm_idx: Vec<u32>,
    /// `FuncId.index()` -> Linking v2 symbol table index.
    func_sym_idx: Vec<u32>,
    /// `DataId.index()` -> Linking v2 symbol table index.
    data_sym_idx: Vec<u32>,
    /// Linking v2 symbol table index for `env.__stack_pointer` (global 0), if imported.
    stack_pointer_sym: Option<u32>,
    /// Linking v2 symbol table index for `env.__indirect_function_table` (table 0), if imported.
    table_sym: Option<u32>,
}

/// Compiles an entire `wz_ir::Module` into a relocatable WebAssembly `.o` byte vector.
pub fn compile_module_impl(
    module: &Module,
    extern_data: &FxHashSet<DataId>,
    _pic: bool,
    opt_level: OptLevel,
) -> Result<Vec<u8>, WasmError> {
    if module.target.arch != Arch::Wasm32 {
        return Err(WasmError::Unsupported(format!(
            "wz-wasm requires Arch::Wasm32 target, got `{}`",
            module.target
        )));
    }
    if !module.global_asm.is_empty() {
        return Err(WasmError::Unsupported(
            "module-level global_asm! is not supported on wasm32".to_owned(),
        ));
    }

    let features = match module.target.features {
        CpuFeatures::Wasm32(f) => f,
        _ => WasmFeatures::baseline(),
    };

    // Pre-scan module for stack pointer & indirect function table requirements.
    let mut needs_stack_pointer = false;
    let mut needs_indirect_table = false;

    for data in &module.data_objects {
        for reloc in &data.relocs {
            if matches!(reloc.target, GlobalRef::Func(_)) {
                needs_indirect_table = true;
            }
        }
    }

    for func in &module.functions {
        if func_needs_stack_frame(func) {
            needs_stack_pointer = true;
        }
        for inst in &func.insts {
            match inst.op {
                Opcode::IndirectCall => needs_indirect_table = true,
                Opcode::TailCall => {
                    if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                        && matches!(cd.target, CallTarget::Indirect(_))
                    {
                        needs_indirect_table = true;
                    }
                }
                Opcode::AddrOfGlobal if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) => {
                    needs_indirect_table = true;
                }
                Opcode::InlineAsm => {
                    return Err(WasmError::Unsupported(format!(
                        "{}: inline assembly is not supported on wasm32",
                        func.name
                    )));
                }
                op if op.is_eh_pad()
                    || matches!(
                        op,
                        Opcode::Invoke | Opcode::Resume | Opcode::CatchRet | Opcode::CleanupRet
                    ) =>
                {
                    return Err(WasmError::Unsupported(format!(
                        "{}: exception-handling opcode `{op}` is not supported on wasm32",
                        func.name
                    )));
                }
                _ => {}
            }
        }
    }

    let mut builder = WasmObjectBuilder::new(features);
    builder.import_table = needs_indirect_table;
    builder.import_stack_pointer = needs_stack_pointer;

    let total_funcs = module.func_index.len();
    let mut func_wasm_idx = vec![0u32; total_funcs];
    let mut func_sym_idx = vec![0u32; total_funcs];

    // 1. Register imported (external) functions first (Wasm function indices 0..num_externs).
    let mut next_func_idx = 0u32;
    for (fid_idx, entry) in module.func_index.iter().enumerate() {
        let FuncEntry::Extern(ext_i) = *entry else {
            continue;
        };
        let ext = &module.extern_funcs[ext_i as usize];
        let ftype = lower_signature(&ext.sig)?;
        let type_idx = builder.intern_type(ftype);
        let wasm_idx = next_func_idx;
        next_func_idx += 1;

        builder.func_imports.push(WasmFuncImport {
            module: "env".to_owned(),
            name: ext.name.clone(),
            type_idx,
        });

        let sym_idx = builder.symbols.len() as u32;
        builder.symbols.push(WasmSymbol::Function {
            flags: symbol_flags(ext.linkage, ext.visibility, false),
            func_idx: wasm_idx,
            name: None,
        });

        func_wasm_idx[fid_idx] = wasm_idx;
        func_sym_idx[fid_idx] = sym_idx;
    }

    // 2. Register defined functions (Wasm function indices num_externs..).
    let mut def_type_indices = vec![0u32; module.functions.len()];
    for (fid_idx, entry) in module.func_index.iter().enumerate() {
        let FuncEntry::Defined(def_i) = *entry else {
            continue;
        };
        let func = &module.functions[def_i as usize];
        let ftype = lower_signature(&func.sig)?;
        let type_idx = builder.intern_type(ftype);
        def_type_indices[def_i as usize] = type_idx;

        let wasm_idx = next_func_idx;
        next_func_idx += 1;

        let sym_idx = builder.symbols.len() as u32;
        builder.symbols.push(WasmSymbol::Function {
            flags: symbol_flags(func.meta.linkage, func.meta.visibility, true),
            func_idx: wasm_idx,
            name: Some(func.name.clone()),
        });

        func_wasm_idx[fid_idx] = wasm_idx;
        func_sym_idx[fid_idx] = sym_idx;
    }

    // 3. Register function aliases.
    for alias in &module.aliases {
        let target_idx = alias.target.index();
        if target_idx < total_funcs {
            builder.symbols.push(WasmSymbol::Function {
                flags: symbol_flags(alias.linkage, alias.visibility, true) | WASM_SYM_EXPLICIT_NAME,
                func_idx: func_wasm_idx[target_idx],
                name: Some(alias.name.clone()),
            });
        }
    }

    // 4. Register imported stack pointer global symbol and indirect table symbol.
    let stack_pointer_sym = if needs_stack_pointer {
        let sym_idx = builder.symbols.len() as u32;
        builder.symbols.push(WasmSymbol::Global {
            flags: WASM_SYM_UNDEFINED,
            global_idx: 0,
            name: None,
        });
        Some(sym_idx)
    } else {
        None
    };

    let table_sym = if needs_indirect_table && features.reference_types {
        let sym_idx = builder.symbols.len() as u32;
        builder.symbols.push(WasmSymbol::Table {
            flags: WASM_SYM_UNDEFINED,
            table_idx: 0,
            name: None,
        });
        Some(sym_idx)
    } else {
        None
    };

    // 5. Plan & deduplicate defined data objects; emit undefined symbols for extern/demoted statics.
    let is_extern_data: Vec<bool> = module
        .data_objects
        .iter()
        .map(|obj| {
            extern_data.contains(&obj.id)
                || obj.linkage == Linkage::AvailableExternally
                || (obj.linkage == Linkage::External
                    && obj.bytes.is_empty()
                    && obj.relocs.is_empty())
        })
        .collect();
    let rodata_plan = plan_data_segments(&module.data_objects, &is_extern_data, opt_level);
    let mut data_sym_idx = vec![0u32; module.data_objects.len()];
    for (did_idx, obj) in module.data_objects.iter().enumerate() {
        let sym_idx = builder.symbols.len() as u32;
        if let Some((seg_idx, seg_off, seg_size)) = rodata_plan.data_to_seg[did_idx] {
            builder.symbols.push(WasmSymbol::Data {
                flags: symbol_flags(obj.linkage, obj.visibility, true),
                name: obj.name.clone(),
                defined: Some((seg_idx, seg_off, seg_size)),
            });
        } else {
            builder.symbols.push(WasmSymbol::Data {
                flags: symbol_flags(obj.linkage, obj.visibility, false),
                name: obj.name.clone(),
                defined: None,
            });
        }
        data_sym_idx[did_idx] = sym_idx;
    }

    // Attach static data relocations to their owning segments.
    for planned in rodata_plan.segments {
        let obj = &module.data_objects[planned.source_data_idx];
        let mut bytes = planned.bytes;
        let mut relocs = Vec::with_capacity(obj.relocs.len());
        for r in &obj.relocs {
            let off = r.offset as usize;
            if off + 4 > bytes.len() {
                return Err(WasmError::InvalidIr(format!(
                    "data relocation at offset {off} out of bounds for `{}` (len={})",
                    obj.name,
                    bytes.len()
                )));
            }
            match r.kind {
                DataRelocKind::AbsPtr | DataRelocKind::ImgRel32 => {}
                DataRelocKind::PcRel32 => {
                    return Err(WasmError::Unsupported(format!(
                        "PC-relative data relocation in `{}` is unsupported on wasm32",
                        obj.name
                    )));
                }
            }
            match r.target {
                GlobalRef::Data(did) => {
                    let sym = *data_sym_idx.get(did.index()).ok_or_else(|| {
                        WasmError::InvalidIr(format!(
                            "data relocation references invalid DataId({})",
                            did.index()
                        ))
                    })?;
                    let addend = r.addend as i32;
                    bytes[off..off + 4].copy_from_slice(&addend.to_le_bytes());
                    relocs.push(DataSegReloc {
                        rtype: R_WASM_MEMORY_ADDR_I32,
                        offset: r.offset,
                        sym_idx: sym,
                        addend: Some(addend),
                    });
                }
                GlobalRef::Func(fid) => {
                    let sym = *func_sym_idx.get(fid.index()).ok_or_else(|| {
                        WasmError::InvalidIr(format!(
                            "data relocation references invalid FuncId({})",
                            fid.index()
                        ))
                    })?;
                    bytes[off..off + 4].copy_from_slice(&0u32.to_le_bytes());
                    relocs.push(DataSegReloc {
                        rtype: R_WASM_TABLE_INDEX_I32,
                        offset: r.offset,
                        sym_idx: sym,
                        addend: None,
                    });
                }
            }
        }
        builder.data_segments.push(EncodedDataSegment {
            name: planned.name,
            align_log2: planned.align_log2,
            flags: planned.flags,
            bytes,
            relocs,
        });
    }

    let env = ModuleEnv {
        features,
        opt_level,
        func_wasm_idx,
        func_sym_idx,
        data_sym_idx,
        stack_pointer_sym,
        table_sym,
    };

    // 6. Lower each defined function in `func_index` order (matching Function section order).
    for entry in &module.func_index {
        let FuncEntry::Defined(def_i) = *entry else {
            continue;
        };
        let func = &module.functions[def_i as usize];
        let type_idx = def_type_indices[def_i as usize];
        let encoded = lower_function(module, func, type_idx, &env, &mut builder)?;
        builder.defined_funcs.push(encoded);
    }

    Ok(builder.finish())
}

fn func_needs_stack_frame(func: &Function) -> bool {
    if func.slots.is_empty() {
        return false;
    }
    let has_addr = func.insts.iter().any(|i| i.op == Opcode::AddrOfSlot);
    has_addr && func.slots.iter().any(|s| s.size > 0)
}

/// Storage binding for an SSA `ValueId`.
#[derive(Clone, Debug)]
enum ValLoc {
    /// Void / unused.
    None,
    /// Single Wasm local index.
    One(u32),
    /// Two Wasm local indices (e.g. `i128` `(lo, hi)` or 2-element `Pair`).
    Two(u32, u32),
    /// 3+ Wasm local indices (e.g. homogeneous `Multi` tuple or pair containing `i128`).
    Multi(Vec<u32>),
    /// Single-use intra-block pure expression emitted directly on the operand stack.
    Inline(InstId),
}

/// Per-function lowering context.
pub(super) struct FuncEmitter<'a> {
    module: &'a Module,
    pub(super) func: &'a Function,
    pub(super) env: &'a ModuleEnv,
    builder: &'a mut WasmObjectBuilder,
    param_count: u32,
    locals: Vec<ValType>,
    val_locs: Vec<ValLoc>,
    /// Stack frame size (16-byte aligned; 0 for slotless/leaf functions).
    frame_size: u32,
    /// Offset of each `SlotId` relative to `$sp`.
    slot_offsets: Vec<u32>,
    /// Local index holding this function's frame base pointer `$sp` (if `frame_size > 0`).
    sp_local: Option<u32>,
    /// Local index holding the irreducible dispatcher `$state` (if needed).
    state_local: Option<u32>,
    /// Scratch locals allocated lazily for multi-use lowering sequences (i128, fmin/fmax, etc.).
    pub(super) ops: Vec<WasmOp>,
    label_stack: Vec<CfgLabel>,
}

impl<'a> FuncEmitter<'a> {
    pub(super) fn alloc_local(&mut self, vt: ValType) -> u32 {
        let idx = self.param_count + self.locals.len() as u32;
        self.locals.push(vt);
        idx
    }

    fn alloc_value_locals(&mut self, ty: TypeId) -> Result<ValLoc, WasmError> {
        let vts = lower_type(ty)?;
        match vts.as_slice() {
            [] => Ok(ValLoc::None),
            [a] => Ok(ValLoc::One(self.alloc_local(*a))),
            [a, b] => {
                let l0 = self.alloc_local(*a);
                let l1 = self.alloc_local(*b);
                Ok(ValLoc::Two(l0, l1))
            }
            many => {
                let mut v = Vec::with_capacity(many.len());
                for &vt in many {
                    v.push(self.alloc_local(vt));
                }
                Ok(ValLoc::Multi(v))
            }
        }
    }

    fn label_depth(&self, target: CfgLabel) -> Result<u32, WasmError> {
        for (i, &lbl) in self.label_stack.iter().rev().enumerate() {
            if lbl == target {
                return Ok(i as u32);
            }
        }
        Err(WasmError::InvalidIr(format!(
            "{}: branch target label {target:?} not found on label stack {:?}",
            self.func.name, self.label_stack
        )))
    }

    pub(super) fn emit_val(&mut self, vid: ValueId, depth: usize) -> Result<(), WasmError> {
        let loc = self
            .val_locs
            .get(vid.index())
            .ok_or_else(|| {
                WasmError::InvalidIr(format!("{}: invalid ValueId({})", self.func.name, vid.index()))
            })?
            .clone();
        match loc {
            ValLoc::None => Ok(()),
            ValLoc::One(l) => {
                self.ops.push(WasmOp::LocalGet(l));
                Ok(())
            }
            ValLoc::Two(l0, l1) => {
                self.ops.push(WasmOp::LocalGet(l0));
                self.ops.push(WasmOp::LocalGet(l1));
                Ok(())
            }
            ValLoc::Multi(ls) => {
                for l in ls {
                    self.ops.push(WasmOp::LocalGet(l));
                }
                Ok(())
            }
            ValLoc::Inline(iid) => {
                let inst = self.func.insts[iid.index()];
                self.emit_inst_expr(&inst, depth + 1)
            }
        }
    }

    pub(super) fn emit_val_lo_hi(&mut self, vid: ValueId) -> Result<(u32, u32), WasmError> {
        match self.val_locs.get(vid.index()) {
            Some(ValLoc::Two(lo, hi)) => Ok((*lo, *hi)),
            other => Err(WasmError::InvalidIr(format!(
                "{}: expected pair/i128 ValueId({}), got {other:?}",
                self.func.name,
                vid.index()
            ))),
        }
    }

    fn store_result(&mut self, vid: ValueId) -> Result<(), WasmError> {
        if vid.is_invalid() {
            return Ok(());
        }
        match self.val_locs[vid.index()].clone() {
            ValLoc::None => Ok(()),
            ValLoc::One(l) => {
                self.ops.push(WasmOp::LocalSet(l));
                Ok(())
            }
            ValLoc::Two(l0, l1) => {
                // Pop top of stack into l1, then l0.
                self.ops.push(WasmOp::LocalSet(l1));
                self.ops.push(WasmOp::LocalSet(l0));
                Ok(())
            }
            ValLoc::Multi(ls) => {
                for l in ls.into_iter().rev() {
                    self.ops.push(WasmOp::LocalSet(l));
                }
                Ok(())
            }
            ValLoc::Inline(_) => Ok(()),
        }
    }

    /// Emits `vid` zero-extended / masked to its exact bit width (for sub-word `I1`/`I8`/`I16`).
    pub(super) fn emit_int_unsigned(&mut self, vid: ValueId, ty: TypeId, depth: usize) -> Result<(), WasmError> {
        self.emit_val(vid, depth)?;
        self.mask_subword_i32(ty);
        Ok(())
    }

    /// Emits `vid` sign-extended to 32 bits (for signed sub-word `I1`/`I8`/`I16` operations).
    pub(super) fn emit_int_signed(&mut self, vid: ValueId, ty: TypeId, depth: usize) -> Result<(), WasmError> {
        self.emit_val(vid, depth)?;
        self.sext_subword_i32(ty);
        Ok(())
    }

    pub(super) fn mask_subword_i32(&mut self, ty: TypeId) {
        match ty {
            TypeId::I1 => {
                self.ops.push(WasmOp::I32Const(1));
                self.ops.push(WasmOp::I32And);
            }
            TypeId::I8 => {
                self.ops.push(WasmOp::I32Const(0xFF));
                self.ops.push(WasmOp::I32And);
            }
            TypeId::I16 => {
                self.ops.push(WasmOp::I32Const(0xFFFF));
                self.ops.push(WasmOp::I32And);
            }
            _ => {}
        }
    }

    pub(super) fn sext_subword_i32(&mut self, ty: TypeId) {
        match ty {
            TypeId::I1 => {
                self.ops.push(WasmOp::I32Const(31));
                self.ops.push(WasmOp::I32Shl);
                self.ops.push(WasmOp::I32Const(31));
                self.ops.push(WasmOp::I32ShrS);
            }
            TypeId::I8 => {
                if self.env.features.sign_ext {
                    self.ops.push(WasmOp::I32Extend8S);
                } else {
                    self.ops.push(WasmOp::I32Const(24));
                    self.ops.push(WasmOp::I32Shl);
                    self.ops.push(WasmOp::I32Const(24));
                    self.ops.push(WasmOp::I32ShrS);
                }
            }
            TypeId::I16 => {
                if self.env.features.sign_ext {
                    self.ops.push(WasmOp::I32Extend16S);
                } else {
                    self.ops.push(WasmOp::I32Const(16));
                    self.ops.push(WasmOp::I32Shl);
                    self.ops.push(WasmOp::I32Const(16));
                    self.ops.push(WasmOp::I32ShrS);
                }
            }
            _ => {}
        }
    }

    fn emit_prologue(&mut self) {
        if self.frame_size > 0 {
            let sp_sym = self
                .env
                .stack_pointer_sym
                .expect("stack_pointer_sym imported when frame_size > 0");
            let sp_loc = self.sp_local.expect("sp_local allocated");
            self.ops.push(WasmOp::GlobalGet {
                global_idx: 0,
                sym_idx: sp_sym,
            });
            self.ops.push(WasmOp::I32Const(self.frame_size as i32));
            self.ops.push(WasmOp::I32Sub);
            self.ops.push(WasmOp::LocalTee(sp_loc));
            self.ops.push(WasmOp::GlobalSet {
                global_idx: 0,
                sym_idx: sp_sym,
            });
        }
    }

    fn emit_epilogue_restore_sp(&mut self) {
        if self.frame_size > 0 {
            let sp_sym = self
                .env
                .stack_pointer_sym
                .expect("stack_pointer_sym imported");
            let sp_loc = self.sp_local.expect("sp_local allocated");
            self.ops.push(WasmOp::LocalGet(sp_loc));
            self.ops.push(WasmOp::I32Const(self.frame_size as i32));
            self.ops.push(WasmOp::I32Add);
            self.ops.push(WasmOp::GlobalSet {
                global_idx: 0,
                sym_idx: sp_sym,
            });
        }
    }

    /// Emits parallel phi copies for edge `(pred -> succ)` using the Wasm value stack
    /// (zero cycle-clobbering bugs and zero extra temporary locals!).
    fn emit_phi_moves(&mut self, pred: BlockId, succ: BlockId) -> Result<(), WasmError> {
        let mut moves: Vec<(ValueId, ValueId)> = Vec::new();
        for iid in self.func.block_insts(succ) {
            let inst = self.func.insts[iid.index()];
            if inst.op != Opcode::Phi {
                break;
            }
            let raw = self.func.inst_raw_operands(&inst);
            let mut i = 0;
            while i + 1 < raw.len() {
                if BlockId::new(raw[i]) == pred {
                    let src = ValueId::new(raw[i + 1]);
                    if src != inst.result {
                        moves.push((inst.result, src));
                    }
                    break;
                }
                i += 2;
            }
        }
        if moves.is_empty() {
            return Ok(());
        }
        // Push all source values first (snapshot before any phi destination is overwritten).
        for &(_, src) in &moves {
            self.emit_val(src, 0)?;
        }
        // Pop into destination phi locals in reverse order.
        for &(dst, _) in moves.iter().rev() {
            self.store_result(dst)?;
        }
        Ok(())
    }

    fn emit_block_body(&mut self, bb: BlockId) -> Result<(), WasmError> {
        for iid in self.func.block_insts(bb) {
            let inst = self.func.insts[iid.index()];
            if inst.op == Opcode::Phi || inst.op.is_terminator() {
                continue;
            }
            // Skip instructions marked for single-use inline stackification.
            if inst.result.is_valid()
                && matches!(self.val_locs[inst.result.index()], ValLoc::Inline(_))
            {
                continue;
            }
            self.emit_inst_stmt(&inst)?;
        }
        Ok(())
    }

    fn emit_return_term(&mut self, bb: BlockId) -> Result<(), WasmError> {
        let last = self.func.blocks[bb.index()].last_inst;
        let inst = self.func.insts[last.index()];
        let ops = self.func.inst_raw_operands(&inst);
        // Push return values onto stack first, then restore $sp (net-0 stack), then return.
        for &raw in ops {
            self.emit_val(ValueId::new(raw), 0)?;
        }
        self.emit_epilogue_restore_sp();
        self.ops.push(WasmOp::Return);
        Ok(())
    }

    fn emit_tail_call_term(&mut self, bb: BlockId) -> Result<(), WasmError> {
        let last = self.func.blocks[bb.index()].last_inst;
        let inst = self.func.insts[last.index()];
        let cd = self
            .func
            .aux_calls
            .get(inst.aux as usize)
            .ok_or_else(|| WasmError::InvalidIr("TailCall missing CallData".into()))?
            .clone();
        let raw = self.func.inst_raw_operands(&inst);

        match cd.target {
            CallTarget::Direct(fid) => {
                for &a in raw {
                    self.emit_val(ValueId::new(a), 0)?;
                }
                if self.env.features.tail_call && self.frame_size == 0 {
                    self.ops.push(WasmOp::ReturnCall {
                        func_idx: self.env.func_wasm_idx[fid.index()],
                        sym_idx: self.env.func_sym_idx[fid.index()],
                    });
                } else {
                    self.ops.push(WasmOp::Call {
                        func_idx: self.env.func_wasm_idx[fid.index()],
                        sym_idx: self.env.func_sym_idx[fid.index()],
                    });
                    self.emit_epilogue_restore_sp();
                    self.ops.push(WasmOp::Return);
                }
            }
            CallTarget::Indirect(sig) => {
                if raw.is_empty() {
                    return Err(WasmError::InvalidIr("indirect TailCall missing callee".into()));
                }
                let callee = ValueId::new(raw[0]);
                for &a in &raw[1..] {
                    self.emit_val(ValueId::new(a), 0)?;
                }
                self.emit_val(callee, 0)?;
                let wtype = lower_signature(&sig)?;
                let type_idx = self.builder.intern_type(wtype);
                let table_sym = if self.env.features.reference_types {
                    self.env.table_sym
                } else {
                    None
                };
                if self.env.features.tail_call && self.frame_size == 0 {
                    self.ops.push(WasmOp::ReturnCallIndirect {
                        type_idx,
                        table_sym_idx: table_sym,
                    });
                } else {
                    self.ops.push(WasmOp::CallIndirect {
                        type_idx,
                        table_sym_idx: table_sym,
                    });
                    self.emit_epilogue_restore_sp();
                    self.ops.push(WasmOp::Return);
                }
            }
        }
        Ok(())
    }

    fn emit_eq_imm(&mut self, val: ValueId, imm: u128, ty: TypeId) -> Result<(), WasmError> {
        match ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::PTR => {
                self.emit_int_unsigned(val, ty, 0)?;
                let masked = match ty {
                    TypeId::I1 => (imm & 1) as i32,
                    TypeId::I8 => (imm & 0xFF) as i32,
                    TypeId::I16 => (imm & 0xFFFF) as i32,
                    _ => (imm as u32) as i32,
                };
                if masked == 0 {
                    self.ops.push(WasmOp::I32Eqz);
                } else {
                    self.ops.push(WasmOp::I32Const(masked));
                    self.ops.push(WasmOp::I32Eq);
                }
                Ok(())
            }
            TypeId::I64 => {
                self.emit_val(val, 0)?;
                let v = (imm as u64) as i64;
                if v == 0 {
                    self.ops.push(WasmOp::I64Eqz);
                } else {
                    self.ops.push(WasmOp::I64Const(v));
                    self.ops.push(WasmOp::I64Eq);
                }
                Ok(())
            }
            TypeId::I128 => {
                let (lo, hi) = self.emit_val_lo_hi(val)?;
                let imm_lo = (imm as u64) as i64;
                let imm_hi = ((imm >> 64) as u64) as i64;
                self.ops.push(WasmOp::LocalGet(lo));
                self.ops.push(WasmOp::I64Const(imm_lo));
                self.ops.push(WasmOp::I64Eq);
                self.ops.push(WasmOp::LocalGet(hi));
                self.ops.push(WasmOp::I64Const(imm_hi));
                self.ops.push(WasmOp::I64Eq);
                self.ops.push(WasmOp::I32And);
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!(
                "switch scrutinee type `{ty}` unsupported on wasm32"
            ))),
        }
    }

    fn emit_inst_stmt(&mut self, inst: &Inst) -> Result<(), WasmError> {
        let res = inst.result;
        if res.is_valid() {
            self.emit_inst_expr(inst, 0)?;
            self.store_result(res)?;
            return Ok(());
        }
        // Void instructions: Store, Memcpy, Memmove, Memset, Lifetime*, Call, IndirectCall, AtomicStore, Fence.
        let ops = self.func.inst_raw_operands(inst);
        match inst.op {
            Opcode::LifetimeStart | Opcode::LifetimeEnd | Opcode::Fence | Opcode::Prefetch => {
                Ok(())
            }
            Opcode::Store | Opcode::AtomicStore => {
                let ptr = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                let align = ops.get(2).copied().unwrap_or(1).max(1);
                let val_ty = self.func.values[val.index()].ty;
                self.emit_store(ptr, val, val_ty, align)
            }
            Opcode::Memcpy | Opcode::Memmove => {
                let dst = ValueId::new(ops[0]);
                let src = ValueId::new(ops[1]);
                let len = ValueId::new(ops[2]);
                let is_memmove = inst.op == Opcode::Memmove;
                self.emit_memcpy_or_move(dst, src, len, is_memmove)
            }
            Opcode::Memset => {
                let dst = ValueId::new(ops[0]);
                let byte = ValueId::new(ops[1]);
                let len = ValueId::new(ops[2]);
                self.emit_memset(dst, byte, len)
            }
            Opcode::Call => self.emit_call(inst, 0),
            Opcode::IndirectCall => self.emit_indirect_call(inst, 0),
            other => Err(WasmError::Unsupported(format!(
                "{}: void opcode `{other}` is not supported on wasm32",
                self.func.name
            ))),
        }
    }

    fn emit_inst_expr(&mut self, inst: &Inst, depth: usize) -> Result<(), WasmError> {
        if depth > MAX_INLINE_DEPTH + 2 {
            return Err(WasmError::InvalidIr(format!(
                "{}: inline expression depth exceeded safety cap",
                self.func.name
            )));
        }
        let res_ty = if inst.result.is_valid() {
            self.func.values[inst.result.index()].ty
        } else {
            TypeId::VOID
        };
        let ops = self.func.inst_raw_operands(inst);

        match inst.op {
            Opcode::ConstInt => {
                let cd = self
                    .func
                    .aux_consts
                    .get(inst.ops_start as usize)
                    .ok_or_else(|| WasmError::InvalidIr("ConstInt aux out of bounds".into()))?;
                let ConstData::Int(bits) = *cd else {
                    return Err(WasmError::InvalidIr("ConstInt expected ConstData::Int".into()));
                };
                match res_ty {
                    TypeId::I1 => self.ops.push(WasmOp::I32Const((bits & 1) as i32)),
                    TypeId::I8 => self.ops.push(WasmOp::I32Const((bits & 0xFF) as i32)),
                    TypeId::I16 => self.ops.push(WasmOp::I32Const((bits & 0xFFFF) as i32)),
                    TypeId::I32 | TypeId::PTR => {
                        self.ops.push(WasmOp::I32Const((bits as u32) as i32))
                    }
                    TypeId::I64 => self.ops.push(WasmOp::I64Const((bits as u64) as i64)),
                    TypeId::I128 => {
                        self.ops.push(WasmOp::I64Const((bits as u64) as i64));
                        self.ops
                            .push(WasmOp::I64Const(((bits >> 64) as u64) as i64));
                    }
                    _ => {
                        return Err(WasmError::Unsupported(format!(
                            "ConstInt of type `{res_ty}`"
                        )));
                    }
                }
                Ok(())
            }
            Opcode::ConstFloat => {
                let cd = self
                    .func
                    .aux_consts
                    .get(inst.ops_start as usize)
                    .ok_or_else(|| WasmError::InvalidIr("ConstFloat aux out of bounds".into()))?;
                let ConstData::Float(bits) = *cd else {
                    return Err(WasmError::InvalidIr(
                        "ConstFloat expected ConstData::Float".into(),
                    ));
                };
                match res_ty {
                    TypeId::F32 => self.ops.push(WasmOp::F32Const(bits as u32)),
                    TypeId::F64 => self.ops.push(WasmOp::F64Const(bits as u64)),
                    _ => {
                        return Err(WasmError::Unsupported(format!(
                            "ConstFloat of type `{res_ty}`"
                        )));
                    }
                }
                Ok(())
            }
            Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison => {
                for vt in lower_type(res_ty)? {
                    match vt {
                        ValType::I32 => self.ops.push(WasmOp::I32Const(0)),
                        ValType::I64 => self.ops.push(WasmOp::I64Const(0)),
                        ValType::F32 => self.ops.push(WasmOp::F32Const(0)),
                        ValType::F64 => self.ops.push(WasmOp::F64Const(0)),
                        ValType::V128 => {
                            return Err(WasmError::Unsupported("V128 zero const".into()));
                        }
                    }
                }
                Ok(())
            }
            Opcode::ExtractResult => {
                let src = ValueId::new(ops[0]);
                let src_ty = self.func.values[src.index()].ty;
                let elem_idx = inst.aux as usize;
                let (slot_offset, slot_count) = if let Some((a, b)) = src_ty.pair_elements() {
                    let a_len = lower_type(a)?.len();
                    let b_len = lower_type(b)?.len();
                    if elem_idx == 0 {
                        (0, a_len)
                    } else {
                        (a_len, b_len)
                    }
                } else if let Some((elem, _)) = src_ty.multi_elements() {
                    let e_len = lower_type(elem)?.len();
                    (elem_idx * e_len, e_len)
                } else {
                    return Err(WasmError::InvalidIr(format!(
                        "ExtractResult on non-pair type `{src_ty}`"
                    )));
                };
                match self.val_locs[src.index()].clone() {
                    ValLoc::Two(l0, l1) => {
                        let arr = [l0, l1];
                        for &l in &arr[slot_offset..slot_offset + slot_count] {
                            self.ops.push(WasmOp::LocalGet(l));
                        }
                    }
                    ValLoc::Multi(ls) => {
                        for &l in &ls[slot_offset..slot_offset + slot_count] {
                            self.ops.push(WasmOp::LocalGet(l));
                        }
                    }
                    other => {
                        return Err(WasmError::InvalidIr(format!(
                            "ExtractResult unexpected loc {other:?}"
                        )));
                    }
                }
                Ok(())
            }

            // --- Calls ---
            Opcode::Call => self.emit_call(inst, depth),
            Opcode::IndirectCall => self.emit_indirect_call(inst, depth),

            // --- Integer arithmetic ---
            Opcode::Add => self.emit_int_binop(inst, res_ty, depth),
            Opcode::Sub => self.emit_int_binop(inst, res_ty, depth),
            Opcode::Mul => self.emit_int_binop(inst, res_ty, depth),
            Opcode::Neg => self.emit_neg(ValueId::new(ops[0]), res_ty, depth),
            Opcode::SDiv => self.emit_div_rem(inst, res_ty, true, false, depth),
            Opcode::UDiv => self.emit_div_rem(inst, res_ty, false, false, depth),
            Opcode::SRem => self.emit_div_rem(inst, res_ty, true, true, depth),
            Opcode::URem => self.emit_div_rem(inst, res_ty, false, true, depth),
            Opcode::AddOverflow => {
                self.emit_overflow_op(inst, res_ty, OverflowKind::Add)
            }
            Opcode::SubOverflow => {
                self.emit_overflow_op(inst, res_ty, OverflowKind::Sub)
            }
            Opcode::MulOverflow => {
                self.emit_overflow_op(inst, res_ty, OverflowKind::Mul)
            }
            Opcode::AddCarry => self.emit_carry_borrow(inst, res_ty, true),
            Opcode::SubBorrow => self.emit_carry_borrow(inst, res_ty, false),

            // --- Bitwise & shifts ---
            Opcode::And | Opcode::Or | Opcode::Xor => self.emit_bitwise_binop(inst, res_ty, depth),
            Opcode::Not => self.emit_not(ValueId::new(ops[0]), res_ty, depth),
            Opcode::Shl => self.emit_shift(inst, res_ty, ShiftKind::Shl, depth),
            Opcode::LShr => self.emit_shift(inst, res_ty, ShiftKind::LShr, depth),
            Opcode::AShr => self.emit_shift(inst, res_ty, ShiftKind::AShr, depth),
            Opcode::Rotl => self.emit_rotate(inst, res_ty, true, depth),
            Opcode::Rotr => self.emit_rotate(inst, res_ty, false, depth),
            Opcode::Clz => self.emit_clz(ValueId::new(ops[0]), res_ty, depth),
            Opcode::Ctz => self.emit_ctz(ValueId::new(ops[0]), res_ty, depth),
            Opcode::Popcnt => self.emit_popcnt(ValueId::new(ops[0]), res_ty, depth),
            Opcode::Bswap => self.emit_bswap(ValueId::new(ops[0]), res_ty),
            Opcode::BitRev => self.emit_bitrev(ValueId::new(ops[0]), res_ty),

            // --- Comparisons, Select, Casts ---
            Opcode::ICmp => {
                let pred = ICmpPred::from_u16(inst.aux)
                    .ok_or_else(|| WasmError::InvalidIr("invalid ICmpPred".into()))?;
                let a = ValueId::new(ops[0]);
                let b = ValueId::new(ops[1]);
                let op_ty = self.func.values[a.index()].ty;
                self.emit_icmp(pred, op_ty, a, b, depth)
            }
            Opcode::Select => {
                let cond = ValueId::new(ops[0]);
                let tval = ValueId::new(ops[1]);
                let fval = ValueId::new(ops[2]);
                if res_ty == TypeId::I128 {
                    let (tlo, thi) = self.emit_val_lo_hi(tval)?;
                    let (flo, fhi) = self.emit_val_lo_hi(fval)?;
                    let cl = self.alloc_local(ValType::I32);
                    self.emit_int_unsigned(cond, TypeId::I1, depth)?;
                    self.ops.push(WasmOp::LocalSet(cl));
                    self.ops.push(WasmOp::LocalGet(tlo));
                    self.ops.push(WasmOp::LocalGet(flo));
                    self.ops.push(WasmOp::LocalGet(cl));
                    self.ops.push(WasmOp::Select);
                    self.ops.push(WasmOp::LocalGet(thi));
                    self.ops.push(WasmOp::LocalGet(fhi));
                    self.ops.push(WasmOp::LocalGet(cl));
                    self.ops.push(WasmOp::Select);
                } else {
                    self.emit_val(tval, depth)?;
                    self.emit_val(fval, depth)?;
                    self.emit_int_unsigned(cond, TypeId::I1, depth)?;
                    self.ops.push(WasmOp::Select);
                }
                Ok(())
            }
            Opcode::Trunc => {
                let src = ValueId::new(ops[0]);
                let src_ty = self.func.values[src.index()].ty;
                self.emit_trunc(src, src_ty, res_ty, depth)
            }
            Opcode::ZExt => {
                let src = ValueId::new(ops[0]);
                let src_ty = self.func.values[src.index()].ty;
                self.emit_zext(src, src_ty, res_ty, depth)
            }
            Opcode::SExt => {
                let src = ValueId::new(ops[0]);
                let src_ty = self.func.values[src.index()].ty;
                self.emit_sext(src, src_ty, res_ty, depth)
            }
            Opcode::PtrToInt => {
                let src = ValueId::new(ops[0]);
                self.emit_val(src, depth)?;
                match res_ty {
                    TypeId::I32 => {}
                    TypeId::I64 => self.ops.push(WasmOp::I64ExtendI32U),
                    TypeId::I128 => {
                        self.ops.push(WasmOp::I64ExtendI32U);
                        self.ops.push(WasmOp::I64Const(0));
                    }
                    TypeId::I1 | TypeId::I8 | TypeId::I16 => self.mask_subword_i32(res_ty),
                    _ => {
                        return Err(WasmError::Unsupported(format!(
                            "PtrToInt to `{res_ty}`"
                        )));
                    }
                }
                Ok(())
            }
            Opcode::IntToPtr => {
                let src = ValueId::new(ops[0]);
                let src_ty = self.func.values[src.index()].ty;
                match src_ty {
                    TypeId::I32 => self.emit_val(src, depth)?,
                    TypeId::I1 | TypeId::I8 | TypeId::I16 => {
                        self.emit_int_unsigned(src, src_ty, depth)?;
                    }
                    TypeId::I64 => {
                        self.emit_val(src, depth)?;
                        self.ops.push(WasmOp::I32WrapI64);
                    }
                    TypeId::I128 => {
                        let (lo, _) = self.emit_val_lo_hi(src)?;
                        self.ops.push(WasmOp::LocalGet(lo));
                        self.ops.push(WasmOp::I32WrapI64);
                    }
                    _ => {
                        return Err(WasmError::Unsupported(format!(
                            "IntToPtr from `{src_ty}`"
                        )));
                    }
                }
                Ok(())
            }
            Opcode::Bitcast => {
                let src = ValueId::new(ops[0]);
                let src_ty = self.func.values[src.index()].ty;
                self.emit_val(src, depth)?;
                match (src_ty, res_ty) {
                    (a, b) if a == b => {}
                    (TypeId::I32 | TypeId::PTR, TypeId::I32 | TypeId::PTR) => {}
                    (TypeId::I32, TypeId::F32) => self.ops.push(WasmOp::F32ReinterpretI32),
                    (TypeId::F32, TypeId::I32) => self.ops.push(WasmOp::I32ReinterpretF32),
                    (TypeId::I64, TypeId::F64) => self.ops.push(WasmOp::F64ReinterpretI64),
                    (TypeId::F64, TypeId::I64) => self.ops.push(WasmOp::I64ReinterpretF64),
                    _ => {
                        return Err(WasmError::Unsupported(format!(
                            "Bitcast `{src_ty}` -> `{res_ty}`"
                        )));
                    }
                }
                Ok(())
            }

            // --- Floating-point ---
            Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv | Opcode::FCopySign => {
                let a = ValueId::new(ops[0]);
                let b = ValueId::new(ops[1]);
                self.emit_val(a, depth)?;
                self.emit_val(b, depth)?;
                let op = match (res_ty, inst.op) {
                    (TypeId::F32, Opcode::FAdd) => WasmOp::F32Add,
                    (TypeId::F32, Opcode::FSub) => WasmOp::F32Sub,
                    (TypeId::F32, Opcode::FMul) => WasmOp::F32Mul,
                    (TypeId::F32, Opcode::FDiv) => WasmOp::F32Div,
                    (TypeId::F32, Opcode::FCopySign) => WasmOp::F32Copysign,
                    (TypeId::F64, Opcode::FAdd) => WasmOp::F64Add,
                    (TypeId::F64, Opcode::FSub) => WasmOp::F64Sub,
                    (TypeId::F64, Opcode::FMul) => WasmOp::F64Mul,
                    (TypeId::F64, Opcode::FDiv) => WasmOp::F64Div,
                    (TypeId::F64, Opcode::FCopySign) => WasmOp::F64Copysign,
                    _ => {
                        return Err(WasmError::Unsupported(format!(
                            "float binop `{}` on `{res_ty}`",
                            inst.op
                        )));
                    }
                };
                self.ops.push(op);
                Ok(())
            }
            Opcode::FMin | Opcode::FMax => {
                let a = ValueId::new(ops[0]);
                let b = ValueId::new(ops[1]);
                self.emit_fmin_fmax(a, b, res_ty, inst.op == Opcode::FMax)
            }
            Opcode::FNeg
            | Opcode::FAbs
            | Opcode::FSqrt
            | Opcode::FCeil
            | Opcode::FFloor
            | Opcode::FTrunc => {
                let a = ValueId::new(ops[0]);
                self.emit_val(a, depth)?;
                let op = match (res_ty, inst.op) {
                    (TypeId::F32, Opcode::FNeg) => WasmOp::F32Neg,
                    (TypeId::F32, Opcode::FAbs) => WasmOp::F32Abs,
                    (TypeId::F32, Opcode::FSqrt) => WasmOp::F32Sqrt,
                    (TypeId::F32, Opcode::FCeil) => WasmOp::F32Ceil,
                    (TypeId::F32, Opcode::FFloor) => WasmOp::F32Floor,
                    (TypeId::F32, Opcode::FTrunc) => WasmOp::F32Trunc,
                    (TypeId::F64, Opcode::FNeg) => WasmOp::F64Neg,
                    (TypeId::F64, Opcode::FAbs) => WasmOp::F64Abs,
                    (TypeId::F64, Opcode::FSqrt) => WasmOp::F64Sqrt,
                    (TypeId::F64, Opcode::FCeil) => WasmOp::F64Ceil,
                    (TypeId::F64, Opcode::FFloor) => WasmOp::F64Floor,
                    (TypeId::F64, Opcode::FTrunc) => WasmOp::F64Trunc,
                    _ => {
                        return Err(WasmError::Unsupported(format!(
                            "float unop `{}` on `{res_ty}`",
                            inst.op
                        )));
                    }
                };
                self.ops.push(op);
                Ok(())
            }
            Opcode::FRound => self.emit_fround(ValueId::new(ops[0]), res_ty),
            Opcode::FCmp => {
                let pred = FCmpPred::from_u16(inst.aux)
                    .ok_or_else(|| WasmError::InvalidIr("invalid FCmpPred".into()))?;
                let a = ValueId::new(ops[0]);
                let b = ValueId::new(ops[1]);
                let op_ty = self.func.values[a.index()].ty;
                self.emit_fcmp(pred, op_ty, a, b)
            }
            Opcode::FPTrunc => {
                let src = ValueId::new(ops[0]);
                let src_ty = self.func.values[src.index()].ty;
                if src_ty == TypeId::F64 && res_ty == TypeId::F32 {
                    self.emit_val(src, depth)?;
                    self.ops.push(WasmOp::F32DemoteF64);
                    Ok(())
                } else {
                    Err(WasmError::Unsupported(format!(
                        "FPTrunc `{src_ty}` -> `{res_ty}`"
                    )))
                }
            }
            Opcode::FPExt => {
                let src = ValueId::new(ops[0]);
                let src_ty = self.func.values[src.index()].ty;
                if src_ty == TypeId::F32 && res_ty == TypeId::F64 {
                    self.emit_val(src, depth)?;
                    self.ops.push(WasmOp::F64PromoteF32);
                    Ok(())
                } else {
                    Err(WasmError::Unsupported(format!(
                        "FPExt `{src_ty}` -> `{res_ty}`"
                    )))
                }
            }
            Opcode::SIToFP | Opcode::UIToFP => {
                let src = ValueId::new(ops[0]);
                let src_ty = self.func.values[src.index()].ty;
                let signed = inst.op == Opcode::SIToFP;
                self.emit_int_to_fp(src, src_ty, res_ty, signed, depth)
            }
            Opcode::FPToSI | Opcode::FPToUI | Opcode::FPToSISat | Opcode::FPToUISat => {
                let src = ValueId::new(ops[0]);
                let src_ty = self.func.values[src.index()].ty;
                let signed = matches!(inst.op, Opcode::FPToSI | Opcode::FPToSISat);
                let sat = matches!(inst.op, Opcode::FPToSISat | Opcode::FPToUISat);
                self.emit_fp_to_int(src, src_ty, res_ty, signed, sat, depth)
            }

            // --- Memory & Addressing ---
            Opcode::AddrOfSlot => {
                let slot_id = ops[0] as usize;
                let slot = self
                    .func
                    .slots
                    .get(slot_id)
                    .ok_or_else(|| WasmError::InvalidIr("SlotId out of bounds".into()))?;
                if let Some(sp) = self.sp_local {
                    let off = *self
                        .slot_offsets
                        .get(slot_id)
                        .ok_or_else(|| WasmError::InvalidIr("SlotId out of bounds".into()))?;
                    self.ops.push(WasmOp::LocalGet(sp));
                    if off != 0 {
                        self.ops.push(WasmOp::I32Const(off as i32));
                        self.ops.push(WasmOp::I32Add);
                    }
                } else if slot.size == 0 {
                    // Valid non-null aligned dangling pointer for ZST slots in frameless functions.
                    self.ops.push(WasmOp::I32Const(slot.align.max(1) as i32));
                } else {
                    return Err(WasmError::InvalidIr("AddrOfSlot without frame".into()));
                }
                Ok(())
            }
            Opcode::AddrOfGlobal => {
                let raw_id = ops[0] as usize;
                if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                    let sym_idx = *self.env.func_sym_idx.get(raw_id).ok_or_else(|| {
                        WasmError::InvalidIr(format!("AddrOfGlobal bad FuncId({raw_id})"))
                    })?;
                    self.ops.push(WasmOp::I32ConstTableIdx { sym_idx });
                } else {
                    let sym_idx = *self.env.data_sym_idx.get(raw_id).ok_or_else(|| {
                        WasmError::InvalidIr(format!("AddrOfGlobal bad DataId({raw_id})"))
                    })?;
                    self.ops.push(WasmOp::I32ConstMemAddr { sym_idx, addend: 0 });
                }
                Ok(())
            }
            Opcode::PtrOffset => {
                let base = ValueId::new(ops[0]);
                let off = ValueId::new(ops[1]);
                let off_ty = self.func.values[off.index()].ty;
                self.emit_val(base, depth)?;
                self.emit_val(off, depth)?;
                if off_ty == TypeId::I64 {
                    self.ops.push(WasmOp::I32WrapI64);
                } else if off_ty != TypeId::I32 {
                    self.sext_subword_i32(off_ty);
                }
                self.ops.push(WasmOp::I32Add);
                Ok(())
            }
            Opcode::Load | Opcode::AtomicLoad => {
                let ptr = ValueId::new(ops[0]);
                let align = ops.get(1).copied().unwrap_or(1).max(1);
                self.emit_load(ptr, res_ty, align, depth)
            }
            Opcode::AtomicRmw => self.emit_atomic_rmw(inst, res_ty),
            Opcode::AtomicCmpXchg => self.emit_atomic_cmpxchg(inst, res_ty),

            other => Err(WasmError::Unsupported(format!(
                "{}: opcode `{other}` is not supported on wasm32",
                self.func.name
            ))),
        }
    }

    fn emit_call(&mut self, inst: &Inst, depth: usize) -> Result<(), WasmError> {
        let cd = self
            .func
            .aux_calls
            .get(inst.aux as usize)
            .ok_or_else(|| WasmError::InvalidIr("Call missing CallData".into()))?
            .clone();
        let CallTarget::Direct(fid) = cd.target else {
            return Err(WasmError::InvalidIr("Call with indirect target".into()));
        };
        let raw = self.func.inst_raw_operands(inst);
        for &a in raw {
            self.emit_val(ValueId::new(a), depth)?;
        }
        let f_idx = fid.index();
        if f_idx >= self.env.func_wasm_idx.len() {
            return Err(WasmError::InvalidIr(format!(
                "Call FuncId({f_idx}) out of bounds"
            )));
        }
        self.ops.push(WasmOp::Call {
            func_idx: self.env.func_wasm_idx[f_idx],
            sym_idx: self.env.func_sym_idx[f_idx],
        });
        Ok(())
    }

    fn emit_indirect_call(&mut self, inst: &Inst, depth: usize) -> Result<(), WasmError> {
        let cd = self
            .func
            .aux_calls
            .get(inst.aux as usize)
            .ok_or_else(|| WasmError::InvalidIr("IndirectCall missing CallData".into()))?
            .clone();
        let CallTarget::Indirect(sig) = cd.target else {
            return Err(WasmError::InvalidIr(
                "IndirectCall with direct target".into(),
            ));
        };
        let raw = self.func.inst_raw_operands(inst);
        if raw.is_empty() {
            return Err(WasmError::InvalidIr(
                "IndirectCall missing callee pointer".into(),
            ));
        }
        let callee = ValueId::new(raw[0]);
        for &a in &raw[1..] {
            self.emit_val(ValueId::new(a), depth)?;
        }
        self.emit_val(callee, depth)?;
        let wtype = lower_signature(&sig)?;
        let type_idx = self.builder.intern_type(wtype);
        let table_sym = if self.env.features.reference_types {
            self.env.table_sym
        } else {
            None
        };
        self.ops.push(WasmOp::CallIndirect {
            type_idx,
            table_sym_idx: table_sym,
        });
        Ok(())
    }

}

#[derive(Copy, Clone, Eq, PartialEq)]
pub(super) enum OverflowKind {
    Add,
    Sub,
    Mul,
}

#[derive(Copy, Clone, Eq, PartialEq)]
pub(super) enum ShiftKind {
    Shl,
    LShr,
    AShr,
}

fn lower_function(
    module: &Module,
    func: &Function,
    type_idx: u32,
    env: &ModuleEnv,
    builder: &mut WasmObjectBuilder,
) -> Result<EncodedFunction, WasmError> {
    let structured = structurize_function(func, env.opt_level)?;

    // Compute 16-byte-aligned shadow stack frame layout (omitted completely for slotless funcs).
    let mut slot_offsets = vec![0u32; func.slots.len()];
    let mut frame_size = 0u32;
    if func_needs_stack_frame(func) {
        for (i, slot) in func.slots.iter().enumerate() {
            let align = slot.align.max(1);
            frame_size = (frame_size + align - 1) & !(align - 1);
            slot_offsets[i] = frame_size;
            frame_size = frame_size
                .checked_add(slot.size)
                .ok_or_else(|| WasmError::InvalidIr(format!("{}: stack frame overflow", func.name)))?;
        }
        frame_size = (frame_size + 15) & !15;
    }

    // Bind function parameters to Wasm locals 0..param_count.
    let mut val_locs = vec![ValLoc::None; func.values.len()];
    let mut next_param_local = 0u32;
    for &pvid in &func.params {
        let pty = func.values[pvid.index()].ty;
        let vts = lower_type(pty)?;
        val_locs[pvid.index()] = match vts.as_slice() {
            [] => ValLoc::None,
            [_] => {
                let l = next_param_local;
                next_param_local += 1;
                ValLoc::One(l)
            }
            [_, _] => {
                let l0 = next_param_local;
                let l1 = next_param_local + 1;
                next_param_local += 2;
                ValLoc::Two(l0, l1)
            }
            many => {
                let mut v = Vec::with_capacity(many.len());
                for _ in 0..many.len() {
                    v.push(next_param_local);
                    next_param_local += 1;
                }
                ValLoc::Multi(v)
            }
        };
    }

    let param_count = next_param_local;

    let mut fe = FuncEmitter {
        module,
        func,
        env,
        builder,
        param_count,
        locals: Vec::new(),
        val_locs,
        frame_size,
        slot_offsets,
        sp_local: None,
        state_local: None,
        ops: Vec::with_capacity(structured.ops.len() * 4),
        label_stack: Vec::with_capacity(structured.max_label_depth + 4),
    };

    if fe.frame_size > 0 {
        fe.sp_local = Some(fe.alloc_local(ValType::I32));
    }
    if structured.needs_state_local {
        fe.state_local = Some(fe.alloc_local(ValType::I32));
    }

    // Single-use expression stackification (enabled for -O1/-O2/-O3/-Os/-Oz, off at -O0).
    let inlineable = if env.opt_level != OptLevel::None {
        compute_inlineable_values(func)
    } else {
        vec![false; func.values.len()]
    };

    // Allocate locals for all non-param, non-inlineable defined SSA values.
    for (vi, meta) in func.values.iter().enumerate() {
        if meta.flags.contains(ValueFlags::IS_PARAM) || meta.ty.is_void() {
            continue;
        }
        if inlineable[vi] {
            fe.val_locs[vi] = ValLoc::Inline(InstId::new(meta.def));
        } else {
            fe.val_locs[vi] = fe.alloc_value_locals(meta.ty)?;
        }
    }

    // Emit shadow-stack prologue (if frame_size > 0).
    fe.emit_prologue();

    // Linearly lower every structured CFG op, maintaining `fe.label_stack`.
    for cfg_op in &structured.ops {
        match cfg_op {
            CfgOp::BeginBlock(lbl) => {
                fe.ops.push(WasmOp::BlockEmpty);
                fe.label_stack.push(*lbl);
            }
            CfgOp::BeginLoop(lbl) => {
                fe.ops.push(WasmOp::LoopEmpty);
                fe.label_stack.push(*lbl);
            }
            CfgOp::BeginIf { label, cond } => {
                fe.emit_int_unsigned(*cond, TypeId::I1, 0)?;
                fe.ops.push(WasmOp::IfEmpty);
                fe.label_stack.push(*label);
            }
            CfgOp::BeginIfEq {
                label,
                val,
                imm,
                ty,
            } => {
                fe.emit_eq_imm(*val, *imm, *ty)?;
                fe.ops.push(WasmOp::IfEmpty);
                fe.label_stack.push(*label);
            }
            CfgOp::BeginIfStateLt { label, mid } => {
                let st = fe.state_local.expect("state_local");
                fe.ops.push(WasmOp::LocalGet(st));
                fe.ops.push(WasmOp::I32Const(*mid as i32));
                fe.ops.push(WasmOp::I32LtU);
                fe.ops.push(WasmOp::IfEmpty);
                fe.label_stack.push(*label);
            }
            CfgOp::Else(lbl) => {
                debug_assert_eq!(fe.label_stack.last(), Some(lbl));
                fe.ops.push(WasmOp::Else);
            }
            CfgOp::End(lbl) => {
                let popped = fe.label_stack.pop();
                debug_assert_eq!(popped, Some(*lbl));
                fe.ops.push(WasmOp::End);
            }
            CfgOp::BlockBody(bb) => fe.emit_block_body(*bb)?,
            CfgOp::PhiMove { pred, succ } => fe.emit_phi_moves(*pred, *succ)?,
            CfgOp::Br(target) => {
                let d = fe.label_depth(*target)?;
                fe.ops.push(WasmOp::Br(d));
            }
            CfgOp::BrIfEq {
                val,
                imm,
                ty,
                target,
            } => {
                fe.emit_eq_imm(*val, *imm, *ty)?;
                let d = fe.label_depth(*target)?;
                fe.ops.push(WasmOp::BrIf(d));
            }
            CfgOp::BrTable {
                scrutinee,
                scrut_ty,
                base_key,
                targets,
                default,
            } => {
                let mut depths = Vec::with_capacity(targets.len());
                for &t in targets {
                    depths.push(fe.label_depth(t)?);
                }
                let def_depth = fe.label_depth(*default)?;

                if *scrut_ty == TypeId::I64 {
                    let diff = fe.alloc_local(ValType::I64);
                    fe.emit_val(*scrutinee, 0)?;
                    if *base_key != 0 {
                        fe.ops.push(WasmOp::I64Const(*base_key as i64));
                        fe.ops.push(WasmOp::I64Sub);
                    }
                    fe.ops.push(WasmOp::LocalTee(diff));
                    fe.ops.push(WasmOp::I32WrapI64);
                    fe.ops.push(WasmOp::I32Const(targets.len() as i32));
                    fe.ops.push(WasmOp::LocalGet(diff));
                    fe.ops.push(WasmOp::I64Const(targets.len() as i64));
                    fe.ops.push(WasmOp::I64LtU);
                    fe.ops.push(WasmOp::Select);
                } else {
                    fe.emit_int_unsigned(*scrutinee, *scrut_ty, 0)?;
                    if *base_key != 0 {
                        fe.ops.push(WasmOp::I32Const((*base_key as u32) as i32));
                        fe.ops.push(WasmOp::I32Sub);
                    }
                }
                fe.ops.push(WasmOp::BrTable {
                    targets: depths,
                    default: def_depth,
                });
            }
            CfgOp::SetState(s) => {
                let st = fe.state_local.expect("state_local");
                fe.ops.push(WasmOp::I32Const(*s as i32));
                fe.ops.push(WasmOp::LocalSet(st));
            }
            CfgOp::StateDispatch { num_blocks } => {
                let st = fe.state_local.expect("state_local");
                fe.ops.push(WasmOp::LocalGet(st));
                let targets: Vec<u32> = (0..*num_blocks).collect();
                let default = num_blocks.saturating_sub(1);
                fe.ops.push(WasmOp::BrTable { targets, default });
            }
            CfgOp::Return(bb) => fe.emit_return_term(*bb)?,
            CfgOp::TailCall(bb) => fe.emit_tail_call_term(*bb)?,
            CfgOp::Trap(_) | CfgOp::Unreachable => fe.ops.push(WasmOp::Unreachable),
        }
    }

    debug_assert!(fe.label_stack.is_empty());

    // Ensure Wasm function body validation succeeds if control could syntactically
    // reach the closing `end` of a non-void function (e.g. after a block/if whose arms
    // all returned/branched).
    let has_results = !func.sig.returns.is_empty();
    let ends_unconditional = matches!(
        fe.ops.last(),
        Some(
            WasmOp::Return
                | WasmOp::Unreachable
                | WasmOp::ReturnCall { .. }
                | WasmOp::ReturnCallIndirect { .. }
                | WasmOp::Br(_)
                | WasmOp::BrTable { .. }
        )
    );
    if has_results && !ends_unconditional {
        fe.ops.push(WasmOp::Unreachable);
    }

    let _ = fe.module;
    let mut locals = fe.locals;
    let mut ops = fe.ops;

    // Run local pruning, non-overlapping coalescing, and `local.tee` peephole fusion.
    optimize_function_locals(param_count, &mut locals, &mut ops, env.opt_level);

    Ok(EncodedFunction {
        type_idx,
        locals,
        ops,
    })
}
