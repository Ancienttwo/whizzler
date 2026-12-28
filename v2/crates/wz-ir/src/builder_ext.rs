//! WZIR v3 builder extensions (`MemSize`, `MemGrow`, `AtomicWait`, `AtomicNotify`,
//! `WasmSimd`, `SveOp`, `VaStart`, `InlineAsmBr`, and imported module externs).

use super::{FunctionBuilder, ModuleBuilder};
use crate::ids::{BlockId, FuncId, InstId, ValueId};
use crate::inst::{AsmData, InstFlags, Opcode, Signature, ValueFlags};
use crate::sve::{SveData, WasmSimdOp};
use crate::types::TypeId;

impl ModuleBuilder {
    /// Declares an external function with an explicit import module namespace.
    pub fn declare_extern_in_module(
        &mut self,
        import_module: impl Into<String>,
        name: impl Into<String>,
        sig: Signature,
    ) -> FuncId {
        let id = self.module.declare_extern_func(name, sig);
        if let Some(ext) = self.module.extern_funcs.last_mut() {
            ext.import_module = Some(import_module.into());
        }
        id
    }
}

impl FunctionBuilder<'_> {
    /// Emits `MemSize(mem_idx) -> I32`.
    pub fn mem_size(&mut self, mem_idx: u16) -> ValueId {
        self.emit_val(
            Opcode::MemSize,
            InstFlags::NONE,
            TypeId::I32,
            ValueFlags::NONE,
            &[],
            mem_idx,
        )
        .1
    }

    /// Emits `MemGrow(delta, mem_idx) -> I32`.
    pub fn mem_grow(&mut self, delta: ValueId, mem_idx: u16) -> ValueId {
        self.emit_val(
            Opcode::MemGrow,
            InstFlags::NONE,
            TypeId::I32,
            ValueFlags::NONE,
            &[delta.raw()],
            mem_idx,
        )
        .1
    }

    /// Emits `AtomicWait(ptr, expected, timeout, align) -> I32`.
    pub fn atomic_wait(
        &mut self,
        ptr: ValueId,
        expected: ValueId,
        timeout: ValueId,
        align: u32,
    ) -> ValueId {
        self.emit_val(
            Opcode::AtomicWait,
            InstFlags::NONE,
            TypeId::I32,
            ValueFlags::NONE,
            &[ptr.raw(), expected.raw(), timeout.raw(), align],
            0,
        )
        .1
    }

    /// Emits `AtomicNotify(ptr, count, align) -> I32`.
    pub fn atomic_notify(&mut self, ptr: ValueId, count: ValueId, align: u32) -> ValueId {
        self.emit_val(
            Opcode::AtomicNotify,
            InstFlags::NONE,
            TypeId::I32,
            ValueFlags::NONE,
            &[ptr.raw(), count.raw(), align],
            0,
        )
        .1
    }

    /// Emits `WasmSimd(op, args) -> ret_ty`.
    pub fn wasm_simd(&mut self, op: WasmSimdOp, args: &[ValueId], ret_ty: TypeId) -> ValueId {
        let words: Vec<u32> = args.iter().map(|v| v.raw()).collect();
        self.emit_val(
            Opcode::WasmSimd,
            InstFlags::NONE,
            ret_ty,
            ValueFlags::NONE,
            &words,
            op as u16,
        )
        .1
    }

    /// Emits `SveOp(data, args)`. Pass `ret_ty = TypeId::VOID` for void SVE operations.
    pub fn sve_op(&mut self, data: SveData, args: &[ValueId], ret_ty: TypeId) -> Option<ValueId> {
        let aux = self.func.aux_sve.len() as u16;
        self.func.aux_sve.push(data);
        let words: Vec<u32> = args.iter().map(|v| v.raw()).collect();
        if ret_ty.is_void() {
            self.emit_void(Opcode::SveOp, InstFlags::NONE, &words, aux);
            None
        } else {
            Some(
                self.emit_val(
                    Opcode::SveOp,
                    InstFlags::NONE,
                    ret_ty,
                    ValueFlags::NONE,
                    &words,
                    aux,
                )
                .1,
            )
        }
    }

    /// Emits `VaStart(va_list_ptr)`.
    pub fn va_start(&mut self, va_list_ptr: ValueId) -> InstId {
        self.emit_void(Opcode::VaStart, InstFlags::NONE, &[va_list_ptr.raw()], 0)
    }

    /// Emits `InlineAsmBr` terminator with optional `fallthrough` block (`None` for `noreturn`)
    /// and ordered `labels` targets referenced by [`crate::AsmOperandKind::Label`].
    pub fn inline_asm_br(
        &mut self,
        data: AsmData,
        ret_ty: TypeId,
        fallthrough: Option<BlockId>,
        labels: &[BlockId],
    ) -> (InstId, Option<ValueId>) {
        let aux = self.func.aux_asm.len() as u16;
        self.func.aux_asm.push(data);
        let mut words = Vec::with_capacity(1 + labels.len());
        words.push(fallthrough.unwrap_or(BlockId::INVALID).raw());
        words.extend(labels.iter().map(|b| b.raw()));
        if ret_ty.is_void() {
            let id = self.emit_void(Opcode::InlineAsmBr, InstFlags::NONE, &words, aux);
            (id, None)
        } else {
            let (id, val) = self.emit_val(
                Opcode::InlineAsmBr,
                InstFlags::NONE,
                ret_ty,
                ValueFlags::NONE,
                &words,
                aux,
            );
            (id, Some(val))
        }
    }
}
