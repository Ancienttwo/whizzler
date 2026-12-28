//! Signature lowering, `-multivalue` implicit `sret` return demotion, and
//! direct/indirect/tail call emission for `wz-wasm`.

use wz_ir::{BlockId, CallTarget, FuncEntry, Function, Inst, Module, Opcode, TypeId, ValueId};
use wz_target::WasmFeatures;

use crate::WasmError;
use crate::encode::{MemArg, ValType, WasmFuncType, WasmOp};
use crate::encode_simd::SimdOp;

use super::eh::is_wz_wasm_throw_fid;
use super::softfloat::collect_func_float_helpers;
use super::{FuncEmitter, lower_type};

fn type_contains_f128(ty: TypeId) -> bool {
    if ty == TypeId::F128 {
        return true;
    }
    if let Some((a, b)) = ty.pair_elements() {
        return type_contains_f128(a) || type_contains_f128(b);
    }
    if let Some((elem, _)) = ty.multi_elements() {
        return type_contains_f128(elem);
    }
    false
}

/// Returns `true` when `sig` demotes its return value(s) to an implicit leading
/// `i32` `sret` pointer (either because `-multivalue` forbids >1 Wasm return
/// slot, or because `f128` returns always use `sret` in the Wasm32 C/Rust ABI).
pub(super) fn sig_uses_implicit_sret(
    sig: &wz_ir::Signature,
    raw_rets: &[ValType],
    features: WasmFeatures,
) -> bool {
    (!features.multivalue && raw_rets.len() > 1)
        || sig.returns.iter().any(|&r| type_contains_f128(r))
}

pub(super) fn raw_return_types(
    sig: &wz_ir::Signature,
    features: WasmFeatures,
) -> Result<Vec<ValType>, WasmError> {
    let mut results = Vec::with_capacity(sig.returns.len());
    for &r in &sig.returns {
        results.extend(lower_type(r, features)?);
    }
    Ok(results)
}

pub(super) fn sret_layout(vts: &[ValType]) -> (Vec<u32>, u32) {
    let mut offsets = Vec::with_capacity(vts.len());
    let mut cur = 0u32;
    for &vt in vts {
        let (sz, al) = match vt {
            ValType::I32 | ValType::F32 => (4u32, 4u32),
            ValType::I64 | ValType::F64 => (8u32, 8u32),
            ValType::V128 => (16u32, 16u32),
            ValType::ExnRef => (4u32, 4u32),
        };
        cur = (cur + al - 1) & !(al - 1);
        offsets.push(cur);
        cur += sz;
    }
    let total = (cur + 15) & !15;
    (offsets, total)
}

pub(super) fn lower_signature(
    sig: &wz_ir::Signature,
    features: WasmFeatures,
) -> Result<WasmFuncType, WasmError> {
    let mut params = Vec::with_capacity(sig.params.len() + 2);
    let mut results = raw_return_types(sig, features)?;
    if sig_uses_implicit_sret(sig, &results, features) {
        params.push(ValType::I32);
        results.clear();
    }
    for &p in &sig.params {
        params.extend(lower_type(p, features)?);
    }
    if sig.variadic {
        params.push(ValType::I32);
    }
    Ok(WasmFuncType { params, results })
}

pub(super) fn func_sret_call_scratch_size(
    module: &Module,
    func: &Function,
    features: WasmFeatures,
) -> Result<u32, WasmError> {
    let mut max_bytes = 0u32;
    if collect_func_float_helpers(func, &mut Vec::new()) {
        max_bytes = max_bytes.max(16);
    }
    for cd in &func.aux_calls {
        let sig = match &cd.target {
            CallTarget::Direct(fid) => match module.func_index.get(fid.index()) {
                Some(&FuncEntry::Defined(di)) => &module.functions[di as usize].sig,
                Some(&FuncEntry::Extern(ei)) => &module.extern_funcs[ei as usize].sig,
                None => continue,
            },
            CallTarget::Indirect(sig) => sig,
        };
        let rets = raw_return_types(sig, features)?;
        if sig_uses_implicit_sret(sig, &rets, features) {
            let (_, total) = sret_layout(&rets);
            max_bytes = max_bytes.max(total);
        }
    }
    Ok(max_bytes)
}

/// Returns `true` if `func` contains any variadic call passing >= 1 anonymous
/// argument (which requires importing `env.__stack_pointer`).
pub(super) fn func_has_variadic_anon_call(module: &Module, func: &Function) -> bool {
    for inst in &func.insts {
        if !matches!(
            inst.op,
            Opcode::Call | Opcode::IndirectCall | Opcode::TailCall | Opcode::Invoke
        ) {
            continue;
        }
        let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
            continue;
        };
        let raw = func.inst_raw_operands(inst);
        let prefix = if inst.op == Opcode::Invoke { 2 } else { 0 };
        let (sig, arg_count) = match &cd.target {
            CallTarget::Direct(fid) => {
                let sig = match module.func_index.get(fid.index()) {
                    Some(&FuncEntry::Defined(di)) => &module.functions[di as usize].sig,
                    Some(&FuncEntry::Extern(ei)) => &module.extern_funcs[ei as usize].sig,
                    None => continue,
                };
                (sig, raw.len().saturating_sub(prefix))
            }
            CallTarget::Indirect(sig) => (sig, raw.len().saturating_sub(prefix + 1)),
        };
        if sig.variadic {
            let fixed = cd
                .fixed_arg_count
                .map(|n| n as usize)
                .unwrap_or(sig.params.len());
            if arg_count > fixed {
                return true;
            }
        }
    }
    false
}

impl<'a> FuncEmitter<'a> {
    pub(super) fn emit_return_term(&mut self, bb: BlockId) -> Result<(), WasmError> {
        let last = self.func.blocks[bb.index()].last_inst;
        let inst = self.func.insts[last.index()];
        let ops = self.func.inst_raw_operands(&inst);
        if let Some(sret_loc) = self.sret_param_local {
            // `-multivalue` demotion: store flattened return slots through leading `sret` pointer.
            let vts = self.sret_return_types.clone();
            let (offsets, _) = sret_layout(&vts);
            let mut temps = Vec::with_capacity(vts.len());
            for &vt in &vts {
                temps.push(self.alloc_local(vt));
            }
            for &raw in ops {
                self.emit_val(ValueId::new(raw), 0)?;
            }
            for &t in temps.iter().rev() {
                self.ops.push(WasmOp::LocalSet(t));
            }
            for ((&vt, &off), &t) in vts.iter().zip(offsets.iter()).zip(temps.iter()) {
                self.ops.push(WasmOp::LocalGet(sret_loc));
                self.ops.push(WasmOp::LocalGet(t));
                self.emit_sret_store_valtype(vt, off);
            }
            self.emit_epilogue_restore_sp();
            self.ops.push(WasmOp::Return);
            return Ok(());
        }
        // Push return values onto stack first, then restore $sp (net-0 stack), then return.
        for &raw in ops {
            self.emit_val(ValueId::new(raw), 0)?;
        }
        self.emit_epilogue_restore_sp();
        self.ops.push(WasmOp::Return);
        Ok(())
    }

    pub(super) fn emit_sret_store_valtype(&mut self, vt: ValType, offset: u32) {
        match vt {
            ValType::I32 => self.ops.push(WasmOp::I32Store(MemArg {
                align_log2: 2,
                offset,
            })),
            ValType::I64 => self.ops.push(WasmOp::I64Store(MemArg {
                align_log2: 3,
                offset,
            })),
            ValType::F32 => self.ops.push(WasmOp::F32Store(MemArg {
                align_log2: 2,
                offset,
            })),
            ValType::F64 => self.ops.push(WasmOp::F64Store(MemArg {
                align_log2: 3,
                offset,
            })),
            ValType::V128 => self.ops.push(WasmOp::Simd(SimdOp::V128Store(MemArg {
                align_log2: 4,
                offset,
            }))),
            ValType::ExnRef => unreachable!("exnref cannot be stored in linear memory"),
        }
    }

    pub(super) fn emit_sret_load_valtype(&mut self, vt: ValType, offset: u32) {
        match vt {
            ValType::I32 => self.ops.push(WasmOp::I32Load(MemArg {
                align_log2: 2,
                offset,
            })),
            ValType::I64 => self.ops.push(WasmOp::I64Load(MemArg {
                align_log2: 3,
                offset,
            })),
            ValType::F32 => self.ops.push(WasmOp::F32Load(MemArg {
                align_log2: 2,
                offset,
            })),
            ValType::F64 => self.ops.push(WasmOp::F64Load(MemArg {
                align_log2: 3,
                offset,
            })),
            ValType::V128 => self.ops.push(WasmOp::Simd(SimdOp::V128Load(MemArg {
                align_log2: 4,
                offset,
            }))),
            ValType::ExnRef => unreachable!("exnref cannot be loaded from linear memory"),
        }
    }

    pub(super) fn emit_tail_call_term(&mut self, bb: BlockId) -> Result<(), WasmError> {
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
                if is_wz_wasm_throw_fid(self.module, fid) {
                    return self.emit_wz_wasm_throw(raw, 0, true);
                }
                let target_sig = match self.module.func_index[fid.index()] {
                    FuncEntry::Defined(di) => &self.module.functions[di as usize].sig,
                    FuncEntry::Extern(ei) => &self.module.extern_funcs[ei as usize].sig,
                };
                let is_variadic = target_sig.variadic;
                let fixed_count = if is_variadic {
                    cd.fixed_arg_count
                        .map(|n| n as usize)
                        .unwrap_or(target_sig.params.len())
                        .min(raw.len())
                } else {
                    raw.len()
                };
                let va_buf_info = if is_variadic {
                    self.emit_vararg_buffer_setup(&raw[fixed_count..], 0)?
                } else {
                    None
                };
                if let Some(sret_loc) = self.sret_param_local {
                    self.ops.push(WasmOp::LocalGet(sret_loc));
                }
                for &a in &raw[..fixed_count] {
                    self.emit_val(ValueId::new(a), 0)?;
                }
                if is_variadic {
                    if let Some((va_buf, _)) = va_buf_info {
                        self.ops.push(WasmOp::LocalGet(va_buf));
                    } else {
                        self.ops.push(WasmOp::I32Const(0));
                    }
                }
                if self.env.features.tail_call && self.frame_size == 0 && va_buf_info.is_none() {
                    self.ops.push(WasmOp::ReturnCall {
                        func_idx: self.env.func_wasm_idx[fid.index()],
                        sym_idx: self.env.func_sym_idx[fid.index()],
                    });
                } else {
                    self.ops.push(WasmOp::Call {
                        func_idx: self.env.func_wasm_idx[fid.index()],
                        sym_idx: self.env.func_sym_idx[fid.index()],
                    });
                    self.emit_vararg_buffer_teardown(va_buf_info);
                    self.emit_epilogue_restore_sp();
                    self.ops.push(WasmOp::Return);
                }
            }
            CallTarget::Indirect(sig) => {
                if raw.is_empty() {
                    return Err(WasmError::InvalidIr(
                        "indirect TailCall missing callee".into(),
                    ));
                }
                let callee = ValueId::new(raw[0]);
                let call_args = &raw[1..];
                let is_variadic = sig.variadic;
                let fixed_count = if is_variadic {
                    cd.fixed_arg_count
                        .map(|n| n as usize)
                        .unwrap_or(sig.params.len())
                        .min(call_args.len())
                } else {
                    call_args.len()
                };
                let va_buf_info = if is_variadic {
                    self.emit_vararg_buffer_setup(&call_args[fixed_count..], 0)?
                } else {
                    None
                };
                if let Some(sret_loc) = self.sret_param_local {
                    self.ops.push(WasmOp::LocalGet(sret_loc));
                }
                for &a in &call_args[..fixed_count] {
                    self.emit_val(ValueId::new(a), 0)?;
                }
                if is_variadic {
                    if let Some((va_buf, _)) = va_buf_info {
                        self.ops.push(WasmOp::LocalGet(va_buf));
                    } else {
                        self.ops.push(WasmOp::I32Const(0));
                    }
                }
                self.emit_val(callee, 0)?;
                let wtype = lower_signature(&sig, self.env.features)?;
                let type_idx = self.builder.intern_type(wtype);
                let table_sym = if self.env.features.reference_types {
                    self.env.table_sym
                } else {
                    None
                };
                if self.env.features.tail_call && self.frame_size == 0 && va_buf_info.is_none() {
                    self.ops.push(WasmOp::ReturnCallIndirect {
                        type_idx,
                        table_sym_idx: table_sym,
                    });
                } else {
                    self.ops.push(WasmOp::CallIndirect {
                        type_idx,
                        table_sym_idx: table_sym,
                    });
                    self.emit_vararg_buffer_teardown(va_buf_info);
                    self.emit_epilogue_restore_sp();
                    self.ops.push(WasmOp::Return);
                }
            }
        }
        Ok(())
    }

    pub(super) fn emit_sret_scratch_addr(&mut self) -> Result<u32, WasmError> {
        let sp = self.sp_local.ok_or_else(|| {
            WasmError::InvalidIr("missing sp_local for sret call".into())
        })?;
        let off = self.sret_scratch_offset.ok_or_else(|| {
            WasmError::InvalidIr("missing sret_scratch_offset for sret call".into())
        })?;
        self.ops.push(WasmOp::LocalGet(sp));
        if off != 0 {
            self.ops.push(WasmOp::I32Const(off as i32));
            self.ops.push(WasmOp::I32Add);
        }
        Ok(off)
    }

    pub(super) fn emit_call(&mut self, inst: &Inst, depth: usize) -> Result<(), WasmError> {
        let cd = self
            .func
            .aux_calls
            .get(inst.aux as usize)
            .ok_or_else(|| WasmError::InvalidIr("Call missing CallData".into()))?
            .clone();
        let CallTarget::Direct(fid) = cd.target else {
            return Err(WasmError::InvalidIr("Call with indirect target".into()));
        };
        if is_wz_wasm_throw_fid(self.module, fid) {
            let raw = self.func.inst_raw_operands(inst);
            return self.emit_wz_wasm_throw(raw, depth, true);
        }
        let f_idx = fid.index();
        if f_idx >= self.env.func_wasm_idx.len() {
            return Err(WasmError::InvalidIr(format!(
                "Call FuncId({f_idx}) out of bounds"
            )));
        }
        let target_sig = match self.module.func_index[f_idx] {
            FuncEntry::Defined(di) => &self.module.functions[di as usize].sig,
            FuncEntry::Extern(ei) => &self.module.extern_funcs[ei as usize].sig,
        };
        let raw_rets = raw_return_types(target_sig, self.env.features)?;
        let use_sret = sig_uses_implicit_sret(target_sig, &raw_rets, self.env.features);
        let raw = self.func.inst_raw_operands(inst);
        let is_variadic = target_sig.variadic;
        let fixed_count = if is_variadic {
            cd.fixed_arg_count
                .map(|n| n as usize)
                .unwrap_or(target_sig.params.len())
                .min(raw.len())
        } else {
            raw.len()
        };
        let va_buf_info = if is_variadic {
            self.emit_vararg_buffer_setup(&raw[fixed_count..], depth)?
        } else {
            None
        };
        if use_sret {
            let _ = self.emit_sret_scratch_addr()?;
        }
        for &a in &raw[..fixed_count] {
            self.emit_val(ValueId::new(a), depth)?;
        }
        if is_variadic {
            if let Some((va_buf, _)) = va_buf_info {
                self.ops.push(WasmOp::LocalGet(va_buf));
            } else {
                self.ops.push(WasmOp::I32Const(0));
            }
        }
        self.ops.push(WasmOp::Call {
            func_idx: self.env.func_wasm_idx[f_idx],
            sym_idx: self.env.func_sym_idx[f_idx],
        });
        self.emit_vararg_buffer_teardown(va_buf_info);
        if use_sret && inst.result.is_valid() {
            let (offsets, _) = sret_layout(&raw_rets);
            let sp = self.sp_local.expect("sp_local");
            let base = self.sret_scratch_offset.expect("sret_scratch_offset");
            for (&vt, &off) in raw_rets.iter().zip(offsets.iter()) {
                self.ops.push(WasmOp::LocalGet(sp));
                self.emit_sret_load_valtype(vt, base + off);
            }
        }
        Ok(())
    }

    pub(super) fn emit_indirect_call(
        &mut self,
        inst: &Inst,
        depth: usize,
    ) -> Result<(), WasmError> {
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
        let raw_rets = raw_return_types(&sig, self.env.features)?;
        let use_sret = sig_uses_implicit_sret(&sig, &raw_rets, self.env.features);
        let callee = ValueId::new(raw[0]);
        let call_args = &raw[1..];
        let is_variadic = sig.variadic;
        let fixed_count = if is_variadic {
            cd.fixed_arg_count
                .map(|n| n as usize)
                .unwrap_or(sig.params.len())
                .min(call_args.len())
        } else {
            call_args.len()
        };
        let va_buf_info = if is_variadic {
            self.emit_vararg_buffer_setup(&call_args[fixed_count..], depth)?
        } else {
            None
        };
        if use_sret {
            let _ = self.emit_sret_scratch_addr()?;
        }
        for &a in &call_args[..fixed_count] {
            self.emit_val(ValueId::new(a), depth)?;
        }
        if is_variadic {
            if let Some((va_buf, _)) = va_buf_info {
                self.ops.push(WasmOp::LocalGet(va_buf));
            } else {
                self.ops.push(WasmOp::I32Const(0));
            }
        }
        self.emit_val(callee, depth)?;
        let wtype = lower_signature(&sig, self.env.features)?;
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
        self.emit_vararg_buffer_teardown(va_buf_info);
        if use_sret && inst.result.is_valid() {
            let (offsets, _) = sret_layout(&raw_rets);
            let sp = self.sp_local.expect("sp_local");
            let base = self.sret_scratch_offset.expect("sret_scratch_offset");
            for (&vt, &off) in raw_rets.iter().zip(offsets.iter()) {
                self.ops.push(WasmOp::LocalGet(sp));
                self.emit_sret_load_valtype(vt, base + off);
            }
        }
        Ok(())
    }
}
