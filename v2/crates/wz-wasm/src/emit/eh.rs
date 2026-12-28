//! WebAssembly Exception Handling (`+exception-handling`) lowering for `wz-wasm`:
//! - `Opcode::Invoke` -> `try_table (catch_ref $__cpp_exception 0) (catch_all_ref 1)`
//! - `Opcode::LandingPad` -> `{exn_ptr, selector}` + per-pad `exnref` capture
//! - `Opcode::Resume` -> shadow-stack SP restore + `local.get $exnref; throw_ref`
//!   (with `throw $__cpp_exception` fallback for non-landingpad pointers)
//! - Funclet EH pads (`CatchSwitch`/`CatchPad`/`CleanupPad`/`CatchRet`/`CleanupRet`)
//! - Intrinsic `"__wz_wasm_throw"` -> direct `throw $__cpp_exception` (tag 0)

use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, CallTarget, ConstData, EhAux, FuncEntry, FuncId, Function, Inst, Module, Opcode,
    TypeId, ValueId,
};
use wz_target::WasmFeatures;

use crate::WasmError;
use crate::encode::{
    CatchClause, EhOp, MemArg, ValType, WASM_SYM_BINDING_WEAK, WasmBlockType, WasmDefinedTag,
    WasmFuncType, WasmObjectBuilder, WasmOp, WasmSymbol,
};

use super::calls::{lower_signature, raw_return_types, sig_uses_implicit_sret, sret_layout};
use super::{FuncEmitter, ValLoc};

/// Reserved internal runtime symbol lowered directly to Wasm `throw $__cpp_exception`.
pub(super) const WZ_WASM_THROW_SYM: &str = "__wz_wasm_throw";

/// Standard LLVM / Rust / C++ WebAssembly exception tag symbol (`(param i32) -> ()`).
pub(super) const CPP_EXCEPTION_TAG_NAME: &str = "__cpp_exception";

/// Returns `true` if `op` is any `wz-ir` exception-handling opcode.
#[inline]
pub(super) fn is_eh_opcode(op: Opcode) -> bool {
    op.is_eh_pad()
        || matches!(
            op,
            Opcode::Invoke | Opcode::Resume | Opcode::CatchRet | Opcode::CleanupRet
        )
}

/// Returns `true` if `fid` refers to the reserved `"__wz_wasm_throw"` pseudo-symbol.
#[inline]
pub(super) fn is_wz_wasm_throw_fid(module: &Module, fid: FuncId) -> bool {
    match module.func_index.get(fid.index()) {
        Some(&FuncEntry::Extern(ei)) => module.extern_funcs[ei as usize].name == WZ_WASM_THROW_SYM,
        _ => false,
    }
}

/// Pre-scans `module` for any EH opcode or `"__wz_wasm_throw"` call.
///
/// Fails closed with `WasmError::Unsupported` if any EH construct is present
/// while `!features.exception_handling`. Returns `Ok(true)` if the module needs
/// the `__cpp_exception` tag registered.
pub(super) fn scan_module_eh(module: &Module, features: WasmFeatures) -> Result<bool, WasmError> {
    let mut needs_eh = false;
    for func in &module.functions {
        for inst in &func.insts {
            if is_eh_opcode(inst.op) {
                if !features.exception_handling {
                    return Err(WasmError::Unsupported(format!(
                        "{}: exception-handling opcode `{}` requires `+exception-handling` on wasm32",
                        func.name, inst.op
                    )));
                }
                needs_eh = true;
            } else if matches!(inst.op, Opcode::Call | Opcode::TailCall)
                && let Some(cd) = func.aux_calls.get(inst.aux as usize)
                && let CallTarget::Direct(fid) = cd.target
                && is_wz_wasm_throw_fid(module, fid)
            {
                if !features.exception_handling {
                    return Err(WasmError::Unsupported(format!(
                        "{}: `{WZ_WASM_THROW_SYM}` requires `+exception-handling` on wasm32",
                        func.name
                    )));
                }
                needs_eh = true;
            }
        }
    }
    Ok(needs_eh)
}

/// Returns `true` if `func` uses any EH opcode or calls `"__wz_wasm_throw"`.
pub(super) fn func_uses_eh(module: &Module, func: &Function) -> bool {
    func.insts.iter().any(|inst| {
        if is_eh_opcode(inst.op) {
            return true;
        }
        if matches!(inst.op, Opcode::Call | Opcode::TailCall)
            && let Some(cd) = func.aux_calls.get(inst.aux as usize)
            && let CallTarget::Direct(fid) = cd.target
        {
            return is_wz_wasm_throw_fid(module, fid);
        }
        false
    })
}

/// Returns `true` if `func` contains at least one `Opcode::Invoke`.
pub(super) fn func_has_invoke(func: &Function) -> bool {
    func.insts.iter().any(|inst| inst.op == Opcode::Invoke)
}

/// Defines the weak `__cpp_exception` tag (`(param i32) -> ()`) in `builder`'s
/// Tag section (Section 13) and Linking v2 symbol table (`SYMTAB_EVENT`),
/// returning `(tag_idx, tag_sym_idx)`.
///
/// Using `WASM_SYM_BINDING_WEAK` allows:
/// - Standalone / multi-object `wz-wasm` links to merge all weak definitions
///   into one self-contained Tag section with zero external imports, AND
/// - Linking against `libunwind` / Emscripten / WASI libc's strong global
///   `__cpp_exception` tag definition without duplicate-symbol conflicts.
pub(super) fn register_cpp_exception_tag(builder: &mut WasmObjectBuilder) -> (u32, u32) {
    let type_idx = builder.intern_type(WasmFuncType {
        params: vec![ValType::I32],
        results: Vec::new(),
    });
    let tag_idx = (builder.tag_imports.len() + builder.defined_tags.len()) as u32;
    builder.defined_tags.push(WasmDefinedTag { type_idx });
    let sym_idx = builder.symbols.len() as u32;
    builder.symbols.push(WasmSymbol::Event {
        flags: WASM_SYM_BINDING_WEAK,
        event_idx: tag_idx,
        name: Some(CPP_EXCEPTION_TAG_NAME.to_owned()),
    });
    (tag_idx, sym_idx)
}

/// Per-function Wasm EH lowering state held inside [`FuncEmitter`].
#[derive(Default)]
pub(super) struct EhFuncState {
    /// Transient `i32` local receiving the caught `__cpp_exception` pointer from `try_table`.
    exn_ptr_local: Option<u32>,
    /// Transient `exnref` local receiving the caught exception reference from `try_table`.
    exnref_local: Option<u32>,
    /// Transient `i32` local (`0` = normal return, `1` = unwound) set by `InvokeCheck`.
    did_unwind_local: Option<u32>,
    /// Saved `__stack_pointer` local for frameless functions that catch exceptions.
    saved_sp_local: Option<u32>,
    /// Dedicated `ValType::ExnRef` local per `LandingPad` / `CleanupPad` result `ValueId`,
    /// preserving the caught `exnref` across nested `Invoke`s inside cleanup code.
    lp_exnref_locals: FxHashMap<ValueId, u32>,
    /// Maps `ExtractResult(lp, 0)` values back to their parent `LandingPad` `ValueId`.
    extract0_to_lp: FxHashMap<ValueId, ValueId>,
    /// Parallel `ValType::ExnRef` local for `Phi` nodes merging landing-pad values.
    phi_exnref_locals: FxHashMap<ValueId, u32>,
}

impl<'a> FuncEmitter<'a> {
    /// Initializes per-function EH locals and `LandingPad`/`Phi` `exnref` tracking.
    pub(super) fn init_eh_state(&mut self) {
        if !func_uses_eh(self.module, self.func) {
            return;
        }
        let has_invoke = func_has_invoke(self.func);
        let has_pads = self.func.insts.iter().any(|i| i.op.is_eh_pad());
        if has_invoke || has_pads {
            self.eh.exn_ptr_local = Some(self.alloc_local(ValType::I32));
            self.eh.exnref_local = Some(self.alloc_local(ValType::ExnRef));
        }
        if has_invoke {
            self.eh.did_unwind_local = Some(self.alloc_local(ValType::I32));
            if self.frame_size == 0 && self.env.stack_pointer_sym.is_some() {
                self.eh.saved_sp_local = Some(self.alloc_local(ValType::I32));
            }
        }
        for inst in &self.func.insts {
            if matches!(inst.op, Opcode::LandingPad | Opcode::CleanupPad) && inst.result.is_valid()
            {
                let loc = self.alloc_local(ValType::ExnRef);
                self.eh.lp_exnref_locals.insert(inst.result, loc);
            }
        }
        for inst in &self.func.insts {
            if inst.op == Opcode::ExtractResult && inst.aux == 0 && inst.result.is_valid() {
                let raw = self.func.inst_raw_operands(inst);
                if let Some(&src) = raw.first() {
                    let src_v = ValueId::new(src);
                    if self.eh.lp_exnref_locals.contains_key(&src_v) {
                        self.eh.extract0_to_lp.insert(inst.result, src_v);
                    }
                }
            }
        }
        // Track any `Phi` merging values derived from `LandingPad`s so shared
        // resume blocks preserve the exact caught `exnref` across nested invokes.
        let mut changed = true;
        while changed {
            changed = false;
            for inst in &self.func.insts {
                if inst.op != Opcode::Phi
                    || !inst.result.is_valid()
                    || self.eh.phi_exnref_locals.contains_key(&inst.result)
                {
                    continue;
                }
                let raw = self.func.inst_raw_operands(inst);
                let mut any_lp_src = false;
                let mut i = 1;
                while i < raw.len() {
                    let src = ValueId::new(raw[i]);
                    if self.lookup_exnref_local(src).is_some() {
                        any_lp_src = true;
                        break;
                    }
                    i += 2;
                }
                if any_lp_src {
                    let loc = self.alloc_local(ValType::ExnRef);
                    self.eh.phi_exnref_locals.insert(inst.result, loc);
                    changed = true;
                }
            }
        }
    }

    fn lookup_exnref_local(&self, v: ValueId) -> Option<u32> {
        if let Some(&loc) = self.eh.lp_exnref_locals.get(&v) {
            return Some(loc);
        }
        if let Some(lp) = self.eh.extract0_to_lp.get(&v)
            && let Some(&loc) = self.eh.lp_exnref_locals.get(lp)
        {
            return Some(loc);
        }
        self.eh.phi_exnref_locals.get(&v).copied()
    }

    /// Saves `env.__stack_pointer` in the prologue for frameless functions that
    /// catch exceptions (so unwinding from callees with shadow-stack frames
    /// never leaks `__stack_pointer`).
    pub(super) fn emit_eh_prologue_save_sp(&mut self) {
        if let Some(saved) = self.eh.saved_sp_local
            && let Some(sp_sym) = self.env.stack_pointer_sym
        {
            self.ops.push(WasmOp::GlobalGet {
                global_idx: 0,
                sym_idx: sp_sym,
            });
            self.ops.push(WasmOp::LocalSet(saved));
        }
    }

    /// Restores `env.__stack_pointer` immediately upon catching an exception.
    fn emit_eh_restore_sp_on_catch(&mut self) {
        let Some(sp_sym) = self.env.stack_pointer_sym else {
            return;
        };
        if let Some(sp) = self.sp_local {
            self.ops.push(WasmOp::LocalGet(sp));
            self.ops.push(WasmOp::GlobalSet {
                global_idx: 0,
                sym_idx: sp_sym,
            });
        } else if let Some(saved) = self.eh.saved_sp_local {
            self.ops.push(WasmOp::LocalGet(saved));
            self.ops.push(WasmOp::GlobalSet {
                global_idx: 0,
                sym_idx: sp_sym,
            });
        }
    }

    /// Copies parallel `exnref` locals for any landing-pad `Phi` on edge `(pred -> succ)`.
    pub(super) fn emit_eh_phi_moves(&mut self, pred: BlockId, succ: BlockId) {
        if self.eh.phi_exnref_locals.is_empty() {
            return;
        }
        let mut moves: Vec<(u32, u32)> = Vec::new();
        for iid in self.func.block_insts(succ) {
            let inst = self.func.insts[iid.index()];
            if inst.op != Opcode::Phi {
                break;
            }
            let Some(&dst_loc) = self.eh.phi_exnref_locals.get(&inst.result) else {
                continue;
            };
            let raw = self.func.inst_raw_operands(&inst);
            let mut i = 0;
            while i + 1 < raw.len() {
                if BlockId::new(raw[i]) == pred {
                    let src = ValueId::new(raw[i + 1]);
                    if let Some(src_loc) = self.lookup_exnref_local(src)
                        && src_loc != dst_loc
                    {
                        moves.push((dst_loc, src_loc));
                    }
                    break;
                }
                i += 2;
            }
        }
        for &(_, src_loc) in &moves {
            self.ops.push(WasmOp::LocalGet(src_loc));
        }
        for &(dst_loc, _) in moves.iter().rev() {
            self.ops.push(WasmOp::LocalSet(dst_loc));
        }
    }

    /// Lowers a call to the reserved `"__wz_wasm_throw"(tag: i32, ptr: ptr)`
    /// intrinsic directly to `throw $__cpp_exception` without importing any
    /// external function.
    ///
    /// Fails closed if `!features.exception_handling` or if `tag` is statically
    /// known to be non-zero; traps at runtime if a dynamic `tag` is non-zero.
    pub(super) fn emit_wz_wasm_throw(
        &mut self,
        raw_args: &[u32],
        depth: usize,
        restore_sp: bool,
    ) -> Result<(), WasmError> {
        if !self.env.features.exception_handling {
            return Err(WasmError::Unsupported(format!(
                "{}: `{WZ_WASM_THROW_SYM}` requires `+exception-handling` on wasm32",
                self.func.name
            )));
        }
        if raw_args.len() != 2 {
            return Err(WasmError::InvalidIr(format!(
                "{}: `{WZ_WASM_THROW_SYM}` expects 2 arguments (tag, ptr), got {}",
                self.func.name,
                raw_args.len()
            )));
        }
        let (tag_idx, tag_sym_idx) = self.env.eh_cpp_tag.ok_or_else(|| {
            WasmError::InvalidIr(format!(
                "{}: missing `__cpp_exception` tag registration",
                self.func.name
            ))
        })?;

        let tag_vid = ValueId::new(raw_args[0]);
        let ptr_vid = ValueId::new(raw_args[1]);

        match eval_const_tag_u32(self.func, tag_vid) {
            Some(0) => {}
            Some(other) => {
                return Err(WasmError::Unsupported(format!(
                    "{}: `{WZ_WASM_THROW_SYM}` unsupported tag {other} (only tag 0 `__cpp_exception` is supported)",
                    self.func.name
                )));
            }
            None => {
                // Runtime guard: only tag 0 (`__cpp_exception`) is valid.
                self.emit_val(tag_vid, depth)?;
                self.ops.push(WasmOp::IfEmpty);
                self.ops.push(WasmOp::Unreachable);
                self.ops.push(WasmOp::End);
            }
        }

        if restore_sp {
            self.emit_epilogue_restore_sp();
        }
        self.emit_val(ptr_vid, depth)?;
        self.ops.push(WasmOp::Eh(EhOp::Throw {
            tag_idx,
            tag_sym_idx,
        }));
        Ok(())
    }

    /// Emits a self-contained `try_table` around the `Opcode::Invoke` terminator
    /// of `bb`, records `$did_unwind` (`0` = normal, `1` = unwound), restores
    /// `__stack_pointer` on catch, and opens `if (!did_unwind)` so the caller's
    /// `CfgOp` stream handles `normal_bb` and `unwind_bb` identically to `Branch`.
    pub(super) fn emit_invoke_check(&mut self, bb: BlockId) -> Result<(), WasmError> {
        let last = self.func.blocks[bb.index()].last_inst;
        let inst = self.func.insts[last.index()];
        let cd = self
            .func
            .aux_calls
            .get(inst.aux as usize)
            .ok_or_else(|| WasmError::InvalidIr("Invoke missing CallData".into()))?
            .clone();
        let raw = self.func.inst_raw_operands(&inst);
        if raw.len() < 2 {
            return Err(WasmError::InvalidIr("Invoke missing target blocks".into()));
        }
        let call_raw = &raw[2..];

        let (tag_idx, tag_sym_idx) = self.env.eh_cpp_tag.ok_or_else(|| {
            WasmError::InvalidIr(format!(
                "{}: Invoke without registered `__cpp_exception` tag",
                self.func.name
            ))
        })?;
        let exn_ptr_loc = self.eh.exn_ptr_local.expect("eh exn_ptr_local");
        let exnref_loc = self.eh.exnref_local.expect("eh exnref_local");
        let did_unwind_loc = self.eh.did_unwind_local.expect("eh did_unwind_local");

        let cpp_catch_block_ty = self.builder.intern_type(WasmFuncType {
            params: Vec::new(),
            results: vec![ValType::I32, ValType::ExnRef],
        });

        self.ops.push(WasmOp::I32Const(0));
        self.ops.push(WasmOp::LocalSet(did_unwind_loc));

        // block $done ()
        //   block $caught_all (result exnref)
        //     block $caught_cpp (result i32 exnref)
        //       try_table () (catch_ref $__cpp_exception 0) (catch_all_ref 1)
        //         <call / call_indirect / __wz_wasm_throw>
        //       end
        //       br 2   ;; normal return -> $done
        //     end      ;; $caught_cpp: stack = [i32, exnref]
        //     local.set $exnref
        //     local.set $exn_ptr
        //     i32.const 1; local.set $did_unwind
        //     <restore __stack_pointer>
        //     br 1     ;; -> $done
        //   end        ;; $caught_all: stack = [exnref]
        //   local.set $exnref
        //   i32.const 0; local.set $exn_ptr
        //   i32.const 1; local.set $did_unwind
        //   <restore __stack_pointer>
        // end          ;; $done
        self.ops.push(WasmOp::BlockEmpty);
        self.ops
            .push(WasmOp::BlockTyped(WasmBlockType::Val(ValType::ExnRef)));
        self.ops
            .push(WasmOp::BlockTyped(WasmBlockType::TypeIdx(cpp_catch_block_ty)));
        self.ops.push(WasmOp::Eh(EhOp::TryTable {
            block_type: WasmBlockType::Empty,
            clauses: vec![
                CatchClause::CatchRef {
                    tag_idx,
                    tag_sym_idx,
                    label: 0,
                },
                CatchClause::CatchAllRef { label: 1 },
            ],
        }));

        self.emit_invoke_call_body(&inst, &cd, call_raw)?;

        self.ops.push(WasmOp::End); // end try_table
        self.ops.push(WasmOp::Br(2)); // -> $done (normal path)

        self.ops.push(WasmOp::End); // end $caught_cpp -> [i32, exnref]
        self.ops.push(WasmOp::LocalSet(exnref_loc));
        self.ops.push(WasmOp::LocalSet(exn_ptr_loc));
        self.ops.push(WasmOp::I32Const(1));
        self.ops.push(WasmOp::LocalSet(did_unwind_loc));
        self.emit_eh_restore_sp_on_catch();
        self.ops.push(WasmOp::Br(1)); // -> $done

        self.ops.push(WasmOp::End); // end $caught_all -> [exnref]
        self.ops.push(WasmOp::LocalSet(exnref_loc));
        self.ops.push(WasmOp::I32Const(0));
        self.ops.push(WasmOp::LocalSet(exn_ptr_loc));
        self.ops.push(WasmOp::I32Const(1));
        self.ops.push(WasmOp::LocalSet(did_unwind_loc));
        self.emit_eh_restore_sp_on_catch();

        self.ops.push(WasmOp::End); // end $done

        // Open `if (!did_unwind)` so the outer CFG stream emits normal arm, Else, unwind arm, End.
        self.ops.push(WasmOp::LocalGet(did_unwind_loc));
        self.ops.push(WasmOp::I32Eqz);
        self.ops.push(WasmOp::IfEmpty);
        Ok(())
    }

    fn emit_invoke_call_body(
        &mut self,
        inst: &Inst,
        cd: &wz_ir::CallData,
        call_raw: &[u32],
    ) -> Result<(), WasmError> {
        match &cd.target {
            CallTarget::Direct(fid) => {
                if is_wz_wasm_throw_fid(self.module, *fid) {
                    // Throw inside our own try_table: do not restore caller SP before throwing.
                    return self.emit_wz_wasm_throw(call_raw, 0, false);
                }
                let f_idx = fid.index();
                if f_idx >= self.env.func_wasm_idx.len() {
                    return Err(WasmError::InvalidIr(format!(
                        "Invoke FuncId({f_idx}) out of bounds"
                    )));
                }
                let target_sig = match self.module.func_index[f_idx] {
                    FuncEntry::Defined(di) => &self.module.functions[di as usize].sig,
                    FuncEntry::Extern(ei) => &self.module.extern_funcs[ei as usize].sig,
                };
                let raw_rets = raw_return_types(target_sig, self.env.features)?;
                let use_sret = sig_uses_implicit_sret(target_sig, &raw_rets, self.env.features);
                let is_variadic = target_sig.variadic;
                let fixed_count = if is_variadic {
                    cd.fixed_arg_count
                        .map(|n| n as usize)
                        .unwrap_or(target_sig.params.len())
                        .min(call_raw.len())
                } else {
                    call_raw.len()
                };
                let va_buf_info = if is_variadic {
                    self.emit_vararg_buffer_setup(&call_raw[fixed_count..], 0)?
                } else {
                    None
                };
                if use_sret {
                    let _ = self.emit_sret_scratch_addr()?;
                }
                for &a in &call_raw[..fixed_count] {
                    self.emit_val(ValueId::new(a), 0)?;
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
                if inst.result.is_valid() {
                    self.store_result(inst.result)?;
                }
                Ok(())
            }
            CallTarget::Indirect(sig) => {
                if call_raw.is_empty() {
                    return Err(WasmError::InvalidIr(
                        "indirect Invoke missing callee pointer".into(),
                    ));
                }
                let raw_rets = raw_return_types(sig, self.env.features)?;
                let use_sret = sig_uses_implicit_sret(sig, &raw_rets, self.env.features);
                let callee = ValueId::new(call_raw[0]);
                let call_args = &call_raw[1..];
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
                if use_sret {
                    let _ = self.emit_sret_scratch_addr()?;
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
                let wtype = lower_signature(sig, self.env.features)?;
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
                if inst.result.is_valid() {
                    self.store_result(inst.result)?;
                }
                Ok(())
            }
        }
    }

    /// Lowers `Opcode::LandingPad`, capturing the active `exnref` into this
    /// pad's own `exnref` local and pushing `{exn_ptr, selector}` (or `exn_ptr`).
    pub(super) fn emit_landing_pad(
        &mut self,
        inst: &Inst,
        res_ty: TypeId,
    ) -> Result<(), WasmError> {
        let exn_ptr_loc = self.eh.exn_ptr_local.expect("eh exn_ptr_local");
        let exnref_loc = self.eh.exnref_local.expect("eh exnref_local");
        if let Some(&lp_exnref) = self.eh.lp_exnref_locals.get(&inst.result) {
            self.ops.push(WasmOp::LocalGet(exnref_loc));
            self.ops.push(WasmOp::LocalSet(lp_exnref));
        }

        let selector = match self.func.aux_eh.get(inst.aux as usize) {
            Some(EhAux::LandingPad {
                is_cleanup,
                clauses,
                ..
            }) => {
                if !clauses.is_empty() {
                    1i32
                } else if *is_cleanup {
                    0i32
                } else {
                    1i32
                }
            }
            _ => {
                return Err(WasmError::InvalidIr(format!(
                    "{}: LandingPad aux_eh index {} invalid",
                    self.func.name, inst.aux
                )));
            }
        };

        if let Some((t0, t1)) = res_ty.pair_elements() {
            self.ops.push(WasmOp::LocalGet(exn_ptr_loc));
            if t0 == TypeId::I64 {
                self.ops.push(WasmOp::I64ExtendI32U);
            }
            if t1 == TypeId::I64 {
                self.ops.push(WasmOp::I64Const(i64::from(selector)));
            } else {
                self.ops.push(WasmOp::I32Const(selector));
            }
        } else {
            self.ops.push(WasmOp::LocalGet(exn_ptr_loc));
            if res_ty == TypeId::I64 {
                self.ops.push(WasmOp::I64ExtendI32U);
            }
        }
        Ok(())
    }

    /// Lowers `Opcode::Resume(exn_val)` by restoring the shadow stack pointer
    /// and emitting `local.get $exnref; throw_ref` (or `throw $__cpp_exception`
    /// fallback if `exn_val` did not originate from a `LandingPad`).
    pub(super) fn emit_resume_term(&mut self, bb: BlockId) -> Result<(), WasmError> {
        let last = self.func.blocks[bb.index()].last_inst;
        let inst = self.func.insts[last.index()];
        let ops = self.func.inst_raw_operands(&inst);
        if ops.is_empty() {
            return Err(WasmError::InvalidIr(format!(
                "{}: Resume in bb{} missing operand",
                self.func.name,
                bb.index()
            )));
        }
        let exn_val = ValueId::new(ops[0]);
        self.emit_epilogue_restore_sp();

        if let Some(exnref_loc) = self.lookup_exnref_local(exn_val) {
            self.ops.push(WasmOp::LocalGet(exnref_loc));
            self.ops.push(WasmOp::Eh(EhOp::ThrowRef));
            return Ok(());
        }

        // Fallback: extract the i32 exception pointer from `exn_val` and throw `__cpp_exception`.
        let (tag_idx, tag_sym_idx) = self.env.eh_cpp_tag.ok_or_else(|| {
            WasmError::InvalidIr(format!(
                "{}: Resume without registered `__cpp_exception` tag",
                self.func.name
            ))
        })?;
        match self.val_locs.get(exn_val.index()).cloned() {
            Some(ValLoc::Two(ptr_loc, _)) => self.ops.push(WasmOp::LocalGet(ptr_loc)),
            Some(ValLoc::One(ptr_loc)) => self.ops.push(WasmOp::LocalGet(ptr_loc)),
            Some(ValLoc::Multi(ls)) if !ls.is_empty() => self.ops.push(WasmOp::LocalGet(ls[0])),
            _ => self.emit_val(exn_val, 0)?,
        }
        self.ops.push(WasmOp::Eh(EhOp::Throw {
            tag_idx,
            tag_sym_idx,
        }));
        Ok(())
    }

    /// Lowers `Opcode::CleanupPad` by capturing the caught `exnref`.
    pub(super) fn emit_cleanup_pad(&mut self, inst: &Inst) -> Result<(), WasmError> {
        if let Some(exnref_loc) = self.eh.exnref_local
            && let Some(&pad_exnref) = self.eh.lp_exnref_locals.get(&inst.result)
        {
            self.ops.push(WasmOp::LocalGet(exnref_loc));
            self.ops.push(WasmOp::LocalSet(pad_exnref));
        }
        self.ops.push(WasmOp::I32Const(0));
        Ok(())
    }

    /// Lowers `Opcode::CatchPad` (storing the caught exception pointer into the
    /// optional catch-object slot if provided).
    pub(super) fn emit_catch_pad(&mut self, inst: &Inst) -> Result<(), WasmError> {
        let ops = self.func.inst_raw_operands(inst);
        if let Some(&catch_obj_raw) = ops.get(3)
            && let Some(exn_ptr_loc) = self.eh.exn_ptr_local
        {
            self.emit_val(ValueId::new(catch_obj_raw), 0)?;
            self.ops.push(WasmOp::LocalGet(exn_ptr_loc));
            self.ops.push(WasmOp::I32Store(MemArg {
                align_log2: 2,
                offset: 0,
            }));
        }
        self.ops.push(WasmOp::I32Const(0));
        Ok(())
    }

    /// Lowers `Opcode::CleanupRet(pad_tok, None)` via `throw_ref`.
    pub(super) fn emit_cleanup_ret_unwind(&mut self, bb: BlockId) -> Result<(), WasmError> {
        let last = self.func.blocks[bb.index()].last_inst;
        let inst = self.func.insts[last.index()];
        let ops = self.func.inst_raw_operands(&inst);
        self.emit_epilogue_restore_sp();
        let exnref_loc = ops
            .first()
            .and_then(|&tok| self.lookup_exnref_local(ValueId::new(tok)))
            .or(self.eh.exnref_local)
            .ok_or_else(|| {
                WasmError::InvalidIr(format!(
                    "{}: CleanupRet without active exnref",
                    self.func.name
                ))
            })?;
        self.ops.push(WasmOp::LocalGet(exnref_loc));
        self.ops.push(WasmOp::Eh(EhOp::ThrowRef));
        Ok(())
    }

    /// Lowers `Opcode::CatchSwitch` with no handlers and no unwind dest via `throw_ref`.
    pub(super) fn emit_catch_switch_rethrow(&mut self, _bb: BlockId) -> Result<(), WasmError> {
        self.emit_epilogue_restore_sp();
        let exnref_loc = self.eh.exnref_local.ok_or_else(|| {
            WasmError::InvalidIr(format!(
                "{}: CatchSwitch rethrow without active exnref",
                self.func.name
            ))
        })?;
        self.ops.push(WasmOp::LocalGet(exnref_loc));
        self.ops.push(WasmOp::Eh(EhOp::ThrowRef));
        Ok(())
    }
}

/// Evaluates a constant integer `u32` tag operand (handles `ConstInt` and `ConstZero`).
fn eval_const_tag_u32(func: &Function, vid: ValueId) -> Option<u32> {
    let meta = func.values.get(vid.index())?;
    let inst = func.insts.get(meta.def as usize)?;
    match inst.op {
        Opcode::ConstZero => Some(0),
        Opcode::ConstInt => match func.aux_consts.get(inst.ops_start as usize) {
            Some(ConstData::Int(bits)) => Some(*bits as u32),
            _ => None,
        },
        _ => None,
    }
}
