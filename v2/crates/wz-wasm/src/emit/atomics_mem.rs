//! WebAssembly linear-memory (`memory.size`, `memory.grow`) and `0xFE`
//! threads/atomics (`atomic.load`, `atomic.store`, `atomic.rmw.*`,
//! `atomic.rmw.cmpxchg`, `atomic.fence`, `memory.atomic.wait{32,64}`,
//! `memory.atomic.notify`) lowering.

use wz_ir::{AtomicRmwOp, Inst, InstFlags, TypeId, ValueId};

use crate::WasmError;
use crate::encode::{MemArg, ValType, WasmOp};
use crate::encode_simd::AtomicOp;

use super::FuncEmitter;

impl<'a> FuncEmitter<'a> {
    pub(super) fn emit_mem_size(&mut self, inst: &Inst) -> Result<(), WasmError> {
        if inst.aux != 0 {
            return Err(WasmError::Unsupported(format!(
                "{}: MemSize memory index {} != 0 is unsupported on wasm32",
                self.func.name, inst.aux
            )));
        }
        self.ops.push(WasmOp::MemorySize);
        Ok(())
    }

    pub(super) fn emit_mem_grow(&mut self, inst: &Inst, depth: usize) -> Result<(), WasmError> {
        if inst.aux != 0 {
            return Err(WasmError::Unsupported(format!(
                "{}: MemGrow memory index {} != 0 is unsupported on wasm32",
                self.func.name, inst.aux
            )));
        }
        let ops = self.func.inst_raw_operands(inst);
        self.emit_val(ValueId::new(ops[0]), depth)?;
        self.ops.push(WasmOp::MemoryGrow);
        Ok(())
    }

    pub(super) fn emit_fence(&mut self, inst: &Inst) {
        if self.env.features.atomics && !inst.flags.contains(InstFlags::SINGLE_THREAD) {
            self.ops.push(WasmOp::Atomic(AtomicOp::AtomicFence));
        }
    }

    pub(super) fn emit_atomic_wait(&mut self, inst: &Inst, depth: usize) -> Result<(), WasmError> {
        if !self.env.features.atomics {
            return Err(WasmError::Unsupported(format!(
                "{}: AtomicWait requires `+atomics` target feature",
                self.func.name
            )));
        }
        let ops = self.func.inst_raw_operands(inst);
        let ptr = ValueId::new(ops[0]);
        let expected = ValueId::new(ops[1]);
        let timeout = ValueId::new(ops[2]);
        let exp_ty = self.func.values[expected.index()].ty;

        self.emit_val(ptr, depth)?;
        self.emit_val(expected, depth)?;
        self.emit_val(timeout, depth)?;
        match exp_ty {
            TypeId::I32 => {
                self.ops.push(WasmOp::Atomic(AtomicOp::MemoryAtomicWait32(
                    Self::atomic_memarg(2),
                )));
                Ok(())
            }
            TypeId::I64 => {
                self.ops.push(WasmOp::Atomic(AtomicOp::MemoryAtomicWait64(
                    Self::atomic_memarg(3),
                )));
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!(
                "AtomicWait expected type `{exp_ty}`"
            ))),
        }
    }

    pub(super) fn emit_atomic_notify(
        &mut self,
        inst: &Inst,
        depth: usize,
    ) -> Result<(), WasmError> {
        if !self.env.features.atomics {
            return Err(WasmError::Unsupported(format!(
                "{}: AtomicNotify requires `+atomics` target feature",
                self.func.name
            )));
        }
        let ops = self.func.inst_raw_operands(inst);
        let ptr = ValueId::new(ops[0]);
        let count = ValueId::new(ops[1]);

        self.emit_val(ptr, depth)?;
        self.emit_val(count, depth)?;
        self.ops
            .push(WasmOp::Atomic(AtomicOp::MemoryAtomicNotify(
                Self::atomic_memarg(2),
            )));
        Ok(())
    }

    #[inline]
    fn atomic_memarg(natural_log2: u32) -> MemArg {
        // Threads requires the exact access width in the encoding. A weaker
        // IR alignment never changes that width or suppresses the runtime trap.
        MemArg { align_log2: natural_log2, offset: 0 }
    }

    pub(super) fn emit_atomic_load(
        &mut self,
        ptr: ValueId,
        ty: TypeId,
        align: u32,
        depth: usize,
    ) -> Result<(), WasmError> {
        if !self.env.features.atomics {
            return self.emit_load(ptr, ty, align, depth);
        }
        self.emit_val(ptr, depth)?;
        match ty {
            TypeId::I1 | TypeId::I8 => {
                self.ops.push(WasmOp::Atomic(AtomicOp::I32AtomicLoad8U(
                    Self::atomic_memarg(0),
                )));
                if ty == TypeId::I1 {
                    self.mask_subword_i32(TypeId::I1);
                }
            }
            TypeId::I16 => {
                self.ops.push(WasmOp::Atomic(AtomicOp::I32AtomicLoad16U(
                    Self::atomic_memarg(1),
                )));
            }
            TypeId::I32 | TypeId::PTR => {
                self.ops.push(WasmOp::Atomic(AtomicOp::I32AtomicLoad(
                    Self::atomic_memarg(2),
                )));
            }
            TypeId::I64 => {
                self.ops.push(WasmOp::Atomic(AtomicOp::I64AtomicLoad(
                    Self::atomic_memarg(3),
                )));
            }
            TypeId::F32 => {
                self.ops.push(WasmOp::Atomic(AtomicOp::I32AtomicLoad(
                    Self::atomic_memarg(2),
                )));
                self.ops.push(WasmOp::F32ReinterpretI32);
            }
            TypeId::F64 => {
                self.ops.push(WasmOp::Atomic(AtomicOp::I64AtomicLoad(
                    Self::atomic_memarg(3),
                )));
                self.ops.push(WasmOp::F64ReinterpretI64);
            }
            _ => {
                return Err(WasmError::Unsupported(format!(
                    "AtomicLoad of type `{ty}`"
                )));
            }
        }
        Ok(())
    }

    pub(super) fn emit_atomic_store(
        &mut self,
        ptr: ValueId,
        val: ValueId,
        ty: TypeId,
        align: u32,
    ) -> Result<(), WasmError> {
        if !self.env.features.atomics {
            return self.emit_store(ptr, val, ty, align);
        }
        self.emit_val(ptr, 0)?;
        match ty {
            TypeId::I1 | TypeId::I8 => {
                self.emit_int_unsigned(val, ty, 0)?;
                self.ops.push(WasmOp::Atomic(AtomicOp::I32AtomicStore8(
                    Self::atomic_memarg(0),
                )));
            }
            TypeId::I16 => {
                self.emit_val(val, 0)?;
                self.ops.push(WasmOp::Atomic(AtomicOp::I32AtomicStore16(
                    Self::atomic_memarg(1),
                )));
            }
            TypeId::I32 | TypeId::PTR => {
                self.emit_val(val, 0)?;
                self.ops.push(WasmOp::Atomic(AtomicOp::I32AtomicStore(
                    Self::atomic_memarg(2),
                )));
            }
            TypeId::I64 => {
                self.emit_val(val, 0)?;
                self.ops.push(WasmOp::Atomic(AtomicOp::I64AtomicStore(
                    Self::atomic_memarg(3),
                )));
            }
            TypeId::F32 => {
                self.emit_val(val, 0)?;
                self.ops.push(WasmOp::I32ReinterpretF32);
                self.ops.push(WasmOp::Atomic(AtomicOp::I32AtomicStore(
                    Self::atomic_memarg(2),
                )));
            }
            TypeId::F64 => {
                self.emit_val(val, 0)?;
                self.ops.push(WasmOp::I64ReinterpretF64);
                self.ops.push(WasmOp::Atomic(AtomicOp::I64AtomicStore(
                    Self::atomic_memarg(3),
                )));
            }
            _ => {
                return Err(WasmError::Unsupported(format!(
                    "AtomicStore of type `{ty}`"
                )));
            }
        }
        Ok(())
    }

    pub(super) fn emit_atomic_rmw_threaded(
        &mut self,
        inst: &Inst,
        ty: TypeId,
    ) -> Result<(), WasmError> {
        let rmw = AtomicRmwOp::from_u16(inst.aux)
            .ok_or_else(|| WasmError::InvalidIr("invalid AtomicRmwOp".into()))?;
        let ops = self.func.inst_raw_operands(inst);
        let ptr = ValueId::new(ops[0]);
        let val = ValueId::new(ops[1]);

        let direct_op = match (ty, rmw) {
            (TypeId::I8, AtomicRmwOp::Add) => {
                Some(AtomicOp::I32AtomicRmw8AddU(Self::atomic_memarg(0)))
            }
            (TypeId::I16, AtomicRmwOp::Add) => {
                Some(AtomicOp::I32AtomicRmw16AddU(Self::atomic_memarg(1)))
            }
            (TypeId::I32 | TypeId::PTR, AtomicRmwOp::Add) => {
                Some(AtomicOp::I32AtomicRmwAdd(Self::atomic_memarg(2)))
            }
            (TypeId::I64, AtomicRmwOp::Add) => {
                Some(AtomicOp::I64AtomicRmwAdd(Self::atomic_memarg(3)))
            }

            (TypeId::I8, AtomicRmwOp::Sub) => {
                Some(AtomicOp::I32AtomicRmw8SubU(Self::atomic_memarg(0)))
            }
            (TypeId::I16, AtomicRmwOp::Sub) => {
                Some(AtomicOp::I32AtomicRmw16SubU(Self::atomic_memarg(1)))
            }
            (TypeId::I32 | TypeId::PTR, AtomicRmwOp::Sub) => {
                Some(AtomicOp::I32AtomicRmwSub(Self::atomic_memarg(2)))
            }
            (TypeId::I64, AtomicRmwOp::Sub) => {
                Some(AtomicOp::I64AtomicRmwSub(Self::atomic_memarg(3)))
            }

            (TypeId::I8, AtomicRmwOp::And) => {
                Some(AtomicOp::I32AtomicRmw8AndU(Self::atomic_memarg(0)))
            }
            (TypeId::I16, AtomicRmwOp::And) => {
                Some(AtomicOp::I32AtomicRmw16AndU(Self::atomic_memarg(1)))
            }
            (TypeId::I32 | TypeId::PTR, AtomicRmwOp::And) => {
                Some(AtomicOp::I32AtomicRmwAnd(Self::atomic_memarg(2)))
            }
            (TypeId::I64, AtomicRmwOp::And) => {
                Some(AtomicOp::I64AtomicRmwAnd(Self::atomic_memarg(3)))
            }

            (TypeId::I8, AtomicRmwOp::Or) => {
                Some(AtomicOp::I32AtomicRmw8OrU(Self::atomic_memarg(0)))
            }
            (TypeId::I16, AtomicRmwOp::Or) => {
                Some(AtomicOp::I32AtomicRmw16OrU(Self::atomic_memarg(1)))
            }
            (TypeId::I32 | TypeId::PTR, AtomicRmwOp::Or) => {
                Some(AtomicOp::I32AtomicRmwOr(Self::atomic_memarg(2)))
            }
            (TypeId::I64, AtomicRmwOp::Or) => {
                Some(AtomicOp::I64AtomicRmwOr(Self::atomic_memarg(3)))
            }

            (TypeId::I8, AtomicRmwOp::Xor) => {
                Some(AtomicOp::I32AtomicRmw8XorU(Self::atomic_memarg(0)))
            }
            (TypeId::I16, AtomicRmwOp::Xor) => {
                Some(AtomicOp::I32AtomicRmw16XorU(Self::atomic_memarg(1)))
            }
            (TypeId::I32 | TypeId::PTR, AtomicRmwOp::Xor) => {
                Some(AtomicOp::I32AtomicRmwXor(Self::atomic_memarg(2)))
            }
            (TypeId::I64, AtomicRmwOp::Xor) => {
                Some(AtomicOp::I64AtomicRmwXor(Self::atomic_memarg(3)))
            }

            (TypeId::I8, AtomicRmwOp::Xchg) => {
                Some(AtomicOp::I32AtomicRmw8XchgU(Self::atomic_memarg(0)))
            }
            (TypeId::I16, AtomicRmwOp::Xchg) => {
                Some(AtomicOp::I32AtomicRmw16XchgU(Self::atomic_memarg(1)))
            }
            (TypeId::I32 | TypeId::PTR, AtomicRmwOp::Xchg) => {
                Some(AtomicOp::I32AtomicRmwXchg(Self::atomic_memarg(2)))
            }
            (TypeId::I64, AtomicRmwOp::Xchg) => {
                Some(AtomicOp::I64AtomicRmwXchg(Self::atomic_memarg(3)))
            }
            _ => None,
        };

        if let Some(aop) = direct_op {
            self.emit_val(ptr, 0)?;
            self.emit_val(val, 0)?;
            self.ops.push(WasmOp::Atomic(aop));
            return Ok(());
        }

        // Lock-free CAS loop for Nand / Min / Max / UMin / UMax under `+atomics`.
        let (vt, load_op, cas_op) = match ty {
            TypeId::I8 => (
                ValType::I32,
                AtomicOp::I32AtomicLoad8U(Self::atomic_memarg(0)),
                AtomicOp::I32AtomicRmw8CmpxchgU(Self::atomic_memarg(0)),
            ),
            TypeId::I16 => (
                ValType::I32,
                AtomicOp::I32AtomicLoad16U(Self::atomic_memarg(1)),
                AtomicOp::I32AtomicRmw16CmpxchgU(Self::atomic_memarg(1)),
            ),
            TypeId::I32 | TypeId::PTR => (
                ValType::I32,
                AtomicOp::I32AtomicLoad(Self::atomic_memarg(2)),
                AtomicOp::I32AtomicRmwCmpxchg(Self::atomic_memarg(2)),
            ),
            TypeId::I64 => (
                ValType::I64,
                AtomicOp::I64AtomicLoad(Self::atomic_memarg(3)),
                AtomicOp::I64AtomicRmwCmpxchg(Self::atomic_memarg(3)),
            ),
            _ => return Err(WasmError::Unsupported(format!("AtomicRmw on `{ty}`"))),
        };

        let pl = self.alloc_local(ValType::I32);
        let rhs = self.alloc_local(vt);
        let old = self.alloc_local(vt);
        let got = self.alloc_local(vt);

        self.emit_val(ptr, 0)?;
        self.ops.push(WasmOp::LocalSet(pl));
        self.emit_val(val, 0)?;
        self.ops.push(WasmOp::LocalSet(rhs));

        // old = atomic.load(pl)
        self.ops.push(WasmOp::LocalGet(pl));
        self.ops.push(WasmOp::Atomic(load_op));
        self.ops.push(WasmOp::LocalSet(old));

        // loop {
        //   desired = f(old, rhs)
        //   got = cmpxchg(pl, old, desired)
        //   if got == old { break }
        //   old = got
        // }
        self.ops.push(WasmOp::BlockEmpty);
        self.ops.push(WasmOp::LoopEmpty);
        self.ops.push(WasmOp::LocalGet(pl));
        self.ops.push(WasmOp::LocalGet(old));
        self.emit_rmw_compute(rmw, ty, vt, old, rhs)?;
        self.ops.push(WasmOp::Atomic(cas_op));
        self.ops.push(WasmOp::LocalTee(got));
        self.ops.push(WasmOp::LocalGet(old));
        self.ops.push(if vt == ValType::I64 {
            WasmOp::I64Eq
        } else {
            WasmOp::I32Eq
        });
        self.ops.push(WasmOp::BrIf(1));
        self.ops.push(WasmOp::LocalGet(got));
        self.ops.push(WasmOp::LocalSet(old));
        self.ops.push(WasmOp::Br(0));
        self.ops.push(WasmOp::End);
        self.ops.push(WasmOp::End);
        self.ops.push(WasmOp::LocalGet(old));
        Ok(())
    }

    fn emit_rmw_compute(
        &mut self,
        rmw: AtomicRmwOp,
        ty: TypeId,
        vt: ValType,
        old: u32,
        rhs: u32,
    ) -> Result<(), WasmError> {
        match (vt, rmw) {
            (ValType::I32, AtomicRmwOp::Nand) => {
                self.ops.push(WasmOp::LocalGet(old));
                self.ops.push(WasmOp::LocalGet(rhs));
                self.ops.push(WasmOp::I32And);
                self.ops.push(WasmOp::I32Const(-1));
                self.ops.push(WasmOp::I32Xor);
            }
            (ValType::I64, AtomicRmwOp::Nand) => {
                self.ops.push(WasmOp::LocalGet(old));
                self.ops.push(WasmOp::LocalGet(rhs));
                self.ops.push(WasmOp::I64And);
                self.ops.push(WasmOp::I64Const(-1));
                self.ops.push(WasmOp::I64Xor);
            }
            (
                ValType::I32,
                AtomicRmwOp::Min | AtomicRmwOp::Max | AtomicRmwOp::UMin | AtomicRmwOp::UMax,
            ) => {
                let signed = matches!(rmw, AtomicRmwOp::Min | AtomicRmwOp::Max);
                let is_min = matches!(rmw, AtomicRmwOp::Min | AtomicRmwOp::UMin);
                self.ops.push(WasmOp::LocalGet(old));
                self.ops.push(WasmOp::LocalGet(rhs));
                self.ops.push(WasmOp::LocalGet(old));
                if signed {
                    self.sext_subword_i32(ty);
                } else {
                    self.mask_subword_i32(ty);
                }
                self.ops.push(WasmOp::LocalGet(rhs));
                if signed {
                    self.sext_subword_i32(ty);
                } else {
                    self.mask_subword_i32(ty);
                }
                self.ops.push(match (signed, is_min) {
                    (true, true) => WasmOp::I32LtS,
                    (true, false) => WasmOp::I32GtS,
                    (false, true) => WasmOp::I32LtU,
                    (false, false) => WasmOp::I32GtU,
                });
                self.ops.push(WasmOp::Select);
            }
            (
                ValType::I64,
                AtomicRmwOp::Min | AtomicRmwOp::Max | AtomicRmwOp::UMin | AtomicRmwOp::UMax,
            ) => {
                let cmp = match rmw {
                    AtomicRmwOp::Min => WasmOp::I64LtS,
                    AtomicRmwOp::Max => WasmOp::I64GtS,
                    AtomicRmwOp::UMin => WasmOp::I64LtU,
                    AtomicRmwOp::UMax => WasmOp::I64GtU,
                    _ => unreachable!(),
                };
                self.ops.push(WasmOp::LocalGet(old));
                self.ops.push(WasmOp::LocalGet(rhs));
                self.ops.push(WasmOp::LocalGet(old));
                self.ops.push(WasmOp::LocalGet(rhs));
                self.ops.push(cmp);
                self.ops.push(WasmOp::Select);
            }
            _ => {
                return Err(WasmError::Unsupported(format!(
                    "AtomicRmw {rmw:?} on `{ty}`"
                )));
            }
        }
        Ok(())
    }

    pub(super) fn emit_atomic_cmpxchg_threaded(
        &mut self,
        inst: &Inst,
        res_ty: TypeId,
    ) -> Result<(), WasmError> {
        let Some((val_ty, _)) = res_ty.pair_elements() else {
            return Err(WasmError::InvalidIr("AtomicCmpXchg expects pair".into()));
        };
        let ops = self.func.inst_raw_operands(inst);
        let ptr = ValueId::new(ops[0]);
        let expected = ValueId::new(ops[1]);
        let desired = ValueId::new(ops[2]);

        let (vt, cas_op) = match val_ty {
            TypeId::I8 => (
                ValType::I32,
                AtomicOp::I32AtomicRmw8CmpxchgU(Self::atomic_memarg(0)),
            ),
            TypeId::I16 => (
                ValType::I32,
                AtomicOp::I32AtomicRmw16CmpxchgU(Self::atomic_memarg(1)),
            ),
            TypeId::I32 | TypeId::PTR => (
                ValType::I32,
                AtomicOp::I32AtomicRmwCmpxchg(Self::atomic_memarg(2)),
            ),
            TypeId::I64 => (
                ValType::I64,
                AtomicOp::I64AtomicRmwCmpxchg(Self::atomic_memarg(3)),
            ),
            _ => {
                return Err(WasmError::Unsupported(format!(
                    "AtomicCmpXchg on `{val_ty}`"
                )));
            }
        };

        let exp_loc = self.alloc_local(vt);
        let old_loc = self.alloc_local(vt);

        // Compute masked expected once so `old == expected` matches subword zero-extension.
        if vt == ValType::I32 {
            self.emit_int_unsigned(expected, val_ty, 0)?;
        } else {
            self.emit_val(expected, 0)?;
        }
        self.ops.push(WasmOp::LocalSet(exp_loc));

        self.emit_val(ptr, 0)?;
        self.ops.push(WasmOp::LocalGet(exp_loc));
        self.emit_val(desired, 0)?;
        self.ops.push(WasmOp::Atomic(cas_op));
        self.ops.push(WasmOp::LocalTee(old_loc));
        // Push `(old, old == exp_loc)`
        self.ops.push(WasmOp::LocalGet(old_loc));
        self.ops.push(WasmOp::LocalGet(exp_loc));
        self.ops.push(if vt == ValType::I64 {
            WasmOp::I64Eq
        } else {
            WasmOp::I32Eq
        });
        Ok(())
    }
}
