//! Call-target resolution and scalar type helpers split out of `builder.rs`.

use wz_ir::{FuncId, GlobalRef, InstFlags, Module, Opcode, TypeId, ValueFlags};

use crate::repr::{ConstDef, WzValue};

/// Resolve a direct callee `FuncId` from either a constant global function address
/// or a same-function SSA `AddrOfGlobal` instruction defining a function pointer.
pub(super) fn resolve_direct_call_func(
    fn_val: WzValue,
    cur_func: FuncId,
    consts: &[ConstDef],
    module: &Module,
) -> Option<FuncId> {
    match fn_val {
        WzValue::Const(cid) => match consts[cid.0 as usize] {
            ConstDef::GlobalAddr {
                gref: GlobalRef::Func(fid),
                offset: 0,
            } => Some(fid),
            _ => None,
        },
        WzValue::Ssa { func, val, .. } if func == cur_func => {
            module.defined_func(cur_func).and_then(|f| {
                let meta = f.value_meta(val)?;
                if meta.flags.contains(ValueFlags::IS_PARAM) {
                    return None;
                }
                let def_inst = f.insts.get(meta.def as usize)?;
                if def_inst.op == Opcode::AddrOfGlobal
                    && def_inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
                {
                    f.inst_raw_operands(def_inst)
                        .first()
                        .copied()
                        .map(FuncId)
                } else {
                    None
                }
            })
        }
        _ => None,
    }
}

#[inline]
pub(super) const fn int_ty_for_bits(bits: u32) -> Option<TypeId> {
    match bits {
        1 => Some(TypeId::I1),
        8 => Some(TypeId::I8),
        16 => Some(TypeId::I16),
        32 => Some(TypeId::I32),
        64 => Some(TypeId::I64),
        128 => Some(TypeId::I128),
        _ => None,
    }
}

impl super::WzBuilder<'_, '_> {
    /// Broadcast a repeated scalar without a tree of per-lane shifts and ORs.
    pub(super) fn pack_neon_splat(
        &mut self,
        lanes: &[WzValue],
        elem: TypeId,
        dst: TypeId,
    ) -> Option<wz_ir::ValueId> {
        if self.cx.target.arch != wz_target::Arch::AArch64 || dst != TypeId::I64 {
            return None;
        }
        let vty = match (elem, lanes.len()) {
            (TypeId::I8, 8) => TypeId::V128_I8,
            (TypeId::I16, 4) => TypeId::V128_I16,
            (TypeId::I32, 2) => TypeId::V128_I32,
            _ => return None,
        };
        let first = lanes[0];
        if !lanes[1..].iter().all(|&x| x == first) {
            return None;
        }
        let scalar = self.ensure_scalar(first, elem);
        let vec = self.emit_inst(Opcode::VecSplat, vty, &[scalar.raw()], 0, InstFlags::NONE);
        let bits = self.emit_inst(
            Opcode::Bitcast,
            TypeId::V128_I64,
            &[vec.raw()],
            0,
            InstFlags::NONE,
        );
        Some(self.emit_inst(
            Opcode::VecExtractLane,
            dst,
            &[bits.raw()],
            0,
            InstFlags::NONE,
        ))
    }

    /// Marks a loaded pointer scalar with `ValueFlags::NON_NULL` when its rustc ABI
    /// `valid_range` excludes `0` (matching `load_operand`'s `Scalar` path for `ScalarPair`).
    pub(super) fn apply_scalar_nonnull(&mut self, loaded: WzValue, scalar: rustc_abi::Scalar) {
        if !scalar.is_always_valid(self.cx)
            && matches!(scalar.primitive(), rustc_abi::Primitive::Pointer(_))
            && !scalar.valid_range(self.cx).contains(0)
            && let WzValue::Ssa { func, val, .. } = loaded
        {
            let mut st = self.cx.state.borrow_mut();
            if let Some(f) = st.module.defined_func_mut(func)
                && let Some(meta) = f.values.get_mut(val.index())
                && meta.ty == TypeId::PTR
            {
                meta.flags = meta.flags.union(ValueFlags::NON_NULL);
            }
        }
    }

    /// Propagates rustc ABI `NonNull` return metadata (`ArgAttribute::NonNull` or non-zero
    /// scalar pointer `valid_range`) onto direct or pair `TypeId::PTR` call/invoke results.
    pub(super) fn apply_call_return_nonnull<'tcx>(
        &mut self,
        fn_abi: Option<&rustc_target::callconv::FnAbi<'tcx, rustc_middle::ty::Ty<'tcx>>>,
        ret: WzValue,
    ) {
        let Some(abi) = fn_abi else {
            return;
        };
        let scalar_ptr_nonnull = |sc: rustc_abi::Scalar| -> bool {
            !sc.is_always_valid(self.cx)
                && matches!(sc.primitive(), rustc_abi::Primitive::Pointer(_))
                && !sc.valid_range(self.cx).contains(0)
        };
        let mark_ptr = |module: &mut Module, v: WzValue| {
            if let WzValue::Ssa { func, val, .. } = v
                && let Some(f) = module.defined_func_mut(func)
                && let Some(meta) = f.values.get_mut(val.index())
                && meta.ty == TypeId::PTR
            {
                meta.flags = meta.flags.union(ValueFlags::NON_NULL);
            }
        };
        match &abi.ret.mode {
            rustc_target::callconv::PassMode::Direct(attrs) => {
                let nonnull = attrs.contains(rustc_target::callconv::ArgAttribute::NonNull)
                    || matches!(
                        abi.ret.layout.backend_repr,
                        rustc_abi::BackendRepr::Scalar(sc) if scalar_ptr_nonnull(sc)
                    );
                if nonnull {
                    let mut st = self.cx.state.borrow_mut();
                    mark_ptr(&mut st.module, ret);
                }
            }
            rustc_target::callconv::PassMode::Pair(a_attrs, b_attrs) => {
                let (sc_a, sc_b) = match abi.ret.layout.backend_repr {
                    rustc_abi::BackendRepr::ScalarPair { a, b, .. } => {
                        (scalar_ptr_nonnull(a), scalar_ptr_nonnull(b))
                    }
                    _ => (false, false),
                };
                let nn_a =
                    a_attrs.contains(rustc_target::callconv::ArgAttribute::NonNull) || sc_a;
                let nn_b =
                    b_attrs.contains(rustc_target::callconv::ArgAttribute::NonNull) || sc_b;
                if (nn_a || nn_b)
                    && let WzValue::Agg(agg_id) = ret
                {
                    let mut st = self.cx.state.borrow_mut();
                    let elems: Option<(WzValue, WzValue)> = st
                        .agg_vals
                        .get(agg_id.0 as usize)
                        .filter(|av| av.elems.len() == 2)
                        .map(|av| (av.elems[0], av.elems[1]));
                    if let Some((e0, e1)) = elems {
                        if nn_a {
                            mark_ptr(&mut st.module, e0);
                        }
                        if nn_b {
                            mark_ptr(&mut st.module, e1);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}
