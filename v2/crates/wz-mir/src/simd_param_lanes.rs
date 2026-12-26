//! Dereferenceable read-only parameter 16-byte lane-window matcher for AArch64 NEON.
//!
//! When a Rust function passes a shared reference to a constant lookup table
//! (`d: &Data` in `zmij::to_unshuffled_digits` / `zmij::to_bcd_4x4`), the pointer
//! parameter carries `ValueFlags::READONLY | ValueFlags::NO_ALIAS` and a known
//! `param_deref` byte length and alignment. Scalar `i32`/`i16` loads from that
//! parameter can therefore safely share a 16-byte `V128` load covering
//! `[win_start, win_start + 16)` within `param_deref`, unlocking AArch64 indexed
//! `sqdmulh`/`mla` (`.s[0..3]` / `.h[0..7]`) without speculative over-reads.

use wz_ir::{Function, InstFlags, Opcode, TypeId, ValueFlags, ValueId};

use crate::builder::WzBuilder;
use crate::simd::{MatchedLaneSrc, PtrRoot, find_safe_v128_window};

/// Returns `true` iff `root` refers to a `READONLY + NO_ALIAS` pointer parameter
/// whose pointee cannot be modified by any instruction inside `f`.
pub(crate) fn is_readonly_noalias_param(f: &Function, root: PtrRoot) -> bool {
    let PtrRoot::Param { index } = root else {
        return false;
    };
    let Some(&p_val) = f.params.get(index as usize) else {
        return false;
    };
    let Some(meta) = f.value_meta(p_val) else {
        return false;
    };
    meta.flags.contains(ValueFlags::READ_ONLY) && meta.flags.contains(ValueFlags::NO_ALIAS)
}

/// Matches a strictly in-bounds 16-byte aligned (or in-bounds) window within a
/// `READONLY + NO_ALIAS` pointer parameter's `param_deref` range.
pub(crate) fn match_readonly_param_v128_window(
    f: &Function,
    root: PtrRoot,
    lane_off: i64,
    elem_bytes: i64,
    elem_ty: TypeId,
) -> Option<(MatchedLaneSrc, u32)> {
    let PtrRoot::Param { index } = root else {
        return None;
    };
    if !is_readonly_noalias_param(f, root) {
        return None;
    }
    let &param = f.params.get(index as usize)?;
    let (deref_bytes, deref_align) = f
        .param_deref
        .iter()
        .find(|&&(p_idx, _, _)| p_idx == index)
        .map(|&(_, sz, al)| (sz, al))?;
    if deref_bytes < 16 {
        return None;
    }
    let bound_len = i64::try_from(deref_bytes).ok()?;
    let (win_start, idx) = find_safe_v128_window(lane_off, elem_bytes, bound_len, |_| true)?;
    // Compute guaranteed alignment of `param + win_start`.
    let mut align = deref_align.max(1).min(16);
    while align > 1 && (win_start as u64) % u64::from(align) != 0 {
        align /= 2;
    }
    Some((
        MatchedLaneSrc::ParamV128Load {
            param,
            win_start,
            lane_ty: elem_ty,
            align: align.max(1),
        },
        idx,
    ))
}

/// Materializes a `V128` load from `param + win_start` in the current block, reusing
/// an existing non-volatile `V128` load of the exact same `(param, win_start)` in
/// the current block if one was already emitted.
pub(crate) fn materialize_param_v128_load(
    bx: &mut WzBuilder<'_, '_>,
    param: ValueId,
    win_start: i64,
    lane_ty: TypeId,
    align: u32,
) -> ValueId {
    let vty = if lane_ty == TypeId::I16 {
        TypeId::V128_I16
    } else {
        TypeId::V128_I32
    };
    // Scan current block for an already-emitted identical V128 load (since `param` is
    // `READONLY + NO_ALIAS`, any earlier load in this block is guaranteed valid).
    {
        let st = bx.cx.state.borrow();
        let f = st.module.defined_func(bx.func).expect("defined func");
        let cur_bb = bx.block;
        let mut cur = f.blocks[cur_bb.index()].last_inst;
        let mut steps = 0usize;
        while cur.is_valid() && steps < 64 {
            steps += 1;
            let inst = &f.insts[cur.index()];
            if inst.op == Opcode::Load
                && !inst.flags.contains(InstFlags::VOLATILE)
                && inst.result.is_valid()
                && f.value_type(inst.result) == Some(vty)
                && let Some(&pp) = f.inst_raw_operands(inst).first()
                && crate::simd::ptr_matches_param_offset(f, ValueId::new(pp), param, win_start)
            {
                return inst.result;
            }
            cur = f.inst_links[cur.index()].prev;
        }
    }

    let addr = if win_start == 0 {
        param
    } else {
        let off = bx.hoist_const_int(TypeId::I64, win_start as u64);
        bx.emit_inst(
            Opcode::PtrOffset,
            TypeId::PTR,
            &[param.raw(), off.raw()],
            0,
            InstFlags::NONE,
        )
    };
    bx.emit_inst(Opcode::Load, vty, &[addr.raw(), align], 0, InstFlags::NONE)
}
