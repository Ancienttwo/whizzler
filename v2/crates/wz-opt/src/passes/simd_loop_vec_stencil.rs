//! Shifted/stencil elementwise slice-map auto-vectorization and `u8` widened-`u16`
//! bit-test (`BitTest16`) vectorization for [`super::SimdLoopVecPass`].
//!
//! Handles counted loops of the form:
//! - `dst[dst_inv + i + dst_c] = expr(src_k[src_inv_k + i + src_c_k], ...)`
//! - `u8` expressions including `(select(cond, mask_t, mask_f) >> (shift & 15)) & 1`
//!   (lowered cleanly in pure `V128(I8)` via hi/lo byte split + `sh & 7`, zero widening/narrowing
//!   overhead and 100% bit-exact for all `u16` masks `0..=65535` and `u8` shifts `0..=255`).
//!
//! Hoists all shifted/invariant-offset slice bounds checks and runtime range no-alias
//! checks into a preheader guard block that falls back to the untouched original scalar
//! loop on any failure, preserving exact panic indices and aliasing semantics.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, Function, ICmpPred, InstFlags, InstId, LaneType, Opcode, TypeId, ValueFlags, ValueId,
    };

#[path = "simd_loop_vec_stencil_emit.rs"]
mod emit;
pub(super) use emit::emit_stencil_map;

use super::{block_def_map, is_loop_invariant};

/// Returns `true` when `bb` is an out-of-loop cold terminal block (unreachable, trap,
/// diverging `Invoke(..., normal=Unreachable/Trap)`, or a short `Jump` chain to one).
pub(super) fn is_cold_terminal_block(
    func: &Function,
    mut bb: BlockId,
    loop_set: &FxHashSet<BlockId>,
) -> bool {
    for _ in 0..4 {
        if loop_set.contains(&bb) || bb.index() >= func.blocks.len() {
            return false;
        }
        let last = func.blocks[bb.index()].last_inst;
        if !last.is_valid() {
            return false;
        }
        let ti = func.insts[last.index()];
        match ti.op {
            Opcode::Unreachable | Opcode::Trap => return true,
            Opcode::Invoke => {
                let ops = func.inst_raw_operands(&ti);
                if ops.len() >= 2 {
                    bb = BlockId::new(ops[0]);
                    continue;
                }
                return false;
            }
            Opcode::Jump => {
                let ops = func.inst_raw_operands(&ti);
                if let Some(&dst) = ops.first() {
                    bb = BlockId::new(dst);
                    continue;
                }
                return false;
            }
            _ => return false,
        }
    }
    false
}
use crate::analysis::{
    AliasResult, CfgInfo, ColdTierMap, EffectKind, LoopInfo, alias, classify_inst_effect,
    compute_escape_map,
};
use crate::passes::util::{const_int_of, for_each_inst_value_use};
use crate::pipeline::{OptPipelineConfig, allow_loop_expansion};

const MAX_STENCIL_CONST_OFF: u64 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LinearIdx {
    inv_off: Option<ValueId>,
    const_off: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HoistedCheck {
    /// `inv_off + iv + const_off <u len` (for all `iv in iv_start..iv_end`).
    Bounds {
        inv_off: Option<ValueId>,
        const_off: u64,
        len: ValueId,
    },
    /// `inv_off + iv + const_off` must not wrap unsigned `u64`.
    NoWrap {
        inv_off: Option<ValueId>,
        const_off: u64,
    },
}

#[derive(Clone, Debug)]
struct StencilLoopBase {
    ph: BlockId,
    hdr: BlockId,
    latch: BlockId,
    exit_bb: BlockId,
    top_tested: bool,
    chain: Vec<BlockId>,
    iv_phi_id: InstId,
    iv_phi: ValueId,
    iv_start: ValueId,
    iv_end: ValueId,
    checks: Vec<HoistedCheck>,
}

#[derive(Clone, Copy, Debug)]
struct ShiftedPtr {
    base: ValueId,
    inv_off: Option<ValueId>,
    const_off: u64,
}

#[derive(Clone, Debug)]
struct ReadStream {
    base: ValueId,
    inv_off: Option<ValueId>,
    min_c: u64,
    max_c: u64,
}

#[derive(Clone, Debug)]
enum Mask16Expr {
    /// Loop-invariant `u16` value (zero-extended or `TypeId::I16`).
    Invariant(ValueId),
    /// `Select(ICmp(pred, ca_i8, cb_i8), tv_u16, fv_u16)`.
    CmpSelect {
        pred: ICmpPred,
        ca: usize,
        cb: usize,
        tv: ValueId,
        fv: ValueId,
    },
}

#[derive(Clone, Debug)]
enum StencilNode {
    Load { stream_idx: usize, const_off: u64 },
    Const(u64),
    Invariant(ValueId),
    BinOp { op: Opcode, lhs: usize, rhs: usize },
    CmpSelect {
        pred: ICmpPred,
        ca: usize,
        cb: usize,
        tv: usize,
        fv: usize,
    },
    /// `((mask_i16 >> (shift_i8 & 15)) & 1) != 0 ? true_val : false_val` (on `I8` lanes).
    BitTest16 {
        shift_node: usize,
        mask: Mask16Expr,
        true_val: usize,
        false_val: usize,
    },
}

pub(super) struct StencilMapPlan {
    base: StencilLoopBase,
    elem_bytes: u64,
    lane_ty: LaneType,
    dst: ShiftedPtr,
    store_align: u32,
    streams: Vec<ReadStream>,
    nodes: Vec<StencilNode>,
    root_node: usize,
    /// Indices into `streams` requiring a runtime range disjointness check against `dst`.
    alias_check_streams: Vec<usize>,
    has_bit_test16: bool,
}

impl StencilMapPlan {
    pub(super) fn header(&self) -> BlockId {
        self.base.hdr
    }
}

fn invert_icmp(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
    }
}

/// Unwraps `ExtractResult(AddOverflow(a, b), 0)` or plain `Add(a, b)`.
fn as_add_operands(func: &Function, v: ValueId) -> Option<(ValueId, ValueId)> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Add if ops.len() >= 2 => Some((ValueId::new(ops[0]), ValueId::new(ops[1]))),
        Opcode::ExtractResult if inst.aux == 0 && !ops.is_empty() => {
            let agg = ValueId::new(ops[0]);
            let am = func.value_meta(agg)?;
            if am.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let ai = func.insts[am.def as usize];
            let aops = func.inst_raw_operands(&ai);
            (ai.op == Opcode::AddOverflow && aops.len() >= 2)
                .then(|| (ValueId::new(aops[0]), ValueId::new(aops[1])))
        }
        _ => None,
    }
}

/// Matches `iv`, `iv + c`, `inv + iv`, or `(inv + iv) + c` / `inv + (iv + c)` (`c <= 64`).
fn match_linear_idx(
    func: &Function,
    v: ValueId,
    iv_phi: ValueId,
    loop_defs: &FxHashMap<ValueId, BlockId>,
) -> Option<LinearIdx> {
    if v == iv_phi {
        return Some(LinearIdx {
            inv_off: None,
            const_off: 0,
        });
    }
    let (a, b) = as_add_operands(func, v)?;
    // `iv + c` or `c + iv`
    if a == iv_phi
        && let Some((c, _)) = const_int_of(func, b)
        && c <= u128::from(MAX_STENCIL_CONST_OFF)
    {
        return Some(LinearIdx {
            inv_off: None,
            const_off: c as u64,
        });
    }
    if b == iv_phi
        && let Some((c, _)) = const_int_of(func, a)
        && c <= u128::from(MAX_STENCIL_CONST_OFF)
    {
        return Some(LinearIdx {
            inv_off: None,
            const_off: c as u64,
        });
    }
    // `inv + iv` or `iv + inv`
    if a == iv_phi && is_loop_invariant(b, loop_defs) {
        return Some(LinearIdx {
            inv_off: Some(b),
            const_off: 0,
        });
    }
    if b == iv_phi && is_loop_invariant(a, loop_defs) {
        return Some(LinearIdx {
            inv_off: Some(a),
            const_off: 0,
        });
    }
    // `(inv + iv) + c` or `c + (inv + iv)`
    if let Some((c, _)) = const_int_of(func, b)
        && c <= u128::from(MAX_STENCIL_CONST_OFF)
        && let Some(inner) = match_linear_idx(func, a, iv_phi, loop_defs)
        && inner.const_off.saturating_add(c as u64) <= MAX_STENCIL_CONST_OFF
    {
        return Some(LinearIdx {
            inv_off: inner.inv_off,
            const_off: inner.const_off + c as u64,
        });
    }
    if let Some((c, _)) = const_int_of(func, a)
        && c <= u128::from(MAX_STENCIL_CONST_OFF)
        && let Some(inner) = match_linear_idx(func, b, iv_phi, loop_defs)
        && inner.const_off.saturating_add(c as u64) <= MAX_STENCIL_CONST_OFF
    {
        return Some(LinearIdx {
            inv_off: inner.inv_off,
            const_off: inner.const_off + c as u64,
        });
    }
    // `inv + (iv + c)` or `(iv + c) + inv`
    if is_loop_invariant(a, loop_defs)
        && let Some(inner) = match_linear_idx(func, b, iv_phi, loop_defs)
        && inner.inv_off.is_none()
    {
        return Some(LinearIdx {
            inv_off: Some(a),
            const_off: inner.const_off,
        });
    }
    if is_loop_invariant(b, loop_defs)
        && let Some(inner) = match_linear_idx(func, a, iv_phi, loop_defs)
        && inner.inv_off.is_none()
    {
        return Some(LinearIdx {
            inv_off: Some(b),
            const_off: inner.const_off,
        });
    }
    None
}

/// Matches a shifted/stencil element pointer:
/// `ptr_offset(base, (inv_off + iv + const_off) * elem_bytes)` (and chained constant `ptr_offset`).
fn match_shifted_ptr(
    func: &Function,
    ptr: ValueId,
    iv_phi: ValueId,
    elem_bytes: u64,
    loop_defs: &FxHashMap<ValueId, BlockId>,
) -> Option<ShiftedPtr> {
    let meta = func.value_meta(ptr)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let base = ValueId::new(ops[0]);
    let off = ValueId::new(ops[1]);

    // Case 1: `ptr_offset(inner_shifted_ptr, const_c * elem_bytes)`
    if !is_loop_invariant(base, loop_defs)
        && let Some((c_bytes, _)) = const_int_of(func, off)
        && c_bytes.is_multiple_of(u128::from(elem_bytes))
    {
        let c_elems = (c_bytes / u128::from(elem_bytes)) as u64;
        if let Some(inner) = match_shifted_ptr(func, base, iv_phi, elem_bytes, loop_defs)
            && inner.const_off.saturating_add(c_elems) <= MAX_STENCIL_CONST_OFF
        {
            return Some(ShiftedPtr {
                base: inner.base,
                inv_off: inner.inv_off,
                const_off: inner.const_off + c_elems,
            });
        }
    }

    if !is_loop_invariant(base, loop_defs) {
        return None;
    }

    if elem_bytes == 1 {
        let lin = match_linear_idx(func, off, iv_phi, loop_defs)?;
        return Some(ShiftedPtr {
            base,
            inv_off: lin.inv_off,
            const_off: lin.const_off,
        });
    }

    let shift = elem_bytes.trailing_zeros() as u128;
    let om = func.value_meta(off)?;
    if om.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let oi = func.insts[om.def as usize];
    let oops = func.inst_raw_operands(&oi);
    if oops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(oops[0]), ValueId::new(oops[1]));
    let idx = match oi.op {
        Opcode::Shl if const_int_of(func, b).is_some_and(|(v, _)| v == shift) => a,
        Opcode::Mul if const_int_of(func, b).is_some_and(|(v, _)| v == u128::from(elem_bytes)) => a,
        Opcode::Mul if const_int_of(func, a).is_some_and(|(v, _)| v == u128::from(elem_bytes)) => b,
        _ => return None,
    };
    let lin = match_linear_idx(func, idx, iv_phi, loop_defs)?;
    Some(ShiftedPtr {
        base,
        inv_off: lin.inv_off,
        const_off: lin.const_off,
    })
}

fn match_stencil_counted_loop(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<StencilLoopBase> {
    let hdr = lp.header;
    let tier = cold_tiers.tier(hdr);
    let orig_insts: u32 = lp
        .blocks
        .iter()
        .map(|&b| func.block_insts(b).count() as u32)
        .sum();
    let orig_est = orig_insts.saturating_mul(cfg.target.avg_inst_bytes);
    let new_est = orig_est.saturating_add(56u32.saturating_mul(cfg.target.avg_inst_bytes));
    if !allow_loop_expansion(cfg.level, tier, orig_est, new_est) {
        return None;
    }
    if lp.latches.len() != 1 || lp.blocks.len() > 16 {
        return None;
    }
    let latch = lp.latches[0];
    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let hdr_preds = cfg_info.preds(hdr);
    if hdr_preds.len() != 2 || !hdr_preds.contains(&latch) {
        return None;
    }
    let ph = lp.preheader.or_else(|| {
        hdr_preds
            .iter()
            .copied()
            .find(|&p| p != latch && !loop_set.contains(&p))
    })?;
    let ph_term = func.blocks[ph.index()].last_inst;
    if !ph_term.is_valid()
        || !matches!(
            func.insts[ph_term.index()].op,
            Opcode::Jump | Opcode::Branch
        )
    {
        return None;
    }

    let mut chain = vec![hdr];
    let mut side_conds: Vec<(ValueId, bool)> = Vec::new();
    let (top_tested, exit_bb, loop_cmp_val, continue_on_true) = if hdr == latch {
        let term = func.blocks[hdr.index()].last_inst;
        if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
            return None;
        }
        let ops = func.inst_raw_operands(&func.insts[term.index()]);
        let (cmp, bt, bf) = (
            ValueId::new(ops[0]),
            BlockId::new(ops[1]),
            BlockId::new(ops[2]),
        );
        if bt == hdr && !loop_set.contains(&bf) {
            (false, bf, cmp, true)
        } else if bf == hdr && !loop_set.contains(&bt) {
            (false, bt, cmp, false)
        } else {
            return None;
        }
    } else {
        let hdr_term = func.blocks[hdr.index()].last_inst;
        let latch_term = func.blocks[latch.index()].last_inst;
        if !hdr_term.is_valid() || !latch_term.is_valid() {
            return None;
        }
        let hti = func.insts[hdr_term.index()];
        let latch_is_jmp = func.insts[latch_term.index()].op == Opcode::Jump;
        let walk_chain = |mut cur: BlockId,
                          chain: &mut Vec<BlockId>,
                          side_conds: &mut Vec<(ValueId, bool)>|
         -> bool {
            while cur != latch {
                if chain.len() > lp.blocks.len() {
                    return false;
                }
                if cur != hdr
                    && (cfg_info.preds(cur).len() != 1
                        || func
                            .block_insts(cur)
                            .any(|iid| func.insts[iid.index()].op == Opcode::Phi))
                {
                    return false;
                }
                let t = func.blocks[cur.index()].last_inst;
                if !t.is_valid() {
                    return false;
                }
                let ti = func.insts[t.index()];
                match ti.op {
                    Opcode::Jump => {
                        let nxt = BlockId::new(func.inst_raw_operands(&ti)[0]);
                        if !loop_set.contains(&nxt) || nxt == hdr {
                            return false;
                        }
                        chain.push(nxt);
                        cur = nxt;
                    }
                    Opcode::Branch => {
                        let bops = func.inst_raw_operands(&ti);
                        let (cond, ct, cf) = (
                            ValueId::new(bops[0]),
                            BlockId::new(bops[1]),
                            BlockId::new(bops[2]),
                        );
                        if loop_set.contains(&ct) && is_cold_terminal_block(func, cf, &loop_set) {
                            side_conds.push((cond, true));
                            chain.push(ct);
                            cur = ct;
                        } else if loop_set.contains(&cf)
                            && is_cold_terminal_block(func, ct, &loop_set)
                        {
                            side_conds.push((cond, false));
                            chain.push(cf);
                            cur = cf;
                        } else {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            cfg_info.preds(latch).len() == 1
                && !func
                    .block_insts(latch)
                    .any(|iid| func.insts[iid.index()].op == Opcode::Phi)
        };

        if latch_is_jmp {
            if hti.op != Opcode::Branch {
                return None;
            }
            let hops = func.inst_raw_operands(&hti);
            let (cmp, bt, bf) = (
                ValueId::new(hops[0]),
                BlockId::new(hops[1]),
                BlockId::new(hops[2]),
            );
            let (body0, exit_bb, cont_on_true) =
                if loop_set.contains(&bt) && !loop_set.contains(&bf) {
                    (bt, bf, true)
                } else if loop_set.contains(&bf) && !loop_set.contains(&bt) {
                    (bf, bt, false)
                } else {
                    return None;
                };
            chain.push(body0);
            if !walk_chain(body0, &mut chain, &mut side_conds) {
                return None;
            }
            if BlockId::new(func.inst_raw_operands(&func.insts[latch_term.index()])[0]) != hdr {
                return None;
            }
            (true, exit_bb, cmp, cont_on_true)
        } else {
            if !walk_chain(hdr, &mut chain, &mut side_conds) {
                return None;
            }
            let lti = func.insts[latch_term.index()];
            if lti.op != Opcode::Branch {
                return None;
            }
            let lops = func.inst_raw_operands(&lti);
            let (cmp, bt, bf) = (
                ValueId::new(lops[0]),
                BlockId::new(lops[1]),
                BlockId::new(lops[2]),
            );
            if bt == hdr && !loop_set.contains(&bf) {
                (false, bf, cmp, true)
            } else if bf == hdr && !loop_set.contains(&bt) {
                (false, bt, cmp, false)
            } else {
                return None;
            }
        }
    };

    if chain.len() != lp.blocks.len() {
        return None;
    }

    let loop_defs = block_def_map(func, &chain);

    // Header must have only the single `i64` IV PHI stepping by `+1`.
    let hdr_phis: Vec<InstId> = func
        .block_insts(hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if hdr_phis.len() != 1 {
        return None;
    }
    let iv_phi_id = hdr_phis[0];
    let iv_phi_inst = func.insts[iv_phi_id.index()];
    if func.value_type(iv_phi_inst.result) != Some(TypeId::I64) {
        return None;
    }
    let incs = func.phi_incomings(&iv_phi_inst);
    if incs.len() != 2 {
        return None;
    }
    let (mut iv_start, mut iv_next) = (None, None);
    for (p, v) in incs {
        if p == ph {
            iv_start = Some(v);
        } else if p == latch {
            iv_next = Some(v);
        }
    }
    let (iv_start, iv_next) = (iv_start?, iv_next?);
    if !is_loop_invariant(iv_start, &loop_defs) {
        return None;
    }
    let (na, nb) = as_add_operands(func, iv_next)?;
    let is_step1 = (na == iv_phi_inst.result && const_int_of(func, nb).is_some_and(|(v, _)| v == 1))
        || (nb == iv_phi_inst.result && const_int_of(func, na).is_some_and(|(v, _)| v == 1));
    if !is_step1 {
        return None;
    }

    let cmp_meta = func.value_meta(loop_cmp_val)?;
    if cmp_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let cmp_inst = func.insts[cmp_meta.def as usize];
    if cmp_inst.op != Opcode::ICmp {
        return None;
    }
    let eff_pred = if continue_on_true {
        ICmpPred::from_u16(cmp_inst.aux)?
    } else {
        invert_icmp(ICmpPred::from_u16(cmp_inst.aux)?)
    };
    let cops = func.inst_raw_operands(&cmp_inst);
    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let tested = if top_tested { iv_phi_inst.result } else { iv_next };
    let iv_end = match eff_pred {
        ICmpPred::Ult | ICmpPred::Ne if cl == tested => cr,
        ICmpPred::Ugt | ICmpPred::Ne if cr == tested => cl,
        _ => return None,
    };
    if !is_loop_invariant(iv_end, &loop_defs) {
        return None;
    }

    // Validate every side-exit check in the chain.
    let mut checks = Vec::new();
    for (cond, require_true) in side_conds {
        let cm = func.value_meta(cond)?;
        if cm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let ci = func.insts[cm.def as usize];
        let ops = func.inst_raw_operands(&ci);
        if ci.op == Opcode::ICmp && ops.len() >= 2 {
            let mut cp = ICmpPred::from_u16(ci.aux)?;
            if !require_true {
                cp = invert_icmp(cp);
            }
            let (l, r) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let (idx_v, len_v) = match cp {
                ICmpPred::Ult => (l, r),
                ICmpPred::Ugt => (r, l),
                _ => return None,
            };
            if !is_loop_invariant(len_v, &loop_defs) {
                return None;
            }
            let lin = match_linear_idx(func, idx_v, iv_phi_inst.result, &loop_defs)?;
            let chk = HoistedCheck::Bounds {
                inv_off: lin.inv_off,
                const_off: lin.const_off,
                len: len_v,
            };
            if !checks.contains(&chk) {
                checks.push(chk);
            }
        } else if ci.op == Opcode::ExtractResult
            && ci.aux == 1
            && !require_true
            && !ops.is_empty()
        {
            // Overflow flag of `AddOverflow(a, b)` must be false.
            let agg = ValueId::new(ops[0]);
            let am = func.value_meta(agg)?;
            if am.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let ai = func.insts[am.def as usize];
            if ai.op != Opcode::AddOverflow {
                return None;
            }
            let aops = func.inst_raw_operands(&ai);
            if aops.len() < 2 {
                return None;
            }
            let (aa, ab) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
            let lin = if aa == iv_phi_inst.result
                && let Some((c, _)) = const_int_of(func, ab)
                && c <= u128::from(MAX_STENCIL_CONST_OFF)
            {
                LinearIdx {
                    inv_off: None,
                    const_off: c as u64,
                }
            } else if ab == iv_phi_inst.result
                && let Some((c, _)) = const_int_of(func, aa)
                && c <= u128::from(MAX_STENCIL_CONST_OFF)
            {
                LinearIdx {
                    inv_off: None,
                    const_off: c as u64,
                }
            } else if aa == iv_phi_inst.result && is_loop_invariant(ab, &loop_defs) {
                LinearIdx {
                    inv_off: Some(ab),
                    const_off: 0,
                }
            } else if ab == iv_phi_inst.result && is_loop_invariant(aa, &loop_defs) {
                LinearIdx {
                    inv_off: Some(aa),
                    const_off: 0,
                }
            } else {
                return None;
            };
            let chk = HoistedCheck::NoWrap {
                inv_off: lin.inv_off,
                const_off: lin.const_off,
            };
            if !checks.contains(&chk) {
                checks.push(chk);
            }
        } else {
            return None;
        }
    }

    Some(StencilLoopBase {
        ph,
        hdr,
        latch,
        exit_bb,
        top_tested,
        chain,
        iv_phi_id,
        iv_phi: iv_phi_inst.result,
        iv_start,
        iv_end,
        checks,
    })
}

struct StencilDagBuilder {
    elem_ty: TypeId,
    elem_bytes: u64,
    streams: Vec<ReadStream>,
    nodes: Vec<StencilNode>,
    cache: FxHashMap<ValueId, usize>,
    has_shift_or_stencil: bool,
    has_bit_test16: bool,
}

impl StencilDagBuilder {
    fn new(elem_ty: TypeId) -> Self {
        let elem_bytes = u64::from(elem_ty.int_bits().unwrap_or(8) / 8);
        Self {
            elem_ty,
            elem_bytes,
            streams: Vec::new(),
            nodes: Vec::new(),
            cache: FxHashMap::default(),
            has_shift_or_stencil: false,
            has_bit_test16: false,
        }
    }

    fn intern_stream(&mut self, sp: ShiftedPtr) -> usize {
        if sp.inv_off.is_some() || sp.const_off != 0 {
            self.has_shift_or_stencil = true;
        }
        if let Some(idx) = self
            .streams
            .iter()
            .position(|s| s.base == sp.base && s.inv_off == sp.inv_off)
        {
            self.streams[idx].min_c = self.streams[idx].min_c.min(sp.const_off);
            self.streams[idx].max_c = self.streams[idx].max_c.max(sp.const_off);
            idx
        } else {
            let idx = self.streams.len();
            self.streams.push(ReadStream {
                base: sp.base,
                inv_off: sp.inv_off,
                min_c: sp.const_off,
                max_c: sp.const_off,
            });
            idx
        }
    }

    fn push_const(&mut self, c: u64) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(StencilNode::Const(c));
        idx
    }

    /// Checks whether `v` is a loop-invariant `u16`-range value (`I16`, `ZExt(I16->I32/64)`,
    /// `And(inv, 0xffff)`, or constant `<= 0xffff`).
    fn is_u16_invariant(
        func: &Function,
        v: ValueId,
        loop_defs: &FxHashMap<ValueId, BlockId>,
    ) -> bool {
        if !is_loop_invariant(v, loop_defs) {
            return false;
        }
        if func.value_type(v) == Some(TypeId::I16) {
            return true;
        }
        if let Some((c, _)) = const_int_of(func, v) {
            return c <= 0xffff;
        }
        if let Some(m) = func.value_meta(v)
            && !m.flags.contains(ValueFlags::IS_PARAM)
        {
            let inst = func.insts[m.def as usize];
            let ops = func.inst_raw_operands(&inst);
            if inst.op == Opcode::ZExt
                && !ops.is_empty()
                && func.value_type(ValueId::new(ops[0])) == Some(TypeId::I16)
            {
                return true;
            }
            if inst.op == Opcode::And
                && ops.len() >= 2
                && (const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c <= 0xffff)
                    || const_int_of(func, ValueId::new(ops[0])).is_some_and(|(c, _)| c <= 0xffff))
            {
                return true;
            }
        }
        false
    }

    /// Matches a shift-count expression `(around_i8 & 15)` widened to `I16`/`I32`/`I64`.
    fn match_shift_i8_mod16(
        &mut self,
        func: &Function,
        sh_val: ValueId,
        lshr_ty: TypeId,
        iv_phi: ValueId,
        loop_defs: &FxHashMap<ValueId, BlockId>,
        depth: usize,
    ) -> Option<usize> {
        let m = func.value_meta(sh_val)?;
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts[m.def as usize];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::And if ops.len() >= 2 => {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let inner = if const_int_of(func, b).is_some_and(|(c, _)| c == 15) {
                    a
                } else if const_int_of(func, a).is_some_and(|(c, _)| c == 15) {
                    b
                } else {
                    return None;
                };
                if func.value_type(inner) == Some(TypeId::I8) {
                    return self.build(func, inner, iv_phi, loop_defs, depth + 1);
                }
                let im = func.value_meta(inner)?;
                if im.flags.contains(ValueFlags::IS_PARAM) {
                    return None;
                }
                let ii = func.insts[im.def as usize];
                let iops = func.inst_raw_operands(&ii);
                if ii.op == Opcode::ZExt
                    && !iops.is_empty()
                    && func.value_type(ValueId::new(iops[0])) == Some(TypeId::I8)
                {
                    return self.build(func, ValueId::new(iops[0]), iv_phi, loop_defs, depth + 1);
                }
                None
            }
            Opcode::ZExt if !ops.is_empty() => {
                let src = ValueId::new(ops[0]);
                if func.value_type(src) != Some(TypeId::I8) {
                    return None;
                }
                // Either `ZExt(And(around_i8, 15))` or `LShr` on `I16` (which masks shift by 15).
                if let Some(sm) = func.value_meta(src)
                    && !sm.flags.contains(ValueFlags::IS_PARAM)
                {
                    let si = func.insts[sm.def as usize];
                    let sops = func.inst_raw_operands(&si);
                    if si.op == Opcode::And && sops.len() >= 2 {
                        let (a, b) = (ValueId::new(sops[0]), ValueId::new(sops[1]));
                        if const_int_of(func, b).is_some_and(|(c, _)| c == 15) {
                            return self.build(func, a, iv_phi, loop_defs, depth + 1);
                        }
                        if const_int_of(func, a).is_some_and(|(c, _)| c == 15) {
                            return self.build(func, b, iv_phi, loop_defs, depth + 1);
                        }
                    }
                }
                if lshr_ty == TypeId::I16 {
                    return self.build(func, src, iv_phi, loop_defs, depth + 1);
                }
                None
            }
            _ => None,
        }
    }

    /// Matches `((counts_u16 >> (around_i8 & 15)) & 1)` (returning `(shift_node, Mask16Expr)`).
    fn match_bit_expr_16(
        &mut self,
        func: &Function,
        bit_val: ValueId,
        iv_phi: ValueId,
        loop_defs: &FxHashMap<ValueId, BlockId>,
        depth: usize,
    ) -> Option<(usize, Mask16Expr)> {
        let bm = func.value_meta(bit_val)?;
        if bm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let bi = func.insts[bm.def as usize];
        let bops = func.inst_raw_operands(&bi);
        if bi.op != Opcode::And || bops.len() < 2 {
            return None;
        }
        let (ba, bb) = (ValueId::new(bops[0]), ValueId::new(bops[1]));
        let shifted = if const_int_of(func, bb).is_some_and(|(c, _)| c == 1) {
            ba
        } else if const_int_of(func, ba).is_some_and(|(c, _)| c == 1) {
            bb
        } else {
            return None;
        };

        let sm = func.value_meta(shifted)?;
        if sm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let si = func.insts[sm.def as usize];
        let sops = func.inst_raw_operands(&si);
        if si.op != Opcode::LShr || sops.len() < 2 {
            return None;
        }
        let lshr_ty = func.value_type(shifted)?;
        if !matches!(lshr_ty, TypeId::I16 | TypeId::I32 | TypeId::I64) {
            return None;
        }
        let counts_val = ValueId::new(sops[0]);
        let sh_val = ValueId::new(sops[1]);

        let mask = if Self::is_u16_invariant(func, counts_val, loop_defs) {
            Mask16Expr::Invariant(counts_val)
        } else {
            let cm = func.value_meta(counts_val)?;
            if cm.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let ci = func.insts[cm.def as usize];
            let cops = func.inst_raw_operands(&ci);
            if ci.op != Opcode::Select || cops.len() < 3 {
                return None;
            }
            let (cond, tv, fv) = (
                ValueId::new(cops[0]),
                ValueId::new(cops[1]),
                ValueId::new(cops[2]),
            );
            if !Self::is_u16_invariant(func, tv, loop_defs)
                || !Self::is_u16_invariant(func, fv, loop_defs)
            {
                return None;
            }
            let km = func.value_meta(cond)?;
            if km.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let ki = func.insts[km.def as usize];
            if ki.op != Opcode::ICmp {
                return None;
            }
            let pred = ICmpPred::from_u16(ki.aux)?;
            let kops = func.inst_raw_operands(&ki);
            if kops.len() < 2 {
                return None;
            }
            let ca = self.build(func, ValueId::new(kops[0]), iv_phi, loop_defs, depth + 1)?;
            let cb = self.build(func, ValueId::new(kops[1]), iv_phi, loop_defs, depth + 1)?;
            Mask16Expr::CmpSelect {
                pred,
                ca,
                cb,
                tv,
                fv,
            }
        };

        let shift_node = self.match_shift_i8_mod16(func, sh_val, lshr_ty, iv_phi, loop_defs, depth)?;
        Some((shift_node, mask))
    }

    /// Matches an `i1` test on a 1-bit `BitTest16` value, returning `(shift_node, mask, inverted)`.
    fn match_bit_test16_cond(
        &mut self,
        func: &Function,
        cond_i1: ValueId,
        iv_phi: ValueId,
        loop_defs: &FxHashMap<ValueId, BlockId>,
        depth: usize,
    ) -> Option<(usize, Mask16Expr, bool)> {
        let cm = func.value_meta(cond_i1)?;
        if cm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let ci = func.insts[cm.def as usize];
        let cops = func.inst_raw_operands(&ci);
        match ci.op {
            Opcode::Trunc if !cops.is_empty() => {
                let src = ValueId::new(cops[0]);
                let (sn, mask) = self
                    .match_bit_expr_16(func, src, iv_phi, loop_defs, depth)
                    .or_else(|| {
                        // Also allow `Trunc(LShr(counts, sh), i1)` directly without `& 1`.
                        let sm = func.value_meta(src)?;
                        if sm.flags.contains(ValueFlags::IS_PARAM) {
                            return None;
                        }
                        let si = func.insts[sm.def as usize];
                        let sops = func.inst_raw_operands(&si);
                        if si.op != Opcode::LShr || sops.len() < 2 {
                            return None;
                        }
                        let lshr_ty = func.value_type(src)?;
                        if !matches!(lshr_ty, TypeId::I16 | TypeId::I32 | TypeId::I64) {
                            return None;
                        }
                        let counts_val = ValueId::new(sops[0]);
                        let sh_val = ValueId::new(sops[1]);
                        let mask = if Self::is_u16_invariant(func, counts_val, loop_defs) {
                            Mask16Expr::Invariant(counts_val)
                        } else {
                            let sel_m = func.value_meta(counts_val)?;
                            if sel_m.flags.contains(ValueFlags::IS_PARAM) {
                                return None;
                            }
                            let sel_i = func.insts[sel_m.def as usize];
                            let sel_ops = func.inst_raw_operands(&sel_i);
                            if sel_i.op != Opcode::Select || sel_ops.len() < 3 {
                                return None;
                            }
                            let (cnd, tv, fv) = (
                                ValueId::new(sel_ops[0]),
                                ValueId::new(sel_ops[1]),
                                ValueId::new(sel_ops[2]),
                            );
                            if !Self::is_u16_invariant(func, tv, loop_defs)
                                || !Self::is_u16_invariant(func, fv, loop_defs)
                            {
                                return None;
                            }
                            let km = func.value_meta(cnd)?;
                            if km.flags.contains(ValueFlags::IS_PARAM) {
                                return None;
                            }
                            let ki = func.insts[km.def as usize];
                            if ki.op != Opcode::ICmp {
                                return None;
                            }
                            let pred = ICmpPred::from_u16(ki.aux)?;
                            let kops = func.inst_raw_operands(&ki);
                            let ca = self.build(
                                func,
                                ValueId::new(kops[0]),
                                iv_phi,
                                loop_defs,
                                depth + 1,
                            )?;
                            let cb = self.build(
                                func,
                                ValueId::new(kops[1]),
                                iv_phi,
                                loop_defs,
                                depth + 1,
                            )?;
                            Mask16Expr::CmpSelect {
                                pred,
                                ca,
                                cb,
                                tv,
                                fv,
                            }
                        };
                        let sn = self.match_shift_i8_mod16(
                            func, sh_val, lshr_ty, iv_phi, loop_defs, depth,
                        )?;
                        Some((sn, mask))
                    })?;
                Some((sn, mask, false))
            }
            Opcode::ICmp if cops.len() >= 2 => {
                let pred = ICmpPred::from_u16(ci.aux)?;
                let (a, b) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                let (bit_v, c_val) = if let Some((c, _)) = const_int_of(func, b) {
                    (a, c)
                } else if let Some((c, _)) = const_int_of(func, a) {
                    (b, c)
                } else {
                    return None;
                };
                let inverted = match (pred, c_val) {
                    (ICmpPred::Eq, 1) | (ICmpPred::Ne, 0) => false,
                    (ICmpPred::Eq, 0) | (ICmpPred::Ne, 1) => true,
                    _ => return None,
                };
                let (sn, mask) = self.match_bit_expr_16(func, bit_v, iv_phi, loop_defs, depth)?;
                Some((sn, mask, inverted))
            }
            _ => None,
        }
    }

    fn build(
        &mut self,
        func: &Function,
        val: ValueId,
        iv_phi: ValueId,
        loop_defs: &FxHashMap<ValueId, BlockId>,
        depth: usize,
    ) -> Option<usize> {
        if depth > 24 {
            return None;
        }
        if let Some(&idx) = self.cache.get(&val) {
            return Some(idx);
        }
        if func.value_type(val) != Some(self.elem_ty) {
            return None;
        }
        if let Some((c, _)) = const_int_of(func, val) {
            let idx = self.push_const(c as u64);
            self.cache.insert(val, idx);
            return Some(idx);
        }
        if is_loop_invariant(val, loop_defs) {
            let idx = self.nodes.len();
            self.nodes.push(StencilNode::Invariant(val));
            self.cache.insert(val, idx);
            return Some(idx);
        }
        let meta = func.value_meta(val)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts[meta.def as usize];
        let ops = func.inst_raw_operands(&inst);
        let node = match inst.op {
            Opcode::Load => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return None;
                }
                let ptr = ValueId::new(*ops.first()?);
                let sp = match_shifted_ptr(func, ptr, iv_phi, self.elem_bytes, loop_defs)?;
                let stream_idx = self.intern_stream(sp);
                StencilNode::Load {
                    stream_idx,
                    const_off: sp.const_off,
                }
            }
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor => {
                let lhs = self.build(func, ValueId::new(ops[0]), iv_phi, loop_defs, depth + 1)?;
                let rhs = self.build(func, ValueId::new(ops[1]), iv_phi, loop_defs, depth + 1)?;
                StencilNode::BinOp {
                    op: inst.op,
                    lhs,
                    rhs,
                }
            }
            Opcode::ZExt if self.elem_ty == TypeId::I8 && !ops.is_empty() => {
                let cond_i1 = ValueId::new(ops[0]);
                if func.value_type(cond_i1) != Some(TypeId::I1) {
                    return None;
                }
                let (shift_node, mask, inverted) =
                    self.match_bit_test16_cond(func, cond_i1, iv_phi, loop_defs, depth + 1)?;
                let c1 = self.push_const(1);
                let c0 = self.push_const(0);
                self.has_bit_test16 = true;
                let (true_val, false_val) = if inverted { (c0, c1) } else { (c1, c0) };
                StencilNode::BitTest16 {
                    shift_node,
                    mask,
                    true_val,
                    false_val,
                }
            }
            Opcode::Trunc if self.elem_ty == TypeId::I8 && !ops.is_empty() => {
                let src = ValueId::new(ops[0]);
                let (shift_node, mask) =
                    self.match_bit_expr_16(func, src, iv_phi, loop_defs, depth + 1)?;
                let c1 = self.push_const(1);
                let c0 = self.push_const(0);
                self.has_bit_test16 = true;
                StencilNode::BitTest16 {
                    shift_node,
                    mask,
                    true_val: c1,
                    false_val: c0,
                }
            }
            Opcode::Select if ops.len() >= 3 => {
                let (cond, tv_val, fv_val) = (
                    ValueId::new(ops[0]),
                    ValueId::new(ops[1]),
                    ValueId::new(ops[2]),
                );
                if self.elem_ty == TypeId::I8
                    && let Some((shift_node, mask, inverted)) =
                        self.match_bit_test16_cond(func, cond, iv_phi, loop_defs, depth + 1)
                {
                    let tv = self.build(func, tv_val, iv_phi, loop_defs, depth + 1)?;
                    let fv = self.build(func, fv_val, iv_phi, loop_defs, depth + 1)?;
                    self.has_bit_test16 = true;
                    let (true_val, false_val) = if inverted { (fv, tv) } else { (tv, fv) };
                    StencilNode::BitTest16 {
                        shift_node,
                        mask,
                        true_val,
                        false_val,
                    }
                } else {
                    let cm = func.value_meta(cond)?;
                    if cm.flags.contains(ValueFlags::IS_PARAM) {
                        return None;
                    }
                    let ci = func.insts[cm.def as usize];
                    if ci.op != Opcode::ICmp {
                        return None;
                    }
                    let pred = ICmpPred::from_u16(ci.aux)?;
                    let cops = func.inst_raw_operands(&ci);
                    let ca =
                        self.build(func, ValueId::new(cops[0]), iv_phi, loop_defs, depth + 1)?;
                    let cb =
                        self.build(func, ValueId::new(cops[1]), iv_phi, loop_defs, depth + 1)?;
                    let tv = self.build(func, tv_val, iv_phi, loop_defs, depth + 1)?;
                    let fv = self.build(func, fv_val, iv_phi, loop_defs, depth + 1)?;
                    StencilNode::CmpSelect {
                        pred,
                        ca,
                        cb,
                        tv,
                        fv,
                    }
                }
            }
            _ => return None,
        };
        let idx = self.nodes.len();
        self.nodes.push(node);
        self.cache.insert(val, idx);
        Some(idx)
    }
}

pub(super) fn analyze_stencil_map(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<StencilMapPlan> {
    let base = match_stencil_counted_loop(func, cfg_info, lp, cold_tiers, cfg)?;
    let loop_set: FxHashSet<BlockId> = base.chain.iter().copied().collect();
    let loop_defs = block_def_map(func, &base.chain);

    // Find the single `Store` in the hot loop chain; reject any other side effects.
    let mut store_info = None;
    for &bb in &base.chain {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Phi
                    | Opcode::Jump
                    | Opcode::Branch
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd
            ) {
                continue;
            }
            if inst.op == Opcode::Store {
                if store_info.is_some() || inst.flags.contains(InstFlags::VOLATILE) {
                    return None;
                }
                let sops = func.inst_raw_operands(&inst);
                if sops.len() < 3 {
                    return None;
                }
                store_info = Some((ValueId::new(sops[0]), ValueId::new(sops[1]), sops[2]));
                continue;
            }
            match classify_inst_effect(func, &inst, None) {
                EffectKind::Pure | EffectKind::ReadOnly => {}
                _ => return None,
            }
        }
    }
    let (store_ptr, store_val, store_align) = store_info?;
    let elem_ty = func.value_type(store_val)?;
    let (lane_ty, elem_bytes) = match elem_ty {
        TypeId::I8 => (LaneType::I8, 1u64),
        TypeId::I16 => (LaneType::I16, 2u64),
        TypeId::I32 => (LaneType::I32, 4u64),
        TypeId::I64 => (LaneType::I64, 8u64),
        _ => return None,
    };

    let dst = match_shifted_ptr(func, store_ptr, base.iv_phi, elem_bytes, &loop_defs)?;
    let mut dag = StencilDagBuilder::new(elem_ty);
    if dst.inv_off.is_some() || dst.const_off != 0 {
        dag.has_shift_or_stencil = true;
    }
    let root_node = dag.build(func, store_val, base.iv_phi, &loop_defs, 0)?;

    // Only claim loops that actually need stencil/shifted indexing or `BitTest16`
    // (plain unshifted `ElemMap` is handled by `analyze_elem_map`).
    if dag.streams.is_empty() || (!dag.has_shift_or_stencil && !dag.has_bit_test16) {
        return None;
    }
    if dag.streams.len() > 8 {
        return None;
    }

    // Ensure no loop-defined value escapes to non-cold blocks outside the loop.
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) || is_cold_terminal_block(func, bb, &loop_set) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let mut bad = false;
            for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                if loop_defs.contains_key(&u) {
                    bad = true;
                }
            });
            if bad {
                return None;
            }
        }
    }

    // Check same-base loop-carried dependence statically and collect runtime alias-check streams.
    let escapes = compute_escape_map(func, None);
    let mut alias_check_streams = Vec::new();
    for (idx, s) in dag.streams.iter().enumerate() {
        if s.base == dst.base && s.inv_off == dst.inv_off {
            if s.min_c == dst.const_off && s.max_c == dst.const_off {
                continue; // Exact in-place `a[i + c] = f(a[i + c])`
            }
            // Same base & invariant offset with shifted read/write (e.g. `a[i + 1] = a[i]`):
            // ranges overlap for every `n > 1`, so skip vectorization cleanly.
            return None;
        }
        if s.base != dst.base && alias(func, &escapes, dst.base, 0, s.base, 0) == AliasResult::NoAlias
        {
            continue;
        }
        alias_check_streams.push(idx);
    }

    Some(StencilMapPlan {
        base,
        elem_bytes,
        lane_ty,
        dst,
        store_align: store_align.min(elem_bytes as u32),
        streams: dag.streams,
        nodes: dag.nodes,
        root_node,
        alias_check_streams,
        has_bit_test16: dag.has_bit_test16,
    })
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder, Opcode,
        TargetSpec, TypeId, verify_module,
    };
    use wz_target::OptLevel;

    use crate::fuzz::diff_check_pipeline;
    use crate::passes::SimdLoopVecPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn vectorizes_shifted_store_and_3pt_stencil_bittest16_matching_vita_safe() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        // Runs both loops on stack buffers:
        // Loop 1: `cols[i + 1] = a[i] + b[i] + c[i]`
        // Loop 2: `out[start + i] = (((if b[i] == 1 { survive } else { birth }) >> ((cols[i]+cols[i+1]+cols[i+2]-b[i]) & 15)) & 1) == 1 ? 1 : 0`
        let f = mb.declare_function(
            "vita_row",
            vec![TypeId::I64, TypeId::I16, TypeId::I16, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f);
            let width = fb.param(0);
            let birth = fb.param(1);
            let survive = fb.param(2);
            let start = fb.param(3);

            let slot_a = fb.create_slot(64, 16);
            let slot_b = fb.create_slot(64, 16);
            let slot_c = fb.create_slot(64, 16);
            let slot_cols = fb.create_slot(66, 16);
            let slot_out = fb.create_slot(128, 16);

            let entry = fb.create_block();
            let init_hdr = fb.create_block();
            let init_body = fb.create_block();
            let l1_pre = fb.create_block();
            let l1_hdr = fb.create_block();
            let l1_body = fb.create_block();
            let l2_pre = fb.create_block();
            let l2_hdr = fb.create_block();
            let l2_body = fb.create_block();
            let l2_ok = fb.create_block();
            let l2_panic = fb.create_block();
            let sum_pre = fb.create_block();
            let sum_hdr = fb.create_block();
            let sum_body = fb.create_block();
            let done = fb.create_block();

            fb.switch_to_block(entry);
            let pa = fb.addr_of_slot(slot_a);
            let pb = fb.addr_of_slot(slot_b);
            let pc = fb.addr_of_slot(slot_c);
            let pcols = fb.addr_of_slot(slot_cols);
            let pout = fb.addr_of_slot(slot_out);
            let c0_64 = fb.const_int(TypeId::I64, 0);
            let c1_64 = fb.const_int(TypeId::I64, 1);
            let c2_64 = fb.const_int(TypeId::I64, 2);
            let c0_8 = fb.const_int(TypeId::I8, 0);
            let c1_8 = fb.const_int(TypeId::I8, 1);
            let c128_64 = fb.const_int(TypeId::I64, 128);
            // Zero border columns[0] and columns[width + 1]
            fb.store(pcols, c0_8, 1);
            let w_p1 = fb.add(width, c1_64);
            let pcol_end = fb.ptr_offset(pcols, w_p1);
            fb.store(pcol_end, c0_8, 1);
            fb.jump(init_hdr);

            // Deterministic init of a, b, c with varied patterns (including values > 7 to test bit3!).
            fb.switch_to_block(init_hdr);
            let (init_pid, init_i) = fb.phi(TypeId::I64, &[(entry, c0_64)]);
            let init_cmp = fb.icmp(ICmpPred::Ult, init_i, width);
            fb.branch(init_cmp, init_body, l1_pre);

            fb.switch_to_block(init_body);
            let i8_v = fb.cast(Opcode::Trunc, init_i, TypeId::I8);
            let m1 = fb.binop(Opcode::And, InstFlags::NONE, i8_v, c1_8);
            let c3_8 = fb.const_int(TypeId::I8, 3);
            let va = fb.binop(Opcode::And, InstFlags::NONE, i8_v, c3_8);
            let p_a = fb.ptr_offset(pa, init_i);
            let p_b = fb.ptr_offset(pb, init_i);
            let p_c = fb.ptr_offset(pc, init_i);
            fb.store(p_a, va, 1);
            fb.store(p_b, m1, 1);
            fb.store(p_c, va, 1);
            let init_next = fb.add(init_i, c1_64);
            fb.add_phi_incoming(init_pid, init_body, init_next);
            fb.jump(init_hdr);

            // Loop 1: `cols[i + 1] = a[i] + b[i] + c[i]`
            fb.switch_to_block(l1_pre);
            fb.jump(l1_hdr);

            fb.switch_to_block(l1_hdr);
            let (l1_pid, l1_i) = fb.phi(TypeId::I64, &[(l1_pre, c0_64)]);
            let l1_cmp = fb.icmp(ICmpPred::Ult, l1_i, width);
            fb.branch(l1_cmp, l1_body, l2_pre);

            fb.switch_to_block(l1_body);
            let p_la = fb.ptr_offset(pa, l1_i);
            let la = fb.load(p_la, TypeId::I8, 1);
            let p_lb = fb.ptr_offset(pb, l1_i);
            let lb = fb.load(p_lb, TypeId::I8, 1);
            let p_lc = fb.ptr_offset(pc, l1_i);
            let lc = fb.load(p_lc, TypeId::I8, 1);
            let s1 = fb.add(la, lb);
            let s2 = fb.add(s1, lc);
            let ip1 = fb.add(l1_i, c1_64);
            let pd1 = fb.ptr_offset(pcols, ip1);
            fb.store(pd1, s2, 1);
            fb.add_phi_incoming(l1_pid, l1_body, ip1);
            fb.jump(l1_hdr);

            // Loop 2: 3-point stencil + shifted store `out[start + i]` + `BitTest16` + bounds check.
            fb.switch_to_block(l2_pre);
            fb.jump(l2_hdr);

            fb.switch_to_block(l2_hdr);
            let (l2_pid, l2_i) = fb.phi(TypeId::I64, &[(l2_pre, c0_64)]);
            let l2_cmp = fb.icmp(ICmpPred::Ult, l2_i, width);
            fb.branch(l2_cmp, l2_body, sum_pre);

            fb.switch_to_block(l2_body);
            let p_h = fb.ptr_offset(pb, l2_i);
            let here = fb.load(p_h, TypeId::I8, 1);
            let p_c0 = fb.ptr_offset(pcols, l2_i);
            let col0 = fb.load(p_c0, TypeId::I8, 1);
            let i_p1 = fb.add(l2_i, c1_64);
            let p_c1 = fb.ptr_offset(pcols, i_p1);
            let col1 = fb.load(p_c1, TypeId::I8, 1);
            let i_p2 = fb.add(l2_i, c2_64);
            let p_c2 = fb.ptr_offset(pcols, i_p2);
            let col2 = fb.load(p_c2, TypeId::I8, 1);
            let dst_idx = fb.add(start, l2_i);
            let in_bnd = fb.icmp(ICmpPred::Ult, dst_idx, c128_64);
            fb.branch(in_bnd, l2_ok, l2_panic);

            fb.switch_to_block(l2_panic);
            fb.trap(wz_ir::TrapCode::BoundsCheck);

            fb.switch_to_block(l2_ok);
            let cs1 = fb.add(col0, col1);
            let cs2 = fb.add(cs1, col2);
            let around = fb.binop(Opcode::Sub, InstFlags::NONE, cs2, here);
            let is_alive = fb.icmp(ICmpPred::Eq, here, c1_8);
            let counts = fb.select(is_alive, survive, birth);
            let around16 = fb.cast(Opcode::ZExt, around, TypeId::I16);
            let c15_16 = fb.const_int(TypeId::I16, 15);
            let sh16 = fb.binop(Opcode::And, InstFlags::NONE, around16, c15_16);
            let shr = fb.binop(Opcode::LShr, InstFlags::NONE, counts, sh16);
            let c1_16 = fb.const_int(TypeId::I16, 1);
            let bit = fb.binop(Opcode::And, InstFlags::NONE, shr, c1_16);
            let bit_eq1 = fb.icmp(ICmpPred::Eq, bit, c1_16);
            let res8 = fb.cast(Opcode::ZExt, bit_eq1, TypeId::I8);
            let p_dst = fb.ptr_offset(pout, dst_idx);
            fb.store(p_dst, res8, 1);
            fb.add_phi_incoming(l2_pid, l2_ok, i_p1);
            fb.jump(l2_hdr);

            // Checksum over `out[start..start + width]`.
            fb.switch_to_block(sum_pre);
            fb.jump(sum_hdr);

            fb.switch_to_block(sum_hdr);
            let (si_pid, si) = fb.phi(TypeId::I64, &[(sum_pre, c0_64)]);
            let (acc_pid, acc) = fb.phi(TypeId::I64, &[(sum_pre, c0_64)]);
            let s_cmp = fb.icmp(ICmpPred::Ult, si, width);
            fb.branch(s_cmp, sum_body, done);

            fb.switch_to_block(sum_body);
            let oi = fb.add(start, si);
            let p_oi = fb.ptr_offset(pout, oi);
            let bval = fb.load(p_oi, TypeId::I8, 1);
            let b64 = fb.cast(Opcode::ZExt, bval, TypeId::I64);
            let c31 = fb.const_int(TypeId::I64, 31);
            let acc_mul = fb.binop(Opcode::Mul, InstFlags::NONE, acc, c31);
            let acc_next = fb.add(acc_mul, b64);
            let si_next = fb.add(si, c1_64);
            fb.add_phi_incoming(si_pid, sum_body, si_next);
            fb.add_phi_incoming(acc_pid, sum_body, acc_next);
            fb.jump(sum_hdr);

            fb.switch_to_block(done);
            fb.ret(&[acc]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SimdLoopVecPass);

        // Test Conway (`0x008`, `0x00c`) AND arbitrary high-bit `u16` masks (`0xa55a`, `0xf1c3`)
        // across short (tail-only), exact 16B, unrolled 64B, and non-multiple widths!
        for &(w, b, s, st) in &[
            (5usize, 0x008u16, 0x00cu16, 0usize),
            (16, 0x008, 0x00c, 16),
            (37, 0xa55a, 0xf1c3, 13),
            (64, 0x008, 0x00c, 64),
            (64, 0xd4b9, 0x7e21, 32),
        ] {
            let after = diff_check_pipeline(
                &module,
                &pipe,
                f,
                &[
                    InterpValue::i64(w as i64),
                    InterpValue::int(u128::from(b), 16),
                    InterpValue::int(u128::from(s), 16),
                    InterpValue::i64(st as i64),
                ],
                InterpConfig::default(),
            )
            .expect("stencil + BitTest16 vectorization must match scalar bit-for-bit");
            verify_module(&after).unwrap();

            let f_after = after.defined_func(f).unwrap();
            let vec_lshr_count: usize = (0..f_after.blocks.len())
                .flat_map(|bi| f_after.block_insts(wz_ir::BlockId::from_usize(bi)))
                .filter(|&iid| {
                    let inst = f_after.insts[iid.index()];
                    inst.op == Opcode::LShr
                        && f_after.value_type(inst.result).is_some_and(|t| t.is_vec())
                })
                .count();
            assert!(
                vec_lshr_count >= 2,
                "expected vectorized V128(I8) LShr in unrolled + cleanup loops, got {vec_lshr_count}"
            );
        }
    }
}
