//! Recognize three adjacent columns across a small set of wrapped rows on
//! a square power-of-two grid. Require one traversal from 0 to width²,
//! one source, no escaping values, and a full rectangle of unit-weight
//! loads. The only permitted missing tap is the center in the conditional
//! form. Addition wraps, so sliding sums can regroup terms exactly.
//!
//! The vector path checks for overlapping buffers at runtime. An individual
//! tap is a permutation of the whole source, so unconditional center loads
//! never read outside memory already accessed by the scalar traversal.

#[path = "wrapped_rows/emit.rs"]
mod emit;
use super::{def, incoming, invert_pred, live_out_blocks, swap_pred};
use crate::analysis::{CfgInfo, LoopInfo};
use crate::passes::util::{const_int_of, for_each_inst_value_use};
use rustc_hash::FxHashSet;
use wz_ir::{BlockId, Function, ICmpPred, Inst, InstFlags, Opcode, TypeId, ValueFlags, ValueId};
const MAX_HEADER_INSTS: usize = 256;
const MAX_COORD_DEPTH: usize = 16;
const MAX_ELEM_COUNT: u64 = (i64::MAX as u64) >> 3;

#[derive(Copy, Clone)]
struct LoopCtx {
    header: BlockId,
    iv: ValueId,
    total: u64,
}

#[derive(Copy, Clone, Eq, PartialEq)]
struct GridDims {
    width: u64,
    height: u64,
}

#[derive(Copy, Clone)]
struct GridCoords {
    dims: GridDims,
    row_res: u64,
    col_res: u64,
}

#[derive(Copy, Clone)]
struct GridAccess {
    base: ValueId,
    coords: GridCoords,
}

// Decode one equality test and normalize inversions to (value, key, equal, other).
fn equality(f: &Function, bb: BlockId) -> Option<(ValueId, u64, BlockId, BlockId)> {
    let term = f.insts[f.blocks[bb.index()].last_inst.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let &[v, y, n] = f.inst_raw_operands(&term) else {
        return None;
    };
    let cmp = def(f, ValueId::new(v))?;
    if cmp.op != Opcode::ICmp || cmp.flags != InstFlags::NONE {
        return None;
    }
    let &[l, r] = f.inst_raw_operands(&cmp) else {
        return None;
    };
    let (value, key) = [(l, r), (r, l)].into_iter().find_map(|(v, k)| {
        let (a, 64) = const_int_of(f, ValueId::new(k))? else {
            return None;
        };
        Some((ValueId::new(v), a as u64))
    })?;
    let (t, e) = match ICmpPred::from_u16(cmp.aux)? {
        ICmpPred::Eq => (y, n),
        ICmpPred::Ne => (n, y),
        _ => return None,
    };
    Some((value, key, BlockId::new(t), BlockId::new(e)))
}

// Trace each arm through jump blocks to the exact incoming edge of the
// stored phi. Tests must be sum==a, sum==b, then center==c, in that order.
fn threshold(
    f: &Function,
    lp: &LoopInfo,
    latch: BlockId,
    stored: ValueId,
    center: Inst,
) -> Option<(ValueId, [u64; 5])> {
    let phi = def(f, stored)?;
    if phi.op != Opcode::Phi || !is_defined_in(f, latch, stored) {
        return None;
    }
    let output = |mut bb: BlockId| -> Option<u64> {
        for _ in 0..lp.blocks.len() {
            if bb == latch || bb == lp.header || !lp.blocks.contains(&bb) {
                return None;
            }
            let term = f.insts[f.blocks[bb.index()].last_inst.index()];
            if term.op != Opcode::Jump {
                return None;
            }
            let &[raw] = f.inst_raw_operands(&term) else {
                return None;
            };
            if BlockId::new(raw) == latch {
                let (v, 64) = const_int_of(f, incoming(f, phi, bb)?)? else {
                    return None;
                };
                return Some(v as u64);
            }
            bb = BlockId::new(raw);
        }
        None
    };
    let (sum, a, hit, other) = equality(f, lp.header)?;
    let (again, b, test, miss) = equality(f, other)?;
    let (cell, c, yes, no) = equality(f, test)?;
    if [other, test]
        .iter()
        .any(|&bb| !lp.blocks.contains(&bb) || bb == lp.header || bb == latch)
        || other == test
        || sum != again
        || cell != center.result
        || !is_defined_in(f, test, cell)
    {
        return None;
    }
    let (t, e) = (output(hit)?, output(miss)?);
    if output(yes)? != t || output(no)? != e || t == e {
        return None;
    }
    Some((sum, [a, b, c, t, e]))
}

fn analyze(
    f: &Function,
    cfg: &CfgInfo,
    lp: &LoopInfo,
    escaping: &mut Option<Vec<bool>>,
) -> Option<emit::Plan> {
    let header = lp.header;
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    let &[exit] = lp.exit_blocks.as_slice() else {
        return None;
    };
    let pre = lp.preheader?;
    let conditional = latch != header;
    if lp.blocks.len() > 16
        || !lp.children.is_empty()
        || lp.exiting_blocks.as_slice() != [latch]
        || (!conditional && lp.blocks.len() != 1)
        || f.blocks[pre.index()].region.is_valid()
        || f.blocks[exit.index()].region.is_valid()
        || cfg.preds(header).len() != 2
        || !cfg.preds(header).contains(&pre)
        || !cfg.preds(header).contains(&latch)
        || cfg.succs(pre) != [header]
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Opcode::Jump
    {
        return None;
    }
    let first = f.blocks[exit.index()].first_inst;
    if !first.is_valid()
        || matches!(
            f.insts[first.index()].op,
            Opcode::Phi
                | Opcode::LandingPad
                | Opcode::CatchPad
                | Opcode::CleanupPad
                | Opcode::CatchSwitch
        )
    {
        return None;
    }
    let mut iv_phi = None;
    let mut store = None;
    let mut center = None;
    let mut loads = 0;
    let mut div = None;
    let mut count = 0;
    for &bb in &lp.blocks {
        if f.blocks[bb.index()].region.is_valid() {
            return None;
        }
        for id in f.block_insts(bb) {
            count += 1;
            let i = f.insts[id.index()];
            if count > MAX_HEADER_INSTS || i.flags != InstFlags::NONE {
                return None;
            }
            match i.op {
                Opcode::Phi if bb == header && iv_phi.is_none() => iv_phi = Some(i),
                Opcode::Phi if conditional && bb == latch => {}
                Opcode::Store if bb == latch && store.is_none() => store = Some(i),
                Opcode::Load if bb == header => loads += 1,
                Opcode::Load if conditional && center.is_none() => center = Some(i),
                Opcode::SDiv if !conditional && div.is_none() => div = Some(i.result),
                Opcode::Branch
                | Opcode::Jump
                | Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::And
                | Opcode::Or
                | Opcode::Xor
                | Opcode::Shl
                | Opcode::LShr
                | Opcode::AShr
                | Opcode::PtrOffset
                | Opcode::ICmp => {}
                _ => return None,
            }
        }
    }
    let phi = iv_phi?;
    let iv = phi.result;
    let next = incoming(f, phi, latch)?;
    if f.value_type(iv) != Some(TypeId::I64)
        || f.inst_raw_operands(&phi).len() != 4
        || loads < 2
        || const_int_of(f, incoming(f, phi, pre)?) != Some((0, 64))
        || !match_iv_step(f, header, iv, next)
    {
        return None;
    }
    let term = f.insts[f.blocks[latch.index()].last_inst.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let &[cond, y, n] = f.inst_raw_operands(&term) else {
        return None;
    };
    if !((y == header.raw() && n == exit.raw()) || (n == header.raw() && y == exit.raw())) {
        return None;
    }
    let total = match_trip_count(f, latch, iv, next, ValueId::new(cond), y == header.raw())?;
    let ctx = LoopCtx { header, iv, total };
    let &[ptr, val, align] = f.inst_raw_operands(&store?) else {
        return None;
    };
    let val = ValueId::new(val);
    if align < 8 || f.value_type(val) != Some(TypeId::I64) {
        return None;
    }
    let (root, op) = if conditional {
        let (root, constants) = threshold(f, lp, latch, val, center?)?;
        (root, emit::Output::Threshold(constants))
    } else if let Some(d) = div {
        if d != val {
            return None;
        }
        let &[sum, by] = f.inst_raw_operands(&def(f, d)?) else {
            return None;
        };
        let (k, 64) = const_int_of(f, ValueId::new(by))? else {
            return None;
        };
        if k as i64 <= 0 {
            return None;
        }
        (ValueId::new(sum), emit::Output::Scale(k as i64))
    } else {
        (val, emit::Output::Scale(1))
    };
    let taps = flatten_sum_tree(f, header, root)?;
    if loads != taps.len() {
        return None;
    }
    let mut source = None;
    let mut dims = None;
    let mut cells = FxHashSet::default();
    for tap in taps {
        let &[p, align] = f.inst_raw_operands(&def(f, tap)?) else {
            return None;
        };
        let a = decode_wrapped_grid_ptr(f, ctx, ValueId::new(p))?;
        let c = a.coords;
        if align < 8
            || *source.get_or_insert(a.base) != a.base
            || *dims.get_or_insert(c.dims) != c.dims
            || !cells.insert((c.row_res, c.col_res))
        {
            return None;
        }
    }
    let src = source?;
    let dims = dims?;
    let width = dims.width;
    let dst = decode_dest_ptr(
        f,
        LoopCtx {
            header: latch,
            ..ctx
        },
        dims,
        ValueId::new(ptr),
    )?;
    if src == dst
        || width != dims.height
        || lp
            .blocks
            .iter()
            .any(|&b| is_defined_in(f, b, src) || is_defined_in(f, b, dst))
    {
        return None;
    }
    if let Some(i) = center {
        let &[p, align] = f.inst_raw_operands(&i) else {
            return None;
        };
        let bb = f.inst_links[f.value_meta(i.result)?.def as usize].block;
        if align < 8
            || decode_dest_ptr(f, LoopCtx { header: bb, ..ctx }, dims, ValueId::new(p))? != src
            || !cells.insert((0, 0))
        {
            return None;
        }
    }
    let mut rows = FxHashSet::default();
    for &(r, c) in &cells {
        if c > 1 && c != width - 1 {
            return None;
        }
        rows.insert(r);
    }
    if rows.len() > 5 || rows.len() * 3 != cells.len() {
        return None;
    }
    let dy = normalize_contiguous_offsets(&rows, width)?;
    if conditional {
        // Only pay for the cross-block check after the full stencil matched.
        for (inst, link) in f.insts.iter().zip(&f.inst_links) {
            if !link.block.is_valid() || lp.blocks.contains(&link.block) {
                continue;
            }
            let mut live = false;
            for_each_inst_value_use(f, inst, |v| {
                live |= lp.blocks.iter().any(|&bb| is_defined_in(f, bb, v))
            });
            if live {
                return None;
            }
        }
    } else if escaping.get_or_insert_with(|| live_out_blocks(f))[header.index()] {
        return None;
    }
    Some(emit::Plan {
        pre,
        header,
        exit,
        src,
        dst,
        width,
        dy,
        op,
    })
}

pub(super) fn transform(
    f: &mut Function,
    graph: &CfgInfo,
    lp: &LoopInfo,
    escaping: &mut Option<Vec<bool>>,
) -> bool {
    let Some(p) = analyze(f, graph, lp, escaping) else {
        return false;
    };
    emit::emit(f, &p)
}
fn is_defined_in(f: &Function, bb: BlockId, v: ValueId) -> bool {
    f.value_meta(v).is_some_and(|m| {
        !m.flags.contains(ValueFlags::IS_PARAM)
            && f.inst_links
                .get(m.def as usize)
                .is_some_and(|l| l.block == bb)
    })
}

fn is_outside(f: &Function, header: BlockId, v: ValueId) -> bool {
    f.value_meta(v).is_some_and(|m| {
        m.flags.contains(ValueFlags::IS_PARAM)
            || f.inst_links
                .get(m.def as usize)
                .is_some_and(|l| l.block.is_valid() && l.block != header)
    })
}

fn match_iv_step(f: &Function, header: BlockId, iv: ValueId, next: ValueId) -> bool {
    if !is_defined_in(f, header, next) || f.value_type(next) != Some(TypeId::I64) {
        return false;
    }
    let Some(inst) = def(f, next) else {
        return false;
    };
    if inst.op != Opcode::Add || inst.flags != InstFlags::NONE {
        return false;
    }
    let &[a_raw, b_raw] = f.inst_raw_operands(&inst) else {
        return false;
    };
    let (a, b) = (ValueId::new(a_raw), ValueId::new(b_raw));
    (a == iv && const_int_of(f, b) == Some((1, 64)))
        || (b == iv && const_int_of(f, a) == Some((1, 64)))
}

fn match_trip_count(
    f: &Function,
    header: BlockId,
    iv: ValueId,
    next: ValueId,
    cond: ValueId,
    continue_on_true: bool,
) -> Option<u64> {
    if !is_defined_in(f, header, cond) {
        return None;
    }
    let cmp = def(f, cond)?;
    if cmp.op != Opcode::ICmp || cmp.flags != InstFlags::NONE {
        return None;
    }
    let &[a_raw, b_raw] = f.inst_raw_operands(&cmp) else {
        return None;
    };
    let (a, b) = (ValueId::new(a_raw), ValueId::new(b_raw));
    let mut pred = ICmpPred::from_u16(cmp.aux)?;
    let (uses_next, limit_bits) = if (a == next || a == iv)
        && let Some((bits, 64)) = const_int_of(f, b)
    {
        (a == next, bits)
    } else if (b == next || b == iv)
        && let Some((bits, 64)) = const_int_of(f, a)
    {
        pred = swap_pred(pred);
        (b == next, bits)
    } else {
        return None;
    };
    if !continue_on_true {
        pred = invert_pred(pred);
    }
    let limit = limit_bits as i64;
    if limit <= 0 {
        return None;
    }
    let limit_u64 = limit as u64;
    let total = match (uses_next, pred) {
        (true, ICmpPred::Slt | ICmpPred::Ult | ICmpPred::Ne) => limit_u64,
        (true, ICmpPred::Sle | ICmpPred::Ule)
        | (false, ICmpPred::Slt | ICmpPred::Ult | ICmpPred::Ne) => limit_u64.checked_add(1)?,
        (false, ICmpPred::Sle | ICmpPred::Ule) => limit_u64.checked_add(2)?,
        _ => return None,
    };
    if (4..=MAX_ELEM_COUNT).contains(&total) && total.is_power_of_two() {
        Some(total)
    } else {
        None
    }
}

fn flatten_sum_tree(f: &Function, header: BlockId, root: ValueId) -> Option<Vec<ValueId>> {
    let mut worklist = vec![root];
    let mut seen_adds = FxHashSet::default();
    let mut seen_loads = FxHashSet::default();
    let mut loads = Vec::new();
    while let Some(v) = worklist.pop() {
        if !is_defined_in(f, header, v) || f.value_type(v) != Some(TypeId::I64) {
            return None;
        }
        let inst = def(f, v)?;
        if inst.flags != InstFlags::NONE {
            return None;
        }
        match inst.op {
            Opcode::Add => {
                if !seen_adds.insert(v) {
                    return None;
                }
                let &[lhs, rhs] = f.inst_raw_operands(&inst) else {
                    return None;
                };
                worklist.push(ValueId::new(rhs));
                worklist.push(ValueId::new(lhs));
            }
            Opcode::Load => {
                if !seen_loads.insert(v) {
                    return None;
                }
                loads.push(v);
            }
            _ => return None,
        }
    }
    Some(loads)
}

fn match_byte_scaled(f: &Function, header: BlockId, v: ValueId) -> Option<ValueId> {
    if !is_defined_in(f, header, v) || f.value_type(v) != Some(TypeId::I64) {
        return None;
    }
    let inst = def(f, v)?;
    if inst.flags != InstFlags::NONE {
        return None;
    }
    let &[a_raw, b_raw] = f.inst_raw_operands(&inst) else {
        return None;
    };
    let (a, b) = (ValueId::new(a_raw), ValueId::new(b_raw));
    match inst.op {
        Opcode::Shl => (const_int_of(f, b) == Some((3, 64))).then_some(a),
        Opcode::Mul => {
            if const_int_of(f, b) == Some((8, 64)) {
                Some(a)
            } else if const_int_of(f, a) == Some((8, 64)) {
                Some(b)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn match_pow2_shift(f: &Function, header: BlockId, v: ValueId) -> Option<(ValueId, u32)> {
    if !is_defined_in(f, header, v) || f.value_type(v) != Some(TypeId::I64) {
        return None;
    }
    let inst = def(f, v)?;
    if inst.flags != InstFlags::NONE {
        return None;
    }
    let &[a_raw, b_raw] = f.inst_raw_operands(&inst) else {
        return None;
    };
    let (a, b) = (ValueId::new(a_raw), ValueId::new(b_raw));
    match inst.op {
        Opcode::Shl => {
            let (s, 64) = const_int_of(f, b)? else {
                return None;
            };
            (1..=61).contains(&s).then_some((a, s as u32))
        }
        Opcode::Mul => {
            let (base, factor) = if let Some((k, 64)) = const_int_of(f, b) {
                (a, k)
            } else if let Some((k, 64)) = const_int_of(f, a) {
                (b, k)
            } else {
                return None;
            };
            let k = u64::try_from(factor).ok()?;
            if k >= 2 && k.is_power_of_two() && k.trailing_zeros() <= 61 {
                Some((base, k.trailing_zeros()))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn match_disjoint_combine(f: &Function, header: BlockId, v: ValueId) -> Option<(ValueId, ValueId)> {
    if !is_defined_in(f, header, v) || f.value_type(v) != Some(TypeId::I64) {
        return None;
    }
    let inst = def(f, v)?;
    if inst.flags != InstFlags::NONE || !matches!(inst.op, Opcode::Or | Opcode::Add | Opcode::Xor) {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(&inst) else {
        return None;
    };
    Some((ValueId::new(a), ValueId::new(b)))
}

fn peel_exact_mask(f: &Function, header: BlockId, v: ValueId, mask: u64) -> Option<ValueId> {
    if !is_defined_in(f, header, v) || f.value_type(v) != Some(TypeId::I64) {
        return None;
    }
    let inst = def(f, v)?;
    if inst.op != Opcode::And || inst.flags != InstFlags::NONE {
        return None;
    }
    let &[a_raw, b_raw] = f.inst_raw_operands(&inst) else {
        return None;
    };
    let (a, b) = (ValueId::new(a_raw), ValueId::new(b_raw));
    if const_int_of(f, b) == Some((u128::from(mask), 64)) {
        Some(a)
    } else if const_int_of(f, a) == Some((u128::from(mask), 64)) {
        Some(b)
    } else {
        None
    }
}

fn is_row_base(f: &Function, header: BlockId, iv: ValueId, log2_width: u32, v: ValueId) -> bool {
    if !is_defined_in(f, header, v) || f.value_type(v) != Some(TypeId::I64) {
        return false;
    }
    let Some(inst) = def(f, v) else {
        return false;
    };
    if inst.flags != InstFlags::NONE || !matches!(inst.op, Opcode::LShr | Opcode::AShr) {
        return false;
    }
    let &[lhs, shift] = f.inst_raw_operands(&inst) else {
        return false;
    };
    ValueId::new(lhs) == iv
        && const_int_of(f, ValueId::new(shift)) == Some((u128::from(log2_width), 64))
}

fn extract_linear_mod(
    f: &Function,
    header: BlockId,
    mask: u64,
    is_base: &impl Fn(ValueId) -> bool,
    mut v: ValueId,
) -> Option<u64> {
    let mut offset = 0u64;
    for _ in 0..MAX_COORD_DEPTH {
        if is_base(v) {
            return Some(offset & mask);
        }
        if !is_defined_in(f, header, v) || f.value_type(v) != Some(TypeId::I64) {
            return None;
        }
        let inst = def(f, v)?;
        if inst.flags != InstFlags::NONE {
            return None;
        }
        let &[a_raw, b_raw] = f.inst_raw_operands(&inst) else {
            return None;
        };
        let (a, b) = (ValueId::new(a_raw), ValueId::new(b_raw));
        match inst.op {
            Opcode::And => {
                if let Some((m, 64)) = const_int_of(f, b)
                    && (m as u64 & mask) == mask
                {
                    v = a;
                } else if let Some((m, 64)) = const_int_of(f, a)
                    && (m as u64 & mask) == mask
                {
                    v = b;
                } else {
                    return None;
                }
            }
            Opcode::Add => {
                if let Some((c, 64)) = const_int_of(f, b) {
                    offset = offset.wrapping_add(c as u64);
                    v = a;
                } else if let Some((c, 64)) = const_int_of(f, a) {
                    offset = offset.wrapping_add(c as u64);
                    v = b;
                } else {
                    return None;
                }
            }
            Opcode::Sub => {
                let (c, 64) = const_int_of(f, b)? else {
                    return None;
                };
                offset = offset.wrapping_sub(c as u64);
                v = a;
            }
            _ => return None,
        }
    }
    None
}

fn match_wrapped_col(f: &Function, ctx: LoopCtx, width: u64, v: ValueId) -> Option<u64> {
    let mask = width - 1;
    let inner = peel_exact_mask(f, ctx.header, v, mask)?;
    extract_linear_mod(f, ctx.header, mask, &|u| u == ctx.iv, inner)
}

fn match_wrapped_row(
    f: &Function,
    ctx: LoopCtx,
    height: u64,
    log2_width: u32,
    v: ValueId,
) -> Option<u64> {
    if is_row_base(f, ctx.header, ctx.iv, log2_width, v) {
        return Some(0);
    }
    let mask = height - 1;
    let inner = peel_exact_mask(f, ctx.header, v, mask)?;
    extract_linear_mod(
        f,
        ctx.header,
        mask,
        &|u| is_row_base(f, ctx.header, ctx.iv, log2_width, u),
        inner,
    )
}

fn try_row_col(
    f: &Function,
    ctx: LoopCtx,
    col_cand: ValueId,
    row_cand: ValueId,
    pre_scaled: bool,
) -> Option<GridCoords> {
    let (row_val, log2_width, col_val) = if pre_scaled {
        let (row_val, row_byte_shift) = match_pow2_shift(f, ctx.header, row_cand)?;
        if !(4..=61).contains(&row_byte_shift) {
            return None;
        }
        let col_val = match_byte_scaled(f, ctx.header, col_cand)?;
        (row_val, row_byte_shift - 3, col_val)
    } else {
        let (row_val, log2_width) = match_pow2_shift(f, ctx.header, row_cand)?;
        if !(1..=58).contains(&log2_width) {
            return None;
        }
        (row_val, log2_width, col_cand)
    };
    let width = 1u64 << log2_width;
    if !ctx.total.is_multiple_of(width) {
        return None;
    }
    let height = ctx.total / width;
    if height < 2 || !height.is_power_of_two() {
        return None;
    }
    let row_res = match_wrapped_row(f, ctx, height, log2_width, row_val)?;
    let col_res = match_wrapped_col(f, ctx, width, col_val)?;
    Some(GridCoords {
        dims: GridDims { width, height },
        row_res,
        col_res,
    })
}

fn decode_row_col_pair(
    f: &Function,
    ctx: LoopCtx,
    a: ValueId,
    b: ValueId,
    pre_scaled: bool,
) -> Option<GridCoords> {
    try_row_col(f, ctx, a, b, pre_scaled).or_else(|| try_row_col(f, ctx, b, a, pre_scaled))
}

fn decode_wrapped_grid_ptr(f: &Function, ctx: LoopCtx, ptr: ValueId) -> Option<GridAccess> {
    if !is_defined_in(f, ctx.header, ptr) || f.value_type(ptr) != Some(TypeId::PTR) {
        return None;
    }
    let ptr_inst = def(f, ptr)?;
    if ptr_inst.op != Opcode::PtrOffset || ptr_inst.flags != InstFlags::NONE {
        return None;
    }
    let &[base_raw, off_raw] = f.inst_raw_operands(&ptr_inst) else {
        return None;
    };
    let (base, off) = (ValueId::new(base_raw), ValueId::new(off_raw));
    if is_outside(f, ctx.header, base) {
        if f.value_type(base) != Some(TypeId::PTR) {
            return None;
        }
        if let Some(elem_idx) = match_byte_scaled(f, ctx.header, off)
            && let Some((a, b)) = match_disjoint_combine(f, ctx.header, elem_idx)
            && let Some(coords) = decode_row_col_pair(f, ctx, a, b, false)
        {
            return Some(GridAccess { base, coords });
        }
        if let Some((a, b)) = match_disjoint_combine(f, ctx.header, off)
            && let Some(coords) = decode_row_col_pair(f, ctx, a, b, true)
        {
            return Some(GridAccess { base, coords });
        }
        return None;
    }
    if !is_defined_in(f, ctx.header, base) || f.value_type(base) != Some(TypeId::PTR) {
        return None;
    }
    let inner_inst = def(f, base)?;
    if inner_inst.op != Opcode::PtrOffset || inner_inst.flags != InstFlags::NONE {
        return None;
    }
    let &[root_raw, off1_raw] = f.inst_raw_operands(&inner_inst) else {
        return None;
    };
    let (root, off1) = (ValueId::new(root_raw), ValueId::new(off1_raw));
    if !is_outside(f, ctx.header, root) || f.value_type(root) != Some(TypeId::PTR) {
        return None;
    }
    let coords = decode_row_col_pair(f, ctx, off1, off, true)?;
    Some(GridAccess { base: root, coords })
}

fn decode_dest_ptr(f: &Function, ctx: LoopCtx, dims: GridDims, ptr: ValueId) -> Option<ValueId> {
    if !is_defined_in(f, ctx.header, ptr) || f.value_type(ptr) != Some(TypeId::PTR) {
        return None;
    }
    let ptr_inst = def(f, ptr)?;
    if ptr_inst.op != Opcode::PtrOffset || ptr_inst.flags != InstFlags::NONE {
        return None;
    }
    let &[base_raw, off_raw] = f.inst_raw_operands(&ptr_inst) else {
        return None;
    };
    let (base, off) = (ValueId::new(base_raw), ValueId::new(off_raw));
    if is_outside(f, ctx.header, base)
        && f.value_type(base) == Some(TypeId::PTR)
        && match_byte_scaled(f, ctx.header, off) == Some(ctx.iv)
    {
        return Some(base);
    }
    let access = decode_wrapped_grid_ptr(f, ctx, ptr)?;
    if access.coords.dims == dims && access.coords.row_res == 0 && access.coords.col_res == 0 {
        Some(access.base)
    } else {
        None
    }
}

fn normalize_contiguous_offsets(residues: &FxHashSet<u64>, period: u64) -> Option<Vec<i64>> {
    let len = residues.len() as u64;
    if residues.is_empty() || len > period {
        return None;
    }
    let mask = period - 1;
    let start = if len == period {
        0u64
    } else {
        let mut found = None;
        for &r in residues {
            let prev = r.wrapping_sub(1) & mask;
            if !residues.contains(&prev) {
                if found.is_some() {
                    return None;
                }
                found = Some(r);
            }
        }
        let start = found?;
        for step in 0..len {
            if !residues.contains(&(start.wrapping_add(step) & mask)) {
                return None;
            }
        }
        start
    };
    let signed_start = if len < period && (start > period / 2 || start + len > period) {
        (start as i64) - (period as i64)
    } else {
        start as i64
    };
    Some((0..len).map(|step| signed_start + step as i64).collect())
}
