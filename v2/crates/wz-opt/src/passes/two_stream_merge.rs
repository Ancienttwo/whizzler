//! Predicated two-stream merge of ordered index ranges.
//!
//! Recognizes an innermost counted merge loop that advances one of two bounded
//! input streams (`i < i_end`, `j < j_end`) into an output slice (`k < k_end`)
//! according to an integer comparison of the two current elements. When a single
//! preheader guard proves all three ranges are nonempty, non-wrapping, and within
//! their checked slice lengths—and their total input count equals the output
//! count—dispatches to a branchless `Select`-based dual-stream loop followed by
//! a single unchecked scalar tail loop. Any failed guard falls back to the
//! untouched original loop, preserving exact bounds-check panics and edge cases.

use super::*;
use crate::analysis::DomTree;
use wz_ir::FunctionBuilder;

const I: TypeId = TypeId::I64;
const MAX_MERGE_BLOCKS: usize = 28;
const MAX_ARM_STEPS: usize = 8;

struct Ctx<'a> {
    f: &'a Function,
    cfg: &'a CfgInfo,
    dom: &'a DomTree,
    hdr: BlockId,
    latch: BlockId,
    loop_set: &'a FxHashSet<BlockId>,
}

impl Ctx<'_> {
    fn is_invariant(&self, v: ValueId) -> bool {
        let Some(m) = self.f.value_meta(v) else {
            return false;
        };
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return true;
        }
        self.f.inst_links.get(m.def as usize).is_some_and(|l| {
            l.block.is_valid()
                && !self.loop_set.contains(&l.block)
                && self.dom.dominates(l.block, self.hdr)
        })
    }
}

struct StreamSpec {
    base: ValueId,
    len: ValueId,
    start: ValueId,
    end: ValueId,
    align: u32,
}

struct Plan {
    ph: BlockId,
    hdr: BlockId,
    exit_bb: BlockId,
    k_start: ValueId,
    k_end: ValueId,
    left: StreamSpec,
    right: StreamSpec,
    dst_base: ValueId,
    dst_len: ValueId,
    dst_align: u32,
    elem_ty: TypeId,
    shift: u32,
    take_left_pred: ICmpPred,
    exit_phis: Vec<(InstId, ValueId)>,
}

struct ArmQuery {
    entry: BlockId,
    expected_done: BlockId,
    idx: ValueId,
    expected_inc: ValueId,
    k: ValueId,
}

#[derive(Clone, Copy)]
struct LoadedElem {
    val: ValueId,
    base: ValueId,
    ty: TypeId,
    shift: u32,
    align: u32,
}

struct ParsedArm {
    src_base: ValueId,
    src_len: ValueId,
    load_align: u32,
    dst_base: ValueId,
    dst_len: ValueId,
    store_align: u32,
    elem_ty: TypeId,
    shift: u32,
}

struct ParsedCompare {
    left_base: ValueId,
    left_len: ValueId,
    left_align: u32,
    right_base: ValueId,
    right_len: ValueId,
    right_align: u32,
    elem_ty: TypeId,
    shift: u32,
    take_left_pred: ICmpPred,
}

fn pure_int_flags(flags: InstFlags) -> bool {
    (flags.raw() & !(InstFlags::NSW.raw() | InstFlags::NUW.raw())) == 0
}

fn scalar_int_shift(ty: TypeId) -> Option<u32> {
    match ty {
        TypeId::I8 => Some(0),
        TypeId::I16 => Some(1),
        TypeId::I32 => Some(2),
        TypeId::I64 => Some(3),
        _ => None,
    }
}

fn swap_icmp(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Eq,
        ICmpPred::Ne => ICmpPred::Ne,
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
    }
}

fn phi_pair(
    f: &Function,
    inst: &Inst,
    pred_a: BlockId,
    pred_b: BlockId,
) -> Option<(ValueId, ValueId)> {
    if inst.op != Opcode::Phi || inst.flags != InstFlags::NONE || inst.ops_len != 4 {
        return None;
    }
    let mut a = None;
    let mut b = None;
    for (p, v) in f.phi_incomings(inst) {
        if p == pred_a && a.is_none() {
            a = Some(v);
        } else if p == pred_b && b.is_none() {
            b = Some(v);
        } else {
            return None;
        }
    }
    Some((a?, b?))
}

fn is_i64_step_one(f: &Function, v: ValueId, base: ValueId) -> bool {
    let Some(m) = f.value_meta(v) else {
        return false;
    };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = f.insts[m.def as usize];
    if inst.op != Opcode::Add || !pure_int_flags(inst.flags) {
        return false;
    }
    let &[a, b] = f.inst_raw_operands(&inst) else {
        return false;
    };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    (a == base && const_int_of(f, b) == Some((1, 64)))
        || (b == base && const_int_of(f, a) == Some((1, 64)))
}

fn match_lt_cmp(f: &Function, cmp: &Inst, cont_on_true: bool) -> Option<(ValueId, ValueId)> {
    if cmp.op != Opcode::ICmp || cmp.flags != InstFlags::NONE {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(cmp) else {
        return None;
    };
    let mut pred = ICmpPred::from_u16(cmp.aux)?;
    if !cont_on_true {
        pred = invert_icmp(pred);
    }
    match pred {
        ICmpPred::Slt | ICmpPred::Ult => Some((ValueId::new(a), ValueId::new(b))),
        ICmpPred::Sgt | ICmpPred::Ugt => Some((ValueId::new(b), ValueId::new(a))),
        _ => None,
    }
}

fn match_stream_not_done(
    f: &Function,
    cmp: &Inst,
    not_done_on_true: bool,
    idx: ValueId,
) -> Option<ValueId> {
    if cmp.op != Opcode::ICmp || cmp.flags != InstFlags::NONE {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(cmp) else {
        return None;
    };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    let mut pred = ICmpPred::from_u16(cmp.aux)?;
    if !not_done_on_true {
        pred = invert_icmp(pred);
    }
    match pred {
        ICmpPred::Slt | ICmpPred::Ult | ICmpPred::Ne if a == idx => Some(b),
        ICmpPred::Sgt | ICmpPred::Ugt | ICmpPred::Ne if b == idx => Some(a),
        _ => None,
    }
}

fn match_bounds_check(f: &Function, cmp: &Inst, hot_on_true: bool) -> Option<(ValueId, ValueId)> {
    if cmp.op != Opcode::ICmp || cmp.flags != InstFlags::NONE {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(cmp) else {
        return None;
    };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    let mut pred = ICmpPred::from_u16(cmp.aux)?;
    if !hot_on_true {
        pred = invert_icmp(pred);
    }
    match pred {
        ICmpPred::Ult => Some((a, b)),
        ICmpPred::Ugt => Some((b, a)),
        _ => None,
    }
}

fn match_scale_inst(
    f: &Function,
    inst: &Inst,
    allow_a: ValueId,
    allow_b: ValueId,
) -> Option<(ValueId, u32)> {
    if !pure_int_flags(inst.flags) {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(inst) else {
        return None;
    };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    match inst.op {
        Opcode::Shl if a == allow_a || a == allow_b => {
            let (sh, 64) = const_int_of(f, b)? else {
                return None;
            };
            (sh <= 3).then_some((a, sh as u32))
        }
        Opcode::Mul => {
            let (idx, c) = if a == allow_a || a == allow_b {
                (a, const_int_of(f, b)?)
            } else if b == allow_a || b == allow_b {
                (b, const_int_of(f, a)?)
            } else {
                return None;
            };
            if c.1 == 64 && matches!(c.0, 1 | 2 | 4 | 8) {
                Some((idx, c.0.trailing_zeros()))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn skip_empty_jumps(
    f: &Function,
    mut bb: BlockId,
    loop_set: &FxHashSet<BlockId>,
    visited: &mut FxHashSet<BlockId>,
) -> Option<BlockId> {
    for _ in 0..3 {
        if !loop_set.contains(&bb) {
            return None;
        }
        let mut iter = f.block_insts(bb);
        let first = iter.next()?;
        if iter.next().is_some() {
            return Some(bb);
        }
        let inst = f.insts[first.index()];
        if inst.op != Opcode::Jump || inst.flags != InstFlags::NONE {
            return Some(bb);
        }
        let &[next] = f.inst_raw_operands(&inst) else {
            return None;
        };
        let next = BlockId::new(next);
        if next == bb {
            return None;
        }
        visited.insert(bb);
        bb = next;
    }
    if !loop_set.contains(&bb) {
        return None;
    }
    let mut iter = f.block_insts(bb);
    let first = iter.next()?;
    if iter.next().is_none() && f.insts[first.index()].op == Opcode::Jump {
        return None;
    }
    Some(bb)
}

fn parse_copy_arm(
    ctx: &Ctx<'_>,
    q: &ArmQuery,
    visited: &mut FxHashSet<BlockId>,
) -> Option<ParsedArm> {
    let mut cur = q.entry;
    let mut prev = BlockId::INVALID;
    let mut scaled: FxHashMap<ValueId, (ValueId, u32)> = FxHashMap::default();
    let mut ptrs: FxHashMap<ValueId, (ValueId, ValueId, u32)> = FxHashMap::default();
    let mut src_len: Option<ValueId> = None;
    let mut dst_len: Option<ValueId> = None;
    let mut loaded: Option<LoadedElem> = None;
    let mut stored: Option<(ValueId, u32)> = None;
    let mut saw_inc = false;

    for _ in 0..MAX_ARM_STEPS {
        if !ctx.loop_set.contains(&cur) || !visited.insert(cur) {
            return None;
        }
        if cur != q.entry && ctx.cfg.preds(cur) != [prev] {
            return None;
        }
        let term_id = ctx.f.blocks[cur.index()].last_inst;
        if !term_id.is_valid() {
            return None;
        }
        let term = ctx.f.insts[term_id.index()];
        let br_cond = if term.op == Opcode::Branch {
            ctx.f
                .inst_raw_operands(&term)
                .first()
                .copied()
                .map(ValueId::new)
        } else {
            None
        };
        let mut block_cmp: Option<Inst> = None;
        for iid in ctx.f.block_insts(cur) {
            if iid == term_id {
                break;
            }
            let inst = ctx.f.insts[iid.index()];
            match inst.op {
                Opcode::Shl | Opcode::Mul => {
                    let (x, sh) = match_scale_inst(ctx.f, &inst, q.idx, q.k)?;
                    scaled.insert(inst.result, (x, sh));
                }
                Opcode::PtrOffset if inst.flags == InstFlags::NONE => {
                    let &[base, off] = ctx.f.inst_raw_operands(&inst) else {
                        return None;
                    };
                    let (base, off) = (ValueId::new(base), ValueId::new(off));
                    if !ctx.is_invariant(base) || ctx.f.value_type(base) != Some(TypeId::PTR) {
                        return None;
                    }
                    let pair = if let Some(&pair) = scaled.get(&off) {
                        pair
                    } else if off == q.idx || off == q.k {
                        (off, 0)
                    } else {
                        return None;
                    };
                    ptrs.insert(inst.result, (base, pair.0, pair.1));
                }
                Opcode::Load if inst.flags == InstFlags::NONE => {
                    if loaded.is_some() || src_len.is_none() {
                        return None;
                    }
                    let &[ptr, align] = ctx.f.inst_raw_operands(&inst) else {
                        return None;
                    };
                    if align == 0 {
                        return None;
                    }
                    let &(base, x, sh) = ptrs.get(&ValueId::new(ptr))?;
                    if x != q.idx {
                        return None;
                    }
                    let ty = ctx.f.value_type(inst.result)?;
                    if scalar_int_shift(ty) != Some(sh) {
                        return None;
                    }
                    loaded = Some(LoadedElem {
                        val: inst.result,
                        base,
                        ty,
                        shift: sh,
                        align,
                    });
                }
                Opcode::Store if inst.flags == InstFlags::NONE => {
                    if stored.is_some() || dst_len.is_none() {
                        return None;
                    }
                    let elem = loaded?;
                    let &[ptr, val, align] = ctx.f.inst_raw_operands(&inst) else {
                        return None;
                    };
                    if align == 0 || ValueId::new(val) != elem.val {
                        return None;
                    }
                    let &(base, x, sh) = ptrs.get(&ValueId::new(ptr))?;
                    if x != q.k || sh != elem.shift {
                        return None;
                    }
                    stored = Some((base, align));
                }
                Opcode::Add if pure_int_flags(inst.flags) => {
                    if saw_inc
                        || inst.result != q.expected_inc
                        || !is_i64_step_one(ctx.f, inst.result, q.idx)
                    {
                        return None;
                    }
                    saw_inc = true;
                }
                Opcode::ICmp if inst.flags == InstFlags::NONE => {
                    if br_cond != Some(inst.result) || block_cmp.is_some() {
                        return None;
                    }
                    block_cmp = Some(inst);
                }
                _ => return None,
            }
        }
        match term.op {
            Opcode::Branch if term.flags == InstFlags::NONE => {
                let &[c, t, e] = ctx.f.inst_raw_operands(&term) else {
                    return None;
                };
                let cmp = block_cmp?;
                if cmp.result.raw() != c {
                    return None;
                }
                let (t, e) = (BlockId::new(t), BlockId::new(e));
                let (hot, cold, hot_on_true) =
                    match (ctx.loop_set.contains(&t), ctx.loop_set.contains(&e)) {
                        (true, false) => (t, e, true),
                        (false, true) => (e, t, false),
                        _ => return None,
                    };
                if !is_cold_terminal_block(ctx.f, cold, ctx.loop_set) {
                    return None;
                }
                let (chk_idx, chk_len) = match_bounds_check(ctx.f, &cmp, hot_on_true)?;
                if !ctx.is_invariant(chk_len) || ctx.f.value_type(chk_len) != Some(I) {
                    return None;
                }
                if chk_idx == q.idx {
                    match src_len {
                        None => src_len = Some(chk_len),
                        Some(prev_l) if prev_l == chk_len => {}
                        _ => return None,
                    }
                } else if chk_idx == q.k {
                    match dst_len {
                        None => dst_len = Some(chk_len),
                        Some(prev_l) if prev_l == chk_len => {}
                        _ => return None,
                    }
                } else {
                    return None;
                }
                prev = cur;
                cur = hot;
            }
            Opcode::Jump if term.flags == InstFlags::NONE => {
                let &[dst] = ctx.f.inst_raw_operands(&term) else {
                    return None;
                };
                if BlockId::new(dst) != ctx.latch || cur != q.expected_done || !saw_inc {
                    return None;
                }
                let elem = loaded?;
                let (dst_base, store_align) = stored?;
                return Some(ParsedArm {
                    src_base: elem.base,
                    src_len: src_len?,
                    load_align: elem.align,
                    dst_base,
                    dst_len: dst_len?,
                    store_align,
                    elem_ty: elem.ty,
                    shift: elem.shift,
                });
            }
            _ => return None,
        }
    }
    None
}

fn parse_compare(
    ctx: &Ctx<'_>,
    start: BlockId,
    mut prev: BlockId,
    left: (ValueId, BlockId),
    right: (ValueId, BlockId),
    visited: &mut FxHashSet<BlockId>,
) -> Option<ParsedCompare> {
    let (i_val, left_entry) = left;
    let (j_val, right_entry) = right;
    let mut cur = start;
    let mut scaled: FxHashMap<ValueId, (ValueId, u32)> = FxHashMap::default();
    let mut ptrs: FxHashMap<ValueId, (ValueId, ValueId, u32)> = FxHashMap::default();
    let mut left_len: Option<ValueId> = None;
    let mut right_len: Option<ValueId> = None;
    let mut left_load: Option<LoadedElem> = None;
    let mut right_load: Option<LoadedElem> = None;

    for _ in 0..MAX_ARM_STEPS {
        if !ctx.loop_set.contains(&cur) || !visited.insert(cur) || ctx.cfg.preds(cur) != [prev] {
            return None;
        }
        let term_id = ctx.f.blocks[cur.index()].last_inst;
        if !term_id.is_valid() {
            return None;
        }
        let term = ctx.f.insts[term_id.index()];
        if term.op != Opcode::Branch || term.flags != InstFlags::NONE {
            return None;
        }
        let &[c, t, e] = ctx.f.inst_raw_operands(&term) else {
            return None;
        };
        let br_cond = ValueId::new(c);
        let mut block_cmp: Option<Inst> = None;
        for iid in ctx.f.block_insts(cur) {
            if iid == term_id {
                break;
            }
            let inst = ctx.f.insts[iid.index()];
            match inst.op {
                Opcode::Shl | Opcode::Mul => {
                    let (x, sh) = match_scale_inst(ctx.f, &inst, i_val, j_val)?;
                    scaled.insert(inst.result, (x, sh));
                }
                Opcode::PtrOffset if inst.flags == InstFlags::NONE => {
                    let &[base, off] = ctx.f.inst_raw_operands(&inst) else {
                        return None;
                    };
                    let (base, off) = (ValueId::new(base), ValueId::new(off));
                    if !ctx.is_invariant(base) || ctx.f.value_type(base) != Some(TypeId::PTR) {
                        return None;
                    }
                    let pair = if let Some(&pair) = scaled.get(&off) {
                        pair
                    } else if off == i_val || off == j_val {
                        (off, 0)
                    } else {
                        return None;
                    };
                    ptrs.insert(inst.result, (base, pair.0, pair.1));
                }
                Opcode::Load if inst.flags == InstFlags::NONE => {
                    let &[ptr, align] = ctx.f.inst_raw_operands(&inst) else {
                        return None;
                    };
                    if align == 0 {
                        return None;
                    }
                    let &(base, x, sh) = ptrs.get(&ValueId::new(ptr))?;
                    let ty = ctx.f.value_type(inst.result)?;
                    if scalar_int_shift(ty) != Some(sh) {
                        return None;
                    }
                    let elem = LoadedElem {
                        val: inst.result,
                        base,
                        ty,
                        shift: sh,
                        align,
                    };
                    if x == i_val {
                        if left_load.is_some() || left_len.is_none() {
                            return None;
                        }
                        left_load = Some(elem);
                    } else if x == j_val {
                        if right_load.is_some() || right_len.is_none() {
                            return None;
                        }
                        right_load = Some(elem);
                    } else {
                        return None;
                    }
                }
                Opcode::ICmp if inst.flags == InstFlags::NONE => {
                    if inst.result != br_cond || block_cmp.is_some() {
                        return None;
                    }
                    block_cmp = Some(inst);
                }
                _ => return None,
            }
        }
        let cmp = block_cmp?;
        let (t, e) = (BlockId::new(t), BlockId::new(e));
        match (ctx.loop_set.contains(&t), ctx.loop_set.contains(&e)) {
            (true, false) | (false, true) => {
                let (hot, cold, hot_on_true) = if ctx.loop_set.contains(&t) {
                    (t, e, true)
                } else {
                    (e, t, false)
                };
                if !is_cold_terminal_block(ctx.f, cold, ctx.loop_set) {
                    return None;
                }
                let (chk_idx, chk_len) = match_bounds_check(ctx.f, &cmp, hot_on_true)?;
                if !ctx.is_invariant(chk_len) || ctx.f.value_type(chk_len) != Some(I) {
                    return None;
                }
                if chk_idx == i_val {
                    match left_len {
                        None => left_len = Some(chk_len),
                        Some(prev_l) if prev_l == chk_len => {}
                        _ => return None,
                    }
                } else if chk_idx == j_val {
                    match right_len {
                        None => right_len = Some(chk_len),
                        Some(prev_l) if prev_l == chk_len => {}
                        _ => return None,
                    }
                } else {
                    return None;
                }
                prev = cur;
                cur = hot;
            }
            (true, true) => {
                let li = left_load?;
                let lj = right_load?;
                if li.ty != lj.ty || li.shift != lj.shift {
                    return None;
                }
                let t_dst = skip_empty_jumps(ctx.f, t, ctx.loop_set, visited)?;
                let e_dst = skip_empty_jumps(ctx.f, e, ctx.loop_set, visited)?;
                let take_left_on_true = if t_dst == left_entry && e_dst == right_entry {
                    true
                } else if t_dst == right_entry && e_dst == left_entry {
                    false
                } else {
                    return None;
                };
                let &[lhs, rhs] = ctx.f.inst_raw_operands(&cmp) else {
                    return None;
                };
                let (lhs, rhs) = (ValueId::new(lhs), ValueId::new(rhs));
                let mut pred = ICmpPred::from_u16(cmp.aux)?;
                if !take_left_on_true {
                    pred = invert_icmp(pred);
                }
                let take_left_pred = if lhs == li.val && rhs == lj.val {
                    pred
                } else if lhs == lj.val && rhs == li.val {
                    swap_icmp(pred)
                } else {
                    return None;
                };
                return Some(ParsedCompare {
                    left_base: li.base,
                    left_len: left_len?,
                    left_align: li.align,
                    right_base: lj.base,
                    right_len: right_len?,
                    right_align: lj.align,
                    elem_ty: li.ty,
                    shift: li.shift,
                    take_left_pred,
                });
            }
            (false, false) => return None,
        }
    }
    None
}

fn analyze(
    f: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    tier: crate::Tier,
) -> Option<Plan> {
    if tier != crate::Tier::Hot
        || !lp.children.is_empty()
        || !(6..=MAX_MERGE_BLOCKS).contains(&lp.blocks.len())
    {
        return None;
    }
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    let hdr = lp.header;
    if hdr == latch || hdr.index() == 0 {
        return None;
    }
    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    if lp
        .blocks
        .iter()
        .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let hdr_preds = cfg.preds(hdr);
    if hdr_preds.len() != 2 {
        return None;
    }
    let ph = if hdr_preds[0] == latch && !loop_set.contains(&hdr_preds[1]) {
        hdr_preds[1]
    } else if hdr_preds[1] == latch && !loop_set.contains(&hdr_preds[0]) {
        hdr_preds[0]
    } else {
        return None;
    };
    if f.blocks[ph.index()].region.is_valid() {
        return None;
    }
    let ph_term = f.blocks[ph.index()].last_inst;
    if !ph_term.is_valid() {
        return None;
    }
    match f.insts[ph_term.index()].op {
        Opcode::Jump => {}
        Opcode::Branch => {
            let &[_, t, e] = f.inst_raw_operands(&f.insts[ph_term.index()]) else {
                return None;
            };
            if t == e {
                return None;
            }
        }
        _ => return None,
    }
    for &bb in &lp.blocks {
        if bb != hdr && cfg.preds(bb).iter().any(|p| !loop_set.contains(p)) {
            return None;
        }
    }

    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    visited.insert(hdr);
    let hdr_insts: Vec<Inst> = f.block_insts(hdr).map(|id| f.insts[id.index()]).collect();
    let [hp0, hp1, hp2, hdr_cmp, hdr_br] = hdr_insts.as_slice() else {
        return None;
    };
    if hdr_br.op != Opcode::Branch || hdr_br.flags != InstFlags::NONE {
        return None;
    }
    let &[hc, ht, he] = f.inst_raw_operands(hdr_br) else {
        return None;
    };
    if hdr_cmp.result.raw() != hc {
        return None;
    }
    let (ht, he) = (BlockId::new(ht), BlockId::new(he));
    let (body_bb, exit_bb, cont_on_true) = match (loop_set.contains(&ht), loop_set.contains(&he)) {
        (true, false) => (ht, he, true),
        (false, true) => (he, ht, false),
        _ => return None,
    };
    if f.blocks[exit_bb.index()].region.is_valid() || body_bb == hdr || cfg.preds(body_bb) != [hdr]
    {
        return None;
    }
    let (k_val, k_end) = match_lt_cmp(f, hdr_cmp, cont_on_true)?;
    let ctx = Ctx {
        f,
        cfg,
        dom,
        hdr,
        latch,
        loop_set: &loop_set,
    };
    if !ctx.is_invariant(k_end) || f.value_type(k_end) != Some(I) {
        return None;
    }
    let mut hdr_phis = Vec::with_capacity(3);
    for hp in [hp0, hp1, hp2] {
        if f.value_type(hp.result) != Some(I) {
            return None;
        }
        let (init, back) = phi_pair(f, hp, ph, latch)?;
        if !ctx.is_invariant(init) {
            return None;
        }
        hdr_phis.push((hp.result, init, back));
    }
    let k_pos = hdr_phis.iter().position(|&(v, _, _)| v == k_val)?;
    let (_, k_start, k_back) = hdr_phis.remove(k_pos);
    let (s0_val, s0_start, s0_back) = hdr_phis[0];
    let (s1_val, s1_start, s1_back) = hdr_phis[1];

    if !visited.insert(latch) {
        return None;
    }
    let latch_preds = cfg.preds(latch);
    if latch_preds.len() != 2 || latch_preds[0] == latch_preds[1] {
        return None;
    }
    let (lp_a, lp_b) = (latch_preds[0], latch_preds[1]);
    let latch_insts: Vec<Inst> = f.block_insts(latch).map(|id| f.insts[id.index()]).collect();
    let (latch_term, latch_mid) = latch_insts.split_last()?;
    if latch_term.op != Opcode::Jump || latch_term.flags != InstFlags::NONE {
        return None;
    }
    let &[back_dst] = f.inst_raw_operands(latch_term) else {
        return None;
    };
    if BlockId::new(back_dst) != hdr {
        return None;
    }
    let mut saw_k_next = false;
    let mut s0_pair = None;
    let mut s1_pair = None;
    for inst in latch_mid {
        if inst.op == Opcode::Phi {
            let pair = phi_pair(f, inst, lp_a, lp_b)?;
            if inst.result == s0_back && s0_pair.is_none() {
                s0_pair = Some(pair);
            } else if inst.result == s1_back && s1_pair.is_none() {
                s1_pair = Some(pair);
            } else {
                return None;
            }
        } else if inst.op == Opcode::Add
            && pure_int_flags(inst.flags)
            && !saw_k_next
            && inst.result == k_back
            && is_i64_step_one(f, inst.result, k_val)
        {
            saw_k_next = true;
        } else {
            return None;
        }
    }
    let (s0_from_a, s0_from_b) = s0_pair?;
    let (s1_from_a, s1_from_b) = s1_pair?;
    let (s0_done, s0_inc, s1_done, s1_inc) = if s0_from_b == s0_val
        && s1_from_a == s1_val
        && is_i64_step_one(f, s0_from_a, s0_val)
        && is_i64_step_one(f, s1_from_b, s1_val)
    {
        (lp_a, s0_from_a, lp_b, s1_from_b)
    } else if s0_from_a == s0_val
        && s1_from_b == s1_val
        && is_i64_step_one(f, s0_from_b, s0_val)
        && is_i64_step_one(f, s1_from_a, s1_val)
    {
        (lp_b, s0_from_b, lp_a, s1_from_a)
    } else {
        return None;
    };

    if !visited.insert(body_bb) {
        return None;
    }
    let body_insts: Vec<Inst> = f
        .block_insts(body_bb)
        .map(|id| f.insts[id.index()])
        .collect();
    let (body_term, body_mid) = body_insts.split_last()?;
    if body_term.op != Opcode::Branch || body_term.flags != InstFlags::NONE {
        return None;
    }
    let &[bc, bt, be] = f.inst_raw_operands(body_term) else {
        return None;
    };
    let mut body_cmp = None;
    for inst in body_mid {
        if inst.op == Opcode::ICmp
            && inst.flags == InstFlags::NONE
            && inst.result.raw() == bc
            && body_cmp.is_none()
        {
            body_cmp = Some(*inst);
        } else if inst.op == Opcode::Add
            && pure_int_flags(inst.flags)
            && !saw_k_next
            && inst.result == k_back
            && is_i64_step_one(f, inst.result, k_val)
        {
            saw_k_next = true;
        } else {
            return None;
        }
    }
    if !saw_k_next {
        return None;
    }
    let body_cmp = body_cmp?;
    let (bt, be) = (BlockId::new(bt), BlockId::new(be));
    if bt == be || !loop_set.contains(&bt) || !loop_set.contains(&be) {
        return None;
    }
    let mut first_match = None;
    for &(not_done_on_true, next_bb, done_bb) in &[(true, bt, be), (false, be, bt)] {
        for &(is_s0, val) in &[(true, s0_val), (false, s1_val)] {
            if let Some(lim) = match_stream_not_done(f, &body_cmp, not_done_on_true, val)
                && ctx.is_invariant(lim)
                && f.value_type(lim) == Some(I)
            {
                first_match = Some((is_s0, lim, next_bb, done_bb));
                break;
            }
        }
        if first_match.is_some() {
            break;
        }
    }
    let (left_is_s0, left_end, check_second_bb, right_raw) = first_match?;
    let (left_val, left_start, left_done, left_inc, right_val, right_start, right_done, right_inc) =
        if left_is_s0 {
            (
                s0_val, s0_start, s0_done, s0_inc, s1_val, s1_start, s1_done, s1_inc,
            )
        } else {
            (
                s1_val, s1_start, s1_done, s1_inc, s0_val, s0_start, s0_done, s0_inc,
            )
        };
    if !visited.insert(check_second_bb) || cfg.preds(check_second_bb) != [body_bb] {
        return None;
    }
    let right_entry = skip_empty_jumps(f, right_raw, &loop_set, &mut visited)?;

    let sec_insts: Vec<Inst> = f
        .block_insts(check_second_bb)
        .map(|id| f.insts[id.index()])
        .collect();
    let [sec_cmp, sec_br] = sec_insts.as_slice() else {
        return None;
    };
    if sec_br.op != Opcode::Branch || sec_br.flags != InstFlags::NONE {
        return None;
    }
    let &[sc, st, se] = f.inst_raw_operands(sec_br) else {
        return None;
    };
    if sec_cmp.result.raw() != sc {
        return None;
    }
    let (st, se) = (BlockId::new(st), BlockId::new(se));
    if st == se || !loop_set.contains(&st) || !loop_set.contains(&se) {
        return None;
    }
    let (right_end, compare_start_bb, left_raw) =
        if let Some(lim) = match_stream_not_done(f, sec_cmp, true, right_val) {
            (lim, st, se)
        } else {
            (match_stream_not_done(f, sec_cmp, false, right_val)?, se, st)
        };
    if !ctx.is_invariant(right_end) || f.value_type(right_end) != Some(I) {
        return None;
    }
    let left_entry = skip_empty_jumps(f, left_raw, &loop_set, &mut visited)?;
    if left_entry == right_entry {
        return None;
    }

    let left_arm = parse_copy_arm(
        &ctx,
        &ArmQuery {
            entry: left_entry,
            expected_done: left_done,
            idx: left_val,
            expected_inc: left_inc,
            k: k_val,
        },
        &mut visited,
    )?;
    let right_arm = parse_copy_arm(
        &ctx,
        &ArmQuery {
            entry: right_entry,
            expected_done: right_done,
            idx: right_val,
            expected_inc: right_inc,
            k: k_val,
        },
        &mut visited,
    )?;
    let cmp = parse_compare(
        &ctx,
        compare_start_bb,
        check_second_bb,
        (left_val, left_entry),
        (right_val, right_entry),
        &mut visited,
    )?;
    if visited.len() != loop_set.len() {
        return None;
    }
    if left_arm.elem_ty != right_arm.elem_ty
        || left_arm.elem_ty != cmp.elem_ty
        || left_arm.shift != right_arm.shift
        || left_arm.shift != cmp.shift
        || left_arm.src_base != cmp.left_base
        || left_arm.src_len != cmp.left_len
        || right_arm.src_base != cmp.right_base
        || right_arm.src_len != cmp.right_len
        || left_arm.dst_base != right_arm.dst_base
        || left_arm.dst_len != right_arm.dst_len
    {
        return None;
    }

    let mut loop_defs: FxHashSet<ValueId> = FxHashSet::default();
    for &bb in &lp.blocks {
        for iid in f.block_insts(bb) {
            let res = f.insts[iid.index()].result;
            if res.is_valid() {
                loop_defs.insert(res);
            }
        }
    }
    let mut exit_phis = Vec::new();
    for iid in f
        .block_insts(exit_bb)
        .take_while(|&id| f.insts[id.index()].op == Opcode::Phi)
    {
        let phi = f.insts[iid.index()];
        let mut from_hdr = None;
        for (pred, val) in f.phi_incomings(&phi) {
            if pred == hdr {
                if from_hdr.is_some() {
                    return None;
                }
                from_hdr = Some(val);
            } else if loop_defs.contains(&val) {
                return None;
            }
        }
        let val = from_hdr?;
        let fast_val = if val == k_val {
            k_end
        } else if val == left_val {
            left_end
        } else if val == right_val {
            right_end
        } else if !loop_defs.contains(&val) && ctx.is_invariant(val) {
            val
        } else {
            return None;
        };
        exit_phis.push((iid, fast_val));
    }
    for bi in 0..f.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) {
            continue;
        }
        if bb != exit_bb
            && is_cold_terminal_block(f, bb, &loop_set)
            && !cfg.preds(bb).is_empty()
            && cfg.preds(bb).iter().all(|p| loop_set.contains(p))
        {
            continue;
        }
        for iid in f.block_insts(bb) {
            let inst = f.insts[iid.index()];
            if bb == exit_bb && inst.op == Opcode::Phi {
                continue;
            }
            let mut escapes = false;
            for_each_inst_value_use(f, &inst, |u| {
                if loop_defs.contains(&u) {
                    escapes = true;
                }
            });
            if escapes {
                return None;
            }
        }
    }

    Some(Plan {
        ph,
        hdr,
        exit_bb,
        k_start,
        k_end,
        left: StreamSpec {
            base: left_arm.src_base,
            len: left_arm.src_len,
            start: left_start,
            end: left_end,
            align: left_arm.load_align.min(cmp.left_align),
        },
        right: StreamSpec {
            base: right_arm.src_base,
            len: right_arm.src_len,
            start: right_start,
            end: right_end,
            align: right_arm.load_align.min(cmp.right_align),
        },
        dst_base: left_arm.dst_base,
        dst_len: left_arm.dst_len,
        dst_align: left_arm.store_align.min(right_arm.store_align),
        elem_ty: left_arm.elem_ty,
        shift: left_arm.shift,
        take_left_pred: cmp.take_left_pred,
        exit_phis,
    })
}

fn emit(f: &mut Function, p: &Plan) {
    let guard_bb = f.create_block();
    let fast_both = f.create_block();
    let fast_tail_prep = f.create_block();
    let fast_tail = f.create_block();

    replace_terminator_target(f, p.ph, p.hdr, guard_bb);
    rename_phi_pred_in_block(f, p.hdr, p.ph, guard_bb);

    let contiguous =
        p.left.start == p.k_start && p.right.start == p.left.end && p.right.end == p.k_end;
    let same_src_base = p.left.base == p.right.base;
    let cap_val = (i64::MAX as u128) >> p.shift;

    let mut b = FunctionBuilder::new(f);

    b.switch_to_block(guard_bb);
    let cap = b.const_int(I, cap_val);
    let c1 = b.const_int(I, 1);
    let c_shift = (p.shift > 0).then(|| b.const_int(I, u128::from(p.shift)));

    let ok = if contiguous {
        let l = p.left.start;
        let m = p.left.end;
        let r = p.k_end;
        let c_lm = b.icmp(ICmpPred::Ult, l, m);
        let c_mr = b.icmp(ICmpPred::Ult, m, r);
        let mut cond = b.binop(Opcode::And, InstFlags::NONE, c_lm, c_mr);
        let c_cap = b.icmp(ICmpPred::Ule, r, cap);
        cond = b.binop(Opcode::And, InstFlags::NONE, cond, c_cap);
        let c_la = b.icmp(ICmpPred::Ule, r, p.left.len);
        cond = b.binop(Opcode::And, InstFlags::NONE, cond, c_la);
        if p.right.len != p.left.len {
            let c_lb = b.icmp(ICmpPred::Ule, r, p.right.len);
            cond = b.binop(Opcode::And, InstFlags::NONE, cond, c_lb);
        }
        if p.dst_len != p.left.len && p.dst_len != p.right.len {
            let c_ld = b.icmp(ICmpPred::Ule, r, p.dst_len);
            cond = b.binop(Opcode::And, InstFlags::NONE, cond, c_ld);
        }
        cond
    } else {
        let c_i = b.icmp(ICmpPred::Ult, p.left.start, p.left.end);
        let c_ic = b.icmp(ICmpPred::Ule, p.left.end, cap);
        let mut cond = b.binop(Opcode::And, InstFlags::NONE, c_i, c_ic);
        let c_il = b.icmp(ICmpPred::Ule, p.left.end, p.left.len);
        cond = b.binop(Opcode::And, InstFlags::NONE, cond, c_il);
        let c_j = b.icmp(ICmpPred::Ult, p.right.start, p.right.end);
        cond = b.binop(Opcode::And, InstFlags::NONE, cond, c_j);
        let c_jc = b.icmp(ICmpPred::Ule, p.right.end, cap);
        cond = b.binop(Opcode::And, InstFlags::NONE, cond, c_jc);
        let c_jl = b.icmp(ICmpPred::Ule, p.right.end, p.right.len);
        cond = b.binop(Opcode::And, InstFlags::NONE, cond, c_jl);
        let c_k = b.icmp(ICmpPred::Ult, p.k_start, p.k_end);
        cond = b.binop(Opcode::And, InstFlags::NONE, cond, c_k);
        let c_kc = b.icmp(ICmpPred::Ule, p.k_end, cap);
        cond = b.binop(Opcode::And, InstFlags::NONE, cond, c_kc);
        let c_kl = b.icmp(ICmpPred::Ule, p.k_end, p.dst_len);
        cond = b.binop(Opcode::And, InstFlags::NONE, cond, c_kl);
        let len_i = b.sub(p.left.end, p.left.start);
        let len_j = b.sub(p.right.end, p.right.start);
        let len_k = b.sub(p.k_end, p.k_start);
        let total = b.add(len_i, len_j);
        let c_sum = b.icmp(ICmpPred::Eq, total, len_k);
        b.binop(Opcode::And, InstFlags::NONE, cond, c_sum)
    };
    b.set_branch_weight(guard_bb, 2000, 1);
    b.branch(ok, fast_both, p.hdr);

    b.switch_to_block(fast_both);
    let (i_phi, i_cur) = b.phi(I, &[(guard_bb, p.left.start)]);
    let (j_phi, j_cur) = b.phi(I, &[(guard_bb, p.right.start)]);
    let (k_phi, k_cur) = b.phi(I, &[(guard_bb, p.k_start)]);
    let off_i = match c_shift {
        Some(sh) => b.binop(Opcode::Shl, InstFlags::NONE, i_cur, sh),
        None => i_cur,
    };
    let ptr_i = b.ptr_offset(p.left.base, off_i);
    let va = b.load(ptr_i, p.elem_ty, p.left.align);
    let off_j = match c_shift {
        Some(sh) => b.binop(Opcode::Shl, InstFlags::NONE, j_cur, sh),
        None => j_cur,
    };
    let ptr_j = b.ptr_offset(p.right.base, off_j);
    let vb = b.load(ptr_j, p.elem_ty, p.right.align);
    let take_left = b.icmp(p.take_left_pred, va, vb);
    let chosen = b.select(take_left, va, vb);
    let i_inc = b.add(i_cur, c1);
    let j_inc = b.add(j_cur, c1);
    let i_next = b.select(take_left, i_inc, i_cur);
    let j_next = b.select(take_left, j_cur, j_inc);
    let off_k = match c_shift {
        Some(sh) => b.binop(Opcode::Shl, InstFlags::NONE, k_cur, sh),
        None => k_cur,
    };
    let ptr_k = b.ptr_offset(p.dst_base, off_k);
    b.store(ptr_k, chosen, p.dst_align);
    let k_next = b.add(k_cur, c1);
    let more_i = b.icmp(ICmpPred::Ult, i_next, p.left.end);
    let more_j = b.icmp(ICmpPred::Ult, j_next, p.right.end);
    let both = b.binop(Opcode::And, InstFlags::NONE, more_i, more_j);
    b.add_phi_incoming(i_phi, fast_both, i_next);
    b.add_phi_incoming(j_phi, fast_both, j_next);
    b.add_phi_incoming(k_phi, fast_both, k_next);
    b.set_branch_weight(fast_both, 10, 1);
    b.branch(both, fast_both, fast_tail_prep);

    // Use `Eq` instead of `Ult` so GVN cannot CSE this check with `more_i`
    // in `fast_both`, preserving single-use `ccmp` fusion on AArch64.
    b.switch_to_block(fast_tail_prep);
    let left_done = b.icmp(ICmpPred::Eq, i_next, p.left.end);
    let src_start = b.select(left_done, j_next, i_next);
    let src_base = if same_src_base {
        p.left.base
    } else {
        b.select(left_done, p.right.base, p.left.base)
    };
    b.jump(fast_tail);

    b.switch_to_block(fast_tail);
    let (s_phi, s_cur) = b.phi(I, &[(fast_tail_prep, src_start)]);
    let (kt_phi, kt_cur) = b.phi(I, &[(fast_tail_prep, k_next)]);
    let off_s = match c_shift {
        Some(sh) => b.binop(Opcode::Shl, InstFlags::NONE, s_cur, sh),
        None => s_cur,
    };
    let ptr_s = b.ptr_offset(src_base, off_s);
    let tail_align = p.left.align.min(p.right.align);
    let vt = b.load(ptr_s, p.elem_ty, tail_align);
    let off_d = match c_shift {
        Some(sh) => b.binop(Opcode::Shl, InstFlags::NONE, kt_cur, sh),
        None => kt_cur,
    };
    let ptr_d = b.ptr_offset(p.dst_base, off_d);
    b.store(ptr_d, vt, p.dst_align);
    let s_next = b.add(s_cur, c1);
    let kt_next = b.add(kt_cur, c1);
    let more_tail = b.icmp(ICmpPred::Ult, kt_next, p.k_end);
    b.add_phi_incoming(s_phi, fast_tail, s_next);
    b.add_phi_incoming(kt_phi, fast_tail, kt_next);
    b.set_branch_weight(fast_tail, 10, 1);
    b.branch(more_tail, fast_tail, p.exit_bb);

    for &(phi_id, fast_val) in &p.exit_phis {
        b.add_phi_incoming(phi_id, fast_tail, fast_val);
    }
}

pub(super) fn run(
    f: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    tier: crate::Tier,
) -> Option<()> {
    if !allow_loop_expansion(OptLevel::Aggressive, tier, 96, 300) {
        return None;
    }
    let plan = analyze(f, cfg, dom, lp, tier)?;
    // The combined guard evaluates all lengths even on empty streams. Only
    // speculate values known to be concrete at the original loop entry.
    for v in [
        plan.left.len,
        plan.right.len,
        plan.dst_len,
        plan.left.start,
        plan.left.end,
        plan.right.start,
        plan.right.end,
        plan.k_start,
        plan.k_end,
    ] {
        let m = f.value_meta(v)?;
        if !m.flags.contains(ValueFlags::IS_PARAM)
            && !matches!(
                f.insts[m.def as usize].op,
                Opcode::ConstInt | Opcode::ConstZero | Opcode::Load
            )
        {
            return None;
        }
    }
    emit(f, &plan);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::LoopForest;
    use crate::fuzz::{diff_check_module, diff_check_pipeline};
    use crate::passes::{
        CfgSimplifyPass, DseAdcePass, GvnPass, InstCombinePass, LicmPass, LoopRotatePass,
    };
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{
        CallingConv, FuncId, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, TrapCode,
        verify_module,
    };
    use wz_target::OptLevel;

    #[derive(Clone, Copy, PartialEq)]
    enum Variant {
        Normal,
        ColdExit,
        PoisonLength,
    }

    fn build_contiguous_merge(
        target: TargetSpec,
        aliased: bool,
        with_exit_phis: bool,
        extra_write: bool,
        variant: Variant,
    ) -> (Module, FuncId) {
        let mut m = ModuleBuilder::new(target);
        let id = m.declare_function(
            "merge_case",
            vec![I, I, I, I, I],
            vec![I],
            CallingConv::Rust,
        );
        let mut b = m.build_function(id);
        let [
            bb0,
            bb1,
            bb2,
            bb3,
            bb11,
            bb12,
            bb13,
            bb14,
            bb15,
            bb16,
            bb17,
            bb18,
            bb19,
            bb20,
            bb21,
            bb22,
            bb23,
            bb24,
            bb25,
            bb26,
            bb27,
            bb28,
            bb29,
            bb30,
            bb31,
        ] = std::array::from_fn(|_| b.create_block());

        b.switch_to_block(bb0);
        let l = b.param(0);
        let m_idx = b.param(1);
        let r = b.param(2);
        let len_a = if variant == Variant::PoisonLength {
            b.const_poison(I)
        } else {
            b.param(3)
        };
        let len_dst = b.param(4);
        let c1 = b.const_int(I, 1);
        let c3 = b.const_int(I, 3);
        let slot_a = b.create_slot(64, 8);
        let a_base = b.addr_of_slot(slot_a);
        let dst_base = if aliased {
            a_base
        } else {
            let slot_dst = b.create_slot(64, 8);
            b.addr_of_slot(slot_dst)
        };
        for (idx, val) in [1i64, 4, 6, 9, 2, 4, 5, 10].into_iter().enumerate() {
            let off = b.const_int(I, (idx * 8) as u128);
            let pa = b.ptr_offset(a_base, off);
            let va = b.const_int(I, val as u64 as u128);
            b.store(pa, va, 8);
            if !aliased {
                let pd = b.ptr_offset(dst_base, off);
                let vd = b.const_int(I, (90 + idx) as u128);
                b.store(pd, vd, 8);
            }
        }
        b.jump(bb1);

        b.switch_to_block(bb1);
        let (pk, k) = b.phi(I, &[(bb0, l)]);
        let (pj, j) = b.phi(I, &[(bb0, m_idx)]);
        let (pi, i) = b.phi(I, &[(bb0, l)]);
        let k_lt = b.icmp(ICmpPred::Slt, k, r);
        b.branch(k_lt, bb3, bb2);

        b.switch_to_block(bb3);
        let k_next = b.add(k, c1);
        let i_lt = b.icmp(ICmpPred::Slt, i, m_idx);
        b.branch(i_lt, bb12, bb11);

        b.switch_to_block(bb11);
        b.jump(bb13);

        b.switch_to_block(bb12);
        let j_eq = b.icmp(ICmpPred::Eq, r, j);
        b.branch(j_eq, bb15, bb14);

        b.switch_to_block(bb15);
        b.jump(bb27);

        b.switch_to_block(bb14);
        let ci0 = b.icmp(ICmpPred::Ult, i, len_a);
        b.branch(ci0, bb16, bb17);

        b.switch_to_block(bb16);
        let off_ci = b.binop(Opcode::Shl, InstFlags::NONE, i, c3);
        let ptr_ci = b.ptr_offset(a_base, off_ci);
        let vi = b.load(ptr_ci, I, 8);
        let cj0 = b.icmp(ICmpPred::Ult, j, len_a);
        b.branch(cj0, bb18, bb19);

        b.switch_to_block(bb18);
        let off_cj = b.binop(Opcode::Shl, InstFlags::NONE, j, c3);
        let ptr_cj = b.ptr_offset(a_base, off_cj);
        let vj = b.load(ptr_cj, I, 8);
        let le = b.icmp(ICmpPred::Sle, vi, vj);
        b.branch(le, bb21, bb20);

        b.switch_to_block(bb20);
        b.jump(bb13);

        b.switch_to_block(bb21);
        b.jump(bb27);

        b.switch_to_block(bb13);
        let cj1 = b.icmp(ICmpPred::Ult, j, len_a);
        b.branch(cj1, bb22, bb23);

        b.switch_to_block(bb22);
        let off_rj = b.binop(Opcode::Shl, InstFlags::NONE, j, c3);
        let ptr_rj = b.ptr_offset(a_base, off_rj);
        let vr = b.load(ptr_rj, I, 8);
        let ck1 = b.icmp(ICmpPred::Ult, k, len_dst);
        b.branch(ck1, bb24, bb25);

        b.switch_to_block(bb24);
        let off_rk = b.binop(Opcode::Shl, InstFlags::NONE, k, c3);
        let ptr_rk = b.ptr_offset(dst_base, off_rk);
        b.store(ptr_rk, vr, 8);
        if extra_write {
            b.store(ptr_rk, vr, 8);
        }
        let j_inc = b.add(j, c1);
        b.jump(bb26);

        b.switch_to_block(bb27);
        let ci1 = b.icmp(ICmpPred::Ult, i, len_a);
        b.branch(ci1, bb28, bb29);

        b.switch_to_block(bb28);
        let off_li = b.binop(Opcode::Shl, InstFlags::NONE, i, c3);
        let ptr_li = b.ptr_offset(a_base, off_li);
        let vl = b.load(ptr_li, I, 8);
        let ck2 = b.icmp(ICmpPred::Ult, k, len_dst);
        b.branch(ck2, bb30, bb31);

        b.switch_to_block(bb30);
        let off_lk = b.binop(Opcode::Shl, InstFlags::NONE, k, c3);
        let ptr_lk = b.ptr_offset(dst_base, off_lk);
        b.store(ptr_lk, vl, 8);
        let i_inc = b.add(i, c1);
        b.jump(bb26);

        b.switch_to_block(bb26);
        let (_, j_next) = b.phi(I, &[(bb30, j), (bb24, j_inc)]);
        let (_, i_next) = b.phi(I, &[(bb30, i_inc), (bb24, i)]);
        b.add_phi_incoming(pk, bb26, k_next);
        b.add_phi_incoming(pj, bb26, j_next);
        b.add_phi_incoming(pi, bb26, i_next);
        b.jump(bb1);

        for bb in [bb17, bb19, bb23, bb25, bb29, bb31] {
            b.set_block_cold(bb, true);
            b.switch_to_block(bb);
            b.trap(TrapCode::BoundsCheck);
        }

        b.switch_to_block(bb2);
        if variant == Variant::ColdExit {
            b.set_block_cold(bb2, true);
            b.add(k, i);
            b.unreachable();
            b.finish();
            return (m.finish(), id);
        }
        let mut acc = if with_exit_phis {
            let (_, kf) = b.phi(I, &[(bb1, k)]);
            let (_, jf) = b.phi(I, &[(bb1, j)]);
            let (_, if_) = b.phi(I, &[(bb1, i)]);
            let c7 = b.const_int(I, 7);
            let t1 = b.mul(kf, c7);
            let t2 = b.add(t1, jf);
            let t3 = b.mul(t2, c7);
            b.add(t3, if_)
        } else {
            b.const_int(I, 0)
        };
        let c31 = b.const_int(I, 31);
        for idx in 0..8u128 {
            let off = b.const_int(I, idx * 8);
            let p = b.ptr_offset(dst_base, off);
            let v = b.load(p, I, 8);
            acc = b.mul(acc, c31);
            acc = b.add(acc, v);
        }
        b.ret(&[acc]);
        b.finish();
        (m.finish(), id)
    }

    #[test]
    fn merges_ordered_streams_preserving_aliasing_live_outs_and_oob_traps() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (aliased, with_exit_phis, extra_write) in [
            (false, false, false),
            (false, true, false),
            (true, false, false),
            (false, false, true),
        ] {
            let (before, id) = build_contiguous_merge(
                target,
                aliased,
                with_exit_phis,
                extra_write,
                Variant::Normal,
            );
            verify_module(&before).unwrap();
            let mut after = before.clone();
            let f = after.defined_func_mut(id).unwrap();
            let cfg = CfgInfo::compute(f);
            let dom = DomTree::compute(f, &cfg);
            let loops = LoopForest::compute(f, &cfg, &dom);
            assert_eq!(
                run(f, &cfg, &dom, &loops.loops[0], crate::Tier::Hot).is_some(),
                !extra_write
            );
            f.recompute_cfg();
            verify_module(&after).unwrap();
            let after_fn = after.defined_func(id).unwrap();
            let has_select = (0..after_fn.blocks.len()).any(|bi| {
                after_fn
                    .block_insts(BlockId::from_usize(bi))
                    .any(|iid| after_fn.insts[iid.index()].op == Opcode::Select)
            });
            assert_eq!(has_select, !extra_write);
            for (l, m, r, len_a, len_dst) in [
                (0, 4, 8, 8, 8),
                (1, 3, 7, 8, 8),
                (0, 1, 2, 8, 8),
                (0, 0, 8, 8, 8),
                (0, 8, 8, 8, 8),
                (5, 5, 5, 8, 8),
                (6, 3, 2, 8, 8),
                (-1, 2, 4, 8, 8),
                (0, -1, 4, 8, 8),
                (0, 2, -1, 8, 8),
                (0, 4, 9, 8, 8),
                (0, 4, 8, 8, 7),
            ] {
                let args = [l, m, r, len_a, len_dst].map(InterpValue::i64);
                diff_check_module(&before, &after, id, &args, InterpConfig::default()).unwrap();
            }
        }
    }

    #[test]
    fn rejects_cold_exit_using_header_values_and_undefined_lengths() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for variant in [Variant::ColdExit, Variant::PoisonLength] {
            let (mut m, id) = build_contiguous_merge(target, false, false, false, variant);
            verify_module(&m).unwrap();
            let f = m.defined_func_mut(id).unwrap();
            let cfg = CfgInfo::compute(f);
            let dom = DomTree::compute(f, &cfg);
            let loops = LoopForest::compute(f, &cfg, &dom);
            assert!(run(f, &cfg, &dom, &loops.loops[0], crate::Tier::Hot).is_none());
            verify_module(&m).unwrap();
        }
    }

    #[test]
    fn pipeline_keeps_predicated_merge() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let (before, id) = build_contiguous_merge(target, false, false, false, Variant::Normal);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(LoopBceVersionPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(LicmPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(GvnPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.add_function_pass(LoopRotatePass);
        for (l, m, r, len_a, len_dst) in [
            (0, 4, 8, 8, 8),
            (0, 1, 2, 8, 8),
            (0, 0, 8, 8, 8),
            (0, 4, 9, 8, 8),
        ] {
            let args = [l, m, r, len_a, len_dst].map(InterpValue::i64);
            let after =
                diff_check_pipeline(&before, &pipe, id, &args, InterpConfig::default()).unwrap();
            verify_module(&after).unwrap();
            let after_fn = after.defined_func(id).unwrap();
            let has_select = (0..after_fn.blocks.len()).any(|bi| {
                after_fn
                    .block_insts(BlockId::from_usize(bi))
                    .any(|iid| after_fn.insts[iid.index()].op == Opcode::Select)
            });
            assert!(
                has_select,
                "predicated merge fast path must survive downstream cleanup passes"
            );
        }
    }
}
