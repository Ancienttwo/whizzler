//! Guarded base-path specialization for pure acyclic recursive DAGs with early
//! cutoffs (e.g., unrolled alpha-beta / minimax search). Preserves all original
//! parameters, short-circuit branches, and fallback paths outside the exact
//! guarded depth.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Linkage, Opcode,
    TypeId, ValueFlags, ValueId,
};
use wz_target::CallingConv;

use crate::passes::util::{
    const_int_of, for_each_inst_value_use, mask_bits, replace_terminator_target, sign_extend_bits,
    unlink_inst_clean,
};

const MAX_SRC_BLOCKS: usize = 48;
const MAX_SRC_INSTS: usize = 256;
const MAX_BODY_BLOCKS: usize = 24;
const MAX_LEVELS: usize = 2;
const MAX_COST: usize = 360;
const MAX_EXPAND_BLOCKS: usize = 64;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DepthStep {
    Sub(u128),
    Div(u128),
}

struct DagPlan {
    depth: ValueId,
    cutoff: u128,
    bits: u8,
    levels: usize,
    entry_ops: Vec<Inst>,
    leaf_ops: Vec<Inst>,
    leaf_result: ValueId,
    body_topo: Vec<BlockId>,
    shared_exit: Option<BlockId>,
    exit_val_for: FxHashMap<BlockId, ValueId>,
}

struct EmitCtx<'a> {
    f: &'a mut Function,
    created: Vec<BlockId>,
}

fn is_scalar_ty(ty: TypeId) -> bool {
    ty.int_bits().is_some() || matches!(ty, TypeId::F32 | TypeId::F64)
}

fn is_const_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt | Opcode::ConstZero | Opcode::ConstFloat
    )
}

fn is_pure_scalar_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::ConstFloat
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Neg
            | Opcode::SDiv
            | Opcode::UDiv
            | Opcode::SRem
            | Opcode::URem
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Not
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr
            | Opcode::Rotl
            | Opcode::Rotr
            | Opcode::Clz
            | Opcode::Ctz
            | Opcode::Popcnt
            | Opcode::Bswap
            | Opcode::BitRev
            | Opcode::ICmp
            | Opcode::FCmp
            | Opcode::Select
            | Opcode::Trunc
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Bitcast
            | Opcode::FAdd
            | Opcode::FSub
            | Opcode::FMul
            | Opcode::FDiv
            | Opcode::FRem
            | Opcode::FNeg
            | Opcode::FAbs
            | Opcode::FSqrt
            | Opcode::FMin
            | Opcode::FMax
            | Opcode::FCeil
            | Opcode::FFloor
            | Opcode::FTrunc
            | Opcode::FRound
            | Opcode::FCopySign
            | Opcode::Fma
            | Opcode::FPTrunc
            | Opcode::FPExt
            | Opcode::SIToFP
            | Opcode::UIToFP
            | Opcode::FPToSISat
            | Opcode::FPToUISat
    )
}

fn may_trap(f: &Function, inst: &Inst) -> bool {
    let ops = f.inst_raw_operands(inst);
    match inst.op {
        Opcode::SDiv | Opcode::SRem => {
            ops.len() != 2
                || !matches!(
                    const_int_of(f, ValueId::new(ops[1])),
                    Some((c, bits)) if c != 0 && c != mask_bits(u128::MAX, bits)
                )
        }
        Opcode::UDiv | Opcode::URem => {
            ops.len() != 2
                || !matches!(const_int_of(f, ValueId::new(ops[1])), Some((c, _)) if c != 0)
        }
        _ => false,
    }
}

fn def_inst(f: &Function, v: ValueId) -> Option<&Inst> {
    let m = f.value_meta(v)?;
    (!m.flags.contains(ValueFlags::IS_PARAM))
        .then(|| f.insts.get(m.def as usize))
        .flatten()
}

fn swap_pred(p: ICmpPred) -> ICmpPred {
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

fn eval_icmp(p: ICmpPred, lhs: u128, rhs: u128, bits: u8) -> bool {
    let (a, b) = (mask_bits(lhs, bits), mask_bits(rhs, bits));
    let (sa, sb) = (sign_extend_bits(a, bits), sign_extend_bits(b, bits));
    match p {
        ICmpPred::Eq => a == b,
        ICmpPred::Ne => a != b,
        ICmpPred::Slt => sa < sb,
        ICmpPred::Sle => sa <= sb,
        ICmpPred::Sgt => sa > sb,
        ICmpPred::Sge => sa >= sb,
        ICmpPred::Ult => a < b,
        ICmpPred::Ule => a <= b,
        ICmpPred::Ugt => a > b,
        ICmpPred::Uge => a >= b,
    }
}

fn match_depth_step(f: &Function, depth: ValueId, arg: ValueId, bits: u8) -> Option<DepthStep> {
    let inst = def_inst(f, arg)?;
    let &[a, b] = f.inst_raw_operands(inst) else {
        return None;
    };
    let limit = 1u128 << (bits - 1);
    match inst.op {
        Opcode::Sub if ValueId::new(a) == depth => {
            let (s, w) = const_int_of(f, ValueId::new(b))?;
            (w == bits && s > 0 && s < limit).then_some(DepthStep::Sub(s))
        }
        Opcode::Add if !inst.flags.contains(InstFlags::NUW) => {
            let other = if ValueId::new(a) == depth {
                b
            } else if ValueId::new(b) == depth {
                a
            } else {
                return None;
            };
            let (c, w) = const_int_of(f, ValueId::new(other))?;
            let neg = mask_bits(0u128.wrapping_sub(c), bits);
            (w == bits && neg > 0 && neg < limit).then_some(DepthStep::Sub(neg))
        }
        Opcode::SDiv | Opcode::UDiv if ValueId::new(a) == depth => {
            let (s, w) = const_int_of(f, ValueId::new(b))?;
            (w == bits && s >= 2 && s < limit).then_some(DepthStep::Div(s))
        }
        _ => None,
    }
}

fn invert_step(step: DepthStep, prev: u128, limit: u128) -> Option<u128> {
    let next = match step {
        DepthStep::Sub(s) => prev.checked_add(s)?,
        DepthStep::Div(s) => prev.checked_mul(s)?,
    };
    if next <= prev || next >= limit {
        return None;
    }
    let back = match step {
        DepthStep::Sub(s) => next - s,
        DepthStep::Div(s) => next / s,
    };
    (back == prev).then_some(next)
}

fn collect_body_topo(
    body_entry: BlockId,
    root: BlockId,
    base: BlockId,
    shared_exit: Option<BlockId>,
    succs: &[Vec<BlockId>],
) -> Option<Vec<BlockId>> {
    let mut state = vec![0u8; succs.len()];
    let mut post = Vec::new();
    let mut stack = vec![(body_entry, 0usize)];
    state[body_entry.index()] = 1;
    while let Some((bb, idx)) = stack.last_mut() {
        let cur = *bb;
        if *idx < succs[cur.index()].len() {
            let next = succs[cur.index()][*idx];
            *idx += 1;
            if Some(next) == shared_exit {
                continue;
            }
            if next == root || next == base || next.index() >= succs.len() {
                return None;
            }
            match state[next.index()] {
                0 => {
                    state[next.index()] = 1;
                    stack.push((next, 0));
                }
                1 => return None,
                _ => {}
            }
        } else {
            state[cur.index()] = 2;
            post.push(cur);
            stack.pop();
        }
    }
    post.reverse();
    Some(post)
}

fn plan(f: &Function) -> Option<DagPlan> {
    if !(3..=MAX_SRC_BLOCKS).contains(&f.blocks.len())
        || f.meta.calling_conv == CallingConv::Naked
        || f.meta.no_inline
        || f.meta.cold
        || f.sig.variadic
        || f.sig.returns.len() != 1
        || !matches!(f.meta.linkage, Linkage::Internal | Linkage::Private)
        || !is_scalar_ty(f.sig.returns[0])
        || f.sig.params.iter().any(|&ty| !is_scalar_ty(ty))
        || f.blocks
            .iter()
            .any(|b| b.region.is_valid() || b.last_inst.is_invalid())
    {
        return None;
    }
    let nb = f.blocks.len();
    let (mut succs, mut preds) = (vec![Vec::new(); nb], vec![Vec::new(); nb]);
    let mut live_insts = 0usize;
    for (bi, edges) in succs.iter_mut().enumerate() {
        let bb = BlockId::from_usize(bi);
        live_insts += f.block_insts(bb).count();
        if live_insts > MAX_SRC_INSTS {
            return None;
        }
        let term = f.insts[f.blocks[bi].last_inst.index()];
        for s in f.terminator_succs(&term) {
            if s.is_invalid() || s.index() >= nb {
                return None;
            }
            edges.push(s);
            if !preds[s.index()].contains(&bb) {
                preds[s.index()].push(bb);
            }
        }
    }
    let root = BlockId::new(0);
    if !preds[0].is_empty() {
        return None;
    }
    let root_term_id = f.blocks[0].last_inst;
    let br = f.insts[root_term_id.index()];
    if br.op != Opcode::Branch {
        return None;
    }
    let &[c, t, e] = f.inst_raw_operands(&br) else {
        return None;
    };
    if t == e || t == 0 || e == 0 {
        return None;
    }
    let cmp_val = ValueId::new(c);
    let cmp = def_inst(f, cmp_val)?;
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let raw_pred = ICmpPred::from_u16(cmp.aux)?;
    let &[ca, cb] = f.inst_raw_operands(cmp) else {
        return None;
    };
    let (depth, depth_index, pred, k, bits) =
        if let Some(i) = f.params.iter().position(|&v| v == ValueId::new(ca)) {
            let (k, bits) = const_int_of(f, ValueId::new(cb))?;
            (ValueId::new(ca), i, raw_pred, k, bits)
        } else {
            let i = f.params.iter().position(|&v| v == ValueId::new(cb))?;
            let (k, bits) = const_int_of(f, ValueId::new(ca))?;
            (ValueId::new(cb), i, swap_pred(raw_pred), k, bits)
        };
    if !matches!(bits, 32 | 64) {
        return None;
    }
    let (tb, eb) = (BlockId::new(t), BlockId::new(e));
    let (base, body_entry, base_on_true, base_depth) = match pred {
        ICmpPred::Eq | ICmpPred::Sle | ICmpPred::Ule => (tb, eb, true, k),
        ICmpPred::Slt | ICmpPred::Ult => (tb, eb, true, k.checked_sub(1)?),
        ICmpPred::Ne | ICmpPred::Sgt | ICmpPred::Ugt => (eb, tb, false, k),
        ICmpPred::Sge | ICmpPred::Uge => (eb, tb, false, k.checked_sub(1)?),
    };
    let limit = 1u128 << (bits - 1);
    if base_depth >= limit || eval_icmp(pred, base_depth, k, bits) != base_on_true {
        return None;
    }
    if preds[body_entry.index()] != [root] {
        return None;
    }

    let mut entry_ops = Vec::new();
    let mut root_avail: FxHashSet<ValueId> = f.params.iter().copied().collect();
    for id in f.block_insts(root) {
        if id == root_term_id {
            break;
        }
        let i = f.insts[id.index()];
        if !i.result.is_valid()
            || !is_pure_scalar_op(i.op)
            || !is_scalar_ty(f.value_type(i.result)?)
        {
            return None;
        }
        if !is_const_op(i.op) {
            if may_trap(f, &i)
                || f.inst_raw_operands(&i)
                    .iter()
                    .any(|&w| !root_avail.contains(&ValueId::new(w)))
            {
                return None;
            }
            entry_ops.push(i);
        }
        root_avail.insert(i.result);
    }

    // The depth comparison can feed ordinary arithmetic before the
    // root branches. Each inlined leaf needs its own comparison then.
    let mut cmp_used = entry_ops
        .iter()
        .any(|i| f.inst_raw_operands(i).contains(&cmp_val.raw()));
    let base_term_id = f.blocks[base.index()].last_inst;
    let mut leaf_ops = Vec::new();
    let mut leaf_avail = root_avail.clone();
    for id in f.block_insts(base) {
        if id == base_term_id {
            break;
        }
        let i = f.insts[id.index()];
        if !i.result.is_valid()
            || !is_pure_scalar_op(i.op)
            || !is_scalar_ty(f.value_type(i.result)?)
        {
            return None;
        }
        if !is_const_op(i.op) {
            for &w in f.inst_raw_operands(&i) {
                let v = ValueId::new(w);
                if !leaf_avail.contains(&v) {
                    return None;
                }
                cmp_used |= v == cmp_val;
            }
        }
        leaf_ops.push(i);
        leaf_avail.insert(i.result);
    }

    let base_term = f.insts[base_term_id.index()];
    let (shared_exit, exit_phi, exit_plain, leaf_result) = match base_term.op {
        Opcode::Return => {
            let &[rv] = f.inst_raw_operands(&base_term) else {
                return None;
            };
            (None, None, None, ValueId::new(rv))
        }
        Opcode::Jump => {
            let &[raw_ex] = f.inst_raw_operands(&base_term) else {
                return None;
            };
            let ex = BlockId::new(raw_ex);
            if ex == root || ex == base || ex == body_entry {
                return None;
            }
            let ex_term_id = f.blocks[ex.index()].last_inst;
            let ex_term = f.insts[ex_term_id.index()];
            if ex_term.op != Opcode::Return {
                return None;
            }
            let &[rv] = f.inst_raw_operands(&ex_term) else {
                return None;
            };
            let rv = ValueId::new(rv);
            let mut phi_inst = None;
            for id in f.block_insts(ex) {
                if id == ex_term_id {
                    break;
                }
                let i = f.insts[id.index()];
                if i.op != Opcode::Phi {
                    return None;
                }
                if i.result == rv {
                    phi_inst = Some(i);
                }
            }
            if let Some(phi) = phi_inst {
                let lv = f
                    .phi_incomings(&phi)
                    .into_iter()
                    .find(|&(p, _)| p == base)?
                    .1;
                (Some(ex), Some(phi), None, lv)
            } else {
                (Some(ex), None, Some(rv), rv)
            }
        }
        _ => return None,
    };
    if !leaf_avail.contains(&leaf_result) {
        return None;
    }
    cmp_used |= leaf_result == cmp_val;

    let body_topo = collect_body_topo(body_entry, root, base, shared_exit, &succs)?;
    if body_topo.is_empty() || body_topo.len() > MAX_BODY_BLOCKS {
        return None;
    }
    let in_body: FxHashSet<BlockId> = body_topo.iter().copied().collect();
    for &bb in &body_topo[1..] {
        if preds[bb.index()].is_empty() || preds[bb.index()].iter().any(|p| !in_body.contains(p)) {
            return None;
        }
    }

    let mut avail = root_avail;
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut exit_val_for: FxHashMap<BlockId, ValueId> = FxHashMap::default();
    let mut step: Option<DepthStep> = None;
    let (mut arity, mut body_ops, mut has_exit) = (0usize, 0usize, false);

    for &bb in &body_topo {
        let term_id = f.blocks[bb.index()].last_inst;
        let mut seen_non_phi = false;
        let mut phi_defs = Vec::new();
        for id in f.block_insts(bb) {
            if id == term_id {
                break;
            }
            let i = f.insts[id.index()];
            if !i.result.is_valid() || !is_scalar_ty(f.value_type(i.result)?) {
                return None;
            }
            if i.op == Opcode::Phi {
                if bb == body_entry || seen_non_phi {
                    return None;
                }
                for (p, v) in f.phi_incomings(&i) {
                    if !visited.contains(&p) || !avail.contains(&v) {
                        return None;
                    }
                    cmp_used |= v == cmp_val;
                }
                phi_defs.push(i.result);
                body_ops += 1;
                continue;
            }
            if !seen_non_phi {
                avail.extend(phi_defs.drain(..));
                seen_non_phi = true;
            }
            if i.op == Opcode::Call {
                let cd = f.aux_calls.get(i.aux as usize)?;
                let ops = f.inst_raw_operands(&i);
                if cd.target != CallTarget::Direct(f.id)
                    || cd.funclet.is_some()
                    || cd.fixed_arg_count.is_some()
                    || i.flags != InstFlags::NONE
                    || ops.len() != f.params.len()
                {
                    return None;
                }
                for &w in ops {
                    let v = ValueId::new(w);
                    if !avail.contains(&v) {
                        return None;
                    }
                    cmp_used |= v == cmp_val;
                }
                let s = match_depth_step(f, depth, ValueId::new(ops[depth_index]), bits)?;
                if step.is_some_and(|prev| prev != s) {
                    return None;
                }
                step = Some(s);
                arity += 1;
            } else {
                if !is_pure_scalar_op(i.op) {
                    return None;
                }
                if !is_const_op(i.op) {
                    for &w in f.inst_raw_operands(&i) {
                        let v = ValueId::new(w);
                        // Reject depth comparisons inside body (also guarantees idempotency).
                        if i.op == Opcode::ICmp && v == depth {
                            return None;
                        }
                        if !avail.contains(&v) {
                            return None;
                        }
                        cmp_used |= v == cmp_val;
                    }
                }
                body_ops += 1;
            }
            avail.insert(i.result);
        }
        avail.extend(phi_defs);

        let term = f.insts[term_id.index()];
        let tops = f.inst_raw_operands(&term);
        let mut record_exit = |bb: BlockId| -> Option<()> {
            let ev = if let Some(phi) = exit_phi {
                f.phi_incomings(&phi).into_iter().find(|&(p, _)| p == bb)?.1
            } else {
                exit_plain?
            };
            if !avail.contains(&ev) {
                return None;
            }
            cmp_used |= ev == cmp_val;
            exit_val_for.insert(bb, ev);
            has_exit = true;
            Some(())
        };
        match term.op {
            Opcode::Return => {
                let &[rv] = tops else { return None };
                let rv = ValueId::new(rv);
                if !avail.contains(&rv) {
                    return None;
                }
                cmp_used |= rv == cmp_val;
                has_exit = true;
            }
            Opcode::Jump => {
                let &[t_raw] = tops else { return None };
                if Some(BlockId::new(t_raw)) == shared_exit {
                    record_exit(bb)?;
                }
            }
            Opcode::Branch => {
                let &[c_raw, t_raw, e_raw] = tops else {
                    return None;
                };
                if t_raw == e_raw {
                    return None;
                }
                let cv = ValueId::new(c_raw);
                if !avail.contains(&cv) {
                    return None;
                }
                if Some(BlockId::new(t_raw)) == shared_exit {
                    record_exit(bb)?;
                }
                if Some(BlockId::new(e_raw)) == shared_exit {
                    record_exit(bb)?;
                }
                cmp_used |= cv == cmp_val;
            }
            _ => return None,
        }
        visited.insert(bb);
    }

    if !cmp_used {
        entry_ops.retain(|i| i.result != cmp_val);
    }
    let step = step?;
    if !(2..=6).contains(&arity) || !has_exit {
        return None;
    }

    let (mut cur_cutoff, mut cur_cost, mut cur_blocks) = (base_depth, leaf_ops.len(), 0usize);
    let mut best = None;
    for lvl in 1..=MAX_LEVELS {
        let Some(next) = invert_step(step, cur_cutoff, limit) else {
            break;
        };
        if eval_icmp(pred, next, k, bits) == base_on_true {
            break;
        }
        cur_cost = body_ops + arity * (cur_cost + entry_ops.len());
        cur_blocks = body_topo.len() + arity * (cur_blocks + usize::from(cur_blocks > 0));
        if cur_cost > MAX_COST || cur_blocks > MAX_EXPAND_BLOCKS {
            break;
        }
        cur_cutoff = next;
        best = Some((lvl, cur_cutoff));
    }
    let (levels, cutoff) = best?;
    Some(DagPlan {
        depth,
        cutoff,
        bits,
        levels,
        entry_ops,
        leaf_ops,
        leaf_result,
        body_topo,
        shared_exit,
        exit_val_for,
    })
}

fn emit_jump(f: &mut Function, bb: BlockId, tgt: BlockId) {
    let (ops_start, ops_len) = f.push_operands(&[tgt.raw()]);
    f.append_inst(
        bb,
        Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

fn emit_branch(f: &mut Function, bb: BlockId, cond: ValueId, t: BlockId, e: BlockId) {
    let (ops_start, ops_len) = f.push_operands(&[cond.raw(), t.raw(), e.raw()]);
    f.append_inst(
        bb,
        Inst {
            op: Opcode::Branch,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

fn emit_phi(f: &mut Function, bb: BlockId, ty: TypeId, incs: &[(BlockId, ValueId)]) -> ValueId {
    let mut words = Vec::with_capacity(incs.len() * 2);
    for &(pb, pv) in incs {
        words.push(pb.raw());
        words.push(pv.raw());
    }
    let (ops_start, ops_len) = f.push_operands(&words);
    let res = f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE);
    f.append_inst(
        bb,
        Inst {
            op: Opcode::Phi,
            flags: InstFlags::NONE,
            result: res,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    res
}

fn clone_pure_inst(
    f: &mut Function,
    bb: BlockId,
    mut i: Inst,
    vals: &mut FxHashMap<ValueId, ValueId>,
) -> ValueId {
    let old = i.result;
    let is_c = is_const_op(i.op);
    if !is_c {
        let words: Vec<u32> = f
            .inst_raw_operands(&i)
            .iter()
            .map(|&raw| {
                let v = ValueId::new(raw);
                vals.get(&v).copied().unwrap_or(v).raw()
            })
            .collect();
        (i.ops_start, i.ops_len) = f.push_operands(&words);
    }
    let ty = f.value_type(old).unwrap();
    i.result = f.alloc_value(
        f.insts.len() as u32,
        ty,
        if is_c {
            ValueFlags::CONST
        } else {
            ValueFlags::NONE
        },
    );
    f.append_inst(bb, i);
    vals.insert(old, i.result);
    i.result
}

impl DagPlan {
    fn emit_leaf_inline(&self, f: &mut Function, bb: BlockId, args: &[ValueId]) -> ValueId {
        let mut vals: FxHashMap<_, _> =
            f.params.iter().copied().zip(args.iter().copied()).collect();
        for &i in self.entry_ops.iter().chain(&self.leaf_ops) {
            clone_pure_inst(f, bb, i, &mut vals);
        }
        vals.get(&self.leaf_result)
            .copied()
            .unwrap_or(self.leaf_result)
    }

    fn emit_body(
        &self,
        ctx: &mut EmitCtx<'_>,
        level: usize,
        args: &[ValueId],
        start_bb: BlockId,
        cont_bb: BlockId,
        exits: &mut Vec<(BlockId, ValueId)>,
    ) {
        let mut vals: FxHashMap<_, _> = ctx
            .f
            .params
            .iter()
            .copied()
            .zip(args.iter().copied())
            .collect();
        if level < self.levels {
            for &i in &self.entry_ops {
                clone_pure_inst(ctx.f, start_bb, i, &mut vals);
            }
        }
        let (mut b_entry, mut b_exit) = (FxHashMap::default(), FxHashMap::default());
        b_entry.insert(self.body_topo[0], start_bb);
        for &orig in &self.body_topo[1..] {
            let nb = ctx.f.create_block();
            ctx.created.push(nb);
            b_entry.insert(orig, nb);
        }
        for &orig in &self.body_topo {
            let mut cur = b_entry[&orig];
            let term_id = ctx.f.blocks[orig.index()].last_inst;
            let insts: Vec<Inst> = ctx
                .f
                .block_insts(orig)
                .take_while(|&id| id != term_id)
                .map(|id| ctx.f.insts[id.index()])
                .collect();
            for inst in insts {
                match inst.op {
                    Opcode::Phi => {
                        let incs: Vec<_> = ctx
                            .f
                            .phi_incomings(&inst)
                            .into_iter()
                            .map(|(p, v)| (b_exit[&p], vals.get(&v).copied().unwrap_or(v)))
                            .collect();
                        let ty = ctx.f.value_type(inst.result).unwrap();
                        let res = emit_phi(ctx.f, cur, ty, &incs);
                        vals.insert(inst.result, res);
                    }
                    Opcode::Call => {
                        let cargs: Vec<_> = ctx
                            .f
                            .inst_raw_operands(&inst)
                            .iter()
                            .map(|&raw| {
                                let v = ValueId::new(raw);
                                vals.get(&v).copied().unwrap_or(v)
                            })
                            .collect();
                        let cv = if level == 1 {
                            self.emit_leaf_inline(ctx.f, cur, &cargs)
                        } else {
                            let after = ctx.f.create_block();
                            ctx.created.push(after);
                            let mut sub_exits = Vec::new();
                            self.emit_body(ctx, level - 1, &cargs, cur, after, &mut sub_exits);
                            cur = after;
                            if sub_exits.len() == 1 {
                                sub_exits[0].1
                            } else {
                                let ty = ctx.f.value_type(inst.result).unwrap();
                                emit_phi(ctx.f, cur, ty, &sub_exits)
                            }
                        };
                        vals.insert(inst.result, cv);
                    }
                    _ => {
                        clone_pure_inst(ctx.f, cur, inst, &mut vals);
                    }
                }
            }
            let term = ctx.f.insts[term_id.index()];
            let tops = ctx.f.inst_raw_operands(&term).to_vec();
            let resolve = |v: ValueId| vals.get(&v).copied().unwrap_or(v);
            match term.op {
                Opcode::Return => {
                    emit_jump(ctx.f, cur, cont_bb);
                    exits.push((cur, resolve(ValueId::new(tops[0]))));
                }
                Opcode::Jump => {
                    let tgt = BlockId::new(tops[0]);
                    if Some(tgt) == self.shared_exit {
                        emit_jump(ctx.f, cur, cont_bb);
                        exits.push((cur, resolve(self.exit_val_for[&orig])));
                    } else {
                        emit_jump(ctx.f, cur, b_entry[&tgt]);
                    }
                }
                Opcode::Branch => {
                    let cond = resolve(ValueId::new(tops[0]));
                    let mut map_t = |raw: u32| {
                        let tgt = BlockId::new(raw);
                        if Some(tgt) == self.shared_exit {
                            exits.push((cur, resolve(self.exit_val_for[&orig])));
                            cont_bb
                        } else {
                            b_entry[&tgt]
                        }
                    };
                    let (mt, me) = (map_t(tops[1]), map_t(tops[2]));
                    emit_branch(ctx.f, cur, cond, mt, me);
                }
                _ => unreachable!(),
            }
            b_exit.insert(orig, cur);
        }
    }
}

fn prune_dead(f: &mut Function, val_start: usize, blocks: &[BlockId]) {
    let n = f.values.len().saturating_sub(val_start);
    if n == 0 {
        return;
    }
    let mut uses = vec![0u32; n];
    for &bb in blocks {
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            for_each_inst_value_use(f, &i, |v| {
                if v.is_valid() && v.index() >= val_start {
                    uses[v.index() - val_start] = uses[v.index() - val_start].saturating_add(1);
                }
            });
        }
    }
    let mut work: Vec<InstId> = blocks
        .iter()
        .flat_map(|&bb| f.block_insts(bb))
        .filter(|&id| {
            let i = f.insts[id.index()];
            i.result.is_valid()
                && i.result.index() >= val_start
                && uses[i.result.index() - val_start] == 0
                && !i.op.is_terminator()
                && !may_trap(f, &i)
        })
        .collect();
    while let Some(id) = work.pop() {
        if f.inst_links[id.index()].block.is_invalid() {
            continue;
        }
        let i = f.insts[id.index()];
        let mut ops = Vec::new();
        for_each_inst_value_use(f, &i, |v| ops.push(v));
        unlink_inst_clean(f, id);
        for v in ops {
            if v.is_valid() && v.index() >= val_start {
                let slot = &mut uses[v.index() - val_start];
                if *slot > 0 {
                    *slot -= 1;
                    if *slot == 0 {
                        let def = InstId::new(f.values[v.index()].def);
                        if f.inst_links[def.index()].block.is_valid() {
                            let di = f.insts[def.index()];
                            if !di.op.is_terminator() && !may_trap(f, &di) {
                                work.push(def);
                            }
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn expand(f: &mut Function) -> bool {
    let Some(p) = plan(f) else { return false };
    let (guard, fast_entry, fast_ret) = (f.create_block(), f.create_block(), f.create_block());
    replace_terminator_target(f, BlockId::new(0), p.body_topo[0], guard);
    let ty = f.value_type(p.depth).unwrap();
    let cidx = f.aux_consts.len() as u32;
    f.aux_consts
        .push(ConstData::Int(mask_bits(p.cutoff, p.bits)));
    let limit = f.alloc_value(f.insts.len() as u32, ty, ValueFlags::CONST);
    f.append_inst(
        guard,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: limit,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    let (ops_start, ops_len) = f.push_operands(&[p.depth.raw(), limit.raw()]);
    let valid = f.alloc_value(f.insts.len() as u32, TypeId::I1, ValueFlags::NONE);
    f.append_inst(
        guard,
        Inst {
            op: Opcode::ICmp,
            flags: InstFlags::NONE,
            result: valid,
            ops_start,
            ops_len,
            aux: ICmpPred::Eq as u16,
        },
    );
    emit_branch(f, guard, valid, fast_entry, p.body_topo[0]);

    let val_start = f.values.len();
    let params = f.params.clone();
    let mut ctx = EmitCtx {
        f,
        created: vec![fast_entry, fast_ret],
    };
    let mut exits = Vec::new();
    p.emit_body(
        &mut ctx, p.levels, &params, fast_entry, fast_ret, &mut exits,
    );
    let ret_val = if exits.len() == 1 {
        exits[0].1
    } else {
        let rty = ctx.f.sig.returns[0];
        emit_phi(ctx.f, fast_ret, rty, &exits)
    };
    let (ops_start, ops_len) = ctx.f.push_operands(&[ret_val.raw()]);
    ctx.f.append_inst(
        fast_ret,
        Inst {
            op: Opcode::Return,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    let created = ctx.created;
    prune_dead(f, val_start, &created);
    f.recompute_cfg();
    true
}

#[cfg(test)]
mod tests {
    use crate::fuzz::diff_check_pass;
    use crate::passes::TailRecPass;
    use crate::pipeline::{
        FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
    };
    use wz_ir::{CallingConv, ICmpPred, InterpConfig, InterpValue, Linkage, ModuleBuilder, TypeId};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn specializes_alpha_beta_cutoffs_and_is_idempotent() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let i = TypeId::I64;
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function("ab_dag", vec![i, i, i, i], vec![i], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let [bb0, bb1, bb2, bb3, bb4, bb5, bb6, bb7, bb8, bb9, bb10] =
            std::array::from_fn(|_| b.create_block());
        let (s, d, alpha, beta) = (b.param(0), b.param(1), b.param(2), b.param(3));
        b.switch_to_block(bb0);
        let (c0, c1, c2001, c1000, cmul, cmod) = (
            b.const_int(i, 0),
            b.const_int(i, 1),
            b.const_int(i, 2001),
            b.const_int(i, 1000),
            b.const_int(i, 48271),
            b.const_int(i, 2147483647),
        );
        let is0 = b.icmp(ICmpPred::Eq, d, c0);
        b.branch(is0, bb1, bb2);
        b.switch_to_block(bb1);
        let r = b.srem(s, c2001);
        let lv = b.sub(r, c1000);
        b.jump(bb3);
        let step_child =
            |b: &mut wz_ir::FunctionBuilder<'_>, bb, s_in, d1, nb, best_in, cut_bb, next_bb| {
                b.switch_to_block(bb);
                let m = b.mul(s_in, cmul);
                let ns = b.srem(m, cmod);
                let na = b.neg(best_in);
                let cr = b.call(id, &[ns, d1, nb, na], i, None, None).unwrap();
                let v = b.neg(cr);
                let gt = b.icmp(ICmpPred::Sgt, best_in, v);
                let best = b.select(gt, best_in, v);
                if let Some(nxt) = next_bb {
                    let ge = b.icmp(ICmpPred::Sge, best, beta);
                    b.branch(ge, cut_bb, nxt);
                } else {
                    b.jump(cut_bb);
                }
                best
            };
        b.switch_to_block(bb2);
        let (d1, nb) = (b.sub(d, c1), b.neg(beta));
        let b0 = step_child(&mut b, bb2, s, d1, nb, alpha, bb8, Some(bb5));
        b.switch_to_block(bb5);
        let (c2, s1) = (b.const_int(i, 2), b.add(s, c1));
        let b1 = step_child(&mut b, bb5, s1, d1, nb, b0, bb9, Some(bb6));
        b.switch_to_block(bb6);
        let (c3, s2) = (b.const_int(i, 3), b.add(s, c2));
        let b2 = step_child(&mut b, bb6, s2, d1, nb, b1, bb10, Some(bb7));
        b.switch_to_block(bb7);
        let s3 = b.add(s, c3);
        let b3 = step_child(&mut b, bb7, s3, d1, nb, b2, bb4, None);
        for cb in [bb8, bb9, bb10] {
            b.switch_to_block(cb);
            b.jump(bb4);
        }
        b.switch_to_block(bb4);
        let (_, best) = b.phi(i, &[(bb8, b0), (bb9, b1), (bb10, b2), (bb7, b3)]);
        b.jump(bb3);
        b.switch_to_block(bb3);
        let (_, out) = b.phi(i, &[(bb1, lv), (bb4, best)]);
        b.ret(&[out]);
        b.finish();
        let mut m = mb.finish();
        m.defined_func_mut(id).unwrap().meta.linkage = Linkage::Internal;
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        for (seed, depth) in [(7, 0), (7, 1), (7, 2), (7, 3), (42, 4), (-19, 3)] {
            let mut after = diff_check_pass(
                &m,
                &TailRecPass,
                id,
                &[
                    InterpValue::i64(seed),
                    InterpValue::i64(depth),
                    InterpValue::i64(-1001),
                    InterpValue::i64(1001),
                ],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let blocks_once = after.defined_func(id).unwrap().blocks.len();
            assert!(blocks_once > 11);
            let pres = TailRecPass
                .run(
                    after.defined_func_mut(id).unwrap(),
                    None,
                    &cfg,
                    &mut FunctionAnalysisCache::new(),
                )
                .unwrap();
            assert_eq!(pres, PreservedAnalyses::ALL);
            assert_eq!(after.defined_func(id).unwrap().blocks.len(), blocks_once);
        }
    }

    #[test]
    fn handles_sle_entry_ops_and_declines_cycles_or_external() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let i = TypeId::I64;
        for (external, cyclic) in [(false, false), (true, false), (false, true)] {
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("cut_sle", vec![i, i], vec![i], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let [e, base, b1, b2, stop] = std::array::from_fn(|_| b.create_block());
            let (x, d) = (b.param(0), b.param(1));
            b.switch_to_block(e);
            let (c0, c1, c7) = (b.const_int(i, 0), b.const_int(i, 1), b.const_int(i, 7));
            let done = b.icmp(ICmpPred::Sle, d, c0);
            let flag = b.cast(wz_ir::Opcode::ZExt, done, i);
            let x7 = b.add(x, c7);
            let h = b.add(x7, flag);
            b.branch(done, base, b1);
            b.switch_to_block(base);
            b.ret(&[flag]);
            b.switch_to_block(b1);
            let d1 = b.sub(d, c1);
            let r0 = b.call(id, &[h, d1], i, None, None).unwrap();
            let cut = b.icmp(ICmpPred::Sge, r0, c7);
            b.branch(cut, if cyclic { b1 } else { stop }, b2);
            b.switch_to_block(stop);
            b.ret(&[h]);
            b.switch_to_block(b2);
            let r1 = b.call(id, &[x, d1], i, None, None).unwrap();
            let r1 = b.mul(r1, c7);
            // Use a non-associative combine so accumulator conversion
            // cannot consume the second call before this pass runs.
            let diff = b.sub(r0, r1);
            b.ret(&[diff]);
            b.finish();
            let mut m = mb.finish();
            m.defined_func_mut(id).unwrap().meta.linkage = if external {
                Linkage::External
            } else {
                Linkage::Internal
            };
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let f = m.defined_func_mut(id).unwrap();
            assert_eq!(super::plan(f).is_some(), !external && !cyclic);
            if cyclic || external {
                assert!(!super::expand(f));
            } else {
                for d_in in [-2, 0, 1, 2, 3] {
                    let after = diff_check_pass(
                        &m,
                        &TailRecPass,
                        id,
                        &[InterpValue::i64(-10), InterpValue::i64(d_in)],
                        cfg.clone(),
                        InterpConfig::default(),
                    )
                    .unwrap();
                    assert!(after.defined_func(id).unwrap().blocks.len() > 5);
                }
            }
        }
    }
}
