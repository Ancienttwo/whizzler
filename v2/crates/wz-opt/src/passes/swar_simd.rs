//! Upgrades 8-byte Mycroft SWAR byte-search loops into 16-byte SIMD vector loops.
//!
//! Recognizes bottom-tested 8-byte chunk loops (such as `slice.chunks_exact(8)` after
//! `LoopRotatePass`) that load an `i64` word, test a Mycroft SWAR high-bit mask for
//! `byte < c_lt` and/or `byte == c_eq_i` (all `c_lt, c_eq_i <= 0x7f`), exit on
//! `masked != 0`, and compute the first matching byte offset solely via
//! `ctz(masked) >> 3`. Prepends a 16-byte `v128_i8` SIMD loop (`ICmp` + `Or` +
//! `VecMovemask` + `Ctz`) while keeping the original 8-byte SWAR loop as the `< 16` B
//! tail, avoiding scalar SWAR constant materialization on the SIMD fast path.

use rustc_hash::FxHashSet;
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId,
    ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::passes::util::{
    const_int_of, inst_value_uses, rename_phi_pred, replace_all_uses_with,
    replace_terminator_target, replace_use_in_inst,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};

const SWAR_HI_MASK: u64 = 0x8080_8080_8080_8080;

/// Upgrades 8-byte Mycroft SWAR scan loops to 16-byte SIMD (`v128_i8`) pre-loops.
pub struct SwarToSimdPass;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SwarPred {
    Lt(u8),
    Eq(u8),
}

struct SwarLoopMatch {
    entry_pred: BlockId,
    needs_preheader_split: bool,
    hdr: BlockId,
    latch: BlockId,
    found_bb: BlockId,
    done_bb: BlockId,
    ptr_phi: ValueId,
    ptr_init: ValueId,
    ptr_next: ValueId,
    rem_phi: ValueId,
    rem_init: ValueId,
    rem_next: ValueId,
    rem_ty: TypeId,
    masked: ValueId,
    ctz_chain: Vec<InstId>,
    byte_idx: ValueId,
    byte_idx_ty: TypeId,
    preds: Vec<SwarPred>,
}

impl FunctionPass for SwarToSimdPass {
    fn name(&self) -> &'static str {
        "swar-to-simd"
    }

    fn run(
        &self,
        func: &mut Function,
        _module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
            || crate::optimize_for_size(cfg.level)
            || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
            || func.blocks.len() < 4
        {
            return Ok(PreservedAnalyses::ALL);
        }

        // O(C) fast reject: Mycroft 8-byte SWAR always tests against `0x8080_8080_8080_8080`.
        let has_hi_mask = func
            .aux_consts
            .iter()
            .any(|c| matches!(*c, ConstData::Int(v) if (v as u64) == SWAR_HI_MASK));
        if !has_hi_mask {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut changed = false;
        let mut transformed_headers: FxHashSet<BlockId> = FxHashSet::default();
        loop {
            let (cfg_info, _dom, loops) = analyses.cfg_dom_loops(func);
            let mut found: Option<SwarLoopMatch> = None;
            for lp in &loops.loops {
                if transformed_headers.contains(&lp.header) {
                    continue;
                }
                if let Some(m) = match_swar_loop(func, cfg_info, lp) {
                    found = Some(m);
                    break;
                }
            }
            let Some(m) = found else {
                break;
            };
            transformed_headers.insert(m.hdr);
            apply_swar_to_simd(func, &m);
            analyses.invalidate(PreservedAnalyses::NONE);
            changed = true;
        }

        if changed {
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

fn const_u64(func: &Function, v: ValueId) -> Option<u64> {
    let (bits, width) = const_int_of(func, v)?;
    (width == 64).then_some(bits as u64)
}

fn as_splat_u8(val: u64) -> Option<u8> {
    let b = (val & 0xff) as u8;
    (val == u64::from(b) * 0x0101_0101_0101_0101).then_some(b)
}

fn def_inst_of(func: &Function, v: ValueId) -> Option<(InstId, Inst)> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let iid = InstId::new(meta.def);
    let inst = *func.insts.get(iid.index())?;
    Some((iid, inst))
}

fn match_not_of(func: &Function, v: ValueId) -> Option<ValueId> {
    let (_, inst) = def_inst_of(func, v)?;
    let ops = func.inst_raw_operands(&inst);
    if inst.op == Opcode::Not && !ops.is_empty() {
        return Some(ValueId::new(ops[0]));
    }
    if inst.op != Opcode::Xor || ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    if const_u64(func, b) == Some(u64::MAX) {
        Some(a)
    } else if const_u64(func, a) == Some(u64::MAX) {
        Some(b)
    } else {
        None
    }
}

fn match_sub_splat(func: &Function, v: ValueId) -> Option<(ValueId, u8)> {
    let (_, inst) = def_inst_of(func, v)?;
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    match inst.op {
        Opcode::Sub => as_splat_u8(const_u64(func, b)?).map(|c| (a, c)),
        Opcode::Add => {
            if let Some(kb) = const_u64(func, b)
                && let Some(c) = as_splat_u8(kb.wrapping_neg())
            {
                Some((a, c))
            } else if let Some(ka) = const_u64(func, a)
                && let Some(c) = as_splat_u8(ka.wrapping_neg())
            {
                Some((b, c))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn match_xor_splat(func: &Function, v: ValueId, word: ValueId) -> Option<u8> {
    if v == word {
        return Some(0);
    }
    let (_, inst) = def_inst_of(func, v)?;
    if inst.op != Opcode::Xor {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    if a == word {
        as_splat_u8(const_u64(func, b)?)
    } else if b == word {
        as_splat_u8(const_u64(func, a)?)
    } else {
        None
    }
}

fn collect_and_factors(func: &Function, v: ValueId, out: &mut Vec<ValueId>, depth: u8) {
    if depth < 8
        && let Some((_, inst)) = def_inst_of(func, v)
        && inst.op == Opcode::And
    {
        let ops = func.inst_raw_operands(&inst);
        if ops.len() >= 2 {
            collect_and_factors(func, ValueId::new(ops[0]), out, depth + 1);
            collect_and_factors(func, ValueId::new(ops[1]), out, depth + 1);
            return;
        }
    }
    out.push(v);
}

fn collect_or_terms(func: &Function, v: ValueId, out: &mut Vec<ValueId>, depth: u8) {
    if depth < 8
        && let Some((_, inst)) = def_inst_of(func, v)
        && inst.op == Opcode::Or
    {
        let ops = func.inst_raw_operands(&inst);
        if ops.len() >= 2 {
            collect_or_terms(func, ValueId::new(ops[0]), out, depth + 1);
            collect_or_terms(func, ValueId::new(ops[1]), out, depth + 1);
            return;
        }
    }
    out.push(v);
}

fn match_swar_term(
    func: &Function,
    term: ValueId,
    word: ValueId,
    has_outer_not_word: bool,
) -> Option<SwarPred> {
    let (sub_val, has_inner_not_x) = if let Some((_, inst)) = def_inst_of(func, term)
        && inst.op == Opcode::And
    {
        let ops = func.inst_raw_operands(&inst);
        if ops.len() < 2 {
            return None;
        }
        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        if let Some(nx) = match_not_of(func, b) {
            (a, Some(nx))
        } else {
            let nx = match_not_of(func, a)?;
            (b, Some(nx))
        }
    } else {
        (term, None)
    };

    let (x, c) = match_sub_splat(func, sub_val)?;
    if c == 0 || c > 0x7f {
        return None;
    }

    if x == word {
        let not_ok = has_inner_not_x == Some(word) || (has_inner_not_x.is_none() && has_outer_not_word);
        return not_ok.then_some(if c == 1 {
            SwarPred::Eq(0)
        } else {
            SwarPred::Lt(c)
        });
    }

    let k = match_xor_splat(func, x, word)?;
    if c != 1 || k > 0x7f {
        return None;
    }
    // Because `k <= 0x7f`, bit 7 of `word ^ k` equals bit 7 of `word`, so `!word` and
    // `!(word ^ k)` have identical high bits in every lane.
    let not_ok = has_inner_not_x == Some(x)
        || has_inner_not_x == Some(word)
        || (has_inner_not_x.is_none() && has_outer_not_word);
    not_ok.then_some(SwarPred::Eq(k))
}

fn match_swar_mask(func: &Function, masked: ValueId, word: ValueId) -> Option<Vec<SwarPred>> {
    if func.value_type(masked) != Some(TypeId::I64) || func.value_type(word) != Some(TypeId::I64) {
        return None;
    }
    let mut factors = Vec::new();
    collect_and_factors(func, masked, &mut factors, 0);

    let mut has_hi_mask = false;
    let mut has_outer_not_word = false;
    let mut body: Option<ValueId> = None;

    for f in factors {
        if const_u64(func, f) == Some(SWAR_HI_MASK) {
            has_hi_mask = true;
        } else if match_not_of(func, f) == Some(word) {
            has_outer_not_word = true;
        } else if body.is_none() {
            body = Some(f);
        } else {
            return None;
        }
    }
    if !has_hi_mask {
        return None;
    }
    let body = body?;

    let mut terms = Vec::new();
    collect_or_terms(func, body, &mut terms, 0);
    if terms.is_empty() || terms.len() > 6 {
        return None;
    }

    let mut preds = Vec::with_capacity(terms.len());
    for term in terms {
        let p = match_swar_term(func, term, word, has_outer_not_word)?;
        if !preds.contains(&p) {
            preds.push(p);
        }
    }
    Some(preds)
}

fn is_pure_loop_op(op: Opcode) -> bool {
    !matches!(
        op,
        Opcode::Call
            | Opcode::IndirectCall
            | Opcode::Invoke
            | Opcode::TailCall
            | Opcode::Store
            | Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::AtomicLoad
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg
            | Opcode::Fence
            | Opcode::InlineAsm
            | Opcode::Trap
            | Opcode::Unreachable
            | Opcode::Load
            | Opcode::VecMaskedLoad
            | Opcode::VecMaskedStore
    )
}

fn match_step_ptr_8(func: &Function, v: ValueId, ptr_phi: ValueId) -> bool {
    let Some((_, inst)) = def_inst_of(func, v) else {
        return false;
    };
    if inst.op != Opcode::PtrOffset {
        return false;
    }
    let ops = func.inst_raw_operands(&inst);
    ops.len() >= 2
        && ValueId::new(ops[0]) == ptr_phi
        && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 8)
}

fn match_step_rem_minus_8(func: &Function, v: ValueId, rem_phi: ValueId) -> bool {
    let Some((_, inst)) = def_inst_of(func, v) else {
        return false;
    };
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return false;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    match inst.op {
        Opcode::Sub => a == rem_phi && const_int_of(func, b).is_some_and(|(c, _)| c == 8),
        Opcode::Add => {
            let is_neg8 = |x: ValueId| {
                const_int_of(func, x).is_some_and(|(c, w)| {
                    crate::passes::util::sign_extend_bits(c, w) == -8
                })
            };
            (a == rem_phi && is_neg8(b)) || (b == rem_phi && is_neg8(a))
        }
        _ => false,
    }
}

fn match_cmp_zero(func: &Function, cond: ValueId) -> Option<(ValueId, bool)> {
    let (_, inst) = def_inst_of(func, cond)?;
    if inst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(inst.aux)?;
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let val = if const_int_of(func, b).is_some_and(|(c, _)| c == 0) {
        a
    } else if const_int_of(func, a).is_some_and(|(c, _)| c == 0) {
        b
    } else {
        return None;
    };
    match pred {
        ICmpPred::Ne => Some((val, true)),
        ICmpPred::Eq => Some((val, false)),
        _ => None,
    }
}

fn match_rem_has_8(func: &Function, cond: ValueId, rem_next: ValueId) -> Option<bool> {
    let (_, inst) = def_inst_of(func, cond)?;
    if inst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(inst.aux)?;
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    if a == rem_next {
        let (c, _) = const_int_of(func, b)?;
        match (pred, c) {
            (ICmpPred::Uge, 8) | (ICmpPred::Ugt, 7) | (ICmpPred::Ne, 0) => Some(true),
            (ICmpPred::Ult, 8) | (ICmpPred::Ule, 7) | (ICmpPred::Eq, 0) => Some(false),
            _ => None,
        }
    } else if b == rem_next {
        let (c, _) = const_int_of(func, a)?;
        match (pred, c) {
            (ICmpPred::Ule, 8) | (ICmpPred::Ult, 7) | (ICmpPred::Ne, 0) => Some(true),
            (ICmpPred::Ugt, 8) | (ICmpPred::Uge, 7) | (ICmpPred::Eq, 0) => Some(false),
            _ => None,
        }
    } else {
        None
    }
}

fn peel_bitcast(func: &Function, mut v: ValueId) -> ValueId {
    for _ in 0..4 {
        if let Some((_, inst)) = def_inst_of(func, v)
            && inst.op == Opcode::Bitcast
            && let Some(&op0) = func.inst_raw_operands(&inst).first()
        {
            v = ValueId::new(op0);
        } else {
            break;
        }
    }
    v
}

fn find_unique_use_in_block(func: &Function, val: ValueId, target_bb: BlockId) -> Option<InstId> {
    let mut found: Option<InstId> = None;
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            if inst_value_uses(func, &func.insts[iid.index()]).contains(&val) {
                if bb != target_bb || found.is_some() {
                    return None;
                }
                found = Some(iid);
            }
        }
    }
    found
}

fn match_swar_loop(
    func: &Function,
    cfg_info: &crate::analysis::CfgInfo,
    lp: &crate::analysis::LoopInfo,
) -> Option<SwarLoopMatch> {
    if !lp.children.is_empty() || lp.blocks.len() != 2 {
        return None;
    }
    let hdr = lp.header;
    let latch = lp.blocks.iter().copied().find(|&b| b != hdr)?;
    let hdr_preds = cfg_info.preds(hdr);
    if hdr_preds.len() != 2 || !hdr_preds.contains(&latch) {
        return None;
    }
    let entry_pred = hdr_preds.iter().copied().find(|&b| b != latch)?;
    let entry_term_id = func.blocks[entry_pred.index()].last_inst;
    if !entry_term_id.is_valid() {
        return None;
    }
    let entry_term = func.insts[entry_term_id.index()];
    let needs_preheader_split = match entry_term.op {
        Opcode::Jump => false,
        Opcode::Branch => {
            let ops = func.inst_raw_operands(&entry_term);
            if ops.len() < 3 {
                return None;
            }
            let (t, f) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
            if t == f || (t != hdr && f != hdr) {
                return None;
            }
            true
        }
        _ => return None,
    };

    // Identify the two induction Phis in `hdr`: `(ptr_phi, rem_phi)`.
    let mut ptr_info: Option<(ValueId, ValueId, ValueId)> = None;
    let mut rem_info: Option<(ValueId, ValueId, ValueId, TypeId)> = None;
    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let inc = func.phi_incomings(&inst);
        if inc.len() != 2 {
            return None;
        }
        let init = inc.iter().find(|&&(b, _)| b == entry_pred)?.1;
        let next = inc.iter().find(|&&(b, _)| b == latch)?.1;
        let ty = func.value_type(inst.result)?;
        if ty == TypeId::PTR && match_step_ptr_8(func, next, inst.result) && ptr_info.is_none() {
            ptr_info = Some((inst.result, init, next));
        } else if ty == TypeId::I64
            && match_step_rem_minus_8(func, next, inst.result)
            && rem_info.is_none()
        {
            rem_info = Some((inst.result, init, next, ty));
        } else {
            return None;
        }
    }
    let (ptr_phi, ptr_init, ptr_next) = ptr_info?;
    let (rem_phi, rem_init, rem_next, rem_ty) = rem_info?;

    // Verify `hdr` has a single non-volatile 8-byte load from `ptr_phi` and no other effects.
    let mut word: Option<ValueId> = None;
    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Load {
            if inst.flags.contains(InstFlags::VOLATILE) || word.is_some() {
                return None;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.is_empty()
                || peel_bitcast(func, ValueId::new(ops[0])) != ptr_phi
                || func.value_type(inst.result) != Some(TypeId::I64)
            {
                return None;
            }
            word = Some(inst.result);
        } else if !is_pure_loop_op(inst.op) {
            return None;
        }
    }
    let word = word?;

    // Verify `latch` is completely pure (no loads, stores, calls).
    for iid in func.block_insts(latch) {
        if !is_pure_loop_op(func.insts[iid.index()].op) {
            return None;
        }
    }

    // Match `hdr` terminator: `Branch(masked != 0, found_bb, latch)` (or `== 0` swapped).
    let hdr_term = func.insts[func.blocks[hdr.index()].last_inst.index()];
    if hdr_term.op != Opcode::Branch {
        return None;
    }
    let hops = func.inst_raw_operands(&hdr_term);
    let (hcond, ht, hf) = (
        ValueId::new(hops[0]),
        BlockId::new(hops[1]),
        BlockId::new(hops[2]),
    );
    let (masked, is_ne) = match_cmp_zero(func, hcond)?;
    let found_bb = if is_ne && hf == latch {
        ht
    } else if !is_ne && ht == latch {
        hf
    } else {
        return None;
    };
    if found_bb == hdr || found_bb == latch || cfg_info.preds(found_bb) != [hdr] {
        return None;
    }
    let preds = match_swar_mask(func, masked, word)?;

    // Match `latch` terminator: `Branch(rem_next >= 8, hdr, done_bb)` (or inverted).
    let latch_term = func.insts[func.blocks[latch.index()].last_inst.index()];
    if latch_term.op != Opcode::Branch {
        return None;
    }
    let lops = func.inst_raw_operands(&latch_term);
    let (lcond, lt, lf) = (
        ValueId::new(lops[0]),
        BlockId::new(lops[1]),
        BlockId::new(lops[2]),
    );
    let true_means_cont = match_rem_has_8(func, lcond, rem_next)?;
    let done_bb = if true_means_cont && lt == hdr {
        lf
    } else if !true_means_cont && lf == hdr {
        lt
    } else {
        return None;
    };
    if done_bb == hdr || done_bb == latch || done_bb == found_bb {
        return None;
    }

    // Collect every value defined inside `{hdr, latch}` and verify ONLY `masked` (via
    // `LShr(Ctz(masked), 3)` in `found_bb`), `ptr_phi`, and `done_bb` Phis for
    // `ptr_next`/`rem_next` escape outside the loop.
    let mut loop_defs: FxHashSet<ValueId> = FxHashSet::default();
    for bb in [hdr, latch] {
        for iid in func.block_insts(bb) {
            let res = func.insts[iid.index()].result;
            if res.is_valid() {
                loop_defs.insert(res);
            }
        }
    }

    let mut ctz_iid: Option<InstId> = None;
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if bb == hdr || bb == latch {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            for u in inst_value_uses(func, &inst) {
                if !loop_defs.contains(&u) {
                    continue;
                }
                if u == masked {
                    if bb != found_bb || inst.op != Opcode::Ctz || ctz_iid.is_some() {
                        return None;
                    }
                    ctz_iid = Some(iid);
                } else if u == ptr_phi {
                    // Valid: `ptr_phi` will be replaced by a merged Phi in `found_bb`,
                    // provided `found_bb` dominates all uses (guaranteed since `preds == [hdr]`
                    // and `ptr_phi` is only live on `hdr -> found_bb` outside the loop).
                    if bb == done_bb {
                        return None;
                    }
                } else if (u == ptr_next || u == rem_next)
                    && bb == done_bb
                    && inst.op == Opcode::Phi
                {
                    // Valid: `done_bb` Phi receives `(simd_tail_chk, s_ptr_next/s_rem_next)`.
                } else {
                    return None;
                }
            }
        }
    }

    let ctz_iid = ctz_iid?;
    let mut ctz_chain = vec![ctz_iid];
    let mut cur_val = func.insts[ctz_iid.index()].result;

    // Follow 0..=2 single-use `Trunc`/`ZExt` casts in `found_bb` (e.g. `u64::trailing_zeros() as usize`)
    // until reaching `LShr(_, 3)` or `UDiv(_, 8)`.
    let mut shr_iid: Option<InstId> = None;
    for _ in 0..3 {
        let next_iid = find_unique_use_in_block(func, cur_val, found_bb)?;
        let inst = func.insts[next_iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::LShr
                if ops.len() >= 2
                    && ValueId::new(ops[0]) == cur_val
                    && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 3) =>
            {
                ctz_chain.push(next_iid);
                shr_iid = Some(next_iid);
                break;
            }
            Opcode::UDiv
                if ops.len() >= 2
                    && ValueId::new(ops[0]) == cur_val
                    && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 8) =>
            {
                ctz_chain.push(next_iid);
                shr_iid = Some(next_iid);
                break;
            }
            Opcode::Trunc | Opcode::ZExt
                if ops.len() == 1
                    && ValueId::new(ops[0]) == cur_val
                    && func.value_type(inst.result).and_then(|t| t.int_bits()).is_some_and(|b| b >= 16) =>
            {
                ctz_chain.push(next_iid);
                cur_val = inst.result;
            }
            _ => return None,
        }
    }
    let shr_iid = shr_iid?;
    let mut byte_idx = func.insts[shr_iid.index()].result;
    // Also absorb a single trailing `ZExt` (e.g. `(tz32 >> 3) as u64`) when present.
    if let Some(zext_iid) = find_unique_use_in_block(func, byte_idx, found_bb) {
        let zinst = func.insts[zext_iid.index()];
        if zinst.op == Opcode::ZExt
            && func.inst_raw_operands(&zinst) == [byte_idx.raw()]
            && func.value_type(zinst.result).and_then(|t| t.int_bits()).is_some_and(|b| b >= 16)
        {
            ctz_chain.push(zext_iid);
            byte_idx = zinst.result;
        }
    }
    let byte_idx_ty = func.value_type(byte_idx)?;
    if byte_idx_ty.int_bits().is_none_or(|b| b < 16) {
        return None;
    }

    Some(SwarLoopMatch {
        entry_pred,
        needs_preheader_split,
        hdr,
        latch,
        found_bb,
        done_bb,
        ptr_phi,
        ptr_init,
        ptr_next,
        rem_phi,
        rem_init,
        rem_next,
        rem_ty,
        masked,
        ctz_chain,
        byte_idx,
        byte_idx_ty,
        preds,
    })
}

#[allow(clippy::too_many_arguments)]
fn append_val(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    flags: InstFlags,
    ty: TypeId,
    vflags: ValueFlags,
    words: &[u32],
    aux: u16,
) -> (InstId, ValueId) {
    let (ops_start, ops_len) = func.push_operands(words);
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), ty, vflags);
    func.append_inst(
        bb,
        Inst {
            op,
            flags,
            result: vid,
            ops_start,
            ops_len,
            aux,
        },
    );
    (iid, vid)
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, val: u128) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(val));
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), ty, ValueFlags::CONST);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    vid
}

fn append_const_vec_splat_u8(func: &mut Function, bb: BlockId, byte: u8) -> ValueId {
    let mut bytes = [0u8; 64];
    bytes[..16].fill(byte);
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Vec { bytes, len: 16 });
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), TypeId::V128_I8, ValueFlags::CONST);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstVec,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    vid
}

fn append_void(func: &mut Function, bb: BlockId, op: Opcode, words: &[u32]) {
    let (ops_start, ops_len) = func.push_operands(words);
    func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

fn insert_const_int_before(
    func: &mut Function,
    before: InstId,
    ty: TypeId,
    val: u128,
) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(val));
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), ty, ValueFlags::CONST);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    vid
}

fn insert_val_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    ty: TypeId,
    words: &[u32],
    aux: u16,
) -> ValueId {
    let (ops_start, ops_len) = func.push_operands(words);
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), ty, ValueFlags::NONE);
    func.insert_inst_before(
        before,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: vid,
            ops_start,
            ops_len,
            aux,
        },
    );
    vid
}

fn move_inst_before(func: &mut Function, iid: InstId, before: InstId) {
    let src_bb = func.inst_links[iid.index()].block;
    let prev = func.inst_links[iid.index()].prev;
    let next = func.inst_links[iid.index()].next;
    if prev.is_valid() {
        func.inst_links[prev.index()].next = next;
    } else {
        func.blocks[src_bb.index()].first_inst = next;
    }
    if next.is_valid() {
        func.inst_links[next.index()].prev = prev;
    } else {
        func.blocks[src_bb.index()].last_inst = prev;
    }

    let dst_bb = func.inst_links[before.index()].block;
    let bprev = func.inst_links[before.index()].prev;
    func.inst_links[iid.index()].block = dst_bb;
    func.inst_links[iid.index()].prev = bprev;
    func.inst_links[iid.index()].next = before;
    func.inst_links[before.index()].prev = iid;
    if bprev.is_valid() {
        func.inst_links[bprev.index()].next = iid;
    } else {
        func.blocks[dst_bb.index()].first_inst = iid;
    }
}

fn emit_phi_at_top(
    func: &mut Function,
    bb: BlockId,
    ty: TypeId,
    incomings: &[(BlockId, ValueId)],
) -> ValueId {
    let mut words = Vec::with_capacity(incomings.len() * 2);
    for &(b, v) in incomings {
        words.push(b.raw());
        words.push(v.raw());
    }
    let (ops_start, ops_len) = func.push_operands(&words);
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), ty, ValueFlags::NONE);
    let inst = Inst {
        op: Opcode::Phi,
        flags: InstFlags::NONE,
        result: vid,
        ops_start,
        ops_len,
        aux: 0,
    };
    let first = func.blocks[bb.index()].first_inst;
    if first.is_valid() {
        func.insert_inst_before(first, inst);
    } else {
        func.append_inst(bb, inst);
    }
    vid
}

fn apply_swar_to_simd(func: &mut Function, m: &SwarLoopMatch) {
    let region = func.blocks[m.hdr.index()].region;
    let cold = func.blocks[m.hdr.index()].cold;

    if m.needs_preheader_split {
        let split_ph = func.create_block();
        func.blocks[split_ph.index()].region = region;
        func.blocks[split_ph.index()].cold = cold;
        append_void(func, split_ph, Opcode::Jump, &[m.hdr.raw()]);
        replace_terminator_target(func, m.entry_pred, m.hdr, split_ph);
        rename_phi_pred(func, m.hdr, m.entry_pred, split_ph);
    }

    let simd_pre = func.create_block();
    let simd_hdr = func.create_block();
    let simd_latch = func.create_block();
    let simd_tail_chk = func.create_block();
    let simd_tail_8b = func.create_block();
    let simd_tail_found = func.create_block();
    let simd_tail_miss = func.create_block();
    let simd_found = func.create_block();
    let scalar_tail_chk = func.create_block();
    let scalar_found = func.create_block();
    for bb in [
        simd_pre,
        simd_hdr,
        simd_latch,
        simd_tail_chk,
        simd_tail_8b,
        simd_tail_found,
        simd_tail_miss,
        simd_found,
        scalar_tail_chk,
        scalar_found,
    ] {
        func.blocks[bb.index()].region = region;
        func.blocks[bb.index()].cold = cold;
    }

    // 1. Peel the first 8-byte GPR SWAR check (`ph -> hdr -> latch`) so short strings
    // (`<= 8` bytes, e.g. JSON keys) stay purely in GPR registers with zero NEON setup
    // or FP->GPR transfer latency. Only after 8 clean bytes (`latch`) with
    // `rem_next >= 16` do we exit into the 16-byte SIMD loop (`simd_pre -> simd_hdr`),
    // keeping `simd_pre` strictly outside any loop (`loop_depth = 0`) so NEON constants
    // never hoist above the 8-byte fast path.

    // Rewrite `m.latch` terminator: `if rem_next >= 16 { goto simd_pre } else { goto scalar_tail_chk }`.
    let latch_term = func.blocks[m.latch.index()].last_inst;
    let c16_latch = insert_const_int_before(func, latch_term, m.rem_ty, 16);
    let has_16_latch = insert_val_before(
        func,
        latch_term,
        Opcode::ICmp,
        TypeId::I1,
        &[m.rem_next.raw(), c16_latch.raw()],
        ICmpPred::Uge as u16,
    );
    let (lb_start, lb_len) =
        func.push_operands(&[has_16_latch.raw(), simd_pre.raw(), scalar_tail_chk.raw()]);
    func.insts[latch_term.index()] = Inst {
        op: Opcode::Branch,
        flags: InstFlags::NONE,
        result: ValueId::INVALID,
        ops_start: lb_start,
        ops_len: lb_len,
        aux: 0,
    };

    // Build `scalar_tail_chk`: `if rem_next >= 8 { goto m.hdr } else { goto m.done_bb }`.
    let c8_st = append_const_int(func, scalar_tail_chk, m.rem_ty, 8);
    let (_, has_8_st) = append_val(
        func,
        scalar_tail_chk,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        ValueFlags::NONE,
        &[m.rem_next.raw(), c8_st.raw()],
        ICmpPred::Uge as u16,
    );
    append_void(
        func,
        scalar_tail_chk,
        Opcode::Branch,
        &[has_8_st.raw(), m.hdr.raw(), m.done_bb.raw()],
    );

    // 2. Build `simd_pre`: hoisted `v128_i8` vector constants -> `Jump(simd_hdr)`.
    let mut vec_consts: Vec<(SwarPred, ValueId)> = Vec::with_capacity(m.preds.len());
    for &p in &m.preds {
        let byte = match p {
            SwarPred::Lt(c) | SwarPred::Eq(c) => c,
        };
        let cv = append_const_vec_splat_u8(func, simd_pre, byte);
        vec_consts.push((p, cv));
    }
    let c0_i16 = append_const_int(func, simd_pre, TypeId::I16, 0);
    let c16_simd = append_const_int(func, simd_pre, m.rem_ty, 16);
    let c8_simd = append_const_int(func, simd_pre, m.rem_ty, 8);
    append_void(func, simd_pre, Opcode::Jump, &[simd_hdr.raw()]);

    // 3. Build `simd_hdr`: Phis, 16B load, vector comparisons, `VecMovemask -> i16`, branch.
    let (s_ptr_iid, s_ptr) = append_val(
        func,
        simd_hdr,
        Opcode::Phi,
        InstFlags::NONE,
        TypeId::PTR,
        ValueFlags::NONE,
        &[simd_pre.raw(), m.ptr_next.raw()],
        0,
    );
    let (s_rem_iid, s_rem) = append_val(
        func,
        simd_hdr,
        Opcode::Phi,
        InstFlags::NONE,
        m.rem_ty,
        ValueFlags::NONE,
        &[simd_pre.raw(), m.rem_next.raw()],
        0,
    );
    let (_, vec_val) = append_val(
        func,
        simd_hdr,
        Opcode::Load,
        InstFlags::NONE,
        TypeId::V128_I8,
        ValueFlags::NONE,
        &[s_ptr.raw(), 1],
        0,
    );
    let mut acc_mask: Option<ValueId> = None;
    for &(pred, cv) in &vec_consts {
        let cmp = match pred {
            SwarPred::Lt(_) => append_val(
                func,
                simd_hdr,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::V128_I8,
                ValueFlags::NONE,
                &[vec_val.raw(), cv.raw()],
                ICmpPred::Ult as u16,
            )
            .1,
            SwarPred::Eq(_) => append_val(
                func,
                simd_hdr,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::V128_I8,
                ValueFlags::NONE,
                &[vec_val.raw(), cv.raw()],
                ICmpPred::Eq as u16,
            )
            .1,
        };
        acc_mask = Some(match acc_mask {
            None => cmp,
            Some(prev) => append_val(
                func,
                simd_hdr,
                Opcode::Or,
                InstFlags::NONE,
                TypeId::V128_I8,
                ValueFlags::NONE,
                &[prev.raw(), cmp.raw()],
                0,
            )
            .1,
        });
    }
    let mask_vec = acc_mask.expect("at least one SWAR predicate");
    let (_, mm) = append_val(
        func,
        simd_hdr,
        Opcode::VecMovemask,
        InstFlags::NONE,
        TypeId::I16,
        ValueFlags::NONE,
        &[mask_vec.raw()],
        0,
    );
    let (_, hit) = append_val(
        func,
        simd_hdr,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        ValueFlags::NONE,
        &[mm.raw(), c0_i16.raw()],
        ICmpPred::Ne as u16,
    );
    append_void(
        func,
        simd_hdr,
        Opcode::Branch,
        &[hit.raw(), simd_found.raw(), simd_latch.raw()],
    );

    // 4. Build `simd_latch`: step by 16, loop while `s_rem_next >= 16`.
    let (_, s_ptr_next) = append_val(
        func,
        simd_latch,
        Opcode::PtrOffset,
        InstFlags::NONE,
        TypeId::PTR,
        ValueFlags::NONE,
        &[s_ptr.raw(), c16_simd.raw()],
        0,
    );
    let (_, s_rem_next) = append_val(
        func,
        simd_latch,
        Opcode::Sub,
        InstFlags::NONE,
        m.rem_ty,
        ValueFlags::NONE,
        &[s_rem.raw(), c16_simd.raw()],
        0,
    );
    let (_, more16) = append_val(
        func,
        simd_latch,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        ValueFlags::NONE,
        &[s_rem_next.raw(), c16_simd.raw()],
        ICmpPred::Uge as u16,
    );
    append_void(
        func,
        simd_latch,
        Opcode::Branch,
        &[more16.raw(), simd_hdr.raw(), simd_tail_chk.raw()],
    );

    // Complete `simd_hdr` Phi backedges.
    for (phi_iid, back_val) in [(s_ptr_iid, s_ptr_next), (s_rem_iid, s_rem_next)] {
        let mut words: Vec<u32> = func.inst_raw_operands(&func.insts[phi_iid.index()]).to_vec();
        words.push(simd_latch.raw());
        words.push(back_val.raw());
        let (ops_start, ops_len) = func.push_operands(&words);
        func.insts[phi_iid.index()].ops_start = ops_start;
        func.insts[phi_iid.index()].ops_len = ops_len;
    }

    // 5. Build `simd_tail_chk`: since `s_rem_next < 16`, if `s_rem_next >= 8` check the
    // single remaining 8-byte word in acyclic `simd_tail_8b`, else jump to `done_bb`.
    let (_, more8) = append_val(
        func,
        simd_tail_chk,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        ValueFlags::NONE,
        &[s_rem_next.raw(), c8_simd.raw()],
        ICmpPred::Uge as u16,
    );
    append_void(
        func,
        simd_tail_chk,
        Opcode::Branch,
        &[more8.raw(), simd_tail_8b.raw(), m.done_bb.raw()],
    );

    // 5b. Build non-looping `simd_tail_8b` (8B Mycroft SWAR check at `s_ptr_next`).
    let (_, t_word) = append_val(
        func,
        simd_tail_8b,
        Opcode::Load,
        InstFlags::NONE,
        TypeId::I64,
        ValueFlags::NONE,
        &[s_ptr_next.raw(), 1],
        0,
    );
    let tc_ff = append_const_int(func, simd_tail_8b, TypeId::I64, u128::from(u64::MAX));
    let tc_80 = append_const_int(func, simd_tail_8b, TypeId::I64, u128::from(SWAR_HI_MASK));
    let tc_0 = append_const_int(func, simd_tail_8b, TypeId::I64, 0);
    let tc_01 = m
        .preds
        .iter()
        .any(|p| matches!(p, SwarPred::Eq(_)))
        .then(|| append_const_int(func, simd_tail_8b, TypeId::I64, 0x0101_0101_0101_0101));
    let (_, t_not_w) = append_val(
        func,
        simd_tail_8b,
        Opcode::Xor,
        InstFlags::NONE,
        TypeId::I64,
        ValueFlags::NONE,
        &[t_word.raw(), tc_ff.raw()],
        0,
    );
    let (_, t_nw_hi) = append_val(
        func,
        simd_tail_8b,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I64,
        ValueFlags::NONE,
        &[t_not_w.raw(), tc_80.raw()],
        0,
    );
    let mut t_acc: Option<ValueId> = None;
    for &pred in &m.preds {
        let term = match pred {
            SwarPred::Lt(c) => {
                let cc = append_const_int(
                    func,
                    simd_tail_8b,
                    TypeId::I64,
                    u128::from(u64::from(c) * 0x0101_0101_0101_0101),
                );
                append_val(
                    func,
                    simd_tail_8b,
                    Opcode::Sub,
                    InstFlags::NONE,
                    TypeId::I64,
                    ValueFlags::NONE,
                    &[t_word.raw(), cc.raw()],
                    0,
                )
                .1
            }
            SwarPred::Eq(0) => append_val(
                func,
                simd_tail_8b,
                Opcode::Sub,
                InstFlags::NONE,
                TypeId::I64,
                ValueFlags::NONE,
                &[t_word.raw(), tc_01.unwrap().raw()],
                0,
            )
            .1,
            SwarPred::Eq(k) => {
                let ck = append_const_int(
                    func,
                    simd_tail_8b,
                    TypeId::I64,
                    u128::from(u64::from(k) * 0x0101_0101_0101_0101),
                );
                let (_, xk) = append_val(
                    func,
                    simd_tail_8b,
                    Opcode::Xor,
                    InstFlags::NONE,
                    TypeId::I64,
                    ValueFlags::NONE,
                    &[t_word.raw(), ck.raw()],
                    0,
                );
                append_val(
                    func,
                    simd_tail_8b,
                    Opcode::Sub,
                    InstFlags::NONE,
                    TypeId::I64,
                    ValueFlags::NONE,
                    &[xk.raw(), tc_01.unwrap().raw()],
                    0,
                )
                .1
            }
        };
        t_acc = Some(match t_acc {
            None => term,
            Some(prev) => append_val(
                func,
                simd_tail_8b,
                Opcode::Or,
                InstFlags::NONE,
                TypeId::I64,
                ValueFlags::NONE,
                &[prev.raw(), term.raw()],
                0,
            )
            .1,
        });
    }
    let (_, t_masked) = append_val(
        func,
        simd_tail_8b,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I64,
        ValueFlags::NONE,
        &[t_nw_hi.raw(), t_acc.expect("at least one SWAR predicate").raw()],
        0,
    );
    let (_, t_hit) = append_val(
        func,
        simd_tail_8b,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        ValueFlags::NONE,
        &[t_masked.raw(), tc_0.raw()],
        ICmpPred::Ne as u16,
    );
    append_void(
        func,
        simd_tail_8b,
        Opcode::Branch,
        &[t_hit.raw(), simd_tail_found.raw(), simd_tail_miss.raw()],
    );

    // Build `simd_tail_found`: `Ctz(t_masked) >> 3` -> `Jump(found_bb)`.
    let (_, t_tz) = append_val(
        func,
        simd_tail_found,
        Opcode::Ctz,
        InstFlags::NONE,
        TypeId::I64,
        ValueFlags::NONE,
        &[t_masked.raw()],
        0,
    );
    let tc_3 = append_const_int(func, simd_tail_found, TypeId::I64, 3);
    let (_, t_bidx64) = append_val(
        func,
        simd_tail_found,
        Opcode::LShr,
        InstFlags::NONE,
        TypeId::I64,
        ValueFlags::NONE,
        &[t_tz.raw(), tc_3.raw()],
        0,
    );
    let t_byte_idx = match m.byte_idx_ty {
        TypeId::I64 => t_bidx64,
        other => append_val(
            func,
            simd_tail_found,
            Opcode::Trunc,
            InstFlags::NONE,
            other,
            ValueFlags::NONE,
            &[t_bidx64.raw()],
            0,
        )
        .1,
    };
    append_void(func, simd_tail_found, Opcode::Jump, &[m.found_bb.raw()]);

    // Build `simd_tail_miss`: advance by 8 -> `Jump(done_bb)`.
    let (_, t_ptr_next) = append_val(
        func,
        simd_tail_miss,
        Opcode::PtrOffset,
        InstFlags::NONE,
        TypeId::PTR,
        ValueFlags::NONE,
        &[s_ptr_next.raw(), c8_simd.raw()],
        0,
    );
    let (_, t_rem_next) = append_val(
        func,
        simd_tail_miss,
        Opcode::Sub,
        InstFlags::NONE,
        m.rem_ty,
        ValueFlags::NONE,
        &[s_rem_next.raw(), c8_simd.raw()],
        0,
    );
    append_void(func, simd_tail_miss, Opcode::Jump, &[m.done_bb.raw()]);

    // Wire `done_bb` Phis: rename `(m.latch, v)` -> `(scalar_tail_chk, v)` and add
    // `(simd_tail_chk, simd_v)` and `(simd_tail_miss, tail_v)`.
    let done_phis: Vec<InstId> = func
        .block_insts(m.done_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_iid in done_phis {
        let inst = func.insts[phi_iid.index()];
        let inc = func.phi_incomings(&inst);
        if let Some(&(_, latch_v)) = inc.iter().find(|&&(b, _)| b == m.latch) {
            let (simd_v, tail_v) = if latch_v == m.ptr_next {
                (s_ptr_next, t_ptr_next)
            } else if latch_v == m.rem_next {
                (s_rem_next, t_rem_next)
            } else {
                (latch_v, latch_v)
            };
            let mut words: Vec<u32> = func.inst_raw_operands(&inst).to_vec();
            for pair in words.as_chunks_mut::<2>().0 {
                if pair[0] == m.latch.raw() {
                    pair[0] = scalar_tail_chk.raw();
                }
            }
            words.push(simd_tail_chk.raw());
            words.push(simd_v.raw());
            words.push(simd_tail_miss.raw());
            words.push(tail_v.raw());
            let (ops_start, ops_len) = func.push_operands(&words);
            func.insts[phi_iid.index()].ops_start = ops_start;
            func.insts[phi_iid.index()].ops_len = ops_len;
        }
    }

    // 6. Update `hdr` Phis: `(latch, next) -> (scalar_tail_chk, next)`; `(ph, init)` stays direct.
    let hdr_phis: Vec<InstId> = func
        .block_insts(m.hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_iid in hdr_phis {
        let mut words: Vec<u32> = func.inst_raw_operands(&func.insts[phi_iid.index()]).to_vec();
        for pair in words.as_chunks_mut::<2>().0 {
            if pair[0] == m.latch.raw() {
                pair[0] = scalar_tail_chk.raw();
            }
        }
        let (ops_start, ops_len) = func.push_operands(&words);
        func.insts[phi_iid.index()].ops_start = ops_start;
        func.insts[phi_iid.index()].ops_len = ops_len;
    }

    // 7. Build `simd_found` (`Ctz(mm: i16)` cast to `byte_idx_ty`) -> `Jump(found_bb)`.
    let (_, tz_simd_i16) = append_val(
        func,
        simd_found,
        Opcode::Ctz,
        InstFlags::NONE,
        TypeId::I16,
        ValueFlags::NONE,
        &[mm.raw()],
        0,
    );
    let simd_byte_idx = match m.byte_idx_ty {
        TypeId::I16 => tz_simd_i16,
        other => append_val(
            func,
            simd_found,
            Opcode::ZExt,
            InstFlags::NONE,
            other,
            ValueFlags::NONE,
            &[tz_simd_i16.raw()],
            0,
        )
        .1,
    };
    append_void(func, simd_found, Opcode::Jump, &[m.found_bb.raw()]);

    // 8. Build `scalar_found`: move the `ctz -> [casts] -> shr(_, 3) -> [zext]` chain
    // from `found_bb` into `scalar_found` (cloning any `found_bb`-local shift constant
    // so dominance holds), redirect `hdr -> found_bb` to `hdr -> scalar_found -> found_bb`,
    // and merge `(found_ptr, found_byte_idx)` via Phis at top of `found_bb`.
    append_void(func, scalar_found, Opcode::Jump, &[m.found_bb.raw()]);
    let sf_term = func.blocks[scalar_found.index()].last_inst;
    for &ciid in &m.ctz_chain {
        let inst = func.insts[ciid.index()];
        if matches!(inst.op, Opcode::LShr | Opcode::UDiv) {
            let ops = func.inst_raw_operands(&inst).to_vec();
            if ops.len() >= 2
                && let Some((cval, _)) = const_int_of(func, ValueId::new(ops[1]))
                && let Some(cty) = func.value_type(ValueId::new(ops[1]))
                && let Some((k_iid, _)) = def_inst_of(func, ValueId::new(ops[1]))
                && func.inst_links[k_iid.index()].block == m.found_bb
            {
                let fresh_c = insert_const_int_before(func, sf_term, cty, cval);
                let mut new_ops = ops;
                new_ops[1] = fresh_c.raw();
                let (s, l) = func.push_operands(&new_ops);
                func.insts[ciid.index()].ops_start = s;
                func.insts[ciid.index()].ops_len = l;
            }
        }
        move_inst_before(func, ciid, sf_term);
    }
    replace_terminator_target(func, m.hdr, m.found_bb, scalar_found);
    let pre_found_phis: Vec<InstId> = func
        .block_insts(m.found_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_iid in pre_found_phis {
        let inst = func.insts[phi_iid.index()];
        let inc = func.phi_incomings(&inst);
        if let Some(&(_, hdr_v)) = inc.iter().find(|&&(b, _)| b == m.hdr) {
            let (sv, tv) = if hdr_v == m.ptr_phi {
                (s_ptr, s_ptr_next)
            } else {
                (hdr_v, hdr_v)
            };
            let mut words: Vec<u32> = func.inst_raw_operands(&inst).to_vec();
            for pair in words.as_chunks_mut::<2>().0 {
                if pair[0] == m.hdr.raw() {
                    pair[0] = scalar_found.raw();
                }
            }
            words.push(simd_found.raw());
            words.push(sv.raw());
            words.push(simd_tail_found.raw());
            words.push(tv.raw());
            let (ops_start, ops_len) = func.push_operands(&words);
            func.insts[phi_iid.index()].ops_start = ops_start;
            func.insts[phi_iid.index()].ops_len = ops_len;
        }
    }

    // Replace outside uses of `ptr_phi` and `byte_idx` with merged Phis in `found_bb`.
    let merged_ptr = emit_phi_at_top(
        func,
        m.found_bb,
        TypeId::PTR,
        &[
            (scalar_found, m.ptr_phi),
            (simd_found, s_ptr),
            (simd_tail_found, s_ptr_next),
        ],
    );
    let merged_idx = emit_phi_at_top(
        func,
        m.found_bb,
        m.byte_idx_ty,
        &[
            (scalar_found, m.byte_idx),
            (simd_found, simd_byte_idx),
            (simd_tail_found, t_byte_idx),
        ],
    );

    // Replace all outside uses of `m.ptr_phi` and `m.byte_idx` safely via `replace_use_in_inst`
    // (never raw operand-pool scanning, which would corrupt `SlotId`/`BlockId` operands whose
    // raw index happens to equal `ptr_phi.raw()`).
    let merged_idx_iid = InstId::new(func.values[merged_idx.index()].def);
    let merged_ptr_iid = InstId::new(func.values[merged_ptr.index()].def);
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if bb == m.hdr
            || bb == m.latch
            || bb == scalar_found
            || bb == scalar_tail_chk
            || bb == simd_pre
            || bb == simd_hdr
            || bb == simd_latch
            || bb == simd_tail_chk
            || bb == simd_tail_8b
            || bb == simd_tail_found
            || bb == simd_tail_miss
            || bb == simd_found
        {
            continue;
        }
        let iids: Vec<InstId> = func.block_insts(bb).collect();
        for iid in iids {
            if iid == merged_idx_iid || iid == merged_ptr_iid {
                continue;
            }
            replace_use_in_inst(func, iid, m.ptr_phi, merged_ptr);
            replace_use_in_inst(func, iid, m.byte_idx, merged_idx);
        }
    }
    super::scan_unroll_short::mark_swar_found_escape_cold(func, m.found_bb);
    let _ = (replace_all_uses_with, m.masked, m.ptr_init, m.rem_init, m.rem_phi);
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InstFlags, InterpConfig, InterpStatus, InterpValue, Interpreter,
        ModuleBuilder, Opcode, TargetSpec, TypeId, verify_module,
    };
    use wz_target::OptLevel;

    use super::SwarToSimdPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    fn build_swar_scan_module(factored_not: bool) -> (wz_ir::Module, wz_ir::FuncId) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        // fn scan(buf: *const u8, len: u64) -> u64 (first index < 0x20 or '"' or '\\', else len & !7)
        let fid = mb.declare_function(
            "swar_scan",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let latch = fb.create_block();
            let found = fb.create_block();
            let done = fb.create_block();

            let base = fb.param(0);
            let len = fb.param(1);

            fb.switch_to_block(entry);
            let c_mask8 = fb.const_int(TypeId::I64, !7u64 as u128);
            let rem0 = fb.binop(Opcode::And, InstFlags::NONE, len, c_mask8);
            let c0 = fb.const_int(TypeId::I64, 0);
            let is_zero = fb.icmp(ICmpPred::Eq, rem0, c0);
            fb.branch(is_zero, done, ph);

            fb.switch_to_block(ph);
            let c_20 = fb.const_int(TypeId::I64, 0x2020_2020_2020_2020);
            let c_01 = fb.const_int(TypeId::I64, 0x0101_0101_0101_0101);
            let c_22 = fb.const_int(TypeId::I64, 0x2222_2222_2222_2222);
            let c_5c = fb.const_int(TypeId::I64, 0x5c5c_5c5c_5c5c_5c5c);
            let c_80 = fb.const_int(TypeId::I64, 0x8080_8080_8080_8080);
            let c_ff = fb.const_int(TypeId::I64, u64::MAX as u128);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c3 = fb.const_int(TypeId::I64, 3);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (p_phi, ptr) = fb.phi(TypeId::PTR, &[(ph, base)]);
            let (r_phi, rem) = fb.phi(TypeId::I64, &[(ph, rem0)]);
            let w = fb.load(ptr, TypeId::I64, 1);
            let not_w = fb.binop(Opcode::Xor, InstFlags::NONE, w, c_ff);
            let sub_ctrl = fb.binop(Opcode::Sub, InstFlags::NONE, w, c_20);
            let xq = fb.binop(Opcode::Xor, InstFlags::NONE, w, c_22);
            let sub_q = fb.binop(Opcode::Sub, InstFlags::NONE, xq, c_01);
            let xb = fb.binop(Opcode::Xor, InstFlags::NONE, w, c_5c);
            let sub_b = fb.binop(Opcode::Sub, InstFlags::NONE, xb, c_01);
            let masked = if factored_not {
                let o1 = fb.binop(Opcode::Or, InstFlags::NONE, sub_ctrl, sub_q);
                let o2 = fb.binop(Opcode::Or, InstFlags::NONE, o1, sub_b);
                let nw_hi = fb.binop(Opcode::And, InstFlags::NONE, not_w, c_80);
                fb.binop(Opcode::And, InstFlags::NONE, nw_hi, o2)
            } else {
                let not_xq = fb.binop(Opcode::Xor, InstFlags::NONE, xq, c_ff);
                let not_xb = fb.binop(Opcode::Xor, InstFlags::NONE, xb, c_ff);
                let t1 = fb.binop(Opcode::And, InstFlags::NONE, sub_ctrl, not_w);
                let t2 = fb.binop(Opcode::And, InstFlags::NONE, sub_q, not_xq);
                let t3 = fb.binop(Opcode::And, InstFlags::NONE, sub_b, not_xb);
                let o1 = fb.binop(Opcode::Or, InstFlags::NONE, t1, t2);
                let o2 = fb.binop(Opcode::Or, InstFlags::NONE, o1, t3);
                fb.binop(Opcode::And, InstFlags::NONE, o2, c_80)
            };
            let hit = fb.icmp(ICmpPred::Ne, masked, c0);
            fb.branch(hit, found, latch);

            fb.switch_to_block(latch);
            let ptr_next = fb.ptr_offset(ptr, c8);
            let rem_next = fb.binop(Opcode::Sub, InstFlags::NONE, rem, c8);
            fb.add_phi_incoming(p_phi, latch, ptr_next);
            fb.add_phi_incoming(r_phi, latch, rem_next);
            let cont = fb.icmp(ICmpPred::Uge, rem_next, c8);
            fb.branch(cont, hdr, done);

            fb.switch_to_block(found);
            let p_i = fb.cast(Opcode::PtrToInt, ptr, TypeId::I64);
            let b_i = fb.cast(Opcode::PtrToInt, base, TypeId::I64);
            let off = fb.binop(Opcode::Sub, InstFlags::NONE, p_i, b_i);
            let tz = fb.unop(Opcode::Ctz, InstFlags::NONE, masked);
            let bidx = fb.binop(Opcode::LShr, InstFlags::NONE, tz, c3);
            let res = fb.binop(Opcode::Add, InstFlags::NONE, off, bidx);
            fb.ret(&[res]);

            fb.switch_to_block(done);
            fb.ret(&[rem0]);
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        (m, fid)
    }

    #[test]
    fn swar_to_simd_is_bit_exact_across_lengths_and_escape_positions() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for factored in [false, true] {
            let (orig, fid) = build_swar_scan_module(factored);
            let mut opt = orig.clone();
            let mut pipe =
                OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
            pipe.add_function_pass(SwarToSimdPass);
            pipe.run_module(&mut opt, None).unwrap();
            verify_module(&opt).unwrap();

            let f = opt.defined_func(fid).unwrap();
            assert!(
                f.insts.iter().any(|i| i.op == Opcode::VecMovemask),
                "expected SwarToSimdPass to emit 16-byte SIMD VecMovemask (factored={factored})"
            );

            // Exhaustively verify lengths 0..=48, all special bytes, and high UTF-8 bytes.
            for len in 0usize..=48 {
                let mut buf = vec![b'a'; len];
                if len >= 3 {
                    buf[1] = 0xc3;
                    buf[2] = 0xa9; // UTF-8 'é' (>= 0x80, must NOT match!)
                }
                for pos in 0..=len {
                    for &special in &[0x00u8, 0x0a, 0x1f, b'"', b'\\', 0x20, 0x7f, 0x80, 0xff] {
                        let mut case = buf.clone();
                        if pos < len {
                            case[pos] = special;
                        }
                        let run_on = |m: &wz_ir::Module| -> u64 {
                            let mut interp = Interpreter::new(m, InterpConfig::default());
                            let pad = if case.is_empty() { vec![0u8] } else { case.clone() };
                            let ptr = interp.memory_mut().alloc_external(&pad, 1, false);
                            let out = interp
                                .run(
                                    fid,
                                    &[InterpValue::Ptr(ptr), InterpValue::i64(len as i64)],
                                )
                                .unwrap();
                            match out.status {
                                InterpStatus::Returned(vals) => match vals[0] {
                                    InterpValue::Int { bits, .. } => bits as u64,
                                    _ => panic!("expected int"),
                                },
                                other => panic!("unexpected status: {other:?}"),
                            }
                        };
                        let expected = run_on(&orig);
                        let actual = run_on(&opt);
                        assert_eq!(
                            actual, expected,
                            "mismatch factored={factored} len={len} pos={pos} byte={special:#x}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn swar_to_simd_handles_branch_preheader_and_trunc_zext_ctz() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "swar_branch_preheader",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let latch = fb.create_block();
            let found = fb.create_block();
            let done = fb.create_block();

            let base = fb.param(0);
            let len = fb.param(1);

            fb.switch_to_block(entry);
            let c_mask8 = fb.const_int(TypeId::I64, !7u64 as u128);
            let rem0 = fb.binop(Opcode::And, InstFlags::NONE, len, c_mask8);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c_20 = fb.const_int(TypeId::I64, 0x2020_2020_2020_2020);
            let c_01 = fb.const_int(TypeId::I64, 0x0101_0101_0101_0101);
            let c_22 = fb.const_int(TypeId::I64, 0x2222_2222_2222_2222);
            let c_5c = fb.const_int(TypeId::I64, 0x5c5c_5c5c_5c5c_5c5c);
            let c_80 = fb.const_int(TypeId::I64, 0x8080_8080_8080_8080);
            let c_ff = fb.const_int(TypeId::I64, u64::MAX as u128);
            let c8 = fb.const_int(TypeId::I64, 8);
            let is_zero = fb.icmp(ICmpPred::Eq, rem0, c0);
            // Directly branch from `entry` into `hdr` (no dedicated `Jump` preheader!).
            fb.branch(is_zero, done, hdr);

            fb.switch_to_block(hdr);
            let (p_phi, ptr) = fb.phi(TypeId::PTR, &[(entry, base)]);
            let (r_phi, rem) = fb.phi(TypeId::I64, &[(entry, rem0)]);
            let w = fb.load(ptr, TypeId::I64, 1);
            let not_w = fb.binop(Opcode::Xor, InstFlags::NONE, w, c_ff);
            let sub_ctrl = fb.binop(Opcode::Sub, InstFlags::NONE, w, c_20);
            let xq = fb.binop(Opcode::Xor, InstFlags::NONE, w, c_22);
            let sub_q = fb.binop(Opcode::Sub, InstFlags::NONE, xq, c_01);
            let xb = fb.binop(Opcode::Xor, InstFlags::NONE, w, c_5c);
            let sub_b = fb.binop(Opcode::Sub, InstFlags::NONE, xb, c_01);
            let o1 = fb.binop(Opcode::Or, InstFlags::NONE, sub_ctrl, sub_q);
            let o2 = fb.binop(Opcode::Or, InstFlags::NONE, o1, sub_b);
            let nw_hi = fb.binop(Opcode::And, InstFlags::NONE, not_w, c_80);
            let masked = fb.binop(Opcode::And, InstFlags::NONE, nw_hi, o2);
            let hit = fb.icmp(ICmpPred::Ne, masked, c0);
            fb.branch(hit, found, latch);

            fb.switch_to_block(latch);
            let ptr_next = fb.ptr_offset(ptr, c8);
            let rem_next = fb.binop(Opcode::Sub, InstFlags::NONE, rem, c8);
            fb.add_phi_incoming(p_phi, latch, ptr_next);
            fb.add_phi_incoming(r_phi, latch, rem_next);
            let cont = fb.icmp(ICmpPred::Uge, rem_next, c8);
            fb.branch(cont, hdr, done);

            fb.switch_to_block(found);
            let p_i = fb.cast(Opcode::PtrToInt, ptr, TypeId::I64);
            let b_i = fb.cast(Opcode::PtrToInt, base, TypeId::I64);
            let off = fb.binop(Opcode::Sub, InstFlags::NONE, p_i, b_i);
            let tz64 = fb.unop(Opcode::Ctz, InstFlags::NONE, masked);
            let tz32 = fb.cast(Opcode::Trunc, tz64, TypeId::I32);
            let c3_32 = fb.const_int(TypeId::I32, 3);
            let bidx32 = fb.binop(Opcode::LShr, InstFlags::NONE, tz32, c3_32);
            let bidx64 = fb.cast(Opcode::ZExt, bidx32, TypeId::I64);
            let res = fb.binop(Opcode::Add, InstFlags::NONE, off, bidx64);
            fb.ret(&[res]);

            fb.switch_to_block(done);
            fb.ret(&[rem0]);
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SwarToSimdPass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();

        let f = opt.defined_func(fid).unwrap();
        assert!(
            f.insts.iter().any(|i| i.op == Opcode::VecMovemask),
            "Branch preheader + Trunc/LShr/ZExt Ctz must emit 16-byte SIMD VecMovemask"
        );
        for len in [0usize, 7, 8, 15, 16, 17, 24, 31, 32, 40] {
            for pos in [0, 3, 7, 8, 15, 16, 23, 31, len] {
                let mut case = vec![b'x'; len];
                if pos < len {
                    case[pos] = b'"';
                }
                let run_on = |m: &wz_ir::Module| -> u64 {
                    let mut interp = Interpreter::new(m, InterpConfig::default());
                    let pad = if case.is_empty() { vec![0u8] } else { case.clone() };
                    let ptr = interp.memory_mut().alloc_external(&pad, 1, false);
                    let out = interp
                        .run(fid, &[InterpValue::Ptr(ptr), InterpValue::i64(len as i64)])
                        .unwrap();
                    match out.status {
                        InterpStatus::Returned(vals) => match vals[0] {
                            InterpValue::Int { bits, .. } => bits as u64,
                            _ => panic!("expected int"),
                        },
                        other => panic!("unexpected status: {other:?}"),
                    }
                };
                assert_eq!(run_on(&opt), run_on(&orig), "len={len} pos={pos}");
            }
        }
    }

    #[test]
    fn swar_to_simd_preserves_slot_addr_when_slot_id_collides_with_ptr_phi() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "swar_slot_collision",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let buf = fb.param(0);
            let len = fb.param(1);
            // Allocate enough stack slots so a valid `SlotId` equals `ptr_phi.raw()`.
            let mut slots = Vec::new();
            for _ in 0..32 {
                slots.push(fb.create_slot(8, 8));
            }
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let latch = fb.create_block();
            let found = fb.create_block();
            let done = fb.create_block();

            fb.switch_to_block(entry);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c_quote = fb.const_int(TypeId::I64, 0x2222_2222_2222_2222);
            let c_ones = fb.const_int(TypeId::I64, 0x0101_0101_0101_0101);
            let c_hi = fb.const_int(TypeId::I64, 0x8080_8080_8080_8080);
            let ok0 = fb.icmp(ICmpPred::Uge, len, c8);
            fb.branch(ok0, hdr, done);

            fb.switch_to_block(hdr);
            let (p_iid, p_phi) = fb.phi(TypeId::PTR, &[(entry, buf)]);
            let (r_iid, r_phi) = fb.phi(TypeId::I64, &[(entry, len)]);
            let word = fb.load(p_phi, TypeId::I64, 1);
            let xq = fb.binop(Opcode::Xor, InstFlags::NONE, word, c_quote);
            let sub = fb.binop(Opcode::Sub, InstFlags::NONE, xq, c_ones);
            let nword = fb.unop(Opcode::Not, InstFlags::NONE, word);
            let m1 = fb.binop(Opcode::And, InstFlags::NONE, sub, nword);
            let masked = fb.binop(Opcode::And, InstFlags::NONE, m1, c_hi);
            let hit = fb.icmp(ICmpPred::Ne, masked, c0);
            fb.branch(hit, found, latch);

            fb.switch_to_block(latch);
            let p_next = fb.ptr_offset(p_phi, c8);
            let r_next = fb.binop(Opcode::Sub, InstFlags::NONE, r_phi, c8);
            fb.add_phi_incoming(p_iid, latch, p_next);
            fb.add_phi_incoming(r_iid, latch, r_next);
            let more = fb.icmp(ICmpPred::Uge, r_next, c8);
            fb.branch(more, hdr, done);

            fb.switch_to_block(found);
            // Reference the stack slot whose raw index collides with `p_phi.raw()`.
            let col_slot = slots[(p_phi.raw() as usize).min(slots.len() - 1)];
            let sp = fb.addr_of_slot(col_slot);
            let b_i = fb.cast(Opcode::PtrToInt, buf, TypeId::I64);
            let p_i = fb.cast(Opcode::PtrToInt, p_phi, TypeId::I64);
            let off = fb.binop(Opcode::Sub, InstFlags::NONE, p_i, b_i);
            let tz = fb.unop(Opcode::Ctz, InstFlags::NONE, masked);
            let c3 = fb.const_int(TypeId::I64, 3);
            let bidx = fb.binop(Opcode::LShr, InstFlags::NONE, tz, c3);
            let res = fb.binop(Opcode::Add, InstFlags::NONE, off, bidx);
            fb.store(sp, res, 8);
            let loaded = fb.load(sp, TypeId::I64, 8);
            fb.ret(&[loaded]);

            fb.switch_to_block(done);
            fb.ret(&[len]);
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SwarToSimdPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).expect("AddrOfSlot operand must never be rewritten as a ValueId");
    }
}
