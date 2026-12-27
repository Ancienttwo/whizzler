//! Guard small constant-count checked fills and lower the fast path to a
//! straight-line sequence of 128-bit NEON stores (paired into `stp q, q` by
//! the AArch64 emitter).
//!
//! When the buffer pointer and/or slice length are reloaded inside the loop
//! from loop-invariant addresses, the guard reloads them in their exact
//! original order and verifies `len >= N`. Every metadata word must
//! be disjoint from the filled bytes, even for differently tagged views.
//! Any failed guard falls back to the original scalar loop.

use super::*;
use crate::analysis::DomTree;
use crate::passes::util::unlink_inst_clean;
use wz_ir::FunctionBuilder;

const WORD_BYTES: u64 = 8;
const MIN_TOTAL_BYTES: u64 = 32;
const MAX_TOTAL_BYTES: u64 = 512;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LoadRole {
    Base,
    Len,
}

#[derive(Clone, Copy)]
struct MetaLoad {
    role: LoadRole,
    addr: ValueId,
    align: u32,
}

#[derive(Clone, Copy)]
enum FillSource {
    Value(ValueId),
    ConstInt(u128),
}

struct Plan {
    pre: BlockId,
    hdr: BlockId,
    exit_bb: BlockId,
    count: u64,
    elem_bytes: u64,
    total_bytes: u64,
    elem_ty: TypeId,
    vec_ty: TypeId,
    store_align: u32,
    fill: FillSource,
    base_invariant: Option<ValueId>,
    len_invariant: Option<ValueId>,
    meta_loads: Vec<MetaLoad>,
    meta_ranges: Vec<(ValueId, u64)>,
    exit_phis: Vec<(InstId, ValueId)>,
}

fn is_plain_arith_flags(flags: InstFlags) -> bool {
    flags.raw() & !(InstFlags::NSW.raw() | InstFlags::NUW.raw()) == 0
}

fn dominates_block(f: &Function, dom: &DomTree, v: ValueId, bb: BlockId) -> bool {
    f.value_meta(v).is_some_and(|m| {
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return true;
        }
        let def_bb = f.inst_links[m.def as usize].block;
        def_bb.is_valid() && dom.dominates(def_bb, bb)
    })
}

fn elem_vec_layout(ty: TypeId) -> Option<(u64, TypeId)> {
    Some(match ty {
        TypeId::I8 => (1, TypeId::V128_I8),
        TypeId::I16 => (2, TypeId::V128_I16),
        TypeId::I32 => (4, TypeId::V128_I32),
        TypeId::I64 => (8, TypeId::V128_I64),
        TypeId::F32 => (4, TypeId::V128_F32),
        TypeId::F64 => (8, TypeId::V128_F64),
        _ => return None,
    })
}

fn decompose_const_ptr_offset(f: &Function, mut v: ValueId) -> (ValueId, i64) {
    let mut total: i64 = 0;
    for _ in 0..4 {
        let Some(m) = f.value_meta(v) else {
            break;
        };
        if m.flags.contains(ValueFlags::IS_PARAM) {
            break;
        }
        let inst = f.insts[m.def as usize];
        if inst.op != Opcode::PtrOffset || inst.flags != InstFlags::NONE {
            break;
        }
        let &[base_raw, off_raw] = f.inst_raw_operands(&inst) else {
            break;
        };
        let Some((bits, 64)) = const_int_of(f, ValueId::new(off_raw)) else {
            break;
        };
        let Some(next) = total.checked_add(bits as u64 as i64) else {
            break;
        };
        total = next;
        v = ValueId::new(base_raw);
    }
    (v, total)
}

fn build_meta_ranges(f: &Function, loads: &[MetaLoad]) -> Vec<(ValueId, u64)> {
    match loads {
        [] => Vec::new(),
        [a] => vec![(a.addr, WORD_BYTES)],
        [a, b] => {
            if a.addr == b.addr {
                return vec![(a.addr, WORD_BYTES)];
            }
            let (ba, oa) = decompose_const_ptr_offset(f, a.addr);
            let (bb, ob) = decompose_const_ptr_offset(f, b.addr);
            if ba == bb {
                let (lo_addr, lo_off, hi_off) = if oa <= ob {
                    (a.addr, oa, ob)
                } else {
                    (b.addr, ob, oa)
                };
                if let Some(delta) = hi_off.checked_sub(lo_off)
                    && (0..=WORD_BYTES as i64).contains(&delta)
                {
                    return vec![(lo_addr, (delta as u64) + WORD_BYTES)];
                }
            }
            vec![(a.addr, WORD_BYTES), (b.addr, WORD_BYTES)]
        }
        _ => unreachable!("at most two metadata loads are accepted"),
    }
}

fn match_byte_offset(
    f: &Function,
    off_val: ValueId,
    iv: ValueId,
    elem_bytes: u64,
    allowed_blocks: &[BlockId],
) -> Option<Option<InstId>> {
    if elem_bytes == 1 && off_val == iv {
        return Some(None);
    }
    let m = f.value_meta(off_val)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let def_id = InstId::new(m.def);
    let def_bb = f.inst_links[def_id.index()].block;
    if !allowed_blocks.contains(&def_bb) {
        return None;
    }
    let inst = f.insts[def_id.index()];
    if !is_plain_arith_flags(inst.flags) {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(&inst) else {
        return None;
    };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    match inst.op {
        Opcode::Shl => {
            let shift = elem_bytes.trailing_zeros();
            (a == iv
                && elem_bytes.is_power_of_two()
                && shift > 0
                && const_int_of(f, b) == Some((u128::from(shift), 64)))
            .then_some(Some(def_id))
        }
        Opcode::Mul => ((a == iv && const_int_of(f, b) == Some((u128::from(elem_bytes), 64)))
            || (b == iv && const_int_of(f, a) == Some((u128::from(elem_bytes), 64))))
        .then_some(Some(def_id)),
        _ => None,
    }
}

fn plan(f: &Function, cfg: &CfgInfo, dom: &DomTree, lp: &LoopInfo) -> Option<Plan> {
    if !lp.children.is_empty() || lp.blocks.len() != 3 || lp.latches.len() != 1 {
        return None;
    }
    let hdr = lp.header;
    let store_bb = lp.latches[0];
    let pre = lp.preheader?;
    if hdr == store_bb
        || cfg.preds(hdr).len() != 2
        || f.blocks[pre.index()].region.is_valid()
        || lp
            .blocks
            .iter()
            .any(|&bb| f.blocks[bb.index()].region.is_valid())
    {
        return None;
    }
    let pre_term = f.blocks[pre.index()].last_inst;
    if !pre_term.is_valid() {
        return None;
    }
    let pre_term_inst = f.insts[pre_term.index()];
    if pre_term_inst.op != Opcode::Jump || f.inst_raw_operands(&pre_term_inst) != [hdr.raw()] {
        return None;
    }

    let mut iv_phi_id = None;
    let mut hdr_cmp_id = None;
    let hdr_term = f.blocks[hdr.index()].last_inst;
    if !hdr_term.is_valid() {
        return None;
    }
    for iid in f.block_insts(hdr) {
        let inst = f.insts[iid.index()];
        if inst.flags != InstFlags::NONE {
            return None;
        }
        match inst.op {
            Opcode::Phi if iv_phi_id.is_none() && hdr_cmp_id.is_none() => {
                iv_phi_id = Some(iid);
            }
            Opcode::ConstInt | Opcode::ConstZero => {}
            Opcode::ICmp if hdr_cmp_id.is_none() => {
                hdr_cmp_id = Some(iid);
            }
            Opcode::Branch if iid == hdr_term => {}
            _ => return None,
        }
    }
    let iv_phi = f.insts[iv_phi_id?.index()];
    let hdr_cmp = f.insts[hdr_cmp_id?.index()];
    let hdr_br = f.insts[hdr_term.index()];
    let iv = iv_phi.result;
    if iv_phi.ops_len != 4 || f.value_type(iv) != Some(TypeId::I64) {
        return None;
    }
    let incs = f.phi_incomings(&iv_phi);
    let init = incs.iter().find(|&&(p, _)| p == pre)?.1;
    let iv_next = incs.iter().find(|&&(p, _)| p == store_bb)?.1;
    if const_int_of(f, init) != Some((0, 64)) || !is_step_one(f, iv_next, iv) {
        return None;
    }

    let &[hc, ht, hf] = f.inst_raw_operands(&hdr_br) else {
        return None;
    };
    if hc != hdr_cmp.result.raw() {
        return None;
    }
    let (ht, hf) = (BlockId::new(ht), BlockId::new(hf));
    let (check_bb, exit_bb, cont_on_true) = match (lp.blocks.contains(&ht), lp.blocks.contains(&hf))
    {
        (true, false) => (ht, hf, true),
        (false, true) => (hf, ht, false),
        _ => return None,
    };
    if check_bb == hdr || check_bb == store_bb || cfg.preds(check_bb) != [hdr] {
        return None;
    }
    let raw_pred = ICmpPred::from_u16(hdr_cmp.aux)?;
    let eff_pred = if cont_on_true {
        raw_pred
    } else {
        invert_icmp(raw_pred)
    };
    let &[hl, hr] = f.inst_raw_operands(&hdr_cmp) else {
        return None;
    };
    let (hl, hr) = (ValueId::new(hl), ValueId::new(hr));
    let count_val = match eff_pred {
        ICmpPred::Slt | ICmpPred::Ult | ICmpPred::Ne if hl == iv => hr,
        ICmpPred::Sgt | ICmpPred::Ugt | ICmpPred::Ne if hr == iv => hl,
        _ => return None,
    };
    let (count_u128, 64) = const_int_of(f, count_val)? else {
        return None;
    };
    if count_u128 == 0 || count_u128 > i64::MAX as u128 {
        return None;
    }
    let count = count_u128 as u64;

    let chk_term = f.blocks[check_bb.index()].last_inst;
    if !chk_term.is_valid() {
        return None;
    }
    let chk_br = f.insts[chk_term.index()];
    if chk_br.op != Opcode::Branch || chk_br.flags != InstFlags::NONE {
        return None;
    }
    let &[cc, ct, cf] = f.inst_raw_operands(&chk_br) else {
        return None;
    };
    let (ct, cf) = (BlockId::new(ct), BlockId::new(cf));
    let (fail_bb, ok_on_true) = if ct == store_bb && !lp.blocks.contains(&cf) {
        (cf, true)
    } else if cf == store_bb && !lp.blocks.contains(&ct) {
        (ct, false)
    } else {
        return None;
    };
    if fail_bb == exit_bb || cfg.preds(store_bb) != [check_bb] {
        return None;
    }
    let chk_cond = ValueId::new(cc);
    let chk_meta = f.value_meta(chk_cond)?;
    if chk_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let chk_cmp_id = InstId::new(chk_meta.def);
    if f.inst_links[chk_cmp_id.index()].block != check_bb {
        return None;
    }
    let chk_cmp = f.insts[chk_cmp_id.index()];
    if chk_cmp.op != Opcode::ICmp || chk_cmp.flags != InstFlags::NONE {
        return None;
    }
    let chk_raw_pred = ICmpPred::from_u16(chk_cmp.aux)?;
    let chk_pred = if ok_on_true {
        chk_raw_pred
    } else {
        invert_icmp(chk_raw_pred)
    };
    let &[cl, cr] = f.inst_raw_operands(&chk_cmp) else {
        return None;
    };
    let (cl, cr) = (ValueId::new(cl), ValueId::new(cr));
    let len_val = match chk_pred {
        ICmpPred::Ult if cl == iv => cr,
        ICmpPred::Ugt if cr == iv => cl,
        _ => return None,
    };
    if f.value_type(len_val) != Some(TypeId::I64) {
        return None;
    }

    let step_meta = f.value_meta(iv_next)?;
    if step_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let step_id = InstId::new(step_meta.def);
    let step_bb = f.inst_links[step_id.index()].block;
    if (step_bb != check_bb && step_bb != store_bb)
        || !is_plain_arith_flags(f.insts[step_id.index()].flags)
    {
        return None;
    }

    let st_term = f.blocks[store_bb.index()].last_inst;
    if !st_term.is_valid() {
        return None;
    }
    let st_jmp = f.insts[st_term.index()];
    if st_jmp.op != Opcode::Jump
        || st_jmp.flags != InstFlags::NONE
        || f.inst_raw_operands(&st_jmp) != [hdr.raw()]
    {
        return None;
    }
    let mut store_id = None;
    for iid in f.block_insts(store_bb) {
        if f.insts[iid.index()].op == Opcode::Store {
            if store_id.is_some() {
                return None;
            }
            store_id = Some(iid);
        }
    }
    let store_id = store_id?;
    let store_inst = f.insts[store_id.index()];
    if store_inst.flags != InstFlags::NONE {
        return None;
    }
    let &[dst_raw, fill_raw, store_align] = f.inst_raw_operands(&store_inst) else {
        return None;
    };
    if store_align == 0 || !store_align.is_power_of_two() {
        return None;
    }
    let dst_ptr = ValueId::new(dst_raw);
    let fill_val = ValueId::new(fill_raw);
    let elem_ty = f.value_type(fill_val)?;
    let (elem_bytes, vec_ty) = elem_vec_layout(elem_ty)?;
    let total_bytes = count.checked_mul(elem_bytes)?;
    if !(MIN_TOTAL_BYTES..=MAX_TOTAL_BYTES).contains(&total_bytes)
        || !total_bytes.is_multiple_of(16)
    {
        return None;
    }
    let fill = if dominates_block(f, dom, fill_val, pre) {
        FillSource::Value(fill_val)
    } else if let Some((bits, _)) = const_int_of(f, fill_val) {
        FillSource::ConstInt(bits)
    } else {
        return None;
    };

    let dst_meta = f.value_meta(dst_ptr)?;
    if dst_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let ptr_off_id = InstId::new(dst_meta.def);
    if f.inst_links[ptr_off_id.index()].block != store_bb {
        return None;
    }
    let ptr_off_inst = f.insts[ptr_off_id.index()];
    if ptr_off_inst.op != Opcode::PtrOffset || ptr_off_inst.flags != InstFlags::NONE {
        return None;
    }
    let &[base_raw, byte_off_raw] = f.inst_raw_operands(&ptr_off_inst) else {
        return None;
    };
    let base_val = ValueId::new(base_raw);
    let byte_off = ValueId::new(byte_off_raw);
    if f.value_type(base_val) != Some(TypeId::PTR) {
        return None;
    }
    let byte_off_id = match_byte_offset(f, byte_off, iv, elem_bytes, &[check_bb, store_bb])?;

    // Verify every instruction in `store_bb` is accounted for (no extra writes or side effects).
    for iid in f.block_insts(store_bb) {
        if iid == store_id
            || iid == ptr_off_id
            || iid == st_term
            || iid == step_id
            || Some(iid) == byte_off_id
        {
            continue;
        }
        let inst = f.insts[iid.index()];
        if inst.flags == InstFlags::NONE && matches!(inst.op, Opcode::ConstInt | Opcode::ConstZero)
        {
            continue;
        }
        return None;
    }

    // Verify every instruction in `check_bb` and record reloaded metadata in exact program order.
    let mut meta_loads = Vec::new();
    let mut loaded_base = false;
    let mut loaded_len = false;
    for iid in f.block_insts(check_bb) {
        if iid == chk_cmp_id || iid == chk_term || iid == step_id || Some(iid) == byte_off_id {
            continue;
        }
        let inst = f.insts[iid.index()];
        if inst.flags != InstFlags::NONE {
            return None;
        }
        match inst.op {
            Opcode::ConstInt | Opcode::ConstZero => {}
            Opcode::Load => {
                let &[addr_raw, align] = f.inst_raw_operands(&inst) else {
                    return None;
                };
                let addr = ValueId::new(addr_raw);
                if align == 0 || !align.is_power_of_two() || !dominates_block(f, dom, addr, pre) {
                    return None;
                }
                if inst.result == base_val && !loaded_base {
                    loaded_base = true;
                    meta_loads.push(MetaLoad {
                        role: LoadRole::Base,
                        addr,
                        align,
                    });
                } else if inst.result == len_val && !loaded_len {
                    loaded_len = true;
                    meta_loads.push(MetaLoad {
                        role: LoadRole::Len,
                        addr,
                        align,
                    });
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }

    let base_invariant = if loaded_base {
        None
    } else if dominates_block(f, dom, base_val, pre) {
        Some(base_val)
    } else {
        return None;
    };
    let len_invariant = if loaded_len {
        None
    } else if dominates_block(f, dom, len_val, pre) {
        Some(len_val)
    } else {
        return None;
    };

    // Reject any loop-defined value escaping outside blocks dominated by `check_bb`.
    let mut loop_defs: FxHashSet<ValueId> = FxHashSet::default();
    for &bb in &lp.blocks {
        for iid in f.block_insts(bb) {
            let r = f.insts[iid.index()].result;
            if r.is_valid() {
                loop_defs.insert(r);
            }
        }
    }
    let mut exit_phis = Vec::new();
    for iid in f
        .block_insts(exit_bb)
        .take_while(|&id| f.insts[id.index()].op == Opcode::Phi)
    {
        let phi = f.insts[iid.index()];
        let (_, inc_val) = f.phi_incomings(&phi).into_iter().find(|&(p, _)| p == hdr)?;
        if loop_defs.contains(&inc_val) || !dominates_block(f, dom, inc_val, pre) {
            return None;
        }
        exit_phis.push((iid, inc_val));
    }
    for bi in 0..f.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if lp.blocks.contains(&bb) || dom.dominates(check_bb, bb) {
            continue;
        }
        for iid in f.block_insts(bb) {
            let inst = f.insts[iid.index()];
            // Include other incoming edges of exit phis. A backedge
            // could refer to a value unavailable on the fast path.
            let mut escaped = false;
            for_each_inst_value_use(f, &inst, |u| {
                if loop_defs.contains(&u) {
                    escaped = true;
                }
            });
            if escaped {
                return None;
            }
        }
    }

    let meta_ranges = build_meta_ranges(f, &meta_loads);
    Some(Plan {
        pre,
        hdr,
        exit_bb,
        count,
        elem_bytes,
        total_bytes,
        elem_ty,
        vec_ty,
        store_align,
        fill,
        base_invariant,
        len_invariant,
        meta_loads,
        meta_ranges,
        exit_phis,
    })
}

pub(super) fn run(
    f: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    tier: crate::Tier,
) -> Option<()> {
    if tier != crate::Tier::Hot {
        return None;
    }
    let p = plan(f, cfg, dom, lp)?;
    let pre_term = f.blocks[p.pre.index()].last_inst;
    let slow = f.create_block();
    let fast = f.create_block();
    f.blocks[slow.index()].cold = true;
    rename_phi_pred_in_block(f, p.hdr, p.pre, slow);
    unlink_inst_clean(f, pre_term);

    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(slow);
    b.jump(p.hdr);

    b.switch_to_block(p.pre);
    let mut base = p.base_invariant;
    let mut len = p.len_invariant;
    for ml in &p.meta_loads {
        match ml.role {
            LoadRole::Base => base = Some(b.load(ml.addr, TypeId::PTR, ml.align)),
            LoadRole::Len => len = Some(b.load(ml.addr, TypeId::I64, ml.align)),
        }
    }
    let base = base.expect("plan guarantees base pointer");
    let len = len.expect("plan guarantees slice length");
    let count = b.const_int(TypeId::I64, u128::from(p.count));
    let mut ok = b.icmp(ICmpPred::Uge, len, count);
    if !p.meta_ranges.is_empty() {
        let total = b.const_int(TypeId::I64, u128::from(p.total_bytes));
        for &(meta_addr, span) in &p.meta_ranges {
            let span_c = b.const_int(TypeId::I64, u128::from(span));
            let range_ok = crate::passes::util::aarch64_ranges_disjoint(
                &mut b, base, meta_addr, total, span_c,
            );
            ok = b.binop(Opcode::And, InstFlags::NONE, ok, range_ok);
        }
    }
    b.branch(ok, fast, slow);
    b.set_branch_weight(p.pre, 2000, 1);

    b.switch_to_block(fast);
    let fill_val = match p.fill {
        FillSource::Value(v) => v,
        FillSource::ConstInt(bits) => b.const_int(p.elem_ty, bits),
    };
    let vec = b.vec_splat(fill_val, p.vec_ty);
    let align = p.store_align.min(p.elem_bytes as u32);
    for off in (0..p.total_bytes).step_by(16) {
        let dst = if off == 0 {
            base
        } else {
            let c = b.const_int(TypeId::I64, u128::from(off));
            b.ptr_offset(base, c)
        };
        b.store(dst, vec, align);
    }
    b.jump(p.exit_bb);

    for (phi_id, val) in p.exit_phis {
        b.add_phi_incoming(phi_id, fast, val);
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::LoopForest;
    use crate::fuzz::{diff_check_module, diff_check_pipeline};
    use crate::passes::{CfgSimplifyPass, DseAdcePass, GvnPass, InstCombinePass, LicmPass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module};

    const I: TypeId = TypeId::I64;
    const PLAIN: InstFlags = InstFlags::NONE;

    fn hash_words(
        b: &mut FunctionBuilder<'_>,
        mem: ValueId,
        skip: Option<u64>,
        seed: ValueId,
    ) -> ValueId {
        let factor = b.const_int(I, 31);
        let mut h = seed;
        for j in 0..64u64 {
            if skip == Some(j) {
                continue;
            }
            let off = b.const_int(I, u128::from(j * 8));
            let p = b.ptr_offset(mem, off);
            let x = b.load(p, I, 8);
            let m = b.mul(h, factor);
            h = b.add(m, x);
        }
        h
    }

    #[test]
    fn reloaded_checked_fill_handles_oob_aliasing_and_load_order() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for ptr_first in [true, false] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("fill", vec![I, I, I], vec![I], CallingConv::C);
            let mut b = m.build_function(id);
            let [entry, hdr, check, store, fail, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let base_idx = b.param(0);
            let len_in = b.param(1);
            let fill_in = b.param(2);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let count = b.const_int(I, 48);
            let slot = b.create_slot(512, 8);
            let mem = b.addr_of_slot(slot);
            for j in 0..64u64 {
                let off = b.const_int(I, u128::from(j * 8));
                let p = b.ptr_offset(mem, off);
                let init = b.const_int(I, u128::from(j * 17 + 3));
                b.store(p, init, 8);
            }
            let off_ptr = b.const_int(I, 64);
            let off_len = b.const_int(I, 72);
            let ptr_addr = b.ptr_offset(mem, off_ptr);
            let len_addr = b.ptr_offset(mem, off_len);
            let base_off = b.binop(Opcode::Shl, PLAIN, base_idx, three);
            let base_init = b.ptr_offset(mem, base_off);
            b.store(ptr_addr, base_init, 8);
            b.store(len_addr, len_in, 8);
            b.jump(hdr);

            b.switch_to_block(hdr);
            let (iv_phi, iv) = b.phi(I, &[(entry, zero)]);
            let more = b.icmp(ICmpPred::Slt, iv, count);
            b.branch(more, check, exit);

            b.switch_to_block(check);
            let next = b.add(iv, one);
            let (base, len) = if ptr_first {
                let p = b.load(ptr_addr, TypeId::PTR, 8);
                let l = b.load(len_addr, I, 8);
                (p, l)
            } else {
                let l = b.load(len_addr, I, 8);
                let p = b.load(ptr_addr, TypeId::PTR, 8);
                (p, l)
            };
            let ok = b.icmp(ICmpPred::Ult, iv, len);
            b.branch(ok, store, fail);

            b.switch_to_block(store);
            let bytes = b.binop(Opcode::Shl, PLAIN, iv, three);
            let dst = b.ptr_offset(base, bytes);
            b.store(dst, fill_in, 8);
            b.add_phi_incoming(iv_phi, store, next);
            b.jump(hdr);

            b.switch_to_block(fail);
            let tag = b.const_int(I, 0xdead_beef);
            let s0 = b.binop(Opcode::Xor, PLAIN, tag, iv);
            let s1 = b.add(s0, len);
            let fail_hash = hash_words(&mut b, mem, Some(8), s1);
            b.ret(&[fail_hash]);

            b.switch_to_block(exit);
            let ok_hash = hash_words(&mut b, mem, Some(8), zero);
            b.ret(&[ok_hash]);
            b.finish();

            let before = m.finish();
            verify_module(&before).unwrap();
            let mut after = before.clone();
            let f = after.defined_func_mut(id).unwrap();
            let cfg = CfgInfo::compute(f);
            let dom = DomTree::compute(f, &cfg);
            let loops = LoopForest::compute(f, &cfg, &dom);
            assert!(run(f, &cfg, &dom, &loops.loops[0], crate::Tier::Hot).is_some());
            f.recompute_cfg();
            verify_module(&after).unwrap();

            let f = after.defined_func(id).unwrap();
            let pre_loads: Vec<ValueId> = f
                .block_insts(entry)
                .filter_map(|iid| {
                    let inst = f.insts[iid.index()];
                    (inst.op == Opcode::Load).then(|| ValueId::new(f.inst_raw_operands(&inst)[0]))
                })
                .collect();
            let expected = if ptr_first {
                vec![ptr_addr, len_addr]
            } else {
                vec![len_addr, ptr_addr]
            };
            assert_eq!(pre_loads, expected);
            let vec_stores = f
                .insts
                .iter()
                .enumerate()
                .filter(|&(idx, inst)| {
                    f.inst_links[idx].block.is_valid()
                        && inst.op == Opcode::Store
                        && f.value_type(ValueId::new(f.inst_raw_operands(inst)[1]))
                            == Some(TypeId::V128_I64)
                })
                .count();
            assert_eq!(vec_stores, 24);

            for &(bidx, len, val) in &[
                (10i64, 48i64, -1i64),
                (10, 54, 0x1234_5678_9abc_def0u64 as i64),
                (12, 48, -1),
                (10, 0, -1),
                (10, 1, -1),
                (10, 7, -1),
                (10, 15, -1),
                (10, 31, -1),
                (10, 47, -1),
                (9, 48, 0),
                (9, 48, 5),
                (9, 48, 1),
            ] {
                let args = [bidx, len, val].map(InterpValue::i64);
                diff_check_module(&before, &after, id, &args, InterpConfig::default()).unwrap();
            }
        }
    }

    #[test]
    fn rejects_volatile_extra_write_escaping_and_bad_sizes() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (count_n, vol_load, vol_store, extra_write, escape_iv, tier) in [
            (48u64, true, false, false, false, crate::Tier::Hot),
            (48, false, true, false, false, crate::Tier::Hot),
            (48, false, false, true, false, crate::Tier::Hot),
            (48, false, false, false, true, crate::Tier::Hot),
            (16, false, false, false, false, crate::Tier::Hot),
            (3, false, false, false, false, crate::Tier::Hot),
            (5, false, false, false, false, crate::Tier::Hot),
            (65, false, false, false, false, crate::Tier::Hot),
            (48, false, false, false, false, crate::Tier::Default),
        ] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("bad", vec![I], vec![I], CallingConv::C);
            let mut b = m.build_function(id);
            let [entry, hdr, check, store, fail, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let neg1 = b.const_int(I, u128::from(u64::MAX));
            let count = b.const_int(I, u128::from(count_n));
            let slot = b.create_slot(600, 8);
            let buf = b.addr_of_slot(slot);
            let slot = b.create_slot(16, 8);
            let meta = b.addr_of_slot(slot);
            let eight = b.const_int(I, 8);
            let len_addr = b.ptr_offset(meta, eight);
            b.store(meta, buf, 8);
            b.store(len_addr, b.param(0), 8);
            b.jump(hdr);

            b.switch_to_block(hdr);
            let (iv_phi, iv) = b.phi(I, &[(entry, zero)]);
            let more = b.icmp(ICmpPred::Slt, iv, count);
            b.branch(more, check, exit);

            b.switch_to_block(check);
            let next = b.add(iv, one);
            let base = b.load(meta, TypeId::PTR, 8);
            let lflags = if vol_load { InstFlags::VOLATILE } else { PLAIN };
            let len = b.load_with_flags(len_addr, I, 8, lflags);
            let ok = b.icmp(ICmpPred::Ult, iv, len);
            b.branch(ok, store, fail);

            b.switch_to_block(store);
            let bytes = b.binop(Opcode::Shl, PLAIN, iv, three);
            let dst = b.ptr_offset(base, bytes);
            let sflags = if vol_store {
                InstFlags::VOLATILE
            } else {
                PLAIN
            };
            b.store_with_flags(dst, neg1, 8, sflags);
            if extra_write {
                b.store(dst, zero, 8);
            }
            b.add_phi_incoming(iv_phi, store, next);
            b.jump(hdr);

            b.switch_to_block(fail);
            b.ret(&[iv]);

            b.switch_to_block(exit);
            let out = if count_n == 16 {
                // The exit has a self-edge carrying an otherwise local value.
                let (_, v) = b.phi(I, &[(hdr, one), (exit, iv)]);
                let done = b.create_block();
                let c = b.icmp(ICmpPred::Eq, v, one);
                b.branch(c, exit, done);
                b.switch_to_block(done);
                v
            } else if escape_iv {
                iv
            } else {
                b.load(buf, I, 8)
            };
            b.ret(&[out]);
            b.finish();

            let mut module = m.finish();
            verify_module(&module).unwrap();
            let f = module.defined_func_mut(id).unwrap();
            let cfg = CfgInfo::compute(f);
            let dom = DomTree::compute(f, &cfg);
            let loops = LoopForest::compute(f, &cfg, &dom);
            let lp = loops.loops.iter().find(|lp| lp.header == hdr).unwrap();
            assert!(run(f, &cfg, &dom, lp, tier).is_none());
        }
    }

    #[test]
    fn pipeline_lowers_nested_checked_fill_with_alias_guard() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = ModuleBuilder::new(target);
        let id = m.declare_function("nested_fill", vec![I, I], vec![I], CallingConv::C);
        let mut b = m.build_function(id);
        let [
            entry,
            outer_hdr,
            pre,
            hdr,
            check,
            store,
            fail,
            sum_hdr,
            sum_body,
            outer_latch,
            done,
        ] = std::array::from_fn(|_| b.create_block());

        b.switch_to_block(entry);
        let iters = b.param(0);
        let len_in = b.param(1);
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let three = b.const_int(I, 3);
        let eight = b.const_int(I, 8);
        let sixteen = b.const_int(I, 16);
        let count = b.const_int(I, 48);
        let base_val = b.const_int(I, 100);
        let factor = b.const_int(I, 31);
        let slot = b.create_slot(384, 8);
        let buf = b.addr_of_slot(slot);
        let slot = b.create_slot(24, 8);
        let vec_slot = b.addr_of_slot(slot);
        let ptr_addr = b.ptr_offset(vec_slot, eight);
        let len_addr = b.ptr_offset(vec_slot, sixteen);
        for j in 0..48u64 {
            let off = b.const_int(I, u128::from(j * 8));
            let p = b.ptr_offset(buf, off);
            b.store(p, zero, 8);
        }
        b.store(ptr_addr, buf, 8);
        b.store(len_addr, len_in, 8);
        b.jump(outer_hdr);

        b.switch_to_block(outer_hdr);
        let (r_phi, r) = b.phi(I, &[(entry, zero)]);
        let (acc_phi, acc) = b.phi(I, &[(entry, zero)]);
        let outer_more = b.icmp(ICmpPred::Slt, r, iters);
        b.branch(outer_more, pre, done);

        b.switch_to_block(pre);
        let fill_v = b.add(r, base_val);
        b.jump(hdr);

        b.switch_to_block(hdr);
        let (iv_phi, iv) = b.phi(I, &[(pre, zero)]);
        let fill_more = b.icmp(ICmpPred::Slt, iv, count);
        b.branch(fill_more, check, sum_hdr);

        b.switch_to_block(check);
        let iv_next = b.add(iv, one);
        let base = b.load(ptr_addr, TypeId::PTR, 8);
        let len = b.load(len_addr, I, 8);
        let in_b = b.icmp(ICmpPred::Ult, iv, len);
        b.branch(in_b, store, fail);

        b.switch_to_block(store);
        let off = b.binop(Opcode::Shl, PLAIN, iv, three);
        let dst = b.ptr_offset(base, off);
        b.store(dst, fill_v, 8);
        b.add_phi_incoming(iv_phi, store, iv_next);
        b.jump(hdr);

        b.switch_to_block(fail);
        let err = b.add(acc, iv);
        b.ret(&[err]);

        b.switch_to_block(sum_hdr);
        let (k_phi, k) = b.phi(I, &[(hdr, zero)]);
        let (s_phi, s) = b.phi(I, &[(hdr, acc)]);
        let sum_more = b.icmp(ICmpPred::Slt, k, count);
        b.branch(sum_more, sum_body, outer_latch);

        b.switch_to_block(sum_body);
        let k_off = b.binop(Opcode::Shl, PLAIN, k, three);
        let k_ptr = b.ptr_offset(buf, k_off);
        let w = b.load(k_ptr, I, 8);
        let s1 = b.mul(s, factor);
        let s2 = b.add(s1, w);
        let k_next = b.add(k, one);
        b.add_phi_incoming(k_phi, sum_body, k_next);
        b.add_phi_incoming(s_phi, sum_body, s2);
        b.jump(sum_hdr);

        b.switch_to_block(outer_latch);
        let r_next = b.add(r, one);
        b.add_phi_incoming(r_phi, outer_latch, r_next);
        b.add_phi_incoming(acc_phi, outer_latch, s);
        b.jump(outer_hdr);

        b.switch_to_block(done);
        b.ret(&[acc]);
        b.finish();

        let module = m.finish();
        verify_module(&module).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(LoopBceVersionPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(LicmPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(GvnPass);
        pipe.add_function_pass(DseAdcePass);

        for &(n, len) in &[(0i64, 48i64), (1, 48), (3, 48), (2, 0), (2, 17), (2, 47)] {
            let after = diff_check_pipeline(
                &module,
                &pipe,
                id,
                &[InterpValue::i64(n), InterpValue::i64(len)],
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(id).unwrap();
            assert!(
                f.insts
                    .iter()
                    .enumerate()
                    .any(|(idx, i)| f.inst_links[idx].block.is_valid() && i.op == Opcode::VecSplat)
            );
            assert!(
                f.insts
                    .iter()
                    .enumerate()
                    .any(|(idx, i)| f.inst_links[idx].block.is_valid() && i.op == Opcode::PtrToInt)
            );
        }
    }
}
