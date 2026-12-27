//! Empty jump-trampoline target threading for [`CfgSimplifyPass`](super::cfg_simplify::CfgSimplifyPass).
//!
//! Rewrites `Jump`, `Branch`, and `Switch` terminator targets that point to an
//! empty jump-only block (`Jump(dest)`) directly to `dest` whenever `dest` has
//! no `Phi` nodes and no EH pad. Unlike `collapse_single_pred_merges`, this
//! threads **multi-predecessor** empty trampolines as well (such as `bb7`/`bb8`
//! in `core::f64::classify`), collapsing distinct trampoline `BlockId`s to their
//! shared destination so `fold_trivial_terminators` and diamond branch folders
//! can reduce 3-target switches to a single `is_finite` branch.

use rustc_hash::FxHashSet;
use wz_ir::{BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags, ValueId};

use crate::analysis::{CfgInfo, DomTree, LoopForest};
use super::util::{const_int_of, insert_const_int_before, rename_phi_pred};

/// Matches sparse in-loop byte `Or`-chains (`(ch == 32 | ch == 10) | (ch == 9 | ch == 13)`)
/// feeding a `Branch` terminator and lowers them to the 2-step range + bit-test guard via
/// [`emit_loop_byte_switch_two_step`].
pub(crate) fn try_lower_loop_byte_or_chain_two_step(
    func: &mut Function,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let num_blocks = func.blocks.len();
    if num_blocks < 2 {
        return false;
    }

    // Cheap O(B) pre-scan: collect blocks with a matching sparse byte `Or`-chain
    // before computing CfgInfo / DomTree / LoopForest.
    let mut candidates: Vec<(BlockId, InstId, ValueId, u64, u64, BlockId, BlockId)> = Vec::new();
    for bi in 0..num_blocks {
        let bb = BlockId::from_usize(bi);
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() {
            continue;
        }
        let term = func.insts[last.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let ops = func.inst_raw_operands(&term);
        if ops.len() < 3 {
            continue;
        }
        let cond = ValueId::new(ops[0]);
        let target_bb = BlockId::new(ops[1]);
        let default_bb = BlockId::new(ops[2]);
        if target_bb == default_bb {
            continue;
        }
        let Some(meta) = func.value_meta(cond) else {
            continue;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM)
            || meta.ty != TypeId::I1
            || (meta.def as usize) >= func.insts.len()
            || func.insts[meta.def as usize].op != Opcode::Or
        {
            continue;
        }
        if let Some((scrut, max_v, bitmask)) = match_sparse_byte_or_chain(func, bb, cond) {
            candidates.push((bb, last, scrut, max_v, bitmask, target_bb, default_bb));
        }
    }
    if candidates.is_empty() {
        return false;
    }

    let cfg = CfgInfo::compute(func);
    if !crate::pipeline::cfg_has_rpo_back_edge(&cfg) {
        return false;
    }
    let dom = DomTree::compute(func, &cfg);
    let loops = LoopForest::compute(func, &cfg, &dom);
    if loops.loops.is_empty() {
        return false;
    }
    let loop_blocks: FxHashSet<BlockId> = loops
        .loops
        .iter()
        .flat_map(|lp| lp.blocks.iter().copied())
        .collect();

    let mut changed = false;
    for (bb, last, scrut, max_v, bitmask, target_bb, default_bb) in candidates {
        if !loop_blocks.contains(&bb) {
            continue;
        }
        emit_loop_byte_switch_two_step(
            func, bb, last, scrut, max_v, bitmask, target_bb, default_bb, dirty_bw,
        );
        changed = true;
    }
    changed
}

fn match_sparse_byte_or_chain(
    func: &Function,
    bb: BlockId,
    root: ValueId,
) -> Option<(ValueId, u64, u64)> {
    let mut stack = vec![(root, 0u8)];
    let mut scrut: Option<ValueId> = None;
    let mut vals: Vec<u64> = Vec::with_capacity(8);
    while let Some((v, depth)) = stack.pop() {
        if depth > 6 || vals.len() > 8 {
            return None;
        }
        let meta = func.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) || meta.ty != TypeId::I1 {
            return None;
        }
        let def_id = InstId::new(meta.def);
        if def_id.index() >= func.insts.len() || func.inst_links[def_id.index()].block != bb {
            return None;
        }
        let inst = func.insts[def_id.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Or if ops.len() >= 2 => {
                stack.push((ValueId::new(ops[0]), depth + 1));
                stack.push((ValueId::new(ops[1]), depth + 1));
            }
            Opcode::ICmp
                if ops.len() >= 2 && ICmpPred::from_u16(inst.aux) == Some(ICmpPred::Eq) =>
            {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let (x, k) = if let Some((c, _)) = const_int_of(func, b) {
                    (a, c)
                } else if let Some((c, _)) = const_int_of(func, a) {
                    (b, c)
                } else {
                    return None;
                };
                if func.value_type(x) != Some(TypeId::I8) {
                    return None;
                }
                match scrut {
                    None => scrut = Some(x),
                    Some(prev) if prev == x => {}
                    Some(_) => return None,
                }
                vals.push((k & 0xff) as u64);
            }
            _ => return None,
        }
    }
    let scrut = scrut?;
    vals.sort_unstable();
    vals.dedup();
    if !(3..=8).contains(&vals.len()) {
        return None;
    }
    let max_v = *vals.last()?;
    if max_v >= 64 {
        return None;
    }
    let mut bitmask = 0u64;
    for &v in &vals {
        bitmask |= 1u64 << v;
    }
    let full_mask = u64::MAX >> (63 - max_v);
    if bitmask == full_mask {
        return None;
    }
    Some((scrut, max_v, bitmask))
}

/// Lowers a sparse in-loop byte switch (`bits == 8`, `0 <= max_v < 64`, `vals.len() <= 8`,
/// e.g. `serde_json` whitespace `b' ' | b'\n' | b'\t' | b'\r'`) to a 2-step range + bit-test:
///
/// ```text
/// bb:
///   in_rng = icmp.ule scrut, max_v
///   br in_rng, test_bb, default_bb     // `cmp w, #0x20; b.hi default_bb`
/// test_bb:
///   shr = lshr bitmask, zext(scrut)    // `lsr x, mask, x`
///   bit = and shr, 1
///   is_set = icmp.ne bit, 0
///   br is_set, target_bb, default_bb   // `tbz w, #0, default_bb`
/// ```
///
/// Compared to a branchless `Select + LShr + And + Ccmp` test, this short-circuits
/// all `scrut > max_v` bytes in 2 instructions instead of 5 and avoids `and #1` on
/// matching bytes (4 instructions instead of 5).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_loop_byte_switch_two_step(
    func: &mut Function,
    bb: BlockId,
    last: InstId,
    scrut: ValueId,
    max_v: u64,
    bitmask: u64,
    target_bb: BlockId,
    default_bb: BlockId,
    dirty_bw: &mut FxHashSet<BlockId>,
) {
    let k_max = insert_const_int_before(func, last, TypeId::I8, u128::from(max_v));
    let in_rng_est = func.insts.len() as u32;
    let in_rng = func.alloc_value(in_rng_est, TypeId::I1, ValueFlags::NONE);
    let (c_os, c_ol) = func.push_operands(&[scrut.raw(), k_max.raw()]);
    let in_rng_iid = func.insert_inst_before(
        last,
        Inst {
            op: Opcode::ICmp,
            flags: InstFlags::NONE,
            result: in_rng,
            ops_start: c_os,
            ops_len: c_ol,
            aux: ICmpPred::Ule as u16,
        },
    );
    func.values[in_rng.index()].def = in_rng_iid.raw();

    let test_bb = func.create_block();
    func.blocks[test_bb.index()].region = func.blocks[bb.index()].region;
    func.blocks[test_bb.index()].cold = func.blocks[bb.index()].cold;

    // Rewrite `bb`'s `Switch` into `Branch(in_rng, test_bb, default_bb)`.
    let (b1_os, b1_ol) = func.push_operands(&[in_rng.raw(), test_bb.raw(), default_bb.raw()]);
    let term_slot = &mut func.insts[last.index()];
    term_slot.op = Opcode::Branch;
    term_slot.flags = InstFlags::NONE;
    term_slot.result = ValueId::INVALID;
    term_slot.ops_start = b1_os;
    term_slot.ops_len = b1_ol;
    term_slot.aux = 0;

    // Populate `test_bb`: zext, lshr, and 1, icmp ne 0, br.
    let x64_est = func.insts.len() as u32;
    let x64 = func.alloc_value(x64_est, TypeId::I64, ValueFlags::NONE);
    let (z_os, z_ol) = func.push_operands(&[scrut.raw()]);
    let x64_iid = func.append_inst(
        test_bb,
        Inst {
            op: Opcode::ZExt,
            flags: InstFlags::NONE,
            result: x64,
            ops_start: z_os,
            ops_len: z_ol,
            aux: 0,
        },
    );
    func.values[x64.index()].def = x64_iid.raw();

    let append_c64 = |f: &mut Function, bits: u64| -> ValueId {
        let cidx = f.aux_consts.len() as u32;
        f.aux_consts.push(wz_ir::ConstData::Int(u128::from(bits)));
        let est = f.insts.len() as u32;
        let v = f.alloc_value(est, TypeId::I64, ValueFlags::CONST);
        let iid = f.append_inst(
            test_bb,
            Inst {
                op: Opcode::ConstInt,
                flags: InstFlags::NONE,
                result: v,
                ops_start: cidx,
                ops_len: 0,
                aux: 0,
            },
        );
        f.values[v.index()].def = iid.raw();
        v
    };
    let k_mask = append_c64(func, bitmask);
    let k_one = append_c64(func, 1);
    let k_zero = append_c64(func, 0);

    let shr_est = func.insts.len() as u32;
    let shr = func.alloc_value(shr_est, TypeId::I64, ValueFlags::NONE);
    let (s_os, s_ol) = func.push_operands(&[k_mask.raw(), x64.raw()]);
    let shr_iid = func.append_inst(
        test_bb,
        Inst {
            op: Opcode::LShr,
            flags: InstFlags::NONE,
            result: shr,
            ops_start: s_os,
            ops_len: s_ol,
            aux: 0,
        },
    );
    func.values[shr.index()].def = shr_iid.raw();

    let bit_est = func.insts.len() as u32;
    let bit = func.alloc_value(bit_est, TypeId::I64, ValueFlags::NONE);
    let (a_os, a_ol) = func.push_operands(&[shr.raw(), k_one.raw()]);
    let bit_iid = func.append_inst(
        test_bb,
        Inst {
            op: Opcode::And,
            flags: InstFlags::NONE,
            result: bit,
            ops_start: a_os,
            ops_len: a_ol,
            aux: 0,
        },
    );
    func.values[bit.index()].def = bit_iid.raw();

    let set_est = func.insts.len() as u32;
    let is_set = func.alloc_value(set_est, TypeId::I1, ValueFlags::NONE);
    let (n_os, n_ol) = func.push_operands(&[bit.raw(), k_zero.raw()]);
    let set_iid = func.append_inst(
        test_bb,
        Inst {
            op: Opcode::ICmp,
            flags: InstFlags::NONE,
            result: is_set,
            ops_start: n_os,
            ops_len: n_ol,
            aux: ICmpPred::Ne as u16,
        },
    );
    func.values[is_set.index()].def = set_iid.raw();

    let (b2_os, b2_ol) = func.push_operands(&[is_set.raw(), target_bb.raw(), default_bb.raw()]);
    func.append_inst(
        test_bb,
        Inst {
            op: Opcode::Branch,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: b2_os,
            ops_len: b2_ol,
            aux: 0,
        },
    );

    // Update Phis in `target_bb` (`bb -> test_bb`) and `default_bb` (add `test_bb` alongside `bb`).
    rename_phi_pred(func, target_bb, bb, test_bb);
    let mut cur = func.blocks[default_bb.index()].first_inst;
    while cur.is_valid() {
        if func.insts[cur.index()].op != Opcode::Phi {
            break;
        }
        let ops = func.inst_raw_operands(&func.insts[cur.index()]).to_vec();
        let mut extra = None;
        let mut i = 0;
        while i + 1 < ops.len() {
            if BlockId::new(ops[i]) == bb {
                extra = Some(ops[i + 1]);
                break;
            }
            i += 2;
        }
        if let Some(val_raw) = extra {
            let mut new_ops = ops;
            new_ops.push(test_bb.raw());
            new_ops.push(val_raw);
            let (os, ol) = func.push_operands(&new_ops);
            func.insts[cur.index()].ops_start = os;
            func.insts[cur.index()].ops_len = ol;
        }
        cur = func.inst_links[cur.index()].next;
    }

    dirty_bw.insert(bb);
}

fn ensure_pred_count<'a>(pc: &'a mut Option<Vec<u32>>, f: &Function) -> &'a [u32] {
    pc.get_or_insert_with(|| {
        let n = f.blocks.len();
        let mut counts = vec![0u32; n];
        for bi in 0..n {
            let last = f.blocks[bi].last_inst;
            if last.is_valid() {
                let term = f.insts[last.index()];
                for succ in f.terminator_succs(&term) {
                    if succ.index() < n {
                        counts[succ.index()] = counts[succ.index()].saturating_add(1);
                    }
                }
            }
        }
        counts
    })
}

/// Threads `Jump`, `Branch`, and `Switch` targets past pure empty jump-only
/// blocks whose final destination has no `Phi` instructions or EH pads.
pub(crate) fn thread_empty_jump_targets(
    func: &mut Function,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let n = func.blocks.len();
    if n < 3 {
        return false;
    }

    // Zero-allocation fast pre-scan: skip immediately when no non-entry block is a
    // single-instruction `Jump(dst)` trampoline.
    let mut first_empty = None;
    for bi in 1..n {
        let blk = &func.blocks[bi];
        if blk.first_inst.is_valid() && blk.first_inst == blk.last_inst {
            let inst = &func.insts[blk.first_inst.index()];
            if inst.op == Opcode::Jump
                && let Some(&raw_dst) = func.inst_raw_operands(inst).first()
            {
                let dst = BlockId::new(raw_dst);
                if dst.index() < n && dst.index() != bi {
                    first_empty = Some((bi, dst));
                    break;
                }
            }
        }
    }
    let Some((first_bi, first_dst)) = first_empty else {
        return false;
    };

    // Identify all single-instruction `Jump(dst)` blocks (excluding entry block 0).
    let mut direct_jump: Vec<Option<BlockId>> = vec![None; n];
    direct_jump[first_bi] = Some(first_dst);
    for (bi, target) in direct_jump.iter_mut().enumerate().skip(first_bi + 1) {
        let blk = &func.blocks[bi];
        if blk.first_inst.is_valid() && blk.first_inst == blk.last_inst {
            let inst = &func.insts[blk.first_inst.index()];
            if inst.op == Opcode::Jump
                && let Some(&raw_dst) = func.inst_raw_operands(inst).first()
            {
                let dst = BlockId::new(raw_dst);
                if dst.index() < n && dst.index() != bi {
                    *target = Some(dst);
                }
            }
        }
    }

    let block_has_phi_or_eh = |f: &Function, b: BlockId| -> bool {
        let first = f.blocks[b.index()].first_inst;
        first.is_valid() && {
            let op = f.insts[first.index()].op;
            op == Opcode::Phi || op.is_eh_pad() || op == Opcode::CatchSwitch
        }
    };

    let resolve = |f: &Function, start: BlockId| -> BlockId {
        let mut cur = start;
        let mut best = start;
        for _ in 0..8 {
            let Some(next) = direct_jump.get(cur.index()).copied().flatten() else {
                break;
            };
            if next == start || next == cur {
                break;
            }
            cur = next;
            if !block_has_phi_or_eh(f, cur) {
                best = cur;
            } else {
                break;
            }
        }
        best
    };

    let mut pred_count: Option<Vec<u32>> = None;

    let branch_or_switch_has_succ = |f: &Function, blk: BlockId, target: BlockId| -> bool {
        let last = f.blocks[blk.index()].last_inst;
        if last.is_invalid() {
            return false;
        }
        let term = f.insts[last.index()];
        matches!(term.op, Opcode::Branch | Opcode::Switch)
            && f.terminator_succs(&term).into_iter().any(|s| s == target)
    };

    let mut changed = false;
    for bi in 0..n {
        let bb = BlockId::from_usize(bi);
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() {
            continue;
        }
        let term = func.insts[last.index()];
        match term.op {
            Opcode::Branch => {
                let raw = func.inst_raw_operands(&term);
                if raw.len() >= 3 {
                    let cond_raw = raw[0];
                    let old_t = BlockId::new(raw[1]);
                    let old_f = BlockId::new(raw[2]);
                    let has_t = direct_jump.get(old_t.index()).copied().flatten().is_some();
                    let has_f = direct_jump.get(old_f.index()).copied().flatten().is_some();
                    if !has_t && !has_f {
                        continue;
                    }
                    let cand_t = if has_t { resolve(func, old_t) } else { old_t };
                    let cand_f = if has_f { resolve(func, old_f) } else { old_f };
                    if cand_t == old_t && cand_f == old_f {
                        continue;
                    }
                    let collapse_same = cand_t == cand_f;
                    // Preserve dedicated single-predecessor loop-exit blocks and if-else
                    // diamonds (whose sibling ends in `Jump`, needed by `try_if_convert_diamond`):
                    // only thread a `Branch` arm past an empty trampoline when it collapses both
                    // arms to the same destination, shares a multi-pred trampoline, or joins a
                    // target already reached by a sibling `Branch`/`Switch` test.
                    let new_t = if cand_t != old_t
                        && (collapse_same
                            || ensure_pred_count(&mut pred_count, func)[old_t.index()] >= 2
                            || branch_or_switch_has_succ(func, old_f, cand_t))
                    {
                        cand_t
                    } else {
                        old_t
                    };
                    let new_f = if cand_f != old_f
                        && (collapse_same
                            || ensure_pred_count(&mut pred_count, func)[old_f.index()] >= 2
                            || branch_or_switch_has_succ(func, old_t, cand_f))
                    {
                        cand_f
                    } else {
                        old_f
                    };
                    if new_t != old_t || new_f != old_f {
                        let (os, ol) = func.push_operands(&[cond_raw, new_t.raw(), new_f.raw()]);
                        func.insts[last.index()].ops_start = os;
                        func.insts[last.index()].ops_len = ol;
                        if new_t == new_f {
                            dirty_bw.insert(bb);
                        }
                        changed = true;
                    }
                }
            }
            Opcode::Switch => {
                let raw = func.inst_raw_operands(&term);
                let aux = term.aux as usize;
                if raw.len() >= 2 && aux < func.aux_switches.len() {
                    let scrut_raw = raw[0];
                    let old_def = BlockId::new(raw[1]);
                    let new_def = resolve(func, old_def);
                    let any_case = func.aux_switches[aux]
                        .cases
                        .iter()
                        .any(|&(_, tgt)| resolve(func, tgt) != tgt);
                    if new_def != old_def || any_case {
                        if any_case {
                            let len = func.aux_switches[aux].cases.len();
                            for ci in 0..len {
                                let tgt = func.aux_switches[aux].cases[ci].1;
                                let nt = resolve(func, tgt);
                                if nt != tgt {
                                    func.aux_switches[aux].cases[ci].1 = nt;
                                }
                            }
                        }
                        if new_def != old_def {
                            let (os, ol) = func.push_operands(&[scrut_raw, new_def.raw()]);
                            func.insts[last.index()].ops_start = os;
                            func.insts[last.index()].ops_len = ol;
                        }
                        dirty_bw.insert(bb);
                        changed = true;
                    }
                }
            }
            _ => {}
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::super::cfg_simplify::CfgSimplifyPass;
    use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};
    use wz_ir::{ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn threads_shared_empty_switch_trampolines_and_collapses_f64_classify() {
        // Exact CFG shape of `serde_json::Serializer::serialize_f64` after mem2reg:
        // bb1 splits on mant == 0 -> (bb2, bb3); bb2 tests exp == 0x7ff0 -> (bb4->bb6, bb5);
        // bb3 and bb5 are switches sharing multi-pred empty trampolines bb7(->bb12) & bb8(->bb6),
        // plus single-pred empty trampolines bb9(->bb12) & bb11(->bb12).
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "serialize_f64_classify_shape",
            vec![TypeId::F64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let f = fb.param(0);
            let bb1 = fb.create_block();
            let bb2 = fb.create_block();
            let bb3 = fb.create_block();
            let bb4 = fb.create_block();
            let bb5 = fb.create_block();
            let bb6 = fb.create_block();
            let bb7 = fb.create_block();
            let bb8 = fb.create_block();
            let bb9 = fb.create_block();
            let bb11 = fb.create_block();
            let bb12 = fb.create_block();

            fb.switch_to_block(bb1);
            let bits = fb.cast(Opcode::Bitcast, f, TypeId::I64);
            let man_m = fb.const_int(TypeId::I64, 0x000f_ffff_ffff_ffff);
            let exp_m = fb.const_int(TypeId::I64, 0x7ff0_0000_0000_0000);
            let zero = fb.const_int(TypeId::I64, 0);
            let mant = fb.binop(Opcode::And, InstFlags::NONE, bits, man_m);
            let exp = fb.binop(Opcode::And, InstFlags::NONE, bits, exp_m);
            let mant_z = fb.icmp(ICmpPred::Eq, mant, zero);
            fb.branch(mant_z, bb2, bb3);

            fb.switch_to_block(bb2);
            let is_inf = fb.icmp(ICmpPred::Eq, exp, exp_m);
            fb.branch(is_inf, bb4, bb5);

            fb.switch_to_block(bb3);
            fb.switch(exp, bb7, vec![(0x7ff0_0000_0000_0000, bb8), (0, bb11)]);

            fb.switch_to_block(bb4);
            fb.jump(bb6);

            fb.switch_to_block(bb5);
            fb.switch(exp, bb7, vec![(0x7ff0_0000_0000_0000, bb8), (0, bb9)]);

            fb.switch_to_block(bb7);
            fb.jump(bb12);

            fb.switch_to_block(bb8);
            fb.jump(bb6);

            fb.switch_to_block(bb9);
            fb.jump(bb12);

            fb.switch_to_block(bb11);
            fb.jump(bb12);

            fb.switch_to_block(bb6);
            let r0 = fb.const_int(TypeId::I64, 0);
            fb.ret(&[r0]);

            fb.switch_to_block(bb12);
            let r1 = fb.const_int(TypeId::I64, 1);
            fb.ret(&[r1]);
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        CfgSimplifyPass
            .run(&mut func, Some(&m), &cfg, &mut cache)
            .unwrap();
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let branch_or_switch_count = (0..f.blocks.len())
            .filter(|&bi| {
                let last = f.blocks[bi].last_inst;
                last.is_valid()
                    && matches!(f.insts[last.index()].op, Opcode::Branch | Opcode::Switch)
            })
            .count();
        assert_eq!(
            branch_or_switch_count, 1,
            "entire f64::classify diamond must collapse into a single is_finite branch"
        );
    }

    #[test]
    fn lowers_loop_whitespace_switch_to_two_step_guard() {
        use crate::pipeline::OptPipeline;
        use wz_ir::{ICmpPred, ModuleBuilder, Opcode, TypeId, ValueFlags};
        use wz_target::{CallingConv, OptLevel, TargetSpec};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "ws_loop_two_step",
            vec![TypeId::PTR, TypeId::I64, TypeId::PTR],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let ptr = fb.param(0);
            let len = fb.param(1);
            let idx_p = fb.param(2);
            fb.add_value_flags(ptr, ValueFlags::READ_ONLY);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let latch = fb.create_block();
            let exit_eof = fb.create_block();
            let exit_ch = fb.create_block();

            fb.switch_to_block(entry);
            let i0 = fb.load(idx_p, TypeId::I64, 8);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_iid, idx) = fb.phi(TypeId::I64, &[(entry, i0)]);
            let inb = fb.icmp(ICmpPred::Ult, idx, len);
            fb.branch(inb, body, exit_eof);

            fb.switch_to_block(body);
            let ch_p = fb.ptr_offset(ptr, idx);
            let ch = fb.load(ch_p, TypeId::I8, 1);
            fb.switch(ch, exit_ch, vec![(32, latch), (10, latch), (9, latch), (13, latch)]);

            fb.switch_to_block(latch);
            let c1 = fb.const_int(TypeId::I64, 1);
            let idx1 = fb.add(idx, c1);
            fb.store(idx_p, idx1, 8);
            fb.add_phi_incoming(i_iid, latch, idx1);
            fb.jump(hdr);

            fb.switch_to_block(exit_ch);
            fb.ret(&[ch]);

            fb.switch_to_block(exit_eof);
            let z = fb.const_int(TypeId::I8, 0);
            fb.ret(&[z]);
        }
        let mut m = mb.finish();
        let pipe = OptPipeline::for_level(OptLevel::Aggressive, target);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let has_lshr = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .any(|iid| f.insts[iid.index()].op == Opcode::LShr);
        let has_select = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .any(|iid| f.insts[iid.index()].op == Opcode::Select);
        assert!(has_lshr && !has_select, "loop whitespace switch must lower to 2-step LShr guard without Select");
    }
}
