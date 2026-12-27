//! Match a conditional fold over adjacent pairs. On an inactive iteration
//! the entire scalar state passes through unchanged. Probe a group with
//! independent offsets. Return to the scalar fold at the first match, or
//! before the final iteration, so every exit keeps its original definitions.
use super::*;
use crate::passes::util::{insert_const_int_before, replace_terminator_target};

const I: TypeId = TypeId::I64;
const F: TypeId = TypeId::F64;
const WIDTH: usize = 8;

struct Plan {
    entry: BlockId,
    head: BlockId,
    latch: BlockId,
    iv: ValueId,
    state: ValueId,
    base: ValueId,
    reference: ValueId,
    threshold: ValueId,
    limit: u128,
    pred: u16,
}
fn analyze(f: &Function, g: &CfgInfo, lp: &LoopInfo) -> Option<Plan> {
    let head = lp.header;
    let entry = lp.preheader?;
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    if lp.blocks.len() != 4
        || g.preds(head).len() != 2
        || f.blocks[entry.index()].region.is_valid()
        || f.insts[f.blocks[entry.index()].last_inst.index()].op != Opcode::Jump
    {
        return None;
    }
    let term = |bb: BlockId| &f.insts[f.blocks[bb.index()].last_inst.index()];
    let &[c, yes, no] = f.inst_raw_operands(term(head)) else {
        return None;
    };
    let (active, skip) = (BlockId::new(yes), BlockId::new(no));
    if term(head).op != Opcode::Branch
        || active == skip
        || [active, skip].iter().any(|&bb| {
            !lp.blocks.contains(&bb)
                || g.preds(bb) != [head]
                || term(bb).op != Opcode::Jump
                || f.inst_raw_operands(term(bb)) != [latch.raw()]
        })
        || f.block_insts(skip).count() != 1
    {
        return None;
    }
    let &[end, back, exit] = f.inst_raw_operands(term(latch)) else {
        return None;
    };
    if term(latch).op != Opcode::Branch
        || back != head.raw()
        || lp.blocks.contains(&BlockId::new(exit))
        || f.block_insts(latch).count() != 3
    {
        return None;
    }
    let test = def(f, ValueId::new(end))?;
    let (next, bound) = binary(f, test, Opcode::ICmp)?;
    let (limit, 64) = const_int_of(f, bound)? else {
        return None;
    };
    let (iv, one) = binary(f, def(f, next)?, Opcode::Add)?;
    if test.aux != ICmpPred::Slt as u16
        || !(64..=1 << 30).contains(&limit)
        || const_int_of(f, one)? != (1, 64)
    {
        return None;
    }
    let mut phis = Vec::new();
    let mut loads = 0;
    for id in f.block_insts(head) {
        let i = f.insts[id.index()];
        if i.flags != InstFlags::NONE {
            return None;
        }
        match i.op {
            Opcode::Phi => phis.push(i.result),
            Opcode::Load => loads += 1,
            Opcode::Add
            | Opcode::Shl
            | Opcode::PtrOffset
            | Opcode::FSub
            | Opcode::FMul
            | Opcode::VecReduceAdd
            | Opcode::FCmp
            | Opcode::Branch => {}
            _ => return None,
        }
    }
    if loads != 1
        || phis.len() != 2
        || !phis.contains(&iv)
        || incoming(f, def(f, iv)?, latch)? != next
    {
        return None;
    }
    let state = *phis.iter().find(|&&v| v != iv)?;
    let merge = f.insts[f.blocks[latch.index()].first_inst.index()];
    if merge.op != Opcode::Phi
        || incoming(f, merge, skip)? != state
        || incoming(f, def(f, state)?, latch)? != merge.result
    {
        return None;
    }
    let cmp = def(f, ValueId::new(c))?;
    let (sum, threshold) = binary(f, cmp, Opcode::FCmp)?;
    let reduce = def(f, sum)?;
    if reduce.op != Opcode::VecReduceAdd || f.value_type(sum) != Some(F) {
        return None;
    }
    let &[sq] = f.inst_raw_operands(&reduce) else {
        return None;
    };
    let (a, b) = binary(f, def(f, ValueId::new(sq))?, Opcode::FMul)?;
    if a != b || f.value_type(a) != Some(V) {
        return None;
    }
    let (reference, v) = binary(f, def(f, a)?, Opcode::FSub)?;
    let load = def(f, v)?;
    if load.op != Opcode::Load
        || f.inst_links[f.value_meta(v)?.def as usize].block != head
        || load.flags != InstFlags::NONE
    {
        return None;
    }
    let &[ptr, 8] = f.inst_raw_operands(&load) else {
        return None;
    };
    let (base, index, 3) = fields::parts(f, def(f, ValueId::new(ptr))?)? else {
        return None;
    };
    let (x, k) = binary(f, def(f, index)?, Opcode::Shl)?;
    if x != iv || const_int_of(f, k)? != (1, 64) {
        return None;
    }
    for val in [base, reference, threshold] {
        let m = f.value_meta(val)?;
        if !m.flags.contains(ValueFlags::IS_PARAM)
            && lp.blocks.contains(&f.inst_links[m.def as usize].block)
        {
            return None;
        }
    }
    Some(Plan {
        entry,
        head,
        latch,
        iv,
        state,
        base,
        reference,
        threshold,
        limit,
        pred: cmp.aux,
    })
}
fn branch(f: &mut Function, bb: BlockId, yes: BlockId, no: BlockId) -> InstId {
    let (ops_start, ops_len) = f.push_operands(&[0, yes.raw(), no.raw()]);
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
    )
}

fn emit(f: &mut Function, p: Plan) {
    let top = f.create_block();
    let probes: [_; WIDTH] = std::array::from_fn(|_| f.create_block());
    let test = branch(f, top, probes[0], p.head);
    replace_terminator_target(f, p.entry, p.head, top);
    replace_terminator_target(f, p.latch, p.head, top);
    let entry = f.blocks[p.entry.index()].last_inst;
    let mut move_phi = |v: ValueId| {
        let id = f.values[v.index()].def as usize;
        let i = f.insts[id];
        let args = f.inst_raw_operands(&i).to_vec();
        let init = before(f, test, Opcode::Phi, f.value_type(v).unwrap(), &args, 0);
        let (ops_start, ops_len) = f.push_operands(&[top.raw(), init.raw()]);
        f.insts[id].ops_start = ops_start;
        f.insts[id].ops_len = ops_len;
        init
    };
    let cursor = move_phi(p.iv);
    let current = move_phi(p.state);
    let bound = insert_const_int_before(f, entry, I, p.limit - WIDTH as u128);
    let four = insert_const_int_before(f, entry, I, 4);
    let width = insert_const_int_before(f, entry, I, WIDTH as u128);
    let ok = before(
        f,
        test,
        Opcode::ICmp,
        TypeId::I1,
        &[cursor.raw(), bound.raw()],
        ICmpPred::Ult as u16,
    );
    f.operand_pool[f.insts[test.index()].ops_start as usize] = ok.raw();
    let bytes = before(f, test, Opcode::Shl, I, &[cursor.raw(), four.raw()], 0);
    let start = before(
        f,
        test,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[p.base.raw(), bytes.raw()],
        0,
    );
    let next = before(f, test, Opcode::Add, I, &[cursor.raw(), width.raw()], 0);
    for (i, &bb) in probes.iter().enumerate() {
        let miss = probes.get(i + 1).copied().unwrap_or(top);
        let br = branch(f, bb, p.head, miss);
        f.branch_weights.push((bb, 1, 32));
        let mut loc = start;
        let mut iv = cursor;
        if i > 0 {
            let offset = insert_const_int_before(f, entry, I, (i * 16) as u128);
            let k = insert_const_int_before(f, entry, I, i as u128);
            loc = before(
                f,
                br,
                Opcode::PtrOffset,
                TypeId::PTR,
                &[start.raw(), offset.raw()],
                0,
            );
            iv = before(f, br, Opcode::Add, I, &[cursor.raw(), k.raw()], 0);
        }
        let l = before(f, br, Opcode::Load, V, &[loc.raw(), 8], 0);
        let d = before(f, br, Opcode::FSub, V, &[p.reference.raw(), l.raw()], 0);
        let sq = before(f, br, Opcode::FMul, V, &[d.raw(), d.raw()], 0);
        let sum = before(f, br, Opcode::VecReduceAdd, F, &[sq.raw()], 0);
        let hit = before(
            f,
            br,
            Opcode::FCmp,
            TypeId::I1,
            &[sum.raw(), p.threshold.raw()],
            p.pred,
        );
        f.operand_pool[f.insts[br.index()].ops_start as usize] = hit.raw();
        add_edge(f, p.iv, bb, iv);
        add_edge(f, p.state, bb, current);
    }
    add_edge(f, cursor, probes[WIDTH - 1], next);
    add_edge(f, current, probes[WIDTH - 1], current);
}
pub(in super::super) fn transform(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> bool {
    let Some(p) = analyze(f, g, lp) else {
        return false;
    };
    emit(f, p);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, FCmpPred, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn ordered_probes_stop_at_hits_and_leave_a_scalar_tail() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function("scan", vec![F, I], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let [entry, head, hit, miss, latch, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let threshold = b.param(0);
        let start = b.param(1);
        let one = b.const_int(I, 1);
        let three = b.const_int(I, 3);
        let limit = b.const_int(I, 67);
        let zero = b.const_int(I, 0);
        let k = b.const_int(I, 137);
        let slot = b.create_slot(67 * 16, 8);
        let base = b.addr_of_slot(slot);
        let origin = b.const_f64(0.);
        let reference = b.vec_splat(origin, V);
        for n in 0..134 {
            let offset = b.const_int(I, n * 8);
            let ptr = b.ptr_offset(base, offset);
            let x = b.const_f64(((n / 2 * 7) % 13) as f64);
            b.store(ptr, x, 8);
        }
        b.jump(head);
        b.switch_to_block(head);
        let (iv, i) = b.phi(I, &[(entry, start)]);
        let (state, s) = b.phi(I, &[(entry, zero)]);
        let next = b.add(i, one);
        let index = b.binop(Opcode::Shl, InstFlags::NONE, i, one);
        let offset = b.binop(Opcode::Shl, InstFlags::NONE, index, three);
        let ptr = b.ptr_offset(base, offset);
        let x = b.load(ptr, V, 8);
        let d = b.binop(Opcode::FSub, InstFlags::NONE, reference, x);
        let sq = b.binop(Opcode::FMul, InstFlags::NONE, d, d);
        let sum = b.vec_reduce(Opcode::VecReduceAdd, sq);
        let accept = b.fcmp(FCmpPred::Olt, sum, threshold);
        b.branch(accept, hit, miss);
        b.switch_to_block(hit);
        let h = b.mul(s, k);
        let total = b.add(h, i);
        b.jump(latch);
        b.switch_to_block(miss);
        b.jump(latch);
        b.switch_to_block(latch);
        let (_, result) = b.phi(I, &[(hit, total), (miss, s)]);
        let cont = b.icmp(ICmpPred::Slt, next, limit);
        b.branch(cont, head, exit);
        b.add_phi_incoming(iv, latch, next);
        b.add_phi_incoming(state, latch, result);
        b.switch_to_block(exit);
        b.ret(&[result]);
        b.finish();
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &m,
            &FpLoops,
            id,
            &[InterpValue::f64(3.), InterpValue::i64(0)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        verify_module(&after).unwrap();
        assert!(after.defined_func(id).unwrap().blocks.len() >= 6 + WIDTH);
        for n in [0, 1, 7, 12, 58, 59, 66] {
            for k in [0., 0.1, 2., 5., 500., f64::NAN] {
                diff_check_module(
                    &m,
                    &after,
                    id,
                    &[InterpValue::f64(k), InterpValue::i64(n)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
