//! In-place right shifts copied from high indices to low ones. A block
//! loads all source bytes before writing, so the next block's input
//! remains untouched even with one element of displacement.
use super::*;

pub(super) struct Shift {
    pre: BlockId,
    pub(super) head: BlockId,
    phi: InstId,
    first: ValueId,
    base: ValueId,
}

fn stream(f: &Function, ptr: ValueId, index: ValueId) -> Option<ValueId> {
    let p = def(f, ptr)?;
    if p.op != Opcode::PtrOffset || p.flags != InstFlags::NONE {
        return None;
    }
    let &[base, off] = f.inst_raw_operands(&p) else {
        return None;
    };
    let shift = def(f, ValueId::new(off))?;
    if shift.op != Opcode::Shl || shift.flags != InstFlags::NONE {
        return None;
    }
    let &[v, n] = f.inst_raw_operands(&shift) else {
        return None;
    };
    (v == index.raw() && const_int_of(f, ValueId::new(n))? == (3, 64)).then_some(ValueId::new(base))
}

pub(super) fn analyze(f: &Function, g: &CfgInfo, head: BlockId) -> Option<Shift> {
    use Opcode::*;
    if g.preds(head).len() != 2 {
        return None;
    }
    let &pre = g.preds(head).iter().find(|&&b| b != head)?;
    let pre_bb = &f.blocks[pre.index()];
    if pre_bb.region.is_valid() || !matches!(f.insts[pre_bb.last_inst.index()].op, Jump | Branch) {
        return None;
    }
    let phi = f.blocks[head.index()].first_inst;
    let i = f.insts[phi.index()];
    let iv = i.result;
    if i.op != Phi || f.value_type(iv) != Some(I) || f.inst_raw_operands(&i).len() != 4 {
        return None;
    }
    let first = incoming(f, i, pre)?;
    let next = incoming(f, i, head)?;
    let sub = def(f, next)?;
    if sub.op != Sub || sub.flags != InstFlags::NONE {
        return None;
    }
    let &[x, one] = f.inst_raw_operands(&sub) else {
        return None;
    };
    if x != iv.raw() || const_int_of(f, ValueId::new(one))? != (1, 64) {
        return None;
    }
    let mut src = None;
    let mut dst = None;
    for (pos, id) in f.block_insts(head).enumerate() {
        let inst = f.insts[id.index()];
        if pos >= MAX_LOOP_INSTS || inst.flags != InstFlags::NONE {
            return None;
        }
        match inst.op {
            Phi if id == phi => {}
            Sub if inst.result == next => {}
            PtrOffset | Shl | ICmp => {}
            Load if src.is_none() && copy_element(f.value_type(inst.result)) => {
                let &[p, 8] = f.inst_raw_operands(&inst) else {
                    return None;
                };
                src = Some((stream(f, ValueId::new(p), next)?, inst.result));
            }
            Store if dst.is_none() => {
                let &[p, v, 8] = f.inst_raw_operands(&inst) else {
                    return None;
                };
                dst = Some((stream(f, ValueId::new(p), iv)?, ValueId::new(v)));
            }
            Branch => {
                let &[c, t, n] = f.inst_raw_operands(&inst) else {
                    return None;
                };
                let test = def(f, ValueId::new(c))?;
                if t != head.raw() || n == t || test.op != ICmp || test.aux != ICmpPred::Sgt as u16
                {
                    return None;
                }
                let &[v, z] = f.inst_raw_operands(&test) else {
                    return None;
                };
                if v != next.raw() || const_int_of(f, ValueId::new(z))? != (0, 64) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    let (base, val) = src?;
    if dst? != (base, val)
        || !is_outside(f, head, base)
        || !is_outside(f, head, first)
        || f.insts[f.blocks[head.index()].last_inst.index()].op != Branch
    {
        return None;
    }
    Some(Shift {
        pre,
        head,
        phi,
        first,
        base,
    })
}

pub(super) fn emit(f: &mut Function, p: Shift) {
    let guard = f.create_block();
    let setup = f.create_block();
    let vector = f.create_block();
    let finish = f.create_block();
    replace_terminator_target(f, p.pre, p.head, guard);
    rename_phi_pred(f, p.head, p.pre, guard);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(guard);
    let chunk = b.const_int(I, 8);
    let minimum = b.const_int(I, 9);
    let shift = b.const_int(I, 3);
    let limit = b.const_int(I, (MAX_SAFE_ELEMS - STEP_ELEMS - 1).into());
    // Keep at least one scalar iteration so all original live-outs,
    // including the final load, are defined at the existing exit.
    let excess = b.sub(p.first, minimum);
    let ok = b.icmp(ICmpPred::Ule, excess, limit);
    b.branch(ok, setup, p.head);
    // The last partial chunk overlaps the preceding chunk. Save its
    // original source before any writes, so the overlapping stores
    // write exactly the same values. The remaining scalar trip supplies
    // all live-outs and reads element zero, which is never overwritten.
    b.switch_to_block(setup);
    let first = [8, 24, 40, 56].map(|offset| {
        let off = b.const_int(I, offset);
        let addr = b.ptr_offset(p.base, off);
        b.load(addr, V, 8)
    });
    b.jump(vector);
    b.switch_to_block(vector);
    let (counter, end) = b.phi(I, &[(setup, p.first)]);
    let start = b.sub(end, chunk);
    let bytes = b.binop(Opcode::Shl, InstFlags::NONE, start, shift);
    let src = b.ptr_offset(p.base, bytes);
    let loaded = [0, 16, 32, 48].map(|offset| {
        let off = b.const_int(I, offset);
        let ptr = b.ptr_offset(src, off);
        b.load(ptr, V, 8)
    });
    for (offset, value) in [8, 24, 40, 56].into_iter().zip(loaded) {
        let off = b.const_int(I, offset);
        let ptr = b.ptr_offset(src, off);
        b.store(ptr, value, 8);
    }
    let more = b.icmp(ICmpPred::Ugt, start, chunk);
    b.branch(more, vector, finish);
    b.add_phi_incoming(counter, vector, start);
    b.switch_to_block(finish);
    for (k, v) in [16, 32, 48, 64].into_iter().zip(first) {
        let off = b.const_int(I, k);
        let ptr = b.ptr_offset(p.base, off);
        b.store(ptr, v, 8);
    }
    let one = b.const_int(I, 1);
    b.jump(p.head);
    b.add_phi_incoming(p.phi, finish, one);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn shift_right_preserves_every_byte_across_chunks_and_tails() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for volatile in [false, true] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function("shift", vec![I], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(fid);
            let [pre, h, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let arg = b.param(0);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let slot = b.create_slot(48 * 8, 8);
            let base = b.addr_of_slot(slot);
            let mut addresses = Vec::new();
            for k in 0..48 {
                let off = b.const_int(I, k * 8);
                let ptr = b.ptr_offset(base, off);
                let v = b.const_int(I, k * k + 77 * k + 41);
                b.store(ptr, v, 8);
                addresses.push(ptr);
            }
            b.jump(h);
            b.switch_to_block(h);
            let (id, i) = b.phi(I, &[(pre, arg)]);
            let next = b.sub(i, one);
            let [src, dst] = [next, i].map(|v| {
                let off = b.binop(Opcode::Shl, InstFlags::NONE, v, three);
                b.ptr_offset(base, off)
            });
            let v = b.load_with_flags(
                src,
                I,
                8,
                if volatile {
                    InstFlags::VOLATILE
                } else {
                    InstFlags::NONE
                },
            );
            b.store(dst, v, 8);
            let more = b.icmp(ICmpPred::Sgt, next, zero);
            b.branch(more, h, exit);
            b.add_phi_incoming(id, h, next);
            b.switch_to_block(exit);
            let mut sum = v;
            for ptr in addresses {
                let x = b.load(ptr, I, 8);
                sum = b.mul(sum, three);
                sum = b.add(sum, x);
            }
            b.ret(&[sum]);
            b.finish();
            let m = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &m,
                &FpLoops,
                fid,
                &[InterpValue::i64(16)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(fid).unwrap();
            assert_eq!(
                f.insts
                    .iter()
                    .any(|op| op.op == Opcode::Load && f.value_type(op.result) == Some(V)),
                !volatile
            );
            for n in 1..48 {
                diff_check_module(
                    &m,
                    &after,
                    fid,
                    &[InterpValue::i64(n)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
