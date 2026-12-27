//! Unroll a contiguous plus strided integer reduction four ways. Keeping
//! the two addresses as induction variables avoids a multiply per element.
//! A scalar last iteration supplies every original live-out.
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use wz_ir::FunctionBuilder;
const I: TypeId = TypeId::I64;

fn pair(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let i = def(f, v)?;
    let &[x, y] = f.inst_raw_operands(&i) else {
        return None;
    };
    (i.op == op && i.flags == InstFlags::NONE).then_some((ValueId::new(x), ValueId::new(y)))
}

fn stream(f: &Function, h: BlockId, v: ValueId) -> Option<(ValueId, ValueId, ValueId)> {
    let load = def(f, v)?;
    if f.value_type(v)? != I
        || load.op != Opcode::Load
        || f.inst_links[f.values[v.index()].def as usize].block != h
    {
        return None;
    }
    let &[ptr, 8] = f.inst_raw_operands(&load) else {
        return None;
    };
    let (base, bytes) = pair(f, ValueId::new(ptr), Opcode::PtrOffset)?;
    let (idx, bits) = pair(f, bytes, Opcode::Shl)?;
    if const_int_of(f, bits)? != (3, 64) || f.value_type(idx)? != I {
        return None;
    }
    let (a, b) = pair(f, idx, Opcode::Add)?;
    Some((base, a, b))
}

fn branch(f: &Function, b: BlockId, h: BlockId) -> Option<(ValueId, ValueId, ICmpPred)> {
    let i = f.insts[f.blocks[b.index()].last_inst.index()];
    let &[c, yes, no] = f.inst_raw_operands(&i) else {
        return None;
    };
    if i.op != Opcode::Branch || yes != h.raw() || yes == no {
        return None;
    }
    let v = ValueId::new(c);
    let (a, b) = pair(f, v, Opcode::ICmp)?;
    Some((a, b, ICmpPred::from_u16(def(f, v)?.aux)?))
}

pub(super) fn run(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    if lp.blocks.len() != 1
        || h.index() == 0
        || g.preds(h).len() != 2
        || f.blocks[h.index()].region.is_valid()
        || f.blocks[h.index()].cold
    {
        return None;
    }
    let &pre = g.preds(h).iter().find(|&&b| b != h)?;
    if f.blocks[pre.index()].region.is_valid() {
        return None;
    }
    let (next, end, order) = branch(f, h, h)?;
    let (iv, one) = pair(f, next, Add)?;
    let induction = def(f, iv)?;
    if !matches!(order, ICmpPred::Slt | ICmpPred::Ult)
        || const_int_of(f, one)? != (1, 64)
        || induction.op != Phi
        || incoming(f, induction, h)? != next
    {
        return None;
    }
    let start = incoming(f, induction, pre)?;
    // The pretest makes end - start the exact unsigned trip count,
    // even for a signed interval spanning zero.
    if branch(f, pre, h)? != (start, end, order) {
        return None;
    }
    let mut other = None;
    let mut loads = 0;
    let mut saw_iv = false;
    for (n, id) in f.block_insts(h).enumerate() {
        let i = f.insts[id.index()];
        if n > 23 || i.flags != InstFlags::NONE {
            return None;
        }
        match i.op {
            Phi if i.result == iv => saw_iv = true,
            Phi if other.is_none() => other = Some(i),
            Load => loads += 1,
            ICmp | Add | Mul | Shl | PtrOffset | Select | Branch => {}
            _ => return None,
        }
    }
    let acc = other?;
    if !saw_iv || loads != 2 || acc.ops_len != 4 || induction.ops_len != 4 {
        return None;
    }
    let init = incoming(f, acc, pre)?;
    let result = incoming(f, acc, h)?;
    let choice = def(f, result)?;
    if choice.op != Select {
        return None;
    }
    let &[test, yes, no] = f.inst_raw_operands(&choice) else {
        return None;
    };
    let test = ValueId::new(test);
    let pred = ICmpPred::from_u16(def(f, test)?.aux)?;
    let (lhs, rhs) = pair(f, test, ICmp)?;
    if matches!(pred, ICmpPred::Eq | ICmpPred::Ne) || yes != lhs.raw() || no != rhs.raw() {
        return None;
    }
    let sum = if lhs == acc.result {
        rhs
    } else if rhs == acc.result {
        lhs
    } else {
        return None;
    };
    let (a, b) = pair(f, sum, Add)?;
    if a == b {
        return None;
    }
    let mut row = stream(f, h, a)?;
    let mut col = stream(f, h, b)?;
    if col.1 == iv || col.2 == iv {
        std::mem::swap(&mut row, &mut col);
    }
    let bias = if row.1 == iv {
        row.2
    } else if row.2 == iv {
        row.1
    } else {
        return None;
    };
    let (offset, stride) = [(col.1, col.2), (col.2, col.1)]
        .into_iter()
        .find_map(|(off, x)| {
            let (i, k) = pair(f, x, Mul)?;
            (i == next).then_some((off, k))
        })?;
    let (pitch, 64) = const_int_of(f, stride)? else {
        return None;
    };
    if !(2..=1024).contains(&pitch) {
        return None;
    }
    for v in [bias, offset, row.0, col.0, end, stride] {
        let m = f.value_meta(v)?;
        if !m.flags.contains(ValueFlags::IS_PARAM) && f.inst_links[m.def as usize].block == h {
            return None;
        }
    }
    let [check, enter, group, resume] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, check);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(check);
    let n = b.sub(end, start);
    let four = b.const_int(I, 4);
    let enough = b.icmp(ICmpPred::Ugt, n, four);
    b.branch(enough, enter, resume);
    b.switch_to_block(enter);
    let three = b.const_int(I, 3);
    let first = b.add(start, bias);
    let one = b.const_int(I, 1);
    let i = b.add(start, one);
    let scaled = b.mul(i, stride);
    let second = b.add(scaled, offset);
    let [x, y] = [(row.0, first), (col.0, second)].map(|(ptr, i)| {
        let bytes = b.binop(Shl, InstFlags::NONE, i, three);
        b.ptr_offset(ptr, bytes)
    });
    b.jump(group);
    b.switch_to_block(group);
    let (p_id, p) = b.phi(TypeId::PTR, &[(enter, x)]);
    let (q_id, q) = b.phi(TypeId::PTR, &[(enter, y)]);
    let (left, remaining) = b.phi(I, &[(enter, n)]);
    let (carry, best) = b.phi(I, &[(enter, init)]);
    let mut read = |base: ValueId, step: u128| {
        [0, 1, 2, 3].map(|k| {
            let off = b.const_int(I, k * 8 * step);
            let ptr = b.ptr_offset(base, off);
            b.load(ptr, I, 8)
        })
    };
    let a = read(p, 1);
    let c = read(q, pitch);
    let [r, s, t, u] = [0, 1, 2, 3].map(|k| b.add(a[k], c[k]));
    let mut pick = |x, y| {
        let lt = b.icmp(pred, x, y);
        b.select(lt, x, y)
    };
    let l = pick(r, s);
    let r = pick(t, u);
    let block = pick(l, r);
    let reduced = pick(best, block);
    b.add_phi_incoming(carry, group, reduced);
    for (id, base, step) in [(p_id, p, 1), (q_id, q, pitch)] {
        let off = b.const_int(I, 32 * step);
        let ptr = b.ptr_offset(base, off);
        b.add_phi_incoming(id, group, ptr);
    }
    let rest = b.sub(remaining, four);
    b.add_phi_incoming(left, group, rest);
    let more = b.icmp(ICmpPred::Ugt, rest, four);
    let cursor = b.sub(end, rest);
    b.branch(more, group, resume);
    b.switch_to_block(resume);
    let (_, tail) = b.phi(I, &[(check, start), (group, cursor)]);
    let (_, subtotal) = b.phi(I, &[(check, init), (group, reduced)]);
    b.jump(h);
    for (val, first, back) in [(iv, tail, next), (acc.result, subtotal, result)] {
        let id = f.values[val.index()].def as usize;
        let ops = f.push_operands(&[resume.raw(), first.raw(), h.raw(), back.raw()]);
        (f.insts[id].ops_start, f.insts[id].ops_len) = ops;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};
    #[test]
    fn strided_pairs_preserve_signed_wrap_ties_and_tail() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (pred, volatile) in [
            (ICmpPred::Slt, false),
            (ICmpPred::Uge, false),
            (ICmpPred::Eq, false),
            (ICmpPred::Sgt, true),
        ] {
            let mut m = ModuleBuilder::new(target);
            let fid = m.declare_function("reduce", vec![I, I], vec![I], CallingConv::Rust);
            let mut b = m.build_function(fid);
            let [entry, h, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let start = b.param(0);
            let end = b.param(1);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let pitch = b.const_int(I, 5);
            let init = b.const_int(I, 37);
            let slot = b.create_slot(128 * 8, 8);
            let base = b.addr_of_slot(slot);
            for k in 0..128 {
                let off = b.const_int(I, k * 8);
                let p = b.ptr_offset(base, off);
                let val = b.const_int(I, ((k * 17) % 23) | ((k % 2) << 63));
                b.store(p, val, 8);
            }
            let any = b.icmp(ICmpPred::Slt, start, end);
            b.branch(any, h, exit);
            b.switch_to_block(h);
            let (driver, i) = b.phi(I, &[(entry, start)]);
            let (state, best) = b.phi(I, &[(entry, init)]);
            let next = b.add(i, one);
            let row = b.add(i, pitch);
            let col = b.mul(next, pitch);
            let col = b.add(col, end);
            let [a, c] = [row, col].map(|idx| {
                let offset = b.binop(Opcode::Shl, InstFlags::NONE, idx, three);
                let ptr = b.ptr_offset(base, offset);
                b.load_with_flags(
                    ptr,
                    I,
                    8,
                    if volatile {
                        InstFlags::VOLATILE
                    } else {
                        InstFlags::NONE
                    },
                )
            });
            let x = b.add(a, c);
            let take = b.icmp(pred, best, x);
            let fold = b.select(take, best, x);
            b.add_phi_incoming(driver, h, next);
            b.add_phi_incoming(state, h, fold);
            let again = b.icmp(ICmpPred::Slt, next, end);
            b.branch(again, h, exit);
            b.switch_to_block(exit);
            let (_, result) = b.phi(I, &[(entry, init), (h, fold)]);
            b.ret(&[result]);
            b.finish();
            let orig = m.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let args = |s, n| [InterpValue::i64(s), InterpValue::i64(n)];
            let after = diff_check_pass(
                &orig,
                &FpLoops,
                fid,
                &args(0, 17),
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            assert_eq!(
                after.defined_func(fid).unwrap().blocks.len() > 3,
                !volatile && pred != ICmpPred::Eq
            );
            for s in [-1, 0, 1, 3] {
                for n in 0..=19 {
                    diff_check_module(&orig, &after, fid, &args(s, n), InterpConfig::default())
                        .unwrap();
                }
            }
        }
    }
}
