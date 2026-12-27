//! Vectorize a contiguous division by a positive power of two. With
//! truncation toward zero, negative dividends need a bias of 2^k - 1.
//! A forward dependence shorter than a batch stays on the scalar path.
use super::sparse_store::{args, branch};
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use wz_ir::FunctionBuilder;
const I: TypeId = TypeId::I64;
const V: TypeId = TypeId::V128_I64;

pub(super) fn run(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    let pre = lp.preheader?;
    if lp.blocks.len() != 1
        || g.preds(h).len() != 2
        || h.index() == 0
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
        || [pre, h]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let (next, end, again, exit) = branch(f, h, ICmpPred::Slt)?;
    let (iv, one) = args(f, next, Add)?;
    let phi = def(f, iv)?;
    let (n, 64) = const_int_of(f, end)? else {
        return None;
    };
    if again != h
        || exit == h
        || !(32..=0x7fff_ffff).contains(&n)
        || phi.op != Phi
        || phi.ops_len != 4
        || f.blocks[h.index()].first_inst.index() != f.value_meta(iv)?.def as usize
        || incoming(f, phi, h)? != next
        || const_int_of(f, incoming(f, phi, pre)?)? != (0, 64)
        || const_int_of(f, one)? != (1, 64)
    {
        return None;
    }
    let mut load = None;
    let mut store = None;
    let mut div = None;
    for id in f.block_insts(h) {
        let i = f.insts[id.index()];
        if i.flags != InstFlags::NONE {
            return None;
        }
        match i.op {
            Phi if i.result == iv => (),
            ConstInt | Add | Shl | PtrOffset | ICmp | Branch => (),
            Load if load.is_none() && f.value_type(i.result) == Some(I) => load = Some(i),
            SDiv if div.is_none() => div = Some(i),
            Store if store.is_none() => store = Some(i),
            _ => return None,
        }
    }
    let (l, s, d) = (load?, store?, div?);
    let &[addr, 8] = f.inst_raw_operands(&l) else {
        return None;
    };
    let &[dest, result, 8] = f.inst_raw_operands(&s) else {
        return None;
    };
    let (x, y) = args(f, d.result, SDiv)?;
    let (denom, 64) = const_int_of(f, y)? else {
        return None;
    };
    if x != l.result
        || result != d.result.raw()
        || !denom.is_power_of_two()
        || !(2..=1 << 62).contains(&denom)
    {
        return None;
    }
    let address = |raw| {
        let (base, idx, 3) = fields::parts(f, def(f, ValueId::new(raw))?)? else {
            return None;
        };
        let m = f.value_meta(base)?;
        (idx == iv
            && (m.flags.contains(ValueFlags::IS_PARAM) || f.inst_links[m.def as usize].block != h))
            .then_some(base)
    };
    let (src, dst) = (address(addr)?, address(dest)?);
    let k = denom.trailing_zeros() as u128;
    let [guard, body] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, guard);
    // Leave 1..=8 elements for the scalar loop, so its final results
    // (including the value loaded before the final store) remain live.
    let prefix = (n - 1) & !7;
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(guard);
    let from = b.cast(PtrToInt, src, I);
    let to = b.cast(PtrToInt, dst, I);
    let distance = b.sub(to, from);
    // AArch64 data pointers may carry different top-byte tags for
    // overlapping addresses. Compare distances modulo 2^56.
    let mask = b.const_int(I, (1u128 << 56) - 1);
    let distance = b.binop(And, InstFlags::NONE, distance, mask);
    let chunk = b.const_int(I, 64);
    let overlap = b.icmp(ICmpPred::Ult, distance, chunk);
    let zero = b.const_int(I, 0);
    let stop = b.const_int(I, prefix * 8);
    let tail = b.const_int(I, prefix);
    let shifts = [63, 64 - k, k].map(|shift| {
        let s = b.const_int(I, shift);
        b.vec_splat(s, V)
    });
    b.branch(overlap, h, body);
    b.switch_to_block(body);
    let (pos, index) = b.phi(I, &[(guard, zero)]);
    let input = b.ptr_offset(src, index);
    let output = b.ptr_offset(dst, index);
    let fields = [0, 16, 32, 48].map(|off| {
        let step = b.const_int(I, off);
        let a = b.ptr_offset(input, step);
        let d = b.ptr_offset(output, step);
        (a, d)
    });
    let values = fields.map(|(addr, _)| b.load(addr, V, 8));
    let quotients = values.map(|v| {
        let sign = b.binop(AShr, InstFlags::NONE, v, shifts[0]);
        let bias = b.binop(LShr, InstFlags::NONE, sign, shifts[1]);
        let sum = b.add(v, bias);
        b.binop(AShr, InstFlags::NONE, sum, shifts[2])
    });
    for ((_, addr), val) in fields.into_iter().zip(quotients) {
        b.store(addr, val, 8);
    }
    let after = b.add(index, chunk);
    b.add_phi_incoming(pos, body, after);
    let more = b.icmp(ICmpPred::Ult, after, stop);
    b.branch(more, body, h);
    let (start, len) = f.push_operands(&[
        guard.raw(),
        zero.raw(),
        body.raw(),
        tail.raw(),
        h.raw(),
        next.raw(),
    ]);
    let id = f.value_meta(iv).unwrap().def as usize;
    f.insts[id].ops_start = start;
    f.insts[id].ops_len = len;
    Some(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn signed_shift_preserves_rounding_live_out_and_forward_aliases() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (n, divisor) in [(32, 2), (39, 8), (41, 1 << 62), (48, 6)] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("normalize", vec![I], vec![I], CallingConv::Rust);
            let mut b = m.build_function(id);
            let [pre, h, out] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let slot = b.create_slot(80 * 8, 8);
            let base = b.addr_of_slot(slot);
            let mut ptrs = vec![];
            for k in 0..80 {
                let offset = b.const_int(I, k * 8);
                let addr = b.ptr_offset(base, offset);
                let seed = [i64::MIN, i64::MAX, -33, -1, 0, 1, 34, -70, 57][k as usize % 9];
                let x = b.const_int(I, seed as u64 as u128);
                b.store(addr, x, 8);
                ptrs.push(addr);
            }
            let src = ptrs[8];
            let dst = b.ptr_offset(base, b.param(0));
            let [zero, one, shift, end, d] = [0, 1, 3, n, divisor].map(|v| b.const_int(I, v));
            b.jump(h);
            b.switch_to_block(h);
            let (counter, i) = b.phi(I, &[(pre, zero)]);
            let offset = b.binop(Opcode::Shl, InstFlags::NONE, i, shift);
            let p = b.ptr_offset(src, offset);
            let x = b.load(p, I, 8);
            let q = b.ptr_offset(dst, offset);
            let value = b.binop(Opcode::SDiv, InstFlags::NONE, x, d);
            b.store(q, value, 8);
            let next = b.add(i, one);
            b.add_phi_incoming(counter, h, next);
            let more = b.icmp(ICmpPred::Slt, next, end);
            b.branch(more, h, out);
            b.switch_to_block(out);
            let mut hash = x;
            for ptr in ptrs {
                let v = b.load(ptr, I, 8);
                let prev = b.mul(hash, end);
                hash = b.add(prev, v);
            }
            b.ret(&[hash]);
            b.finish();
            let orig = m.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &orig,
                &FpLoops,
                id,
                &[InterpValue::i64(160)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(id).unwrap();
            assert_eq!(
                f.insts
                    .iter()
                    .any(|v| v.op == Opcode::AShr && f.value_type(v.result) == Some(V)),
                divisor != 6
            );
            for j in [0, 7, 8, 9, 11, 15, 16, 17, 28] {
                diff_check_module(
                    &orig,
                    &after,
                    id,
                    &[InterpValue::i64(8 * j)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
