//! Exact vector ramps for interpolation weights i/d and 1-i/d.
//! For 0 <= i <= d = 2^k, k <= 32, every value, difference and
//! increment is a multiple of 2^-k with at most 33 significant bits.
//! This includes +0 at both endpoints. No reassociation of the
//! operations consuming the weights is allowed or needed.
use super::*;
use crate::analysis::ColdTierMap;
use wz_ir::ConstData;
const V: TypeId = TypeId::V128_F64;

fn number(f: &Function, v: ValueId) -> Option<f64> {
    let c = def(f, v)?;
    if c.op != Opcode::ConstFloat || f.value_type(v)? != TypeId::F64 {
        return None;
    }
    let ConstData::Float(bits) = f.aux_consts.get(c.ops_start as usize)? else {
        return None;
    };
    Some(f64::from_bits(*bits as u64))
}
fn splat(f: &mut Function, pos: InstId, x: f64) -> ValueId {
    let k = fraction::factor(f, pos, x);
    before(f, pos, Opcode::VecSplat, V, &[k.raw()], 0)
}

fn weight(f: &Function, i: Inst, iv: ValueId) -> Option<(ValueId, bool, u64)> {
    use Opcode::*;
    if i.op != VecSplat || f.value_type(i.result)? != V {
        return None;
    }
    let &[arg] = f.inst_raw_operands(&i) else {
        return None;
    };
    let mut val = ValueId::new(arg);
    let mut div = def(f, val)?;
    let complement = div.op == FSub;
    if complement {
        let &[a, b] = f.inst_raw_operands(&div) else {
            return None;
        };
        if div.flags != InstFlags::NONE || number(f, ValueId::new(a))? != 1. {
            return None;
        }
        val = ValueId::new(b);
        div = def(f, val)?;
    }
    if div.op != FDiv || div.flags != InstFlags::NONE {
        return None;
    }
    let &[src, d] = f.inst_raw_operands(&div) else {
        return None;
    };
    let cast = def(f, ValueId::new(src))?;
    if cast.op != SIToFP || f.inst_raw_operands(&cast) != [iv.raw()] {
        return None;
    }
    let n = number(f, ValueId::new(d))?;
    let den = n as u64;
    (den.is_power_of_two() && den <= 1 << 32 && n == den as f64).then_some((val, complement, den))
}

pub(super) fn run(f: &mut Function, lp: &LoopInfo, tiers: &ColdTierMap) -> Option<()> {
    let s = series::counted(f, lp, tiers)?;
    if s.end - s.begin < 8 {
        return None;
    }
    let mut first = None;
    let mut second = None;
    for id in f.block_insts(s.head) {
        let inst = f.insts[id.index()];
        if let Some((base, reverse, d)) = weight(f, inst, s.iv) {
            let found = (base, d, inst.result);
            if reverse {
                second = Some(found)
            } else {
                first = Some(found)
            }
        }
    }
    let (x, n, asc) = first?;
    let (y, _, desc) = second?;
    if x != y || s.end > u128::from(n) + 1 {
        return None;
    }
    let head = f.blocks[s.head.index()].first_inst;
    let start = f.blocks[s.pre.index()].last_inst;
    let tail = f.blocks[s.head.index()].last_inst;
    let h = 1. / n as f64;
    let step = splat(f, start, h);
    let a = s.begin as f64 * h;
    let mut map = FxHashMap::default();
    for (old, op, init) in [(asc, Opcode::FAdd, a), (desc, Opcode::FSub, 1. - a)] {
        let initial = splat(f, start, init);
        let current = before(f, head, Opcode::Phi, V, &[s.pre.raw(), initial.raw()], 0);
        let next = before(f, tail, op, V, &[current.raw(), step.raw()], 0);
        add_edge(f, current, s.head, next);
        map.insert(old, current);
    }
    batch_replace_uses(f, &map);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};
    #[test]
    fn only_exact_interpolation_steps_become_vector_phis() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let t = TypeId::I64;
        let float = TypeId::F64;
        for (first, last, d, exact) in [
            (0, 17, 16., true),
            (3, 32, 32., true),
            (1, 18, 16., false),
            (1, 16, 17., false),
            (0, 12, 16.25, false),
        ] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("weights", vec![], vec![float], CallingConv::Rust);
            let mut b = m.build_function(id);
            let [pre, h, out] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let begin = b.const_int(t, first);
            let end = b.const_int(t, last);
            let step = b.const_int(t, 1);
            let zero = b.const_f64(0.);
            let one = b.const_f64(1.);
            let den = b.const_f64(d);
            b.jump(h);
            b.switch_to_block(h);
            let (iv, i) = b.phi(t, &[(pre, begin)]);
            let (acc, a) = b.phi(float, &[(pre, zero)]);
            let k = b.cast(Opcode::SIToFP, i, float);
            let x = b.binop(Opcode::FDiv, InstFlags::NONE, k, den);
            let y = b.binop(Opcode::FSub, InstFlags::NONE, one, x);
            let u = b.vec_splat(x, V);
            let v = b.vec_splat(y, V);
            let p = b.binop(Opcode::FMul, InstFlags::NONE, u, v);
            let lane = b.vec_extract_lane(p, 1);
            let sum = b.binop(Opcode::FAdd, InstFlags::NONE, a, lane);
            let next = b.add(i, step);
            b.add_phi_incoming(iv, h, next);
            b.add_phi_incoming(acc, h, sum);
            let more = b.icmp(ICmpPred::Slt, next, end);
            b.branch(more, h, out);
            b.switch_to_block(out);
            b.ret(&[sum]);
            b.finish();
            let orig = m.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after =
                diff_check_pass(&orig, &FpLoops, id, &[], cfg, InterpConfig::default()).unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(id).unwrap();
            assert_eq!(
                f.block_insts(h)
                    .filter(|i| {
                        let inst = f.insts[i.index()];
                        inst.op == Opcode::Phi && f.value_type(inst.result) == Some(V)
                    })
                    .count(),
                if exact { 2 } else { 0 }
            );
        }
    }
}
