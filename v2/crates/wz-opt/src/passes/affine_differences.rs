//! Strength-reduce groups of affine expressions sharing a unit-stride
//! counter. In wrapping arithmetic, A - B * (i - C) advances by -B.
//! Start with the same arithmetic at the actual (possibly dynamic) origin.
//! Only handle groups with multiple runtime multipliers in an inner loop.
use super::*;
use crate::analysis::LoopInfo;

struct Line {
    out: ValueId,
    base: ValueId,
    step: ValueId,
    offset: ValueId,
    init: ValueId,
    iv: ValueId,
}

const I: TypeId = TypeId::I64;

fn line(f: &Function, dom: &DomTree, pre: BlockId, lp: &LoopInfo, i: Inst) -> Option<Line> {
    if i.op != Opcode::Sub || i.flags != InstFlags::NONE || f.value_type(i.result) != Some(I) {
        return None;
    }
    let outside = |v: ValueId| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || dom.dominates(f.inst_links[m.def as usize].block, pre)
        })
    };
    let get = |v: ValueId, op: Opcode| {
        let m = f.value_meta(v)?;
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let d = f.insts[m.def as usize];
        (d.op == op && d.flags == InstFlags::NONE).then_some(d)
    };
    let args = |op: Inst| {
        let &[a, b] = f.inst_raw_operands(&op) else {
            return None;
        };
        Some((ValueId::new(a), ValueId::new(b)))
    };
    let (base, prod) = args(i)?;
    if !outside(base) {
        return None;
    }
    let (a, b) = args(get(prod, Opcode::Mul)?)?;
    let (step, x) = if outside(a) { (a, b) } else { (b, a) };
    if !outside(step) || const_int_of(f, step).is_some() {
        return None;
    }
    let (iv, offset) = args(get(x, Opcode::Sub)?)?;
    if !outside(offset)
        || f.value_meta(iv)?.flags.contains(ValueFlags::IS_PARAM)
        || f.inst_links[f.value_meta(iv)?.def as usize].block != lp.header
    {
        return None;
    }
    let phi = get(iv, Opcode::Phi)?;
    if phi.ops_len != 4 {
        return None;
    }
    let inc = f.phi_incomings(&phi);
    let init = inc.iter().find(|p| p.0 == pre)?.1;
    let next = inc.iter().find(|p| p.0 == lp.latches[0])?.1;
    is_step_plus_one(f, iv, next).then_some(Line {
        out: i.result,
        base,
        step,
        offset,
        init,
        iv,
    })
}

fn value(f: &mut Function, site: InstId, op: Opcode, args: &[u32]) -> ValueId {
    let result = f.alloc_value(f.insts.len() as u32, I, ValueFlags::NONE);
    let (ops_start, ops_len) = f.push_operands(args);
    f.insert_inst_before(
        site,
        Inst {
            op,
            flags: InstFlags::NONE,
            aux: 0,
            result,
            ops_start,
            ops_len,
        },
    );
    result
}

pub(super) fn run(f: &mut Function, dom: &DomTree, loops: &LoopForest) -> bool {
    let mut remap = FxHashMap::default();
    for lp in &loops.loops {
        let Some(pre) = lp.preheader else { continue };
        let &[back] = lp.latches.as_slice() else {
            continue;
        };
        if !lp.children.is_empty()
            || lp.blocks.len() > 32
            || f.blocks[pre.index()].region.is_valid()
            || lp
                .blocks
                .iter()
                .any(|bb| f.blocks[bb.index()].region.is_valid())
        {
            continue;
        }
        let entry = f.blocks[pre.index()].last_inst;
        let head = f.blocks[lp.header.index()].first_inst;
        let end = f.blocks[back.index()].last_inst;
        if f.insts[entry.index()].op != Opcode::Jump || f.insts[end.index()].op != Opcode::Jump {
            continue;
        }
        let mut lines = Vec::new();
        for &bb in &lp.blocks {
            if !dom.dominates(bb, back) {
                continue;
            }
            for id in f.block_insts(bb) {
                if let Some(x) = line(f, dom, pre, lp, f.insts[id.index()]) {
                    lines.push(x);
                }
            }
        }
        if !(2..=4).contains(&lines.len()) || lines.iter().any(|x| x.iv != lines[0].iv) {
            continue;
        }
        for x in lines {
            let delta = value(f, entry, Opcode::Sub, &[x.init.raw(), x.offset.raw()]);
            let prod = value(f, entry, Opcode::Mul, &[x.step.raw(), delta.raw()]);
            let first = value(f, entry, Opcode::Sub, &[x.base.raw(), prod.raw()]);
            let phi = value(
                f,
                head,
                Opcode::Phi,
                &[pre.raw(), first.raw(), back.raw(), first.raw()],
            );
            let next = value(f, end, Opcode::Sub, &[phi.raw(), x.step.raw()]);
            let inst = f.insts[f.value_meta(phi).unwrap().def as usize];
            f.operand_pool[inst.ops_start as usize + 3] = next.raw();
            remap.insert(x.out, phi);
        }
    }
    batch_replace_uses(f, &remap) > 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder};
    use wz_target::TargetSpec;
    #[test]
    fn dynamic_origin_and_wrapping_products() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for stride in [1, 2] {
            let mut m = ModuleBuilder::new(target);
            let fid = m.declare_function("lines", vec![I; 4], vec![I], CallingConv::Rust);
            let mut b = m.build_function(fid);
            let [pre, h, body, end] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let (start, limit, a, c) = (b.param(0), b.param(1), b.param(2), b.param(3));
            let zero = b.const_int(I, 0);
            let step = b.const_int(I, stride);
            b.jump(h);
            b.switch_to_block(h);
            let (idx, iv) = b.phi(I, &[(pre, start)]);
            let (out, sum) = b.phi(I, &[(pre, zero)]);
            let test = b.icmp(ICmpPred::Slt, iv, limit);
            b.branch(test, body, end);
            b.switch_to_block(body);
            let mut s = sum;
            for (x, y) in [(a, c), (c, a)] {
                let off = b.sub(iv, x);
                let delta = b.mul(y, off);
                let row = b.sub(limit, delta);
                s = b.add(s, row);
            }
            let next = b.add(iv, step);
            b.add_phi_incoming(idx, body, next);
            b.add_phi_incoming(out, body, s);
            b.jump(h);
            b.switch_to_block(end);
            b.ret(&[sum]);
            b.finish();
            let m = m.finish();
            for args in [
                [0, 0, 7, 9],
                [7, 8, 2, 4],
                [-10, 10, i64::MAX, i64::MIN],
                [-3, 45, -17, 31],
            ] {
                let post = diff_check_pass(
                    &m,
                    &RangeInclusiveOptPass,
                    fid,
                    &args.map(InterpValue::i64),
                    OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                    InterpConfig::default(),
                )
                .unwrap();
                let f = post.defined_func(fid).unwrap();
                let phis = f
                    .block_insts(h)
                    .filter(|id| f.insts[id.index()].op == Opcode::Phi)
                    .count();
                assert_eq!(phis, if stride == 1 { 4 } else { 2 });
            }
        }
    }
}
