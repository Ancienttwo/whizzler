//! Unroll the rejection edge of a strided record filter. Invariant
//! loads are reusable only across misses. A hit restarts the original
//! scalar iteration and invalidates every cached load before resuming.
use super::*;
use crate::passes::small_unroll::clone_inst_into;

const LANES: usize = 6;

pub(in crate::pipeline::fp_loops) fn run(
    f: &mut Function,
    g: &CfgInfo,
    lp: &LoopInfo,
) -> Option<()> {
    use Opcode::*;
    let h = lp.header;
    let pre = lp.preheader?;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    if g.preds(h).len() != 2
        || f.blocks[pre.index()].region.is_valid()
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
        || f.block_insts(back).count() != 3
        || !f.block_insts(back).all(|id| {
            let i = f.insts[id.index()];
            i.flags == InstFlags::NONE && matches!(i.op, Add | ICmp | Branch)
        })
    {
        return None;
    }
    let (next, end, again, out) = branch(f, back, ICmpPred::Slt)?;
    let (iv, unit) = args(f, next, Add)?;
    let phi = def(f, iv)?;
    let (n, 64) = const_int_of(f, end)? else {
        return None;
    };
    let (score, bound, hit, miss) = branch(f, h, ICmpPred::Slt)?;
    if again != h
        || lp.blocks.contains(&out)
        || !lp.blocks.contains(&hit)
        || !lp.blocks.contains(&miss)
        || g.preds(miss) != [h]
        || g.succs(miss) != [back]
        || f.block_insts(miss).count() != 1
        || f.insts[f.blocks[miss.index()].last_inst.index()].op != Jump
        || !(128..=1 << 28).contains(&n)
        || const_int_of(f, unit)? != (1, 64)
        || phi.op != Phi
        || f.inst_links[f.value_meta(iv)?.def as usize].block != h
        || phi.ops_len != 4
        || incoming(f, phi, back)? != next
    {
        return None;
    }
    let zero = incoming(f, phi, pre)?;
    if const_int_of(f, zero)? != (0, 64) || f.value_type(score)? != I {
        return None;
    }
    let mut stable = Vec::new();
    let mut body = Vec::new();
    let mut streams = Vec::new();
    let mut stride = None;
    let mut base = None;
    for id in f.block_insts(h) {
        let inst = f.insts[id.index()];
        if inst.flags != InstFlags::NONE || body.len() > 12 {
            return None;
        }
        match inst.op {
            Phi if inst.result == iv => (),
            Load if inst.aux == 0 && f.value_type(inst.result)? == I => {
                let &[raw, 8] = f.inst_raw_operands(&inst) else {
                    return None;
                };
                let p = ValueId::new(raw);
                let m = f.value_meta(p)?;
                if m.flags.contains(ValueFlags::IS_PARAM)
                    || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
                {
                    stable.push(inst);
                    continue;
                }
                let (src, mut index) = array_index_8(f, p)?;
                let k = if let Some((idx, c)) = args(f, index, Add) {
                    index = idx;
                    const_int_of(f, c)?.0
                } else {
                    0
                };
                let (i, s) = args(f, index, Mul)?;
                let (d, 64) = const_int_of(f, s)? else {
                    return None;
                };
                let m = f.value_meta(src)?;
                if i != iv
                    || !(2..=8).contains(&d)
                    || k >= d
                    || *stride.get_or_insert(d) != d
                    || *base.get_or_insert(src) != src
                    || (!m.flags.contains(ValueFlags::IS_PARAM)
                        && lp.blocks.contains(&f.inst_links[m.def as usize].block))
                {
                    return None;
                }
                streams.push((inst.result, k));
            }
            Add | Sub | Mul | Shl | PtrOffset | ICmp => body.push(inst),
            Branch => (),
            _ => return None,
        }
    }
    if streams.len() != 2
        || !(2..=4).contains(&stable.len())
        || !stable.iter().any(|i| i.result == bound)
    {
        return None;
    }
    // Trace only the score arithmetic. Stream pointers are rebuilt
    // from their checked linear forms, with fixed offsets in each lane.
    let mut needed = FxHashSet::default();
    needed.insert(score);
    let mut math = Vec::new();
    for i in body.into_iter().rev() {
        if !needed.contains(&i.result) {
            continue;
        }
        if !matches!(i.op, Add | Sub | Mul) {
            return None;
        }
        for_each_inst_value_use(f, &i, |v| {
            needed.insert(v);
        });
        math.push(i);
    }
    if !(2..=7).contains(&math.len())
        || needed.contains(&iv)
        || !streams.iter().all(|s| needed.contains(&s.0))
    {
        return None;
    }
    let (base, stride) = (base?, stride?);
    let check = f.create_block();
    let setup = f.create_block();
    let probes: [_; LANES] = std::array::from_fn(|_| f.create_block());
    let resume: [_; LANES] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, check);
    replace_terminator_target(f, back, h, check);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(check);
    let (cursor, pos) = b.phi(I, &[(pre, zero), (back, next)]);
    let limit = b.const_int(I, n - LANES as u128);
    let width = b.const_int(I, LANES as u128);
    let step = b.add(pos, width);
    let enough = b.icmp(ICmpPred::Ult, pos, limit);
    b.branch(enough, setup, h);
    b.switch_to_block(setup);
    let mut map = FxHashMap::default();
    for inst in stable {
        clone_inst_into(b.func_mut(), setup, inst, &mut map);
    }
    let bytes = b.const_int(I, stride * 8);
    let offset = b.mul(pos, bytes);
    let addr = b.ptr_offset(base, offset);
    b.jump(probes[0]);
    let mut words = vec![check.raw(), pos.raw()];
    for (k, bb) in probes.iter().copied().enumerate() {
        b.switch_to_block(bb);
        for &(v, field) in &streams {
            let off = b.const_int(I, 8 * (stride * k as u128 + field));
            let ptr = b.ptr_offset(addr, off);
            map.insert(v, b.load(ptr, I, 8));
        }
        for &i in math.iter().rev() {
            clone_inst_into(b.func_mut(), bb, i, &mut map);
        }
        let take = b.icmp(ICmpPred::Slt, map[&score], map[&bound]);
        b.branch(take, resume[k], probes.get(k + 1).copied().unwrap_or(check));
        b.set_branch_weight(bb, 1, 32);
        b.switch_to_block(resume[k]);
        let delta = b.const_int(I, k as u128);
        let j = b.add(pos, delta);
        b.jump(h);
        words.extend([resume[k].raw(), j.raw()]);
    }
    b.add_phi_incoming(cursor, probes[LANES - 1], step);
    let ops = f.push_operands(&words);
    let index = f.value_meta(iv).unwrap().def as usize;
    (f.insts[index].ops_start, f.insts[index].ops_len) = ops;
    f.branch_weights.retain(|&(bb, _, _)| bb != back);
    Some(())
}
