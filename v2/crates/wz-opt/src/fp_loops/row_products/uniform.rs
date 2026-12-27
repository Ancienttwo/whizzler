//! Batch independent, read-only reductions with a shared conditional
//! coefficient. Compute the index-only diamond once for each column and
//! evaluate the floating point body across rows. Replay the integer
//! consumer once per result, in its original order.
use super::*;
use crate::passes::small_unroll::clone_inst_into;
use crate::passes::util::for_each_inst_value_use;

const PAIRS: usize = 4;
const GROUP: u128 = PAIRS as u128 * 2;

fn condition(f: &Function, bb: BlockId) -> Option<(ValueId, BlockId, BlockId)> {
    let t = f.insts[f.blocks[bb.index()].last_inst.index()];
    let &[v, a, b] = f.inst_raw_operands(&t) else {
        return None;
    };
    (t.op == Opcode::Branch && a != b).then_some((
        ValueId::new(v),
        BlockId::new(a),
        BlockId::new(b),
    ))
}

pub(in crate::pipeline::fp_loops) fn run(
    f: &mut Function,
    g: &CfgInfo,
    lp: &LoopInfo,
) -> Option<()> {
    use Opcode::*;
    let pre = lp.preheader?;
    let h = lp.header;
    let &[tail] = lp.latches.as_slice() else {
        return None;
    };
    let (row, zero, rows, out) = counter(f, h, pre, tail)?;
    let &[inner] = g.succs(h) else { return None };
    let (c1, short, test) = condition(f, inner)?;
    let (c2, same, alt) = condition(f, test)?;
    let &[back] = g.succs(short) else { return None };
    let (col, init, cols, latch) = counter(f, inner, h, back)?;
    let blocks = [h, inner, test, short, alt, back, tail];
    if rows < 16
        || cols < 32
        || same != short
        || latch != tail
        || lp.blocks.contains(&out)
        || blocks.iter().enumerate().any(|(n, b)| {
            blocks[..n].contains(b)
                || !lp.blocks.contains(b)
                || f.blocks[b.index()].region.is_valid()
                || f.blocks[b.index()].cold
        })
        || g.preds(h).len() != 2
        || g.preds(inner).len() != 2
        || g.preds(test) != [inner]
        || g.preds(short).len() != 2
        || g.preds(alt) != [test]
        || g.succs(alt) != [back]
        || g.preds(back).len() != 2
        || g.preds(tail) != [back]
        || f.blocks[pre.index()].region.is_valid()
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Jump
    {
        return None;
    }
    let external = |v| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    let mut scalar = Vec::new();
    let mut body = Vec::new();
    let mut consume = Vec::new();
    let mut domains = FxHashSet::default();
    domains.insert(col);
    let mut rows_only = FxHashSet::default();
    let mut input = None;
    let mut output = None;
    let mut fold = None;
    let mut weight = None;
    for bb in blocks {
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.flags != InstFlags::NONE {
                return None;
            }
            let independent = |vars: &FxHashSet<ValueId>| {
                let mut ok = true;
                for_each_inst_value_use(f, &i, |v| ok &= vars.contains(&v) || external(v));
                ok
            };
            match i.op {
                Phi if i.result == row || i.result == col => (),
                Phi if bb == h && output.is_none() && f.value_type(i.result) == Some(I) => {
                    output = Some(i)
                }
                Phi if bb == inner && fold.is_none() && f.value_type(i.result) == Some(F) => {
                    fold = Some(i)
                }
                Phi if bb == back && weight.is_none() && f.value_type(i.result) == Some(F) => {
                    weight = Some(i)
                }
                Load if bb == h && input.is_none() && i.aux == 0 => input = Some(i.result),
                Shl | PtrOffset | Add if bb == h => (),
                Branch if [inner, test, back, tail].contains(&bb) => (),
                Jump if [h, alt, short].contains(&bb) => (),
                Add | ICmp if bb == back => (),
                FAdd | FSub | FMul | FDiv if bb == back && f.value_type(i.result) == Some(F) => {
                    body.push(i);
                }
                SIToFP | UIToFP | FDiv | FMul | FAdd | FSub | And | ICmp | Add | Select
                    if (bb == inner
                        || ([test, alt].contains(&bb)
                            && matches!(i.op, And | ICmp | Add | Select)))
                        && independent(&domains) =>
                {
                    domains.insert(i.result);
                    scalar.push(i);
                }
                FAdd | FDiv | FMul | FSub | Bitcast | Add | Mul | Sub | And | Or | Xor | LShr
                | AShr | ICmp
                    if bb == tail =>
                {
                    consume.push(i);
                }
                _ => return None,
            }
        }
    }
    let (input, output, fold, weight) = (input?, output?, fold?, weight?);
    let (base, pos) = load(f, input)?;
    let initial = incoming(f, fold, h)?;
    let state = incoming(f, output, pre)?;
    let total = incoming(f, fold, back)?;
    let update = incoming(f, output, tail)?;
    let (a, bw) = (incoming(f, weight, short)?, incoming(f, weight, alt)?);
    if pos != row
        || [base, zero, init, state, initial]
            .into_iter()
            .any(|v| !external(v))
        || [c1, c2, a, bw]
            .into_iter()
            .any(|v| !external(v) && !domains.contains(&v))
        || body.is_empty()
        || body.len() > 16
        || scalar.len() > 16
        || consume.len() > 24
        || !body.iter().any(|i| i.result == total)
        || !consume.iter().any(|i| i.result == update)
    {
        return None;
    }
    domains.extend([fold.result, weight.result, input]);
    for i in &body {
        let (x, y) = args(f, i.result, i.op)?;
        if [x, y]
            .iter()
            .any(|&v| !external(v) && !domains.contains(&v))
        {
            return None;
        }
        domains.insert(i.result);
    }
    let row_end = incoming(f, def(f, row)?, tail)?;
    rows_only.extend([total, output.result, row, row_end]);
    for i in &consume {
        let mut ok = true;
        for_each_inst_value_use(f, i, |v| ok &= external(v) || rows_only.contains(&v));
        if !ok {
            return None;
        }
        rows_only.insert(i.result);
    }
    let [group, loop_bb, finish] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, group);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(group);
    let (ri, r) = b.phi(I, &[(pre, zero)]);
    let (dest, mut hash) = b.phi(I, &[(pre, state)]);
    let shift = b.const_int(I, 3);
    let bytes = b.binop(Shl, InstFlags::NONE, r, shift);
    let start = b.ptr_offset(base, bytes);
    let values: [_; PAIRS] = std::array::from_fn(|t| {
        let off = b.const_int(I, t as u128 * 16);
        let ptr = b.ptr_offset(start, off);
        b.load(ptr, V, 8)
    });
    let seed = b.vec_splat(initial, V);
    let one = b.const_int(I, 1);
    let end = b.const_int(I, cols);
    b.jump(loop_bb);
    b.switch_to_block(loop_bb);
    let (idx, j) = b.phi(I, &[(group, init)]);
    let sums: [_; PAIRS] = std::array::from_fn(|_| b.phi(V, &[(group, seed)]));
    let mut map = FxHashMap::default();
    map.insert(col, j);
    for i in scalar {
        clone_inst_into(b.func_mut(), loop_bb, i, &mut map);
    }
    let value = |v| map.get(&v).copied().unwrap_or(v);
    // Retain short-circuit semantics even if the second condition is poison.
    let either = b.select(value(c1), value(c1), value(c2));
    let coef = b.select(either, value(a), value(bw));
    map.insert(weight.result, coef);
    let mut lanes = FxHashMap::default();
    lanes.insert(input, values);
    lanes.insert(fold.result, sums.map(|s| s.1));
    for op in body {
        let (x, y) = args(b.func_mut(), op.result, op.op).unwrap();
        let [xs, ys] = [x, y].map(|v| {
            *lanes
                .entry(v)
                .or_insert_with(|| [b.vec_splat(map.get(&v).copied().unwrap_or(v), V); PAIRS])
        });
        let results = std::array::from_fn(|t| b.binop(op.op, InstFlags::NONE, xs[t], ys[t]));
        lanes.insert(op.result, results);
    }
    let results = lanes[&total];
    for (s, t) in sums.into_iter().zip(results) {
        b.add_phi_incoming(s.0, loop_bb, t);
    }
    let next = b.add(j, one);
    b.add_phi_incoming(idx, loop_bb, next);
    let more = b.icmp(ICmpPred::Ult, next, end);
    b.branch(more, loop_bb, finish);
    b.switch_to_block(finish);
    let mut pos = r;
    for t in 0..GROUP as usize {
        let v = b.vec_extract_lane(results[t / 2], (t % 2) as u8);
        let mut m = FxHashMap::default();
        let next_row = b.add(pos, one);
        m.extend([
            (total, v),
            (output.result, hash),
            (row, pos),
            (row_end, next_row),
        ]);
        for &i in &consume {
            clone_inst_into(b.func_mut(), finish, i, &mut m);
        }
        hash = m[&update];
        pos = next_row;
    }
    b.add_phi_incoming(ri, finish, pos);
    b.add_phi_incoming(dest, finish, hash);
    let bound = b.const_int(I, rows - GROUP);
    let again = b.icmp(ICmpPred::Ult, pos, bound);
    b.branch(again, group, h);
    for (phi, v, last) in [(row, pos, row_end), (output.result, hash, update)] {
        let id = f.values[phi.index()].def as usize;
        let ops = f.push_operands(&[finish.raw(), v.raw(), tail.raw(), last.raw()]);
        (f.insts[id].ops_start, f.insts[id].ops_len) = ops;
    }
    Some(())
}
