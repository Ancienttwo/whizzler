//! Fuse a constant-trip three-point stencil with a pointwise update of
//! its input. Keep one old pair live across iterations. No future read
//! can then observe the newly written input. Both scalar loops remain
//! intact on the overlapping path.
use super::*;
use crate::analysis::{ColdTierMap, LoopForest};

struct Plan {
    pre: BlockId,
    exit: BlockId,
    producer: StreamPlan,
    consumer: StreamPlan,
    src: ValueId,
    dst: ValueId,
    first: u128,
    end: u128,
    loads: FxHashMap<ValueId, Read>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Read {
    Left,
    Center,
    Right,
    Output,
}

fn address(f: &Function, ptr: ValueId) -> Option<(ValueId, ValueId)> {
    let (base, bytes) = binary(f, ptr, Opcode::PtrOffset)?;
    let (idx, scale) = binary(f, bytes, Opcode::Shl)?;
    (const_int_of(f, scale)? == (3, 64) && f.value_type(idx)? == I).then_some((base, idx))
}

fn load_kind(f: &Function, ptr: ValueId, iv: ValueId, src: ValueId, dst: ValueId) -> Option<Read> {
    let (base, idx) = address(f, ptr)?;
    if base == dst {
        return (idx == iv).then_some(Read::Output);
    }
    if base != src {
        return None;
    }
    if idx == iv {
        return Some(Read::Center);
    }
    for (op, kind) in [(Opcode::Add, Read::Right), (Opcode::Sub, Read::Left)] {
        if let Some((v, delta)) = binary(f, idx, op)
            && v == iv
            && const_int_of(f, delta)? == (1, 64)
        {
            return Some(kind);
        }
    }
    None
}

fn plan(
    f: &Function,
    g: &CfgInfo,
    p: &LoopInfo,
    q: &LoopInfo,
    escape: &mut Option<Vec<bool>>,
) -> Option<Plan> {
    let pre = p.preheader?;
    let &[exit] = q.exit_blocks.as_slice() else {
        return None;
    };
    if f.blocks[pre.index()].region.is_valid()
        || f.blocks[exit.index()].region.is_valid()
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Opcode::Jump
        || f.insts[f.blocks[exit.index()].first_inst.index()].op == Opcode::Phi
    {
        return None;
    }
    let producer = analyze(f, g, p)?;
    let consumer = analyze(f, g, q)?;
    if producer.second.is_some() || consumer.second.is_some() {
        return None;
    }
    // All memory addresses must be available before the loops. In
    // particular, disallow invariant loads of metadata in either loop.
    if producer
        .reads
        .iter()
        .chain(&consumer.reads)
        .any(|&(_, varying)| !varying)
    {
        return None;
    }
    let (dst, i) = address(f, producer.dst)?;
    let (src, j) = address(f, consumer.dst)?;
    if dst == src || i != producer.iv || j != consumer.iv {
        return None;
    }
    let (first, 64) = const_int_of(f, producer.first)? else {
        return None;
    };
    let (end, 64) = const_int_of(f, producer.end)? else {
        return None;
    };
    // The small positive bounds from analyze() plus first >= 1
    // exclude all subscript or byte-offset wrap, including the halo.
    if first == 0
        || first >= end
        || end - first < 32
        || !(end - first).is_multiple_of(2)
        || const_int_of(f, consumer.first)? != (first, 64)
        || const_int_of(f, consumer.end)? != (end, 64)
    {
        return None;
    }
    // The second pass only observes same-index input and updated output.
    // In particular a shifted output read might need a future result.
    let mut loads = FxHashMap::default();
    let mut left = false;
    let mut right = false;
    let mut forwarded = false;
    for s in [&producer, &consumer] {
        for op in &s.ops {
            if op.op != Opcode::Load {
                continue;
            }
            let ptr = ValueId::new(f.inst_raw_operands(op)[0]);
            let kind = load_kind(f, ptr, s.iv, src, dst)?;
            if s.header == producer.header {
                left |= kind == Read::Left;
                right |= kind == Read::Right;
            } else {
                if matches!(kind, Read::Left | Read::Right) {
                    return None;
                }
                forwarded |= kind == Read::Output;
            }
            loads.insert(op.result, kind);
        }
    }
    if !left || !right || !forwarded {
        return None;
    }
    // Also excludes values passed from the first loop to the second.
    let live = escape.get_or_insert_with(|| live_out_blocks(f));
    if live[p.header.index()] || live[q.header.index()] {
        return None;
    }
    Some(Plan {
        pre,
        exit,
        producer,
        consumer,
        src,
        dst,
        first,
        end,
        loads,
    })
}

pub(in super::super) fn transform(
    f: &mut Function,
    g: &CfgInfo,
    loops: &LoopForest,
    tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<[BlockId; 2]> {
    if cfg.target.target.max_simd_width().bytes() < 16 {
        return None;
    }
    let eligible = |lp: &LoopInfo| {
        lp.blocks.len() == 1
            && tiers.tier(lp.header) == crate::Tier::Hot
            && !f.blocks[lp.header.index()].region.is_valid()
            && !f.blocks[lp.header.index()].cold
    };
    let mut escape = None;
    for p in loops.loops.iter().rev().filter(|lp| eligible(lp)) {
        let &[bridge] = p.exit_blocks.as_slice() else {
            continue;
        };
        let bb = &f.blocks[bridge.index()];
        if g.preds(bridge) != [p.header]
            || bb.region.is_valid()
            || bb.first_inst != bb.last_inst
            || f.insts[bb.last_inst.index()].op != Opcode::Jump
        {
            continue;
        }
        let &[next] = g.succs(bridge) else { continue };
        let Some(id) = loops.block_loop[next.index()] else {
            continue;
        };
        let q = &loops.loops[id.index()];
        if q.header == next
            && q.preheader == Some(bridge)
            && q.parent == p.parent
            && p.id != id
            && eligible(q)
            && allow_loop_expansion(cfg.level, tiers.tier(p.header), 128, 640)
            && let Some(pair) = plan(f, g, p, q, &mut escape)
        {
            emit_fused(f, pair);
            return Some([p.header, q.header]);
        }
    }
    None
}
fn ptr(f: &mut Function, at: InstId, base: ValueId, offset: ValueId) -> ValueId {
    before(
        f,
        at,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[base.raw(), offset.raw()],
        0,
    )
}
fn load(f: &mut Function, at: InstId, addr: ValueId) -> ValueId {
    before(f, at, Opcode::Load, V, &[addr.raw(), 8], 0)
}
fn store(f: &mut Function, at: InstId, addr: ValueId, v: ValueId) {
    let (ops_start, ops_len) = f.push_operands(&[addr.raw(), v.raw(), 8]);
    f.insert_inst_before(
        at,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            aux: 0,
            ops_start,
            ops_len,
        },
    );
}

fn emit_fused(f: &mut Function, p: Plan) {
    let check = f.create_block();
    let init = f.create_block();
    let body = f.create_block();
    // Include the rightmost neighbor in the input span. The shared
    // range guard accounts for AArch64 tags and address wraparound.
    let (end, start) = {
        let mut b = wz_ir::FunctionBuilder::new(f);
        b.switch_to_block(check);
        let src_len = b.const_int(I, (p.end + 1) * 8);
        let end = b.const_int(I, p.end * 8);
        let safe = crate::passes::util::aarch64_ranges_disjoint(&mut b, p.src, p.dst, src_len, end);
        b.branch(safe, init, p.producer.header);
        b.switch_to_block(init);
        (end, b.jump(body))
    };
    let again = branch(f, body, body, p.exit);
    replace_terminator_target(f, p.pre, p.producer.header, check);
    rename_phi_pred(f, p.producer.header, p.pre, check);
    f.branch_weights.push((body, 32, 1));
    let add = |f: &mut Function, at, a: ValueId, b: ValueId| {
        before(f, at, Opcode::Add, I, &[a.raw(), b.raw()], 0)
    };

    let lo_off = insert_const_int_before(f, start, I, (p.first - 1) * 8);
    let left_ptr = ptr(f, start, p.src, lo_off);
    let seed = load(f, start, left_ptr);
    let begin = insert_const_int_before(f, start, I, p.first * 8);
    let eight = insert_const_int_before(f, start, I, 8);
    let shifted = ptr(f, start, p.src, eight);
    let iv = before(f, again, Opcode::Phi, I, &[init.raw(), begin.raw()], 0);
    let carry = before(f, again, Opcode::Phi, V, &[init.raw(), seed.raw()], 0);
    let mut left = carry;
    let mut splats = FxHashMap::default();
    let pairs = (p.end - p.first) / 2;
    // Choose a whole number of pairs so neither loop needs a peel or tail.
    let unroll = (1..=3).rev().find(|n| pairs.is_multiple_of(*n)).unwrap();
    for chunk in 0..unroll {
        let offset = if chunk == 0 {
            iv
        } else {
            let delta = insert_const_int_before(f, start, I, 16 * chunk);
            add(f, again, iv, delta)
        };
        let src_ptr = ptr(f, again, p.src, offset);
        let dst_ptr = ptr(f, again, p.dst, offset);
        let right_ptr = ptr(f, again, shifted, offset);
        let right = load(f, again, right_ptr);
        let mut center = None;
        let mut output = None;
        for s in [&p.producer, &p.consumer] {
            let mut values = FxHashMap::default();
            for op in &s.ops {
                let v = if op.op == Opcode::Load {
                    match p.loads[&op.result] {
                        Read::Left => left,
                        Read::Right => right,
                        Read::Center => *center.get_or_insert_with(|| load(f, again, src_ptr)),
                        Read::Output => *output.get_or_insert_with(|| load(f, again, dst_ptr)),
                    }
                } else {
                    let words = f.inst_raw_operands(op);
                    let args = [words[0], words[1]].map(|word| {
                        let v: ValueId = values.get(&word).copied().unwrap_or_else(|| {
                            *splats.entry(word).or_insert_with(|| {
                                before(f, start, Opcode::VecSplat, V, &[word], 0)
                            })
                        });
                        v.raw()
                    });
                    before(f, again, op.op, V, &args, 0)
                };
                values.insert(op.result.raw(), v);
            }
            let value = values[&s.result.raw()];
            if s.header == p.producer.header {
                store(f, again, dst_ptr, value);
                output = Some(value);
            } else {
                store(f, again, src_ptr, value);
            }
        }
        // For lanes i and i+1 the old right pair [i+1,i+2] is the
        // next pair's left input, even after overwriting element i+1.
        left = right;
    }
    let step = insert_const_int_before(f, start, I, unroll * 16);
    let next = add(f, again, iv, step);
    add_edge(f, iv, body, next);
    add_edge(f, carry, body, left);
    let more = before(
        f,
        again,
        Opcode::ICmp,
        TypeId::I1,
        &[next.raw(), end.raw()],
        ICmpPred::Ult as u16,
    );
    set_cond(f, again, more);
}

#[cfg(test)]
#[path = "fuse_tests.rs"]
mod tests;
