//! Software pipeline an integer recurrence that advances only on a
//! successful floating-point test. Keep the pending state and its scaled
//! value in two PHIs. A miss must preserve both, including the final miss.
//! Only arithmetic with a defined result for every bit pattern can move.
//! Nothing that consumes the pending value moves before the original test.
use super::*;
use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::const_int_of;
use wz_ir::ConstData;

const F: TypeId = TypeId::F64;
const I: TypeId = TypeId::I64;

struct Plan {
    blocks: [BlockId; 5],
    initial: ValueId,
    current: ValueId,
    ops: Vec<Inst>,
}

// A masked recurrence may take no steps at all. SRem observes poison
// even when the result is unused, so the initial state must be concrete.
// Follow only PHIs, treating the proven total update as the induction step.
// An argument without noundef also qualifies if it was already consumed
// unconditionally by division or remainder on the way here.
fn observed(f: &Function, g: &CfgInfo, dom: &DomTree, pre: BlockId, arg: ValueId) -> bool {
    let mut at = pre;
    for _ in 0..12 {
        let input = |v: ValueId| {
            if v == arg {
                return true;
            }
            let Some(i) = def(f, v) else { return false };
            if i.op != Opcode::Phi
                || i.ops_len != 4
                || f.inst_links[f.values[v.index()].def as usize].block != at
            {
                return false;
            }
            // A one-block loop has necessarily executed its first iteration.
            // Any other incoming edge could have bypassed this argument.
            let preds = g.preds(at);
            preds.len() == 2
                && preds.contains(&at)
                && preds
                    .iter()
                    .any(|&p| p != at && incoming(f, i, p) == Some(arg))
        };
        for id in f.block_insts(at).take(48) {
            let i = f.insts[id.index()];
            if !matches!(
                i.op,
                Opcode::SRem | Opcode::URem | Opcode::SDiv | Opcode::UDiv
            ) {
                continue;
            }
            let v = ValueId::new(f.inst_raw_operands(&i)[0]);
            if input(v) {
                return true;
            }
            if let Some(product) = def(f, v)
                && product.op == Opcode::Mul
                && f.inst_raw_operands(&product)
                    .iter()
                    .any(|&r| input(ValueId::new(r)))
            {
                return true;
            }
        }
        let Some(p) = dom.idom(at) else { break };
        if at == p {
            break;
        }
        at = p;
    }
    false
}

fn concrete(
    f: &Function,
    g: &CfgInfo,
    dom: &DomTree,
    pre: BlockId,
    initial: ValueId,
    next: ValueId,
) -> bool {
    let mut work = vec![initial];
    let mut seen = FxHashSet::default();
    let mut seed = false;
    while let Some(v) = work.pop() {
        if v == next || !seen.insert(v) {
            continue;
        }
        let Some(m) = f.value_meta(v) else {
            return false;
        };
        if seen.len() > 24 || f.value_type(v) != Some(I) {
            return false;
        }
        if m.flags.contains(ValueFlags::NO_UNDEF) || const_int_of(f, v).is_some() {
            seed = true;
            continue;
        }
        if m.flags.contains(ValueFlags::IS_PARAM) && observed(f, g, dom, pre, v) {
            seed = true;
            continue;
        }
        let Some(i) = def(f, v) else { return false };
        if i.op != Opcode::Phi || i.ops_len > 8 {
            return false;
        }
        work.extend(f.phi_incomings(&i).into_iter().map(|(_, x)| x));
    }
    seed
}

fn analyze(f: &Function, g: &CfgInfo, dom: &DomTree, lp: &LoopInfo) -> Option<Plan> {
    let h = lp.header;
    let pre = lp.preheader?;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let term = |bb: BlockId| f.insts[f.blocks[bb.index()].last_inst.index()];
    let br = term(h);
    if !(3..=4).contains(&lp.blocks.len())
        || term(pre).op != Opcode::Jump
        || br.op != Opcode::Branch
        || g.preds(h).len() != 2
        || f.blocks[pre.index()].region.is_valid()
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let &[cond, a, b] = f.inst_raw_operands(&br) else {
        return None;
    };
    let (yes, no) = (BlockId::new(a), BlockId::new(b));
    // The miss edge may pass through an empty block or go straight to
    // the latch. Keep the exact predecessor for the two new merge PHIs.
    let miss = |x: BlockId| {
        if x == back {
            return Some(h);
        }
        (g.preds(x) == [h]
            && g.succs(x) == [back]
            && term(x).op == Opcode::Jump
            && f.blocks[x.index()].first_inst == f.blocks[x.index()].last_inst)
            .then_some(x)
    };
    let (take, skip) = if let Some(skip) = miss(yes) {
        (no, skip)
    } else {
        (yes, miss(no)?)
    };
    if def(f, ValueId::new(cond))?.op != Opcode::FCmp
        || g.preds(take) != [h]
        || g.succs(take) != [back]
        || g.preds(back).len() != 2
        || term(take).op != Opcode::Jump
        || term(back).op != Opcode::Branch
        || !g.succs(back).contains(&h)
    {
        return None;
    }
    let local = |v: ValueId, bb| {
        let m = f.value_meta(v)?;
        let i = def(f, v)?;
        (i.flags == InstFlags::NONE && f.inst_links[m.def as usize].block == bb).then_some(i)
    };
    let invariant = |v| {
        f.value_meta(v).is_some_and(|m| {
            !m.flags.contains(ValueFlags::IS_PARAM)
                && dom.dominates(f.inst_links[m.def as usize].block, pre)
        })
    };
    // Do not cross a call, an ordered access or an exceptional edge.
    for &b in &lp.blocks {
        for (n, id) in f.block_insts(b).enumerate() {
            let i = f.insts[id.index()];
            if n >= 32
                || i.flags != InstFlags::NONE
                || !matches!(
                    i.op,
                    Opcode::Phi
                        | Opcode::Add
                        | Opcode::Shl
                        | Opcode::Mul
                        | Opcode::SRem
                        | Opcode::FCmp
                        | Opcode::ICmp
                        | Opcode::Load
                        | Opcode::Store
                        | Opcode::PtrOffset
                        | Opcode::Jump
                        | Opcode::Branch
                        | Opcode::Select
                        | Opcode::FNeg
                        | Opcode::FAbs
                        | Opcode::SIToFP
                        | Opcode::FAdd
                        | Opcode::FSub
                        | Opcode::FMul
                        | Opcode::FDiv
                )
            {
                return None;
            }
        }
    }
    for id in f
        .block_insts(h)
        .take_while(|id| f.insts[id.index()].op == Opcode::Phi)
    {
        let phi = f.insts[id.index()];
        let current = phi.result;
        if phi.ops_len != 4 || f.value_type(current) != Some(I) {
            continue;
        }
        let initial = incoming(f, phi, pre)?;
        let Some(merge) = local(incoming(f, phi, back)?, back) else {
            continue;
        };
        if merge.op != Opcode::Phi || merge.ops_len != 4 || incoming(f, merge, skip)? != current {
            continue;
        }
        let next = incoming(f, merge, take)?;
        let rem = local(next, take)?;
        let &[product, modulus] = f.inst_raw_operands(&rem) else {
            return None;
        };
        let modulus = ValueId::new(modulus);
        if rem.op != Opcode::SRem
            || !invariant(modulus)
            || !(2..=i64::MAX as u128).contains(&const_int_of(f, modulus)?.0)
        {
            continue;
        }
        let mul = local(ValueId::new(product), take)?;
        let &[u, v] = f.inst_raw_operands(&mul) else {
            return None;
        };
        let factor = if u == current.raw() {
            ValueId::new(v)
        } else if v == current.raw() {
            ValueId::new(u)
        } else {
            continue;
        };
        if mul.op != Opcode::Mul || !invariant(factor) || const_int_of(f, factor).is_none() {
            continue;
        }
        let mut ops = vec![mul, rem];
        let mut input = next;
        let mut divided = false;
        for id in f.block_insts(take) {
            let i = f.insts[id.index()];
            if f.value_type(i.result) != Some(F) {
                continue;
            }
            let raw = f.inst_raw_operands(&i);
            if input == next {
                if i.op != Opcode::SIToFP || raw != [input.raw()] {
                    continue;
                }
            } else {
                if !matches!(
                    i.op,
                    Opcode::FDiv | Opcode::FAdd | Opcode::FMul | Opcode::FSub
                ) {
                    continue;
                }
                let &[l, r] = raw else { return None };
                let other = if l == input.raw() {
                    ValueId::new(r)
                } else if r == input.raw() && i.op != Opcode::FDiv {
                    ValueId::new(l)
                } else {
                    continue;
                };
                if !invariant(other) {
                    continue;
                }
                let constant = def(f, other)?;
                if constant.op != Opcode::ConstFloat {
                    continue;
                }
                let ConstData::Float(bits) = f.aux_consts.get(constant.ops_start as usize)? else {
                    return None;
                };
                let c = f64::from_bits(*bits as u64);
                if !c.is_finite() || (i.op == Opcode::FDiv && c == 0.) {
                    continue;
                }
                divided |= i.op == Opcode::FDiv;
            }
            input = i.result;
            ops.push(i);
            if ops.len() == 8 {
                break;
            }
        }
        if divided && ops.len() >= 4 && concrete(f, g, dom, pre, initial, next) {
            return Some(Plan {
                blocks: [pre, h, take, skip, back],
                current,
                initial,
                ops,
            });
        }
    }
    None
}

impl Plan {
    fn evaluate(&self, f: &mut Function, at: InstId, seed: ValueId) -> [ValueId; 2] {
        let mut old = self.current;
        let mut new = seed;
        let mut next = ValueId::INVALID;
        for i in &self.ops {
            let mut args = f.inst_raw_operands(i).to_vec();
            for x in &mut args {
                if *x == old.raw() {
                    *x = new.raw();
                }
            }
            let ty = f.value_type(i.result).unwrap();
            new = before(f, at, i.op, ty, &args, i.aux);
            if i.op == Opcode::SRem {
                next = new
            }
            old = i.result;
        }
        [next, new]
    }
}

pub(super) fn run(f: &mut Function, g: &CfgInfo, dom: &DomTree, lp: &LoopInfo) -> bool {
    let Some(p) = analyze(f, g, dom, lp) else {
        return false;
    };
    let [pre, h, take, skip, back] = p.blocks;
    let start = p.evaluate(f, f.blocks[pre.index()].last_inst, p.initial);
    let head_pos = first_non_phi_inst(f, h).unwrap();
    let merge_pos = first_non_phi_inst(f, back).unwrap();
    let [pending, scaled] = [0, 1].map(|i| {
        before(
            f,
            head_pos,
            Opcode::Phi,
            [I, F][i],
            &[pre.raw(), start[i].raw()],
            0,
        )
    });
    let next = p.evaluate(f, f.blocks[take.index()].last_inst, pending);
    for (i, carry) in [pending, scaled].into_iter().enumerate() {
        let val = before(
            f,
            merge_pos,
            Opcode::Phi,
            [I, F][i],
            &[skip.raw(), carry.raw(), take.raw(), next[i].raw()],
            0,
        );
        add_edge(f, carry, back, val);
    }
    let mut uses = FxHashMap::default();
    uses.insert(p.ops[1].result, pending);
    uses.insert(p.ops.last().unwrap().result, scaled);
    batch_replace_uses(f, &uses);
    true
}

#[cfg(test)]
#[path = "pending_tests.rs"]
mod tests;
