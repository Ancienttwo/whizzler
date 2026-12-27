//! Inline the bottom levels of regular branching recursions. Guard the
//! expansion with one exact depth test. All other inputs take the original
//! path, including negative depths and non-exact division sequences.
use super::*;
use crate::passes::util::{const_int_of, replace_terminator_target};
#[path = "recursive_cutoffs.rs"]
mod cutoffs;
const MAX_COST: usize = 880;
const LEVELS: usize = 3;

struct Plan {
    depth: ValueId,
    cutoff: u128,
    entry: Vec<Inst>,
    leaf: Vec<Inst>,
    body: Vec<Inst>,
    leaf_result: ValueId,
    body_result: ValueId,
    branch: BlockId,
}

fn straight_line(f: &Function, bb: BlockId, recursive: bool) -> Option<Vec<Inst>> {
    let mut ops = Vec::new();
    for id in f.block_insts(bb) {
        if f.blocks[bb.index()].last_inst == id {
            break;
        }
        let i = f.insts[id.index()];
        if !i.result.is_valid() || i.flags != InstFlags::NONE {
            return None;
        }
        match i.op {
            Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::ConstFloat
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Shl
            | Opcode::AShr
            | Opcode::LShr
            | Opcode::ICmp
            | Opcode::Select
            | Opcode::FAdd
            | Opcode::FMul
            | Opcode::FSub
            | Opcode::FNeg
            | Opcode::Bitcast
            | Opcode::SExt
            | Opcode::Trunc
            | Opcode::ZExt
            | Opcode::SDiv
            | Opcode::UDiv => {}
            Opcode::Call if recursive => {
                let cd = f.aux_calls.get(i.aux as usize)?;
                if cd.target != CallTarget::Direct(f.id)
                    || cd.funclet.is_some()
                    || cd.fixed_arg_count.is_some()
                    || f.inst_raw_operands(&i).len() != f.params.len()
                {
                    return None;
                }
            }
            _ => return None,
        }
        ops.push(i);
    }
    Some(ops)
}

fn plan(f: &Function) -> Option<Plan> {
    if f.blocks.len() != 4
        || f.meta.calling_conv == wz_ir::CallingConv::Naked
        || f.meta.no_inline
        || f.meta.cold
        || f.insts.len() > 512
        || f.sig.variadic
        || f.sig.returns.len() != 1
        || !matches!(
            f.meta.linkage,
            wz_ir::Linkage::Internal | wz_ir::Linkage::Private
        )
        || f.blocks
            .iter()
            .any(|b| b.region.is_valid() || b.last_inst.is_invalid())
        || f.sig
            .params
            .iter()
            .any(|&ty| ty.int_bits().is_none() && !matches!(ty, TypeId::F32 | TypeId::F64))
    {
        return None;
    }
    let root = BlockId::new(0);
    let term = |bb: BlockId| &f.insts[f.blocks[bb.index()].last_inst.index()];
    let br = term(root);
    if br.op != Opcode::Branch {
        return None;
    }
    let &[c, t, e] = f.inst_raw_operands(br) else {
        return None;
    };
    let def = |v: ValueId| {
        let m = f.value_meta(v)?;
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        f.insts.get(m.def as usize)
    };
    let cmp = def(ValueId::new(c))?;
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let (base, branch) = match ICmpPred::from_u16(cmp.aux)? {
        ICmpPred::Eq => (BlockId::new(t), BlockId::new(e)),
        ICmpPred::Ne => (BlockId::new(e), BlockId::new(t)),
        _ => return None,
    };
    if t == e
        || t == 0
        || e == 0
        || term(base).op != Opcode::Jump
        || term(branch).op != Opcode::Jump
        || f.inst_raw_operands(term(base)) != f.inst_raw_operands(term(branch))
    {
        return None;
    }
    let exit = BlockId::new(f.inst_raw_operands(term(base))[0]);
    if term(exit).op != Opcode::Return || f.block_insts(exit).count() != 2 {
        return None;
    }
    let phi = f.insts[f.blocks[exit.index()].first_inst.index()];
    if phi.op != Opcode::Phi || f.inst_raw_operands(term(exit)) != [phi.result.raw()] {
        return None;
    }
    let inc = f.phi_incomings(&phi);
    let result = |bb| inc.iter().find(|x| x.0 == bb).map(|x| x.1);
    let &[d, k] = f.inst_raw_operands(cmp) else {
        return None;
    };
    let depth = ValueId::new(d);
    let depth_index = f.params.iter().position(|v| *v == depth)?;
    let (mut cutoff, bits) = const_int_of(f, ValueId::new(k))?;
    if !matches!(bits, 32 | 64) {
        return None;
    }
    let entry = straight_line(f, root, false)?;
    let leaf = straight_line(f, base, false)?;
    let body = straight_line(f, branch, true)?;
    let mut calls = body
        .iter()
        .filter(|i| i.op == Opcode::Call)
        .map(|i| ValueId::new(f.inst_raw_operands(i)[depth_index]));
    let next = calls.next()?;
    let arity = calls.clone().count() + 1;
    if !(2..=4).contains(&arity) || !calls.all(|n| n == next) {
        return None;
    }
    let step = def(next)?;
    let &[x, y] = f.inst_raw_operands(step) else {
        return None;
    };
    if ValueId::new(x) != depth {
        return None;
    }
    let (stride, _) = const_int_of(f, ValueId::new(y))?;
    // Invert a monotone step to find ONE depth whose full subtree has
    // known shape. Stay in the nonnegative signed range for both divides.
    let mut cost = leaf.len() + entry.len();
    for _ in 0..LEVELS {
        let prev = cutoff;
        cutoff = match step.op {
            Opcode::Sub => cutoff.checked_add(stride)?,
            Opcode::SDiv | Opcode::UDiv => cutoff.checked_mul(stride)?,
            _ => return None,
        };
        cost = cost * arity + entry.len() + body.len();
        if cost > MAX_COST || cutoff <= prev || cutoff >= (1u128 << (bits - 1)) {
            return None;
        }
    }
    Some(Plan {
        depth,
        cutoff,
        entry,
        leaf,
        body,
        leaf_result: result(base)?,
        body_result: result(branch)?,
        branch,
    })
}

impl Plan {
    fn emit(&self, f: &mut Function, bb: BlockId, args: &[ValueId], levels: usize) -> ValueId {
        let mut vals: FxHashMap<_, _> =
            f.params.iter().copied().zip(args.iter().copied()).collect();
        let (ops, result) = if levels == 0 {
            (&self.leaf, self.leaf_result)
        } else {
            (&self.body, self.body_result)
        };
        for inst in self.entry.iter().chain(ops) {
            let mut i = *inst;
            let old = i.result;
            if !matches!(
                i.op,
                Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstZero
            ) {
                let args: Vec<_> = f
                    .inst_raw_operands(&i)
                    .iter()
                    .map(|&v| vals[&ValueId::new(v)])
                    .collect();
                if i.op == Opcode::Call {
                    vals.insert(old, self.emit(f, bb, &args, levels - 1));
                    continue;
                }
                let words: Vec<_> = args.iter().map(|v| v.raw()).collect();
                (i.ops_start, i.ops_len) = f.push_operands(&words);
            }
            let ty = f.value_type(old).unwrap();
            i.result = f.alloc_value(f.insts.len() as u32, ty, f.value_meta(old).unwrap().flags);
            f.append_inst(bb, i);
            vals.insert(old, i.result);
        }
        vals[&result]
    }
}

pub(super) fn expand(f: &mut Function) -> bool {
    let Some(p) = plan(f) else {
        return cutoffs::expand(f);
    };
    let guard = f.create_block();
    let leaf = f.create_block();
    let root = BlockId::new(0);
    let ty = f.value_type(p.depth).unwrap();
    let limit = insert_const_int_before(f, f.blocks[0].last_inst, ty, p.cutoff);
    replace_terminator_target(f, root, p.branch, guard);
    let valid = f.alloc_value(f.insts.len() as u32, TypeId::I1, ValueFlags::NONE);
    let mut emit = |op, result, aux, words: &[u32]| {
        let (ops_start, ops_len) = f.push_operands(words);
        f.append_inst(
            guard,
            Inst {
                op,
                result,
                aux,
                flags: InstFlags::NONE,
                ops_start,
                ops_len,
            },
        );
    };
    emit(
        Opcode::ICmp,
        valid,
        ICmpPred::Eq as u16,
        &[p.depth.raw(), limit.raw()],
    );
    emit(
        Opcode::Branch,
        ValueId::INVALID,
        0,
        &[valid.raw(), leaf.raw(), p.branch.raw()],
    );
    let args = f.params.clone();
    let val = p.emit(f, leaf, &args, LEVELS);
    let (ops_start, ops_len) = f.push_operands(&[val.raw()]);
    f.append_inst(
        leaf,
        Inst {
            op: Opcode::Return,
            result: ValueId::INVALID,
            aux: 0,
            flags: InstFlags::NONE,
            ops_start,
            ops_len,
        },
    );
    f.recompute_cfg();
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{InterpConfig, InterpValue, Linkage, ModuleBuilder};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn keeps_original_calls_outside_the_proven_subtree() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let i = TypeId::I64;
        for (op, base, forbid) in [
            (Opcode::Sub, 0, false),
            (Opcode::SDiv, 0, false),
            (Opcode::UDiv, 1, false),
            (Opcode::Sub, 0, true),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("fold_children", vec![i, i], vec![i], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let [entry, leaf, children, exit] = std::array::from_fn(|_| b.create_block());
            let d = b.param(0);
            let x = b.param(1);
            b.switch_to_block(entry);
            let k = b.const_int(i, base);
            let one = b.const_int(i, 1);
            let stride = b.const_int(i, if op == Opcode::Sub { 1 } else { 2 });
            let done = b.icmp(ICmpPred::Eq, d, k);
            b.branch(done, leaf, children);
            b.switch_to_block(leaf);
            let v = b.mul(x, x);
            b.jump(exit);
            b.switch_to_block(children);
            let next = b.binop(op, InstFlags::NONE, d, stride);
            let left = b.call(id, &[next, x], i, None, None).unwrap();
            let y = b.add(x, one);
            let right = b.call(id, &[next, y], i, None, None).unwrap();
            let both = b.sub(left, right);
            b.jump(exit);
            b.switch_to_block(exit);
            let (_, value) = b.phi(i, &[(leaf, v), (children, both)]);
            b.ret(&[value]);
            b.finish();
            let mut m = mb.finish();
            let f = m.defined_func_mut(id).unwrap();
            f.meta.linkage = Linkage::Internal;
            f.meta.no_inline = forbid;
            for n in [1, 2, 3, 4, 5, 6] {
                let depth = if op == Opcode::Sub { n } else { n * 2 };
                let after = diff_check_pass(
                    &m,
                    &TailRecPass,
                    id,
                    &[InterpValue::i64(depth), InterpValue::i64(-3)],
                    OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                    InterpConfig::default(),
                )
                .unwrap();
                assert_eq!(
                    after.defined_func(id).unwrap().blocks.len() > 4,
                    !forbid && (op == Opcode::Sub || base == 1)
                );
            }
        }
    }
}
