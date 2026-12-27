//! Specialize a read-only lookup and a dominated update that both invoke
//! the same expensive, side-effect-free integer mixer. Save the three input
//! words with the result. Intervening mutations are allowed: the update uses
//! the saved result only if every word still agrees. No hash or table ABI
//! knowledge, symbol names or assumptions about the contents of the key.
use super::*;
use crate::analysis::DomTree;
use wz_ir::{ParamAttrs, StackSlot};

fn direct(f: &Function, i: InstId) -> Option<FuncId> {
    let inst = &f.insts[i.index()];
    if !matches!(inst.op, Opcode::Invoke | Opcode::Call) || inst.flags.contains(InstFlags::VOLATILE)
    {
        return None;
    }
    let cd = f.aux_calls.get(inst.aux as usize)?;
    if cd.funclet.is_some() || cd.fixed_arg_count.is_some() {
        return None;
    }
    match cd.target {
        CallTarget::Direct(id) => Some(id),
        _ => None,
    }
}

fn eligible(f: &Function) -> bool {
    matches!(f.meta.linkage, Linkage::Private | Linkage::Internal)
        && !f.meta.no_inline
        && !f.meta.always_inline
        && !f.meta.cold
        && !f.meta.pin_identity
        && !f.sig.variadic
        && f.sig.calling_conv == CallingConv::Rust
        && f.sig.param_attrs.iter().all(|a| a.kind == ParamKind::Plain)
        && f.insts.len() <= 2048
        && f.aux_consts.len() < usize::from(u16::MAX) - 32
        && f.aux_asm.is_empty()
        && f.aux_eh.is_empty()
}

// The only externally visible inputs must be base[0], base[1] and *key.
// Disallow observing pointer identity, reading another location, volatile
// operations and nondeterminism. The one permitted private stack roundtrip
// is checked by repeatable(), including the initialized load width.
fn pure(k: &Function) -> bool {
    use Opcode::*;
    if !eligible(k)
        || k.sig.params != [TypeId::PTR, TypeId::PTR]
        || k.sig.returns != [TypeId::I64]
        || !k
            .params
            .iter()
            .all(|v| k.values[v.index()].flags.contains(ValueFlags::READ_ONLY))
        || k.blocks.len() != 1
        || !mixer(k, k.block_insts(BlockId::new(0)).count())
        || !repeatable(k, TypeId::I64)
    {
        return false;
    }
    let mut seen = 0;
    let mut arithmetic = 0;
    let mut second = None;
    for j in k.block_insts(BlockId::new(0)) {
        let i = &k.insts[j.index()];
        let args = k.inst_raw_operands(i);
        if second.is_some_and(|p| uses(k, i, p)) && i.op != Load {
            return false;
        }
        if uses(k, i, k.params[0]) && !matches!(i.op, Load | PtrOffset) {
            return false;
        }
        match i.op {
            PtrOffset if args[0] == k.params[0].raw() => {
                if second.is_some()
                    || !matches!(const_int_of(k, ValueId::new(args[1])), Some((8, _)))
                {
                    return false;
                }
                second = Some(i.result);
            }
            PtrOffset
                if definition(k, ValueId::new(args[0])).is_some_and(|p| p.op == AddrOfSlot) => {}
            Load => {
                if k.value_type(i.result) != Some(TypeId::I64) {
                    return false;
                }
                let p = ValueId::new(args[0]);
                if p == k.params[0] {
                    seen |= 1
                } else if p == k.params[1] {
                    seen |= 2
                } else if Some(p) == second {
                    seen |= 4
                } else if !definition(k, p).is_some_and(|d| {
                    d.op == PtrOffset
                        && definition(k, ValueId::new(k.inst_raw_operands(d)[0]))
                            .is_some_and(|a| a.op == AddrOfSlot)
                }) {
                    return false;
                }
            }
            Add | Sub | Mul | Xor | And | Or | Rotl | Rotr => arithmetic += 1,
            Store | LifetimeStart | LifetimeEnd | AddrOfSlot | ConstInt | ConstZero | Return => (),
            _ => return false,
        }
    }
    seen == 7 && arithmetic >= 48
}

struct Lookup {
    proof: Function,
    mixer: FuncId,
    call: InstId,
    skip: BlockId,
}

fn lookup(m: &Module, c: &Function) -> Option<Lookup> {
    if !candidate(c) || !eligible(c) || c.aux_calls.len() != 1 {
        return None;
    }
    let CallTarget::Direct(k) = c.aux_calls[0].target else {
        return None;
    };
    if !pure(m.defined_func(k)?) {
        return None;
    }
    let last = &c.insts[c.blocks[0].last_inst.index()];
    if last.op != Opcode::Branch {
        return None;
    }
    let &[_, yes, no] = c.inst_raw_operands(last) else {
        return None;
    };
    if yes == 0 || no == 0 || yes == no {
        return None;
    }
    // Each path out of entry either captures all words or marks the record
    // invalid. A skipped call must never read a previous iteration's snapshot.
    for (path, skip) in [(yes, no), (no, yes)] {
        let Some(call) = c
            .block_insts(BlockId::new(path))
            .find(|&i| direct(c, i) == Some(k))
        else {
            continue;
        };
        let inst = &c.insts[call.index()];
        let &[p, key] = c.inst_raw_operands(inst) else {
            return None;
        };
        if inst.op != Opcode::Call || key != c.params[1].raw() {
            return None;
        }
        let d = definition(c, ValueId::new(p))?;
        if d.op != Opcode::PtrOffset
            || c.inst_raw_operands(d)[0] != c.params[0].raw()
            || const_int_of(c, ValueId::new(c.inst_raw_operands(d)[1])).is_none()
        {
            return None;
        }
        // For the retry proof only, treat the already verified deterministic call
        // as a pure scalar. All remaining key uses still go through inspect().
        let mut proof = c.clone();
        let op = &mut proof.insts[call.index()];
        op.op = Opcode::ConstZero;
        op.aux = 0;
        op.ops_len = 0;
        op.ops_start = 0;
        return Some(Lookup {
            proof,
            mixer: k,
            call,
            skip: BlockId::new(skip),
        });
    }
    None
}

fn ptr(f: &mut Function, at: InstId, p: ValueId, n: u128) -> ValueId {
    if n == 0 {
        return p;
    }
    let c = insert_const_int_before(f, at, TypeId::I64, n * 8);
    value(f, at, Opcode::PtrOffset, TypeId::PTR, &[p.raw(), c.raw()])
}

fn load(f: &mut Function, at: InstId, p: ValueId, n: u128) -> ValueId {
    let a = ptr(f, at, p, n);
    value(f, at, Opcode::Load, TypeId::I64, &[a.raw(), 1])
}

fn store(f: &mut Function, at: InstId, p: ValueId, n: u128, v: ValueId) {
    let a = ptr(f, at, p, n);
    value(f, at, Opcode::Store, TypeId::I64, &[a.raw(), v.raw(), 8]);
}

fn capture(f: &mut Function, call: InstId, cache: ValueId) {
    let at = f.inst_links[call.index()].next;
    let i = f.insts[call.index()];
    let args = f.inst_raw_operands(&i);
    let (base, key) = (ValueId::new(args[0]), ValueId::new(args[1]));
    let a = load(f, at, base, 0);
    let b = load(f, at, base, 1);
    let x = load(f, at, key, 0);
    let one = insert_const_int_before(f, at, TypeId::I64, 1);
    for (n, v) in [one, a, b, x, i.result].into_iter().enumerate() {
        store(f, at, cache, n as u128, v);
    }
}

// Split at the original call. Read the record only on the valid edge, then
// join the saved result with a fresh calculation using the original SSA name.
fn consume(f: &mut Function, call: InstId, cache: ValueId) {
    let bb = f.inst_links[call.index()].block;
    let check = f.create_block();
    let slow = f.create_block();
    let done = f.create_block();
    let i = f.insts[call.index()];
    let args = f.inst_raw_operands(&i);
    let (base, key) = (ValueId::new(args[0]), ValueId::new(args[1]));
    let valid = load(f, call, cache, 0);
    let pred = value(f, call, Opcode::Trunc, TypeId::I1, &[valid.raw()]);
    value(
        f,
        call,
        Opcode::Branch,
        TypeId::I1,
        &[pred.raw(), check.raw(), slow.raw()],
    );
    let mut next = f.inst_links[call.index()].next;
    move_inst_to_block_end(f, call, slow);
    while next.is_valid() {
        let cur = next;
        next = f.inst_links[cur.index()].next;
        move_inst_to_block_end(f, cur, done);
    }
    for succ in f.terminator_succs(&f.insts[f.blocks[done.index()].last_inst.index()]) {
        rename_phi_pred(f, succ, bb, done);
    }
    for (block, _, _) in &mut f.branch_weights {
        if *block == bb {
            *block = done
        }
    }
    append_jump(f, slow, done);
    append_jump(f, check, done);
    let at = f.blocks[check.index()].last_inst;
    let mut mask = None;
    for (n, (p, off)) in [(base, 0), (base, 1), (key, 0)].into_iter().enumerate() {
        let a = load(f, at, p, off);
        let b = load(f, at, cache, 1 + n as u128);
        let v = value(f, at, Opcode::Xor, TypeId::I64, &[a.raw(), b.raw()]);
        mask = Some(if let Some(prev) = mask {
            value(f, at, Opcode::Or, TypeId::I64, &[prev, v.raw()]).raw()
        } else {
            v.raw()
        });
    }
    let h = load(f, at, cache, 4);
    let zero = insert_const_int_before(f, at, TypeId::I64, 0);
    let cmp = value(
        f,
        at,
        Opcode::ICmp,
        TypeId::I1,
        &[mask.unwrap(), zero.raw()],
    );
    let index = f.values[cmp.index()].def as usize;
    f.insts[index].aux = ICmpPred::Eq as u16;
    let (ops_start, ops_len) = f.push_operands(&[cmp.raw(), done.raw(), slow.raw()]);
    let branch = &mut f.insts[at.index()];
    branch.op = Opcode::Branch;
    branch.ops_start = ops_start;
    branch.ops_len = ops_len;
    f.set_branch_weight(check, 2000, 1);
    f.set_branch_weight(bb, 2000, 1);
    let res = i.result;
    let fresh = f.alloc_value(call.raw(), TypeId::I64, ValueFlags::NONE);
    f.insts[call.index()].result = fresh;
    f.values[res.index()].def = f.insts.len() as u32;
    let (ops_start, ops_len) = f.push_operands(&[check.raw(), h.raw(), slow.raw(), fresh.raw()]);
    insert_at_block_top(
        f,
        done,
        Inst {
            op: Opcode::Phi,
            flags: InstFlags::NONE,
            result: res,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    f.recompute_cfg();
}

fn clone_with_cache(m: &mut Module, id: FuncId, call: InstId, skip: Option<BlockId>) -> FuncId {
    let mut f = m.defined_func(id).unwrap().clone();
    let param = f.alloc_value(f.params.len() as u32, TypeId::PTR, ValueFlags::IS_PARAM);
    f.params.push(param);
    f.sig.params.push(TypeId::PTR);
    if !f.sig.param_attrs.is_empty() {
        f.sig.param_attrs.push(ParamAttrs::PLAIN);
    }
    if let Some(skip) = skip {
        capture(&mut f, call, param);
        let at = f.blocks[skip.index()].last_inst;
        let zero = insert_const_int_before(&mut f, at, TypeId::I64, 0);
        store(&mut f, at, param, 0, zero);
    } else {
        consume(&mut f, call, param);
        // Keep the private record visible to scalar promotion across the pair.
        f.meta.always_inline = true;
    }
    let mut suffix = m.functions.len();
    loop {
        let name = format!("{}.__wz_reuse_{}", f.name, suffix);
        if m.find_func_by_name(&name).is_none()
            && m.find_alias_by_name(&name).is_none()
            && m.find_data_by_name(&name).is_none()
        {
            f.name = name;
            break;
        }
        suffix += 1;
    }
    f.meta.linkage = Linkage::Internal;
    f.meta.address_significant = false;
    let new = m.define_function(f.name.clone(), f.sig.clone(), Some(f.meta.clone()));
    f.id = new;
    *m.defined_func_mut(new).unwrap() = f;
    new
}

fn redirect(f: &mut Function, id: InstId, fid: FuncId, cache: ValueId) {
    let inst = f.insts[id.index()];
    let mut args = f.inst_raw_operands(&inst).to_vec();
    args.push(cache.raw());
    let mut cd = f.aux_calls[inst.aux as usize].clone();
    cd.target = CallTarget::Direct(fid);
    let (ops_start, ops_len) = f.push_operands(&args);
    let new = &mut f.insts[id.index()];
    new.ops_start = ops_start;
    new.ops_len = ops_len;
    new.aux = f.aux_calls.len() as u16;
    f.aux_calls.push(cd);
}

struct Site {
    caller: FuncId,
    retry: Retry,
    first: InstId,
    update: InstId,
    lookup: FuncId,
    consumer: FuncId,
    kernel: InstId,
}

fn update_site(
    m: &Module,
    f: &Function,
    j: InstId,
    l: &Lookup,
    obj: u32,
    key: u32,
) -> Option<(FuncId, InstId)> {
    let other = direct(f, j)?;
    if [f.id, l.proof.id, l.mixer].contains(&other) {
        return None;
    }
    let [base, x, ..] = call_arg_operands(f, &f.insts[j.index()]) else {
        return None;
    };
    if *base != obj {
        return None;
    }
    let d = definition(f, ValueId::new(*x))?;
    if d.op != Opcode::Load
        || f.inst_raw_operands(d)[0] != key
        || f.value_type(d.result) != Some(TypeId::I64)
    {
        return None;
    }
    let b = m.defined_func(other)?;
    if !eligible(b) || !b.sig.params.starts_with(&[TypeId::PTR, TypeId::I64]) || b.params.len() > 6
    {
        return None;
    }
    let kernel = b
        .block_insts(BlockId::new(0))
        .find(|&i| b.insts[i.index()].op == Opcode::Call && direct(b, i) == Some(l.mixer))?;
    Some((other, kernel))
}

// Cap escape scans per caller and specialization growth per module. The
// first call must dominate the update even when the retry has other parents.
fn sites(m: &Module, lookups: &FxHashMap<FuncId, Lookup>) -> Vec<Site> {
    let mut plans = Vec::new();
    for f in &m.functions {
        if f.insts.len() > 10000
            || f.aux_consts.len() > usize::from(u16::MAX) - 32
            || f.aux_calls.len() > 512
            || f.aux_calls
                .iter()
                .filter(|x| matches!(x.target, CallTarget::Direct(id) if lookups.contains_key(&id)))
                .count()
                < 2
        {
            continue;
        }
        let cfg = CfgInfo::compute(f);
        let dom = DomTree::compute(f, &cfg);
        let mut touched = FxHashSet::default();
        let mut budget = 8;
        for &bb in cfg.rpo() {
            if budget == 0 {
                break;
            }
            for id in f.block_insts(bb) {
                if f.insts[id.index()].op != Opcode::Call || budget == 0 {
                    continue;
                }
                let Some(l) = direct(f, id).and_then(|c| lookups.get(&c)) else {
                    continue;
                };
                budget -= 1;
                let Some(retry) = inspect(&l.proof, f, &cfg, id, Some(TypeId::I64)) else {
                    continue;
                };
                let test = InstId::new(f.values[retry.passed.index()].def);
                let first = f.inst_links[test.index()].prev;
                let start = f.inst_links[first.index()].block;
                if start == bb || !dom.dominates(start, bb) {
                    continue;
                }
                let p = f.inst_raw_operands(&f.insts[first.index()])[0];
                let key = f.inst_raw_operands(&f.insts[id.index()])[1];
                let group = [start, bb, retry.edge, retry.other];
                if group.iter().any(|b| touched.contains(b)) {
                    continue;
                }
                let found = cfg
                    .rpo()
                    .iter()
                    .copied()
                    .filter(|&b| {
                        !group.contains(&b) && !touched.contains(&b) && dom.dominates(bb, b)
                    })
                    .find_map(|b| {
                        f.block_insts(b).find_map(|j| {
                            let (consumer, kernel) = update_site(m, f, j, l, p, key)?;
                            Some((b, j, consumer, kernel))
                        })
                    });
                if let Some((end, update, consumer, kernel)) = found {
                    touched.extend(group);
                    touched.insert(end);
                    plans.push(Site {
                        caller: f.id,
                        retry,
                        first,
                        update,
                        lookup: l.proof.id,
                        consumer,
                        kernel,
                    });
                    if plans.len() == 8 {
                        return plans;
                    }
                }
            }
        }
    }
    plans
}

pub(super) fn prepare(m: &mut Module) -> bool {
    let lookups: FxHashMap<_, _> = m
        .functions
        .iter()
        .filter_map(|c| lookup(m, c).map(|l| (c.id, l)))
        .take(8)
        .collect();
    if lookups.is_empty() {
        return false;
    }
    let plans = sites(m, &lookups);
    let changed = !plans.is_empty();
    let mut clones = FxHashMap::default();
    for Site {
        caller,
        retry,
        first,
        update,
        lookup,
        consumer,
        kernel,
    } in plans
    {
        let l = &lookups[&lookup];
        let producer = *clones
            .entry((lookup, l.call, true))
            .or_insert_with(|| clone_with_cache(m, lookup, l.call, Some(l.skip)));
        let receiver = *clones
            .entry((consumer, kernel, false))
            .or_insert_with(|| clone_with_cache(m, consumer, kernel, None));
        let f = m.defined_func_mut(caller).unwrap();
        rewrite(f, [retry], None);
        // Each dynamic invocation owns a private record: valid, three inputs, result.
        let slot = f.create_slot(StackSlot::new(40, 8));
        let cache = value(f, first, Opcode::AddrOfSlot, TypeId::PTR, &[slot.raw()]);
        redirect(f, first, producer, cache);
        redirect(f, update, receiver, cache);
        f.compact_aux_tables();
    }
    changed
}

#[cfg(test)]
mod tests;
