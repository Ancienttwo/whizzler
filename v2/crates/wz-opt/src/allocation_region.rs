//! Batch private, fixed-layout allocations made by recursive constructors.
//!
//! A pair of owned pointers can be materialized in a single region when the
//! constructor's success paths have exact allocation counts, the only observer
//! is an address-insensitive reader, and cleanup only releases storage. Preserve
//! both invokes (including their cleanup edges) for large inputs and allocation
//! failure. The reader runs unchanged on either representation.

use crate::analysis::{AllocatorKind, classify_callee_allocator};
use crate::passes::util::{const_int_of, rename_phi_pred, value_use_counts};
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses};
use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, FunctionBuilder, ICmpPred, Inst, InstFlags, InstId,
    InstLink, Linkage, Module, Opcode, TypeId, ValueFlags, ValueId,
};
use wz_runtime::ContentCache;
use wz_target::{Arch, CallingConv, OptLevel};

pub(super) struct AllocationRegion;

const WORD: u32 = 8;
const RECORD: u32 = 2 * WORD;
const STEP: u32 = 2 * RECORD;
const MAX_BYTES: u32 = 32 * 1024 * 1024;
const PTR: TypeId = TypeId::PTR;
const INT: TypeId = TypeId::I64;

fn local(f: &Function) -> bool {
    matches!(f.meta.linkage, Linkage::Internal | Linkage::Private)
        && !f.sig.variadic
        && f.sig.calling_conv == CallingConv::Rust
}

fn direct(f: &Function, i: &Inst) -> Option<FuncId> {
    if !matches!(i.op, Opcode::Call | Opcode::Invoke) {
        return None;
    }
    let data = f.aux_calls.get(i.aux as usize)?;
    let CallTarget::Direct(id) = data.target else {
        return None;
    };
    (data.funclet.is_none() && data.fixed_arg_count.is_none()).then_some(id)
}

fn def(f: &Function, v: ValueId) -> Option<&Inst> {
    let m = f.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    f.insts.get(m.def as usize)
}

fn int(f: &Function, raw: u32) -> Option<u32> {
    let (n, 64) = const_int_of(f, ValueId::new(raw))? else {
        return None;
    };
    u32::try_from(n).ok()
}

// Only null or results from smaller recursive calls can become object fields.
// In particular no field can point back to the stack, itself, or an ancestor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Field {
    Null,
    Child(usize, usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Symbol {
    Depth,
    Smaller,
    Int(u32),
    DepthTest(bool),
    NullTest(usize, bool),
    Slot(u32, usize),
    Object(usize, usize),
    Address(usize),
    Pair(usize),
    Pointer(Field),
}

struct Recipe {
    alloc: FuncId,
    calls: usize,
    records: [[Field; 2]; 2],
}

// A fallible allocation with a user-defined recovery path must keep that
// behavior. Only elide branches to the standard diverging OOM handler.
fn oom_edge(m: &Module, f: &Function, bb: BlockId) -> bool {
    let Some(first) = f.block_insts(bb).next() else {
        return false;
    };
    let i = &f.insts[first.index()];
    let Some(handler) = direct(f, i).and_then(|id| m.extern_func(id)) else {
        return false;
    };
    let name = handler.name.trim_start_matches('_');
    name.starts_with('R')
        && name.ends_with("5alloc5alloc18handle_alloc_error")
        && handler.sig.params == [INT, INT]
        && handler.sig.returns.is_empty()
}

// Interpret only operations that admit an exact symbolic result. Follow all
// successful executions with a single zero/nonzero split on the argument.
// Any data-dependent control flow we cannot resolve rejects the function.
fn trace(m: &Module, f: &Function, zero: bool) -> Option<Recipe> {
    use Symbol::*;
    let mut values = vec![None; f.values.len()];
    values[f.params[0].index()] = Some(Depth);
    let mut slots = FxHashMap::default();
    let mut records = [[None; 2]; 2];
    let mut alloc = None;
    let mut objects = 0;
    let mut calls = 0;
    let mut pred = BlockId::INVALID;
    let mut bb = BlockId::new(0);
    let mut seen = FxHashSet::default();
    while seen.insert(bb) {
        let mut next = None;
        for id in f.block_insts(bb) {
            let i = &f.insts[id.index()];
            let ops = f.inst_raw_operands(i);
            let get = |n: usize| values.get(*ops.get(n)? as usize).copied().flatten();
            let sym = match i.op {
                Opcode::ConstInt | Opcode::ConstZero if f.value_type(i.result) == Some(INT) => {
                    Int(int(f, i.result.raw())?)
                }
                Opcode::ConstZero if f.value_type(i.result) == Some(PTR) => Pointer(Field::Null),
                Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                    slots.remove(&(ops[0], 0));
                    slots.remove(&(ops[0], 1));
                    continue;
                }
                Opcode::AddrOfSlot => Slot(ops[0], 0),
                Opcode::PtrOffset if get(1)? == Int(WORD) => match get(0)? {
                    Slot(s, 0) => Slot(s, 1),
                    Object(n, 0) => Object(n, 1),
                    _ => return None,
                },
                Opcode::Load
                    if i.flags == InstFlags::NONE && f.value_type(i.result) == Some(PTR) =>
                {
                    let Slot(s, k) = get(0)? else { return None };
                    *slots.get(&(s, k))?
                }
                Opcode::Store
                    if i.flags == InstFlags::NONE
                        && f.value_type(ValueId::new(ops[1])) == Some(PTR) =>
                {
                    match get(0)? {
                        Slot(s, k) if f.slots.get(s as usize)?.size >= (k as u32 + 1) * WORD => {
                            slots.insert((s, k), get(1)?);
                        }
                        Object(n, k) => {
                            let Pointer(field) = get(1)? else { return None };
                            records[n][k] = Some(field);
                        }
                        _ => return None,
                    }
                    continue;
                }
                Opcode::Sub if !zero && get(0)? == Depth && get(1)? == Int(1) => Smaller,
                Opcode::ICmp if i.aux == ICmpPred::Eq as u16 || i.aux == ICmpPred::Ne as u16 => {
                    let eq = i.aux == ICmpPred::Eq as u16;
                    match (get(0)?, get(1)?) {
                        (Depth, Int(0)) | (Int(0), Depth) => DepthTest(zero == eq),
                        (Object(n, 0), Pointer(Field::Null))
                        | (Pointer(Field::Null), Object(n, 0)) => NullTest(n, !eq),
                        _ => return None,
                    }
                }
                Opcode::Select => match get(0)? {
                    DepthTest(test) => get(if test { 1 } else { 2 })?,
                    // Rust's nullable pointer conversion preserves both outcomes.
                    NullTest(n, test)
                        if get(if test { 1 } else { 2 })? == Object(n, 0)
                            && get(if test { 2 } else { 1 })? == Pointer(Field::Null) =>
                    {
                        Object(n, 0)
                    }
                    _ => return None,
                },
                Opcode::PtrToInt if f.value_type(i.result) == Some(INT) => {
                    let Object(n, 0) = get(0)? else { return None };
                    Address(n)
                }
                Opcode::IntToPtr => {
                    let Address(n) = get(0)? else { return None };
                    Object(n, 0)
                }
                Opcode::Call | Opcode::Invoke => {
                    let target = direct(f, i)?;
                    let first = if i.op == Opcode::Invoke {
                        next = Some(BlockId::new(ops[0]));
                        2
                    } else {
                        0
                    };
                    if target == f.id && !zero && calls < 2 && get(first)? == Smaller {
                        calls += 1;
                        Pair(calls - 1)
                    } else if objects < 2
                        && classify_callee_allocator(m, target) == Some(AllocatorKind::Alloc)
                        && m.func_signature(target)?.params == [INT, INT]
                        && get(first)? == Int(RECORD)
                        && get(first + 1)? == Int(WORD)
                        && alloc.is_none_or(|a| a == target)
                    {
                        alloc = Some(target);
                        objects += 1;
                        Object(objects - 1, 0)
                    } else {
                        return None;
                    }
                }
                Opcode::ExtractResult if i.aux < 2 => {
                    let Pair(n) = get(0)? else { return None };
                    Pointer(Field::Child(n, i.aux as usize))
                }
                Opcode::Phi => {
                    let v = f.phi_incomings(i).into_iter().find(|&(b, _)| b == pred)?.1;
                    values[v.index()]?
                }
                Opcode::Jump => {
                    next = Some(BlockId::new(ops[0]));
                    continue;
                }
                Opcode::Branch => {
                    let b = match get(0)? {
                        DepthTest(test) => test,
                        NullTest(_, test)
                            if oom_edge(m, f, BlockId::new(ops[if test { 2 } else { 1 }])) =>
                        {
                            test
                        }
                        _ => return None,
                    };
                    next = Some(BlockId::new(ops[if b { 1 } else { 2 }]));
                    continue;
                }
                Opcode::Return => {
                    let (Object(a, 0), Object(b, 0)) = (get(0)?, get(1)?) else {
                        return None;
                    };
                    if a == b || (!zero && calls == 0) {
                        return None;
                    }
                    // Canonicalize allocation order to the order of the results.
                    return Some(Recipe {
                        alloc: alloc?,
                        calls,
                        records: [
                            [records[a][0]?, records[a][1]?],
                            [records[b][0]?, records[b][1]?],
                        ],
                    });
                }
                _ => return None,
            };
            values[i.result.index()] = Some(sym);
        }
        pred = bb;
        bb = next?;
    }
    None
}

fn recipe(m: &Module, f: &Function) -> Option<Recipe> {
    if f.sig.params != [INT]
        || f.sig.returns != [PTR, PTR]
        || !local(f)
        || f.meta.no_inline
        || f.meta.cold
        || f.blocks.is_empty()
        || f.insts.len() > 1024
        || f.values.len() > 1024
        || !f
            .aux_calls
            .iter()
            .any(|c| matches!(c.target, CallTarget::Direct(id) if id == f.id))
    {
        return None;
    }
    let leaf = trace(m, f, true)?;
    let branch = trace(m, f, false)?;
    // A leaf consists entirely of null records. Ensure each recursive result
    // owns one distinct field, so every instantiated object has one owner.
    if leaf.alloc != branch.alloc || leaf.records != [[Field::Null; 2]; 2] {
        return None;
    }
    for child in 0..branch.calls {
        for lane in 0..2 {
            if branch
                .records
                .iter()
                .flatten()
                .filter(|&&v| v == Field::Child(child, lane))
                .count()
                != 1
            {
                return None;
            }
        }
    }
    Some(branch)
}

// Verify a closed call graph of readers or of release-only destructors. A
// recursive call must follow a pointer load, which strictly descends through
// the acyclic records above. Reject CFG loops and mutual recursion. Because
// nothing admitted here can unwind, only normal invoke edges are reachable.
#[derive(Default)]
struct Walk {
    done: FxHashSet<FuncId>,
    active: FxHashSet<FuncId>,
    release: Option<FuncId>,
}

fn loaded(f: &Function, v: ValueId) -> bool {
    let Some(i) = def(f, v) else { return false };
    match i.op {
        Opcode::Load => true,
        Opcode::PtrOffset => {
            def(f, ValueId::new(f.inst_raw_operands(i)[0])).is_some_and(|p| p.op == Opcode::Load)
        }
        _ => false,
    }
}

impl Walk {
    fn check(&mut self, m: &Module, id: FuncId, destroy: bool) -> Option<()> {
        if self.done.contains(&id) {
            return Some(());
        }
        let f = m.defined_func(id)?;
        if !local(f)
            || f.sig.params != [PTR]
            || f.blocks.is_empty()
            || f.blocks.len() > 64
            || f.insts.len() > 512
            || self.active.len() + self.done.len() >= 8
            || !self.active.insert(id)
        {
            return None;
        }
        match f.sig.returns.as_slice() {
            [] if destroy => (),
            [r] if !destroy && r.int_bits().is_some() => (),
            _ => return None,
        }
        let mut todo = vec![(BlockId::new(0), false)];
        let mut state = vec![0; f.blocks.len()];
        while let Some((bb, exit)) = todo.pop() {
            if exit {
                state[bb.index()] = 2;
                continue;
            }
            match state[bb.index()] {
                1 => return None,
                2 => continue,
                _ => state[bb.index()] = 1,
            }
            todo.push((bb, true));
            for iid in f.block_insts(bb) {
                let i = &f.insts[iid.index()];
                let ops = f.inst_raw_operands(i);
                let val = |n: usize| ValueId::new(ops[n]);
                match i.op {
                    Opcode::ConstInt | Opcode::ConstZero | Opcode::Return => (),
                    Opcode::Jump => todo.push((BlockId::new(ops[0]), false)),
                    Opcode::Branch => {
                        todo.push((BlockId::new(ops[1]), false));
                        todo.push((BlockId::new(ops[2]), false));
                    }
                    Opcode::Phi
                    | Opcode::Select
                    | Opcode::Add
                    | Opcode::Sub
                    | Opcode::Mul
                    | Opcode::And
                    | Opcode::Or
                    | Opcode::Xor
                        if f.value_type(i.result)?.int_bits().is_some() => {}
                    Opcode::ICmp => {
                        if f.value_type(val(0))? == PTR
                            && (i.aux > ICmpPred::Ne as u16
                                || !(0..2).any(|k| {
                                    def(f, val(k)).is_some_and(|x| x.op == Opcode::ConstZero)
                                }))
                        {
                            return None;
                        }
                    }
                    Opcode::Load
                        if i.flags == InstFlags::NONE
                            && f.value_type(i.result)? == PTR
                            && ops[1] <= WORD => {}
                    Opcode::PtrOffset
                        if int(f, ops[1])? == WORD
                            && (val(0) == f.params[0] || def(f, val(0))?.op == Opcode::Load) => {}
                    Opcode::Call | Opcode::Invoke => {
                        let target = direct(f, i)?;
                        let first = if i.op == Opcode::Invoke {
                            todo.push((BlockId::new(ops[0]), false));
                            2
                        } else {
                            0
                        };
                        if target == id {
                            if !loaded(f, val(first)) {
                                return None;
                            }
                        } else if destroy
                            && classify_callee_allocator(m, target) == Some(AllocatorKind::Dealloc)
                        {
                            if !loaded(f, val(first))
                                || int(f, ops[first + 1])? != RECORD
                                || int(f, ops[first + 2])? != WORD
                                || self.release.is_some_and(|a| a != target)
                            {
                                return None;
                            }
                            self.release = Some(target);
                        } else {
                            self.check(m, target, destroy)?;
                        }
                    }
                    _ => return None,
                }
            }
        }
        self.active.remove(&id);
        self.done.insert(id);
        Some(())
    }
}

struct Site {
    build: InstId,
    read: InstId,
    drop: InstId,
    root: ValueId,
    depth: ValueId,
    release: FuncId,
}

struct Uses {
    values: Vec<u32>,
    addresses: Vec<u8>,
}

impl Uses {
    fn new(f: &Function) -> Self {
        // Build this once per candidate caller, even with many rejected sites.
        let mut addresses = vec![0u8; f.slots.len()];
        for (i, link) in f.insts.iter().zip(&f.inst_links) {
            if i.op == Opcode::AddrOfSlot && link.block.is_valid() {
                let count = &mut addresses[f.inst_raw_operands(i)[0] as usize];
                *count = count.saturating_add(1);
            }
        }
        Self {
            values: value_use_counts(f),
            addresses,
        }
    }
}

// Require a single private root with exactly the stores, borrow, and drop.
// Counting the pair, each extract and *all* aliases of the slot also rules out
// uses from other blocks (including landing pads and later loop iterations).
fn site(m: &Module, f: &Function, build: InstId, counts: &Uses, alloc: FuncId) -> Option<Site> {
    let uses = &counts.values;
    let call = &f.insts[build.index()];
    let [normal, _, depth] = *f.inst_raw_operands(call) else {
        return None;
    };
    let head = f.inst_links[build.index()].block;
    let bb = BlockId::new(normal);
    if f.blocks[head.index()].region.is_valid()
        || f.blocks[bb.index()].region.is_valid()
        || f.block_preds(bb) != [head]
        || call.result.is_invalid()
        || uses[call.result.index()] != 2
    {
        return None;
    }
    let mut body = f.block_insts(bb);
    let a = &f.insts[body.next()?.index()];
    let b = &f.insts[body.next()?.index()];
    let first = &f.insts[body.next()?.index()];
    let offset = &f.insts[body.next()?.index()];
    let second = &f.insts[body.next()?.index()];
    let read = body.next()?;
    let borrow = &f.insts[read.index()];
    for (k, i) in [a, b].iter().enumerate() {
        if i.op != Opcode::ExtractResult
            || i.aux as usize != k
            || f.inst_raw_operands(i) != [call.result.raw()]
            || uses[i.result.index()] != 1
        {
            return None;
        }
    }
    if first.op != Opcode::Store
        || second.op != Opcode::Store
        || offset.op != Opcode::PtrOffset
        || first.flags != InstFlags::NONE
        || second.flags != InstFlags::NONE
        || borrow.op != Opcode::Call
    {
        return None;
    }
    let root = ValueId::new(f.inst_raw_operands(first)[0]);
    let addr = def(f, root)?;
    if addr.op != Opcode::AddrOfSlot
        || uses[root.index()] != 4
        || uses[offset.result.index()] != 1
        || f.inst_raw_operands(first) != [root.raw(), a.result.raw(), WORD]
        || f.inst_raw_operands(offset)[0] != root.raw()
        || int(f, f.inst_raw_operands(offset)[1])? != WORD
        || f.inst_raw_operands(second) != [offset.result.raw(), b.result.raw(), WORD]
        || f.inst_raw_operands(borrow) != [root.raw()]
    {
        return None;
    }
    let slot = f.inst_raw_operands(addr)[0];
    let local = f.slots.get(slot as usize)?;
    if local.size != RECORD || local.align < WORD || counts.addresses[slot as usize] != 1 {
        return None;
    }
    let drop = f.blocks[bb.index()].last_inst;
    let cleanup = &f.insts[drop.index()];
    if cleanup.op != Opcode::Invoke || f.inst_raw_operands(cleanup)[2..] != [root.raw()] {
        return None;
    }
    let cont = BlockId::new(f.inst_raw_operands(cleanup)[0]);
    if f.insts[f.blocks[cont.index()].first_inst.index()].op == Opcode::Phi {
        return None;
    }
    // The root cannot alias any other storage. Preserve independent scalar
    // updates between the read and the drop on both paths.
    for id in body.take_while(|id| *id != drop) {
        let i = &f.insts[id.index()];
        match i.op {
            Opcode::Load | Opcode::Store if i.flags == InstFlags::NONE => (),
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::And | Opcode::Or | Opcode::Xor => (),
            _ => return None,
        }
    }
    Walk::default().check(m, direct(f, borrow)?, false)?;
    let mut destroy = Walk::default();
    destroy.check(m, direct(f, cleanup)?, true)?;
    let release = destroy.release?;
    // Do not mix the Rust global allocator and the default allocator.
    if m.func_name(alloc)?.ends_with("__rdl_alloc")
        != m.func_name(release)?.ends_with("__rdl_dealloc")
    {
        return None;
    }
    Some(Site {
        build,
        read,
        drop,
        root,
        depth: ValueId::new(depth),
        release,
    })
}

impl Recipe {
    // Bounds both the dynamic shifts and the size of a speculative request.
    // Also cap linear recursion independently of the byte budget.
    fn max_depth(&self) -> u32 {
        if self.calls == 1 {
            (MAX_BYTES / STEP - 1).min(1023)
        } else {
            (MAX_BYTES / STEP + 1).ilog2() - 1
        }
    }

    // Breadth-first numbering makes the destination of each pointer a
    // function of the current byte offset. With fanout k, the children of
    // record pair i start at k*i + 1. Exactly (count - 1)/k pairs have
    // children, and the remaining all-null leaves form one contiguous suffix.
    fn fill(&self, b: &mut FunctionBuilder<'_>, arena: ValueId, bytes: ValueId) {
        let entry = b.current_block();
        let header = b.create_block();
        let body = b.create_block();
        let leaves = b.create_block();
        let zero = b.const_int(INT, 0);
        let null = b.const_zero(PTR);
        let step = b.const_int(INT, STEP.into());
        let remaining = b.sub(bytes, step);
        let inner = if self.calls == 2 {
            let one = b.const_int(INT, 1);
            b.binop(Opcode::LShr, InstFlags::NONE, remaining, one)
        } else {
            remaining
        };
        b.jump(header);
        b.switch_to_block(header);
        let (phi, off) = b.phi(INT, &[(entry, zero)]);
        let more = b.icmp(ICmpPred::Ult, off, inner);
        b.branch(more, body, leaves);
        b.switch_to_block(body);
        let dst = b.ptr_offset(arena, off);
        let child_offset = if self.calls == 2 {
            b.add(off, off)
        } else {
            off
        };
        let src = b.ptr_offset(arena, child_offset);
        let mut values = [null; 4];
        for (slot, &field) in values.iter_mut().zip(self.records.iter().flatten()) {
            *slot = match field {
                Field::Null => null,
                Field::Child(child, lane) => {
                    let delta = (child as u32 + 1) * STEP + lane as u32 * RECORD;
                    let delta = b.const_int(INT, delta.into());
                    b.ptr_offset(src, delta)
                }
            };
        }
        for (idx, value) in values.into_iter().enumerate() {
            let offset = b.const_int(INT, (idx as u32 * WORD).into());
            let addr = b.ptr_offset(dst, offset);
            b.store(addr, value, WORD);
        }
        let next = b.add(off, step);
        b.add_phi_incoming(phi, body, next);
        b.jump(header);
        b.switch_to_block(leaves);
        let start = b.ptr_offset(arena, inner);
        let len = b.sub(bytes, inner);
        let byte = b.const_int(TypeId::I8, 0);
        b.memset(start, byte, len, WORD, false);
    }
}

// Move a suffix without renumbering definitions, value flags, or call metadata.
fn move_suffix(f: &mut Function, mut id: InstId, dest: BlockId) {
    while id.is_valid() {
        let next = f.inst_links[id.index()].next;
        f.unlink_inst(id);
        let prev = f.blocks[dest.index()].last_inst;
        f.inst_links[id.index()] = InstLink {
            prev,
            next: InstId::INVALID,
            block: dest,
        };
        if prev.is_valid() {
            f.inst_links[prev.index()].next = id;
        } else {
            f.blocks[dest.index()].first_inst = id;
        }
        f.blocks[dest.index()].last_inst = id;
        id = next;
    }
}

fn rewrite(f: &mut Function, site: Site, recipe: &Recipe) {
    let head = f.inst_links[site.build.index()].block;
    let slow_init = f.inst_links[site.read.index()].block;
    let unwind = BlockId::new(f.inst_raw_operands(&f.insts[site.build.index()])[1]);
    let cleanup = f.inst_raw_operands(&f.insts[site.drop.index()]);
    let (cont, drop_unwind) = (BlockId::new(cleanup[0]), BlockId::new(cleanup[1]));
    let slow = f.create_block();
    let request = f.create_block();
    let fast = f.create_block();
    let join = f.create_block();
    let drop = f.create_block();
    let free = f.create_block();
    move_suffix(f, site.build, slow);
    rename_phi_pred(f, unwind, head, slow);
    move_suffix(f, site.drop, drop);
    rename_phi_pred(f, drop_unwind, slow_init, drop);

    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(head);
    let null = b.const_zero(PTR);
    let zero = b.const_int(INT, 0);
    let one = b.const_int(INT, 1);
    let limit = b.const_int(INT, recipe.max_depth().into());
    let align = b.const_int(INT, WORD.into());
    let step = b.const_int(INT, STEP.into());
    let bounded = b.icmp(ICmpPred::Ule, site.depth, limit);
    b.branch(bounded, request, slow);
    b.switch_to_block(request);
    let count = if recipe.calls == 1 {
        b.add(site.depth, one)
    } else {
        let two = b.const_int(INT, 2);
        let power = b.binop(Opcode::Shl, InstFlags::NONE, two, site.depth);
        b.sub(power, one)
    };
    let bytes = b.mul(count, step);
    let arena = b
        .call(recipe.alloc, &[bytes, align], PTR, None, None)
        .unwrap();
    let failed = b.icmp(ICmpPred::Eq, arena, null);
    b.branch(failed, slow, fast);
    b.func_mut().set_branch_weight(request, 1, 2000);

    b.switch_to_block(fast);
    recipe.fill(&mut b, arena, bytes);
    let ready = b.current_block();
    let stride = b.const_int(INT, RECORD.into());
    let right = b.ptr_offset(arena, stride);
    b.store(site.root, arena, WORD);
    let second = b.ptr_offset(site.root, align);
    b.store(second, right, WORD);
    b.jump(join);

    b.switch_to_block(join);
    let (_, base) = b.phi(PTR, &[(slow_init, null), (ready, arena)]);
    let (_, size) = b.phi(INT, &[(slow_init, zero), (ready, bytes)]);
    move_suffix(b.func_mut(), site.read, join);
    let separate = b.icmp(ICmpPred::Eq, base, null);
    b.branch(separate, drop, free);
    b.switch_to_block(slow_init);
    b.jump(join);
    b.switch_to_block(free);
    b.call(site.release, &[base, size, align], TypeId::VOID, None, None);
    b.jump(cont);
    b.finish();
}

impl ModulePass for AllocationRegion {
    fn name(&self) -> &'static str {
        "allocation-region"
    }

    fn run(
        &self,
        m: &mut Module,
        cfg: &OptPipelineConfig,
        _: &mut AnalysisCache,
        _: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level != OptLevel::Aggressive
            || !matches!(m.target.arch, Arch::AArch64 | Arch::X86_64)
        {
            return Ok(PreservedAnalyses::ALL);
        }
        let candidates: FxHashMap<_, _> = m
            .functions
            .iter()
            .filter_map(|f| recipe(m, f).map(|r| (f.id, r)))
            .collect();
        if candidates.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        let mut sites = Vec::new();
        'callers: for f in &m.functions {
            if f.meta.cold
                || f.meta.opt_level != OptLevel::Aggressive
                || f.aux_calls.len() > 65000
                || !f.aux_calls.iter().any(
                    |c| matches!(c.target, CallTarget::Direct(id) if candidates.contains_key(&id)),
                )
            {
                continue;
            }
            let mut uses = None;
            for block in &f.blocks {
                let id = block.last_inst;
                if id.is_invalid() {
                    continue;
                }
                let i = &f.insts[id.index()];
                if i.op != Opcode::Invoke {
                    continue;
                }
                let Some(target) = direct(f, i) else { continue };
                let Some(r) = candidates.get(&target) else {
                    continue;
                };
                let counts = uses.get_or_insert_with(|| Uses::new(f));
                if let Some(s) = site(m, f, id, counts, r.alloc) {
                    sites.push((f.id, target, s));
                    if sites.len() == 16 {
                        break 'callers;
                    }
                }
            }
        }
        if sites.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        for (caller, target, s) in sites {
            rewrite(m.defined_func_mut(caller).unwrap(), s, &candidates[&target]);
        }
        Ok(PreservedAnalyses::NONE)
    }
}

#[cfg(test)]
#[path = "allocation_region_tests.rs"]
mod tests;
