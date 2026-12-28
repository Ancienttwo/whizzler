//! Intra-block single-use expression stackification analysis for WebAssembly.
//!
//! Identifies SSA values whose defining expression can be evaluated directly at
//! their unique intra-block consumer without storing into and reloading from a
//! Wasm local. Tracks transitive `Load` dependencies so no expression containing
//! a memory load is ever deferred past a memory or trap barrier.

use rustc_hash::FxHashMap;
use wz_ir::{BlockId, Function, Inst, InstFlags, InstId, Opcode, TypeId, ValueId};

use super::MAX_INLINE_DEPTH;

/// Computes which SSA values are safe to stackify (inline into their single
/// intra-block consumer) to elide `local.set`/`local.get` pairs.
pub(super) fn compute_inlineable_values(func: &Function) -> Vec<bool> {
    let nvals = func.values.len();
    let mut use_count = vec![0u32; nvals];
    let mut single_user: Vec<Option<(BlockId, InstId)>> = vec![None; nvals];
    let mut used_in_phi = vec![false; nvals];

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            let raw = func.inst_raw_operands(inst);
            if inst.op == Opcode::Phi {
                let mut i = 1;
                while i < raw.len() {
                    let v = raw[i] as usize;
                    if v < nvals {
                        use_count[v] = use_count[v].saturating_add(1);
                        used_in_phi[v] = true;
                    }
                    i += 2;
                }
                continue;
            }
            for_each_value_operand(func, inst, |vid| {
                let v = vid.index();
                if v < nvals {
                    use_count[v] = use_count[v].saturating_add(1);
                    if use_count[v] == 1 {
                        single_user[v] = Some((bb, iid));
                    } else {
                        single_user[v] = None;
                    }
                }
            });
        }
    }

    let mut inlineable = vec![false; nvals];
    let mut has_inlined_load = vec![false; nvals];

    // Check each block in order for safe single-use intra-block stackification.
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let insts: Vec<InstId> = func.block_insts(bb).collect();
        let mut pos_map: FxHashMap<InstId, usize> = FxHashMap::default();
        for (pos, &iid) in insts.iter().enumerate() {
            pos_map.insert(iid, pos);
        }

        // Track side-effect barriers (memory writes, volatile loads, calls, traps) per instruction.
        let mut barrier_prefix = Vec::with_capacity(insts.len() + 1);
        barrier_prefix.push(0u32);
        let mut barriers = 0u32;
        for &iid in &insts {
            let inst = &func.insts[iid.index()];
            if is_memory_or_trap_barrier(inst.op)
                || (inst.op == Opcode::Load && inst.flags.contains(InstFlags::VOLATILE))
            {
                barriers += 1;
            }
            barrier_prefix.push(barriers);
        }

        let mut tree_depth = vec![0usize; nvals];

        for (def_pos, &iid) in insts.iter().enumerate() {
            let inst = &func.insts[iid.index()];
            let res = inst.result;
            if res.is_invalid() {
                continue;
            }
            let vi = res.index();
            if use_count[vi] != 1 || used_in_phi[vi] {
                continue;
            }
            let Some((use_bb, use_iid)) = single_user[vi] else {
                continue;
            };
            if use_bb != bb {
                continue;
            }
            let res_ty = func.values[vi].ty;
            // Only stackify single-Wasm-slot values (not I128 or Pair).
            if !is_single_wasm_slot_ty(res_ty) {
                continue;
            }
            // Verify consumer evaluates this operand at most once.
            let consumer = &func.insts[use_iid.index()];
            if !is_single_eval_consumer(consumer, func) {
                continue;
            }
            let is_pure = is_pure_inlineable_op(inst);
            let is_nonvolatile_load =
                inst.op == Opcode::Load && !inst.flags.contains(InstFlags::VOLATILE);
            if !is_pure && !is_nonvolatile_load {
                continue;
            }

            // Compute expression tree depth and propagate transitive inlined `Load` dependency.
            let mut max_child_depth = 0usize;
            let mut subtree_has_load = is_nonvolatile_load;
            for_each_value_operand(func, inst, |op_v| {
                let oi = op_v.index();
                if oi < nvals && inlineable[oi] {
                    max_child_depth = max_child_depth.max(tree_depth[oi] + 1);
                    if has_inlined_load[oi] {
                        subtree_has_load = true;
                    }
                }
            });
            if max_child_depth >= MAX_INLINE_DEPTH {
                continue;
            }

            // Any expression that directly or transitively evaluates a `Load` MUST NOT
            // cross a memory/trap barrier before its consumer (e.g. `Add(Load(p), 1)`
            // must not be deferred past `Store(p, 999)`).
            if subtree_has_load {
                let barrier_free = pos_map.get(&use_iid).is_some_and(|&use_pos| {
                    use_pos > def_pos && barrier_prefix[use_pos] == barrier_prefix[def_pos + 1]
                });
                if !barrier_free {
                    continue;
                }
            }

            tree_depth[vi] = max_child_depth;
            has_inlined_load[vi] = subtree_has_load;
            inlineable[vi] = true;
        }
    }

    inlineable
}

fn is_single_wasm_slot_ty(ty: TypeId) -> bool {
    matches!(
        ty,
        TypeId::I1
            | TypeId::I8
            | TypeId::I16
            | TypeId::I32
            | TypeId::PTR
            | TypeId::I64
            | TypeId::F32
            | TypeId::F64
    )
}

fn is_pure_inlineable_op(inst: &Inst) -> bool {
    matches!(
        inst.op,
        Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Neg
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Not
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr
            | Opcode::Clz
            | Opcode::Ctz
            | Opcode::Popcnt
            | Opcode::ICmp
            | Opcode::Select
            | Opcode::Trunc
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::PtrToInt
            | Opcode::IntToPtr
            | Opcode::Bitcast
            | Opcode::FAdd
            | Opcode::FSub
            | Opcode::FMul
            | Opcode::FDiv
            | Opcode::FNeg
            | Opcode::FAbs
            | Opcode::FSqrt
            | Opcode::FCeil
            | Opcode::FFloor
            | Opcode::FTrunc
            | Opcode::FCopySign
            | Opcode::FPTrunc
            | Opcode::FPExt
            | Opcode::SIToFP
            | Opcode::UIToFP
            | Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
            | Opcode::PtrOffset
    )
}

fn is_memory_or_trap_barrier(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Store
            | Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::Call
            | Opcode::IndirectCall
            | Opcode::TailCall
            | Opcode::Invoke
            | Opcode::LandingPad
            | Opcode::Resume
            | Opcode::CatchSwitch
            | Opcode::CatchPad
            | Opcode::CleanupPad
            | Opcode::CatchRet
            | Opcode::CleanupRet
            | Opcode::AtomicLoad
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg
            | Opcode::AtomicWait
            | Opcode::AtomicNotify
            | Opcode::MemGrow
            | Opcode::VaStart
            | Opcode::VecMaskedStore
            | Opcode::Fence
            | Opcode::SDiv
            | Opcode::UDiv
            | Opcode::SRem
            | Opcode::URem
            | Opcode::FPToSI
            | Opcode::FPToUI
            | Opcode::Trap
            | Opcode::Unreachable
    )
}

fn is_single_eval_consumer(inst: &Inst, func: &Function) -> bool {
    match inst.op {
        Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::Neg
        | Opcode::SDiv
        | Opcode::UDiv
        | Opcode::SRem
        | Opcode::URem
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Not
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr
        | Opcode::Clz
        | Opcode::Ctz
        | Opcode::Popcnt
        | Opcode::ICmp
        | Opcode::Select
        | Opcode::Trunc
        | Opcode::ZExt
        | Opcode::SExt
        | Opcode::PtrToInt
        | Opcode::IntToPtr
        | Opcode::Bitcast
        | Opcode::FAdd
        | Opcode::FSub
        | Opcode::FMul
        | Opcode::FDiv
        | Opcode::FNeg
        | Opcode::FAbs
        | Opcode::FSqrt
        | Opcode::FCeil
        | Opcode::FFloor
        | Opcode::FTrunc
        | Opcode::FCopySign
        | Opcode::FPTrunc
        | Opcode::FPExt
        | Opcode::SIToFP
        | Opcode::UIToFP
        | Opcode::FPToSI
        | Opcode::FPToUI
        | Opcode::PtrOffset
        | Opcode::Load
        | Opcode::Store
        | Opcode::Call
        | Opcode::IndirectCall
        | Opcode::Branch
        | Opcode::Return => {
            // Ensure result type is single-slot (so I128 consumers don't double-read).
            if inst.result.is_valid() {
                let rty = func.values[inst.result.index()].ty;
                if !is_single_wasm_slot_ty(rty) {
                    return false;
                }
            }
            // Also ensure for ICmp/Store/Trunc/ZExt/SExt that operand isn't I128.
            let raw = func.inst_raw_operands(inst);
            if matches!(
                inst.op,
                Opcode::ICmp | Opcode::Store | Opcode::Trunc | Opcode::ZExt | Opcode::SExt
            ) && let Some(&first) = raw.first()
                && let Some(meta) = func.values.get(first as usize)
                && !is_single_wasm_slot_ty(meta.ty)
            {
                return false;
            }
            true
        }
        _ => false,
    }
}

fn for_each_value_operand(func: &Function, inst: &Inst, mut f: impl FnMut(ValueId)) {
    let raw = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::ConstVec
        | Opcode::AddrOfSlot
        | Opcode::AddrOfGlobal
        | Opcode::LifetimeStart
        | Opcode::LifetimeEnd
        | Opcode::Jump
        | Opcode::Unreachable
        | Opcode::Trap
        | Opcode::Fence
        | Opcode::Prefetch => {}
        Opcode::Branch => {
            if let Some(&c) = raw.first() {
                f(ValueId::new(c));
            }
        }
        Opcode::Switch => {
            if let Some(&s) = raw.first() {
                f(ValueId::new(s));
            }
        }
        Opcode::Load | Opcode::AtomicLoad => {
            if let Some(&p) = raw.first() {
                f(ValueId::new(p));
            }
        }
        Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicNotify => {
            if raw.len() >= 2 {
                f(ValueId::new(raw[0]));
                f(ValueId::new(raw[1]));
            }
        }
        Opcode::Memcpy
        | Opcode::Memmove
        | Opcode::Memset
        | Opcode::AtomicCmpXchg
        | Opcode::AtomicWait
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore => {
            for &w in raw.iter().take(3) {
                f(ValueId::new(w));
            }
        }
        Opcode::MemSize | Opcode::LandingPad | Opcode::CatchSwitch => {}
        Opcode::Invoke => {
            // `raw[0]` = normal_bb, `raw[1]` = unwind_bb; value operands start at index 2.
            for &w in raw.iter().skip(2) {
                f(ValueId::new(w));
            }
        }
        Opcode::CatchRet | Opcode::CleanupRet => {
            if let Some(&tok) = raw.first() {
                f(ValueId::new(tok));
            }
        }
        Opcode::Phi => {
            let mut i = 1;
            while i < raw.len() {
                f(ValueId::new(raw[i]));
                i += 2;
            }
        }
        _ => {
            for &w in raw {
                f(ValueId::new(w));
            }
        }
    }
}
